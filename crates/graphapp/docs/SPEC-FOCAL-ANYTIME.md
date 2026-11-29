# SPEC-0004: High-Throughput Sharded Delivery, FocalLens Working Views & Anytime Graph Approximations

- **Crate:** `graphapp` (zero external dependencies, `std`-only Rust 2021)
- **License:** The Unlicense
- **Design Principle:** Deterministic, portable CPU-first graph computation. Every algorithm honors explicit resource/step budgets, produces bit-for-bit identical outputs across runs and thread counts for identical seeds/inputs, and reports honest truncation/confidence metadata.

---

## 1. Substrate Throughput & Sharded Deterministic Delivery

### 1.1 Bottlenecks Measured on Baseline `graphapp-bench`

Baseline measurement on `100,000` actors, `1,000,000` directed edges (`deg=10`, `seed=2501`), `20` ticks (2-vCPU Xeon @ 2.30 GHz, `--release`):

| Backend | Elapsed | Ticks/s | Msgs/s | Final Digest |
|---|---:|---:|---:|---|
| `sequential` | 2.399s | 8.3 | 8.34M | `84315f7784e3546c` |
| `parallel workers=1` | 2.198s | 9.1 | 9.10M | `84315f7784e3546c` |
| `parallel workers=4` | 2.122s | 9.4 | 9.43M | `84315f7784e3546c` |

Three concrete bottlenecks explain the near-1.0× parallel scaling:
1. **Mailbox Tag Bloat (`[Option<M>; C]`):** For `PageRank` (`M = f32`, `C = 64`), `size_of::<Option<f32>>() == 8`, inflating per-actor mailbox memory from 256 B to 512 B (51.2 MB across 100k actors, thrashing L3 cache on random writes).
2. **Double-Copy Sequential `deliver_all()`:** Every tick drained each actor's outbox into an intermediate `scratch` vector and then drained `scratch` single-threaded across all 100k mailboxes.
3. **Unparallelized Emission Flush:** Only `run_phase` ran in parallel; the 1M random mailbox writes in `deliver_all` ran on 1 thread.

### 1.2 Zero-Tag Ring Mailbox (`[MaybeUninit<M>; C]`)

Because `MailboxHeader` already tracks monotonic `head` (claimed) and `tail` (consumed) with invariant `0 <= head - tail <= C` and `M: Copy` (no drop glue):
- Slot `k` is initialized if and only if `k ∈ [tail, head)` modulo `C`.
- `put(slot, msg)` writes `MaybeUninit::new(msg)` strictly before `head += 1`.
- `take_claimed(slot)` reads `assume_init()` strictly when `tail < snap_head`, before `tail += 1`.
- Memory per `Mailbox<f32, 64>` drops by **50%** (`512 B → 256 B`), matching the spec's `C * size_of::<M>()` formula.

### 1.3 Two-Phase Sharded Parallel Delivery (Canonical Order Proof)

For `W > 1` workers on `N` actors:
- Partition senders into `W` contiguous chunks `[w * s_chunk, min((w+1) * s_chunk, N))`.
- Partition destinations into `W` contiguous shards `[d * d_chunk, min((d+1) * d_chunk, N))`, where `d_chunk = N.div_ceil(W)`.
- **Phase A (Parallel Scatter):** Worker `w` drains its sender chunk in ascending `s`, and within `s` in emission index order `emit_idx = 0, 1, ...`, pushing `(s, emit_idx, dst, msg)` into `buckets[w][dst / d_chunk]`. Reusable `DeliveryScratch` retains `Vec` capacity across ticks (zero steady-state allocation).
- **Phase B (Parallel Sharded Deliver):** Worker `d` owns disjoint slices `headers[d_start..d_end]` and `mailboxes[d_start..d_end]`. It iterates `w = 0..W` in ascending worker order and delivers every entry in `buckets[w][d]`.
  - **Order Proof:** Since `w1 < w2 ⇒ max_sender(w1) < min_sender(w2)`, and within each `w` entries are appended in ascending `(s, emit_idx)`, every destination `dst` receives messages in **strictly identical `(sender_id, emit_idx)` order** to sequential delivery.
  - **Overflow Proof:** Because arrival order at each `dst` is identical, the exact same subset of messages overflows. Overflows are recorded as `(s, emit_idx, msg)` in `shard_drops[d]`.
- **Phase C (Cold Drop Merge):** Only when `dropped_this_tick > 0`, all `shard_drops` are merged, sorted by `(s, emit_idx)`, and appended to `drop_returns[s]`, preserving exact `ActorClass::on_dropped` callback order even when one sender overflows across multiple destination shards.

**Invariant:** `SequentialBackend` and `ParallelBackend(W)` for all `W >= 1` MUST produce **bit-for-bit identical** `JournalRecord` hash chains on every actor class, including under overflow.

---

## 2. Portable Weighted CSR Graph (`src/csr.rs`)

`WeightedCsr` stores a compact, immutable, dual-indexed (out-edges + in-edges) weighted directed graph:
- `out_offsets: Vec<u32>`, `out_targets: Vec<u32>`, `out_weights: Vec<f32>`
- `in_offsets: Vec<u32>`, `in_sources: Vec<u32>`, `in_weights: Vec<f32>`
- `node_kind: Vec<u16>` (domain/ontology class tag per vertex)
- `node_weight: Vec<f32>` (prior/importance weight per vertex)

Memory footprint: `16 * N + 16 * E` bytes (`~17.6 MB` for 100k nodes and 1M directed edges — fits in L3/RAM on phones, edge devices, and servers alike). Includes deterministic generators (`synth_directed`, `synth_sbm`, `synth_metric_points`) using `splitmix64`.

---

## 3. `FocalLens` Multi-Lane Local Subgraph Cache & `QuotientSketch` (`src/focal.rs`)

Instead of materializing or scanning a full graph during rapid focus shifts, `FocalLens` maintains a bounded cache of **warm ego-subgraphs ("lanes")** plus a bounded archive of **compressed structural summaries ("quotient sketches")**.

### 3.1 Operations & Complexity Bounds

| Operation | Complexity | Purpose |
|---|---|---|
| `focus_on(graph, seeds, hops, max_nodes)` | `O(max_nodes · d̄)` (bounded, independent of `N`) | Materialize or hit a `k`-hop induced subgraph with hard node cap |
| `tick_decay()` | `O(L_warm)` | Exponential salience decay `s ← s · γ`; auto-evict cold lanes to `QuotientSketch` |
| `compare_lanes(a, b)` | `O(|V_a| + |V_b|)` | Sorted-merge node intersection, Jaccard similarity, 1-hop seam bridges |
| `compare_active_against_all()` | `O(L_warm · max_nodes)` | Continuously compare active lane against all warm background lanes |
| `spawn_along_seam(graph, lane, top_k, ...)` | `O(max_nodes · d̄)` | Pivot across highest-scoring boundary seam edges into an adjacent subgraph |
| `compress_to_sketch(graph, lane)` | `O(|V_l| + |E_l|)` | Contract lane by `node_kind` into a fixed-size SHA-256 content-addressed `QuotientSketch` |
| `match_archived_sketches(graph, lane, top_k)` | `O(L_arch · K_classes)` | Fast structural cosine+Jaccard similarity against archived sketches |

### 3.2 `QuotientSketch` Invariants
- Partition induced vertices by `node_kind: u16` into `SuperNode`s carrying `(class_id, member_count, total_weight, exemplar_global_id, degree_quartiles)`.
- Aggregate induced edges between classes into `SuperEdge`s `(src_class, dst_class, edge_count, weight_sum)`.
- Record structural motif vector `[num_nodes, num_edges, boundary_seams, distinct_classes]` and canonical SHA-256 `digest`.
- Two isomorphic subgraphs with identical `node_kind` labels and weights produce identical `sketch_similarity == 1.0`.

---

## 4. Anytime / Truncated Approximation Suite (`src/anytime.rs`)

Every algorithm accepts a deterministic `Budget { max_steps: u64 }` and returns `AnytimeResult<T>`:
- `value: T` — always a valid incumbent solution when truncated early
- `score: f64` — objective metric (e.g., tour cost, conductance, top path score)
- `steps_used: u64` — strictly `<= budget.max_steps`
- `truncated: bool` — explicit disclosure of whether termination was budget-limited vs. converged
- `digest: [u8; 32]` — canonical SHA-256 over outputs for deterministic replay checks

### 4.1 Included Algorithms

1. **Anytime Greedy Nearest-Neighbor + Bounded 2-Opt (`anytime_tsp_2opt`, `anytime_tsp_multistart`):**
   - Instant `O(n²)` greedy feasible tour, followed by monotone improving 2-Opt edge swaps until local optimum or `Budget` exhaustion.
   - **Invariant:** `final_cost <= greedy_cost`; increasing budget never degrades single-start 2-Opt cost.
2. **Deterministic Truncated Beam Search (`beam_search_paths`):**
   - Multi-hop path/hypothesis ranking on `WeightedCsr` with configurable `beam_width`, `max_depth`, `length_penalty`, simple-path cycle avoidance, and canonical `(score_bits, node_id)` tie-breaking.
3. **Sublinear Local Push Personalized PageRank + Conductance Sweep Cut (`local_push_ppr`):**
   - Andersen–Chung–Lang (ACL) `approx_ppr` push algorithm starting from seed set `S`.
   - Touches only `O(1 / (α · ε))` work — **independent of total graph size `N`**.
   - **Conservation Invariant:** `Σ p[u] + Σ r[u] == 1.0` (within `f64` rounding) at every step, even when truncated!
   - Computes minimum-conductance **sweep cut** over degree-normalized `p[u] / deg(u)` ordering to identify the tightest natural cluster boundary around `S`.
4. **Deterministic UCB1 Bandit Rollout Allocator (`ucb1_rollout_rank`):**
   - Allocates a finite evaluation `Budget` across `K` candidate hypotheses/arms using `mean + c · sqrt(ln(t) / n_i)`.
   - Reports `(mean, lcb, ucb, pulls)` per arm — explicit confidence intervals, concentrating probes on top candidates while pruning weak arms early.
5. **Landmark Triangle-Inequality Distance Index + Weighted Anytime A* (`LandmarkIndex`, `anytime_landmark_astar`):**
   - Precomputes exact Dijkstra/BFS distances from `L` deterministic landmarks.
   - Provides `O(L)` admissible lower bound `max_l |d(l, u) - d(l, v)|` and upper bound `min_l (d(l, u) + d(l, v))`.
   - Drives bounded weighted A* (`f = g + w · h`, `w >= 1.0`): exact shortest path at `w = 1.0`, faster approximate paths at `w > 1.0`, clean early termination at `Budget`.

---

## 5. Verification & Benchmark Gates

1. **Differential Determinism:** `SequentialBackend` ≡ `ParallelBackend(1)` ≡ `ParallelBackend(2)` ≡ `ParallelBackend(4)` digest-for-digest across `PageRank`, `Ledger` (with active overflow), `Counter`, and `SelfCorrect`.
2. **Mathematical Oracles:**
   - ACL PPR probability mass conservation (`|Σp + Σr - 1.0| < 1e-9`) and SBM community recovery.
   - 2-Opt tour validity (exact permutation of `0..n`) and monotone cost improvement.
   - Landmark triangle inequality (`lb <= exact <= ub`) over random vertex pairs.
   - `FocalLens` bounded memory, exact sorted-merge intersection, decay eviction to sketch, and sketch similarity sanity.
3. **Honest CPU Benchmarks (`graphapp-bench` & `focal-bench`):** All throughput and latency figures measured live in `--release` on the target CPU and printed verbatim.

### 5.1 Measured Results (2-vCPU Intel Xeon @ 2.30 GHz, `--release`, zero external deps)

#### Substrate (`graphapp-bench --actors 100000 --deg 10 --ticks 20`)

| Configuration | Before | After | Speedup | Final 24-Tick Digest |
|---|---:|---:|---:|---|
| `sequential` | 2.399s (8.34M msgs/s) | 2.006s (9.97M msgs/s) | 1.20× | `84315f7784e3546c` |
| `parallel workers=4` | 2.122s (9.43M msgs/s) | **0.573s (34.91M msgs/s)** | **3.70×** | `84315f7784e3546c` |

#### FocalLens & Anytime Suite (`focal-bench`)

| Workload | Measured Latency / Throughput | Key Metric |
|---|---|---|
| `WeightedCsr` SBM (50k nodes, 600k directed edges) | 34 ms build | 9.82 MB total RAM |
| `FocalLens` focus switch (cap=128) | 173.0 µs/op | 195.8 KB across 8 warm lanes |
| `FocalLens` compare active vs all 8 warm lanes | 49.7 µs/op | Exact sorted-merge + 1-hop bridges |
| `FocalLens` `QuotientSketch` match (64 archived) | 84.0 µs/op | SHA-256 content-addressed sketches |
| ACL Local Push PPR + Sweep Cut (50k-node SBM) | 1.09 ms | Touched 341 nodes (0.68%), mass=1.000000000, F1=1.000 |
| Anytime TSP (`N=400`, budget `0 → 50k → full`) | 0.28 ms → 0.93 ms → 8.05 ms | `9894.9 → 9621.0 (-2.8%) → 8356.9 (-15.5%)` |
| Truncated Beam Search (50k SBM, width=32, depth=5) | 0.19 ms | 1,334 steps, deterministic |
| UCB1 Bandit Rollout (16 arms, 10k probes) | 1.05 ms (~9.5M probes/s) | Winner `arm_7` (est `0.888 [0.836,0.940]`, 67% pulls) |
| ALT Landmarks (`10k` nodes, `L=16`, exact A*) | 111 µs (`88.5 ms` index build) | 18 node pops (`lb <= exact <= ub` verified) |

