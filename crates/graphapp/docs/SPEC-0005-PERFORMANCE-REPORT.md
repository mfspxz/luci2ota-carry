# SPEC-0005 — Graph Processing Performance Optimization Report

- **Crate:** `graphapp` (zero external dependencies, `std`-only Rust 2021, The Unlicense)
- **Hardware:** 2-vCPU Intel Xeon @ 2.30 GHz (`avx2`, `fma`, `popcnt`, `bmi1`, `bmi2`), 7.8 GiB RAM, Ubuntu 24.04, `rustc 1.100.0` (`--release`)
- **Tooling Note (honest disclosure):** Linux `perf` PMU counters are not installed in this VM; hardware cycle counts were measured with x86_64 `rdtsc` alongside `std::time::Instant` p50/p95/p99 latency distributions. `cargo-miri` has no `miri` component installed on the offline `stable` toolchain; `Mailbox<M, C>` `[MaybeUninit<M>; C]` invariants are dynamically checked via zero-release-cost `#[cfg(debug_assertions)] init_flags` across all 64 debug tests.

---

## 1. Scorecard: Baseline vs SPEC-0005 Targets vs Measured

| Operation | Previous Baseline | SPEC-0005 Target | Measured (`--release`, 100k-node SBM / 100k CSR) | Status |
|---|---:|---:|---|---|
| **Warm context switch (handle)** | Not measured | `50–500 ns` | **p50 = `35 ns`**, p95 = `38 ns`, p99 = `38 ns` (`229 cycles`) | **Exceeded** |
| **Warm context switch (seed lookup)** | Not measured | `50–500 ns` | **p50 = `38 ns`**, p95 = `38 ns`, p99 = `38 ns` (`177 cycles`) | **Exceeded** |
| **Cold 128-node view (lightweight)** | `173.0 µs` | `5–20 µs` | **p50 = `7.31 µs`**, p95 = `9.32 µs`, p99 = `29.15 µs` (`18,367 cycles`) | **Met (23.7× faster)** |
| **Cold 128-node view (full edges+seams+evict sketch)** | `173.0 µs` | (materialized) | p50 = `109.26 µs`, p95 = `161.87 µs`, p99 = `203.63 µs` | Separated cleanly |
| **Compare 8 contexts (bitset `POPCNT`)** | `49.7 µs` | `1–5 µs` | **p50 = `2.29 µs`**, p95 = `2.54 µs`, p99 = `3.04 µs` (`5,892 cycles`) | **Met (21.7× faster)** |
| **Compare 64 summaries (AVX2+FMA SIMD)** | `84.0 µs` | `1–10 µs` | **p50 = `1.47 µs`**, p95 = `1.54 µs`, p99 = `4.45 µs` (`4,258 cycles`) | **Met (57× faster)** |
| **Compare 64 summaries (scalar fallback)** | `84.0 µs` | `1–10 µs` | p50 = `2.17 µs`, p95 = `2.27 µs`, p99 = `2.68 µs` (`5,359 cycles`) | **Met (1.48× slower than AVX2)** |
| **Local PageRank (ACL `α=0.15`, `ε=1e-4`)** | `1,090 µs` | `50–250 µs` | **p50 = `162.9 µs`**, edges = `7,053`, `mass = 1.000000`, `F1 = 0.995` | **Met (6.7× faster)** |
| **Dense-Pull CSR PageRank (100k nodes, 2w AVX2)** | `34.91M/s` (actors) | `100M/s` | **`573.2M edges/s`** (`320.0M edges/s` at 1M nodes, `max_diff <= 5.5e-12`) | **Exceeded (5.7× above target)** |

---

## 2. Scale Sweep & Adaptive Kernels

### 2.1 Dense-Pull CSR PageRank (Scalar vs 2-Worker AVX2+FMA)

| Graph | Nodes | Directed Edges | Build | Scalar | 2-Worker AVX2 | Max Diff vs Scalar | CSR RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1k-uniform` | 1,000 | 10,000 | 0.6 ms | **497.7M/s** | 401.5M/s | `2.3e-10` | 0.2 MB |
| `10k-uniform` | 10,000 | 100,000 | 8.1 ms | **436.2M/s** | 266.5M/s | `4.4e-11` | 1.7 MB |
| `100k-uniform` | 100,000 | 1,000,000 | 87.1 ms | 422.9M/s | **573.2M/s** | `5.5e-12` | 17.4 MB |
| `100k-skew-hub` | 100,000 | 891,800 | 81.2 ms | 385.0M/s | **413.4M/s** | `2.9e-10` | 15.7 MB |
| `1M-uniform` | 1,000,000 | 10,000,000 | 3,682.6 ms | 259.1M/s | **320.0M/s** | `6.8e-13` | 173.6 MB |

**Finding:** For `N <= 10k`, single-threaded scalar beats 2-worker scoped threads because OS thread spawn overhead dominates sub-millisecond ticks; above `N >= 100k`, 2-worker AVX2 gather-pull wins cleanly.

### 2.2 Ligra-Style Direction-Switching BFS (100k-node Skewed Hub Graph)

| Strategy | Elapsed | Edge Checks | Push / Pull Levels | Exact Distance Match |
|---|---:|---:|---|---|
| Push-only | 7.96 ms | 889,221 | 8 / 0 | Reference |
| Pull-only | 10.29 ms | 2,119,955 | 0 / 8 | Exact |
| **Adaptive** | **3.86 ms (2.06×)** | **290,014 (3.07× fewer)** | **6 / 2** | **Exact** |

---

## 3. Local PageRank: ACL vs Active-Set PCG (`arXiv:2609.12076` Arm)

Tested on 100k-node, 1.2M-edge SBM (1,000 planted communities × 100 nodes):

| Parameters | ACL (Gen-Scratch) p50 | ACL Edges | ACL F1 | Active-Set PCG p50 | PCG Edges | PCG F1 |
|---|---:|---:|---:|---:|---:|---:|
| `α=0.15, ε=1e-4` | **162.9 µs** | 7,053 | 0.995 | 262.2 µs | 37,931 | 1.000 |
| `α=0.05, ε=1e-4` | **283.4 µs** | 15,671 | 1.000 | 436.4 µs | 86,214 | 1.000 |
| `α=0.01, ε=2e-4` | **305.5 µs** | 17,822 | 1.000 | 520.2 µs | 95,645 | 1.000 |

**Honest Finding:** On 100-node SBM clusters for `α ∈ [0.01, 0.15]`, generation-stamped FIFO ACL push outperforms dense Active-Set PCG in both wall time and edge visits because ACL converges in 7k–17.8k direct array pushes without repeated restricted-system matvecs. Active-Set SDD solvers (`arXiv:2609.12076`) target smaller `α` / larger high-mixing active sets where `1/α >> 1/√α`.

---

## 4. Block-Level Incremental Commitment Crossover (SHA-256 vs Zero-Dep BLAKE3, `N=100,000`, `block_size=64`)

Full linear state hash: SHA-256 = `4,724.6 µs` vs Pure Zero-Dep BLAKE3 = `1,756.2 µs` (**2.69× faster**).

| Dirty Actors | Dirty % | SHA-256 Incremental | BLAKE3 Incremental | Speedup vs Full BLAKE3 |
|---:|---:|---:|---:|---:|
| 1 | 0.001% | 20.5 µs (1 block) | **7.4 µs** (12 hashes) | **237.4×** |
| 10 | 0.01% | 333.3 µs (10 blocks) | **53.1 µs** (92 hashes) | **33.1×** |
| 100 | 0.10% | 857.6 µs (100 blocks) | **265.0 µs** (598 hashes) | **6.63×** |
| 1,000 | 1.00% | 5,183.2 µs (1,000 blocks) | 2,276.6 µs (2,567 hashes) | **0.77× (crossover < 1%)** |
| 10,000 | 10.0% | 9,502.8 µs (1,563 blocks) | 2,933.6 µs (3,131 hashes) | 0.60× |

**Measured Crossover:** Below **~0.7% dirty states**, block-level incremental BLAKE3 Merkle wins by `6×–237×`; above `~1%` dirty, full-state linear BLAKE3 is faster. Existing v1 `JournalRecord` SHA-256 compatibility remains untouched.

---

## 5. Adaptive Feature Encoder (RFC §4) & Resumable Sessions

- **Adaptive Encoder (`AdaptiveEncoder`, 200-doc 20-topic corpus):** At `dim=32` (`2.07 µs/doc`), `f32` (`128 B`), `int8` (`32 B`), and `1-bit binary` (`4 B`, 32× smaller) all achieved `0.90` recall@10 against exact sparse cosine.
- **Resumable `TspSession` (`N=400`):** Explicitly reports `init_steps = 79,800` (Greedy NN) separately from `refine_steps` (`0 → 50k → converged`), never reporting 0 total work for a 0-refinement budget.
- **Verification:** `126/126` workspace tests pass (`64/64` in `graphapp`, including 9 official BLAKE3 1.8.8 test vectors, `SparseBitset` exact equality, `DensePullPageRank` vs actor `PageRank` equivalence, and `BlockCommitment` incremental == full rebuild).
