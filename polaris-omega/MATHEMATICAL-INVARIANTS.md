# Operation Polaris Ω — Mathematical & Algorithmic Invariants

Every numerical, incremental, and epistemic component in `graphapp`, `lowland`, `babel`, and `luci2ota` enforces explicit mathematical invariants verified against independent reference oracles.

---

## 1. Damped PageRank & Dangling-Mass Algebra (`csr.rs`, `kernels.rs`, `dzig.rs`, `classes.rs`)

Let $G = (V, E)$ be a directed graph with $|V| = N \ge 1$, out-degree $d^+(u) = |\{v : (u, v) \in E\}|$, dangling set $D = \{u \in V : d^+(u) = 0\}$, and damping factor $d \in (0, 1)$. All four PageRank engines (`DensePullPageRank`, `ChangeAwareDeltaPageRank`, `classes::PageRank`, and `babel::subjects::pagerank_full`) share the single canonical [`DanglingMode`](../crates/graphapp/src/csr.rs) enum:

1. **`DanglingMode::Leaky`**:
   $$r^{(t+1)}(v) = \frac{1 - d}{N} + d \sum_{u \to v} \frac{r^{(t)}(u)}{d^+(u)}$$
   Contraction factor $\le d$ in $\ell_1$; total stationary mass $\sum_v r^*(v) \le 1$ when $D \ne \emptyset$. Matches upstream `GraphBolt` (`PageRank.C`) up to exact scalar factor $N$ (`vertex_value[v] = N * r_leaky[v]`).
2. **`DanglingMode::SelfLoop`**:
   $$r^{(t+1)}(v) = \frac{1 - d}{N} + d \sum_{u \to v} \frac{r^{(t)}(u)}{d^+(u)} + d \cdot \mathbf{1}_{[v \in D]} r^{(t)}(v)$$
   Stochastic transition matrix $P$ has unit column sums ($\|P^T x\|_1 = \|x\|_1$ for $x \ge 0$), so $\sum_v r^*(v) = 1$.
3. **`DanglingMode::UniformRedistribute`** (LDBC Graphalytics / textbook standard):
   $$r^{(t+1)}(v) = \frac{1 - d}{N} + \frac{d}{N}\sum_{w \in D} r^{(t)}(w) + d \sum_{u \to v} \frac{r^{(t)}(u)}{d^+(u)}$$
   Strictly stochastic ($\sum_v r^*(v) = 1$).

---

## 2. Change-Aware Bulk-Synchronous Delta PageRank (`dzig.rs`)

`ChangeAwareDeltaPageRank` maintains three exact structural invariants across arbitrary batches of edge insertions and deletions (`ADV-01`, `ADV-02`, and interrupted-frontier closure):

1. **Zero-Degree Emission Invariant (`ADV-01`):**
   $$\forall u \in V,\quad d^+(u) = 0 \implies \text{last\_emitted}[u] = 0.$$
   Deleting a vertex's final outgoing edge immediately zeroes `last_emitted[u]` after subtracting its prior contribution from the deleted target's `accum`, preventing stale historical mass from ever being emitted on a future edge insertion (eliminating the baseline `59d2dcb` `L1 = 1.204167` corruption).
2. **Contribution Conservation Invariant:**
   $$\forall v \in V,\quad \text{accum}[v] = \sum_{u : (u, v) \in E} \text{last\_emitted}[u]$$
   up to IEEE-754 rounding.
3. **Bulk-Synchronous Mutation-Order Invariance (`ADV-02`):**
   Active frontiers are canonically sorted per superstep, new ranks and outgoing deltas are staged in separate read/write buffers (`delta_in`), and updates commit only at the superstep barrier. Permuting the order of independent mutations in a batch yields bit-identical ranks.
4. **Interrupted & Withheld Frontier Preservation:**
   Vertices remaining in `frontier` when `max_iters` expires (`pending_frontier`) and vertices whose nonzero delta was withheld below `delta_eps` (`withheld_nodes`) are retained across batches and re-seeded on `resume()` or subsequent `apply_batch()` calls.
5. **Empirical Efficiency Boundary (`DZIG-EFF`, Recorded Negative Result):**
   On low-diameter random/expander graphs at tight tolerances ($\varepsilon_\Delta \le 10^{-9}$) or large churn ($|\Delta E| > 0.1\% |E|$), global frontier fill-in causes sparse delta propagation to visit more edges than sequential CSR dense-pull. `AdaptiveGraphRuntime` therefore restricts `ChangeAwareDeltaPageRank` to $\varepsilon_\Delta \ge 10^{-8}$ and $|\Delta E| \le 0.1\% |E|$.

---

## 3. Personalized PageRank, Active-Set SPD Linear Solve & Residual Certificates (`anytime.rs`, `veil.rs`)

For seed distribution $s$ ($\|s\|_1 = 1$, $s \ge 0$), teleport $\alpha \in (0, 1)$, and random-walk matrix $P = D^{-1} W$ (with unit self-loop $P_{uu} = 1$ when $d_w^+(u) = 0$):

1. **Unconditional Analytical $\ell_1$ Error Certificate:**
   For any approximate vector $\hat{x} \in \mathbb{R}^N$ with residual $r = \alpha s + (1 - \alpha) P^T \hat{x} - \hat{x}$, since $\|P^T\|_1 \le 1$:
   $$\|x^* - \hat{x}\|_1 = \left\|\sum_{k=0}^{\infty} (1 - \alpha)^k (P^T)^k r\right\|_1 \le \frac{\|r\|_1}{\alpha}.$$
2. **Symmetric Active-Set Preconditioned Conjugate Gradient (`ADV-03` & Clamp Closure):**
   - **Precondition:** Requires exact symmetry $W = W^T$ (`graph.is_symmetric()`, cached in $O(1)$ at CSR construction, closing `REG-PCG-253X`). Asymmetric graphs fail closed with `Err`.
   - **Weighted & Isolated SPD Operator:** Define effective diagonal $\tilde{D}_{uu} = d_w^+(u)$ if $d_w^+(u) > 0$ else $1$, and effective self-loop weight $\tilde{W}_{uu} = W_{uu} + \mathbf{1}_{[d_w^+(u) = 0]}$. On active set $S \subseteq V$,
     $$M_{SS} = \tilde{D}_{SS} - (1 - \alpha)\tilde{W}_{SS}$$
     satisfies $x_S^T M_{SS} x_S \ge \alpha \min_{u \in S} \tilde{D}_{uu} \|x_S\|_2^2 > 0$, hence $M_{SS} \succ 0$ is strictly SPD.
   - **Unclamped Krylov Recurrence & Mass Identity:** Solving $M_{SS} x_S = s_S$ without in-loop projection clamps preserves the CG residual recurrence $r_{\text{cg}} = s_S - M_{SS} x_S$. Setting $p_u = \alpha \tilde{D}_{uu} x_u$ ($u \in S$) and boundary residual $r_v = (1 - \alpha)\sum_{u \in S} W_{uv} x_u$ ($v \in \partial S$) satisfies exact probability conservation:
     $$\sum_{u \in S} p_u + \sum_{v \in \partial S} r_v + \sum_{u \in S} r_{\text{cg}, u} = \sum_{u \in S} s_u = 1,$$
     and on any converged inner solve ($r_{\text{cg}} \approx 0$), $\|x^* - p\|_1 \le \|r_{\partial S}\|_1$ because $(1 - \alpha) W_{\bar{S} S} x_S = r_{\partial S}$ already accounts for the $(1 - \alpha)$ factor (`truncated_active_set_residual_bounds_true_l1_error`).
   - **Withdrawn Speedup Claim (`PERF-ACTIVESET-SLOWER`):** Across $\alpha \in \{0.01, 0.05, 0.15\}$ at matched accuracy, generation-stamped ACL local push runs $\approx 2\times$ faster than `ActiveSet-PCG`; `AdaptiveGraphRuntime` therefore selects ACL local push rather than `ActiveSet-PCG`.
3. **Directed vs Symmetric Sweep Conductance (`CGPT-SWEEP-DIRECTED`):**
   For any prefix set $S_k$, directed cut weight is $\text{cut}(S_k, \bar{S}_k) = \sum_{u \in S_k, v \notin S_k} w(u \to v)$. When adding vertex $u$ to $S$, outgoing edges $(u \to w)$ with $w \notin S$ add $w(u \to w)$ to the cut, while **incoming** edges $(v \to u)$ with $v \in S$ subtract $w(v \to u)$ via `in_sources(u)` / `in_weights(u)`.
4. **Induced-Contraction Boundary Summary (`VeilSolver`, `ADV-10`):**
   Per outer expansion, `VeilSolver` contracts $A \times A$ transitions once into `adj_a`, solves the reduced fixpoint strictly on $A \times A$, and computes both internal residual on $A$ and boundary flux on $\partial A$ in a single $O(|E_{\text{out}}(A)|)$ pass when $x_I \equiv 0$, accounting 100% of edge visits in `active_edge_visits`.

---

## 4. Non-Overlapping Evidence & Cryptographic Boundary Invariants (`evidence.rs`, `lowland`, `luci2ota-core`)

1. **OpenNARS Stamp Disjointness (`ADV-09`):** `EvidenceRecord::revise(a, b)` requires `a.stamp` and `b.stamp` to be non-empty and disjoint (`a.stamp ∩ b.stamp = ∅`). Empty stamps and overlapping derivations fail closed.
2. **Unambiguous Keyed MAC (`ADV-L3-01`):** `ContentDigest::keyed_mac(key, domain, fields)` derives a domain subkey via `blake3::derive_key` and hashes `[u64_le(fields.len()), u64_le(f_0.len()), f_0, ...]`, forming an injective tuple encoding compared via constant-time `ct_eq`.
3. **Torn-Tail vs Corruption Classification (`lowland::validate_tail`):** Only an invalid final line lacking a terminating `\n` is classified `TornTail`; any invalid `\n`-terminated line (mid-file or final) is classified `Corrupt`.
