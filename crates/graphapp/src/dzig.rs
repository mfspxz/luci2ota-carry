//! Change-aware, truly bulk-synchronous incremental PageRank under dynamic
//! edge mutations (`ChangeAwareDeltaPageRank`, aliased as `DzigPageRank` for
//! API compatibility).
//!
//! Honest algorithmic scope (Operation Polaris Ω):
//! - This is a single-threaded, change-aware BSP delta propagator tracking
//!   `last_emitted[u]` per vertex. It does **not** claim to be a full
//!   reimplementation of GraphBolt/DZiG (EuroSys 2021), which adds parallel
//!   OpenMP/Cilk execution, per-iteration history, non-monotonic retraction,
//!   and an adaptive cost-model fallback.
//! - **Invariants enforced (fixes ADV-01, ADV-02, ADV-04, interrupted-frontier):**
//!   1. **Zero stale `last_emitted` on degree-0 transition:** Whenever a vertex's
//!      out-degree drops to `0`, `last_emitted[u]` is immediately reset to `0.0`
//!      so a later edge insertion can never emit phantom historical mass.
//!   2. **Zero lost withheld or interrupted frontiers:** Any vertex whose update
//!      is withheld below `delta_eps` OR left in an unfinished frontier when
//!      `max_iters` expires is retained in `pending_frontier` and automatically
//!      resumed on the next `apply_batch` / `resume` call.
//!   3. **True Bulk-Synchronous Parallel (BSP) Phase 2:** Outgoing deltas are
//!      accumulated into a separate `delta_in` buffer and committed to `accum`
//!      only at the round barrier, guaranteeing `0.0` order dependence across
//!      arbitrary mutation permutations.
//!   4. **Explicit `DanglingMode`:** Supports `Leaky`, `SelfLoop`, and
//!      `UniformRedistribute` (LDBC Graphalytics standard), with `apply_batch`
//!      and `recompute_full` mathematically identical under every mode.

use crate::csr::DanglingMode;

/// A single directed edge mutation in a dynamic batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeMutation {
    Insert(u32, u32),
    Delete(u32, u32),
}

/// Telemetry returned by [`ChangeAwareDeltaPageRank::apply_batch`],
/// [`ChangeAwareDeltaPageRank::resume`], or [`ChangeAwareDeltaPageRank::recompute_full`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DzigBatchStats {
    pub iterations: u32,
    pub active_vertex_updates: u64,
    pub edges_processed: u64,
    pub withheld_propagations: u64,
    /// `true` iff convergence halted early because `max_iters` was reached
    /// (unfinished frontier is preserved in `pending_frontier` for `resume`).
    pub interrupted: bool,
}

/// Backwards-compatible alias for [`ChangeAwareDeltaPageRank`].
pub type DzigPageRank = ChangeAwareDeltaPageRank;

/// Dynamic change-aware bulk-synchronous incremental PageRank engine.
#[derive(Clone, Debug)]
pub struct ChangeAwareDeltaPageRank {
    n: usize,
    damping: f64,
    dangling_mode: DanglingMode,
    adj: Vec<Vec<u32>>,
    rank: Vec<f64>,
    /// Maintained sum of `last_emitted[u]` over all incoming edges `u -> v`.
    accum: Vec<f64>,
    /// Exact contribution `rank[u] / out_deg[u]` last emitted to `adj[u]`.
    /// Invariant: whenever `adj[u].is_empty()`, `last_emitted[u] == 0.0`.
    last_emitted: Vec<f64>,
    /// Maintained sum of `rank[u]` over all dangling (`out_deg == 0`) vertices.
    dangling_mass: f64,
    /// Generation-stamped BSP frontier & delta-accumulation buffers.
    active_gen: Vec<u32>,
    delta_gen: Vec<u32>,
    withheld_gen: Vec<u32>,
    cur_gen: u32,
    frontier: Vec<u32>,
    next_frontier: Vec<u32>,
    delta_in: Vec<f64>,
    /// Vertices with unfinished work (either interrupted by `max_iters` or
    /// previously withheld below `delta_eps`) so mass is never silently lost.
    pending_frontier: Vec<u32>,
    withheld_nodes: Vec<u32>,
    withheld_dangling: bool,
}

impl ChangeAwareDeltaPageRank {
    /// Build with default `DanglingMode::Leaky` (legacy constructor compatibility).
    pub fn new(n: usize, edges: &[(u32, u32)], damping: f64, tol: f64, max_iters: u32) -> Self {
        Self::new_with_mode(n, edges, damping, DanglingMode::Leaky, tol, max_iters)
    }

    /// Build with an explicit [`DanglingMode`] (`Leaky`, `SelfLoop`, or `UniformRedistribute`).
    pub fn new_with_mode(
        n: usize,
        edges: &[(u32, u32)],
        damping: f64,
        dangling_mode: DanglingMode,
        tol: f64,
        max_iters: u32,
    ) -> Self {
        assert!(
            damping.is_finite() && damping > 0.0 && damping < 1.0,
            "damping must be finite and in (0, 1), got {damping}"
        );
        assert!(tol.is_finite() && tol >= 0.0, "tol must be finite and >= 0");
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if (u as usize) < n && (v as usize) < n {
                adj[u as usize].push(v);
            }
        }
        let mut eng = ChangeAwareDeltaPageRank {
            n,
            damping,
            dangling_mode,
            adj,
            rank: vec![0.0; n],
            accum: vec![0.0; n],
            last_emitted: vec![0.0; n],
            dangling_mass: 0.0,
            active_gen: vec![0; n],
            delta_gen: vec![0; n],
            withheld_gen: vec![0; n],
            cur_gen: 0,
            frontier: Vec::with_capacity(n.min(4096)),
            next_frontier: Vec::with_capacity(n.min(4096)),
            delta_in: vec![0.0; n],
            pending_frontier: Vec::new(),
            withheld_nodes: Vec::new(),
            withheld_dangling: false,
        };
        let _ = eng.recompute_full(tol, max_iters);
        eng
    }

    pub fn ranks(&self) -> &[f64] {
        &self.rank
    }

    pub fn damping(&self) -> f64 {
        self.damping
    }

    pub fn dangling_mode(&self) -> DanglingMode {
        self.dangling_mode
    }

    pub fn num_edges(&self) -> usize {
        self.adj.iter().map(Vec::len).sum()
    }

    pub fn pending_count(&self) -> usize {
        self.pending_frontier.len() + self.withheld_nodes.len() + usize::from(self.withheld_dangling)
    }

    /// Full from-scratch PageRank recomputation (independent baseline oracle
    /// and initial fixed-point builder). Resynchronizes `accum`, `last_emitted`,
    /// `dangling_mass`, and clears pending queues.
    pub fn recompute_full(&mut self, tol: f64, max_iters: u32) -> DzigBatchStats {
        let n = self.n;
        self.pending_frontier.clear();
        self.withheld_nodes.clear();
        self.withheld_dangling = false;
        if n == 0 {
            return DzigBatchStats::default();
        }
        let base = (1.0 - self.damping) / n as f64;
        let init = 1.0 / n as f64;
        self.rank.fill(init);
        let mut next_accum = vec![0.0f64; n];
        let mut edges_processed = 0u64;
        let mut iterations = 0u32;

        for iter in 0..max_iters {
            iterations = iter + 1;
            next_accum.fill(0.0);
            let mut dang_sum = 0.0f64;
            for u in 0..n {
                let deg = self.adj[u].len();
                if deg == 0 {
                    dang_sum += self.rank[u];
                    self.last_emitted[u] = 0.0;
                    continue;
                }
                let c = self.rank[u] / deg as f64;
                self.last_emitted[u] = c;
                edges_processed += deg as u64;
                for &v in &self.adj[u] {
                    next_accum[v as usize] += c;
                }
            }
            let uniform_dang = if self.dangling_mode == DanglingMode::UniformRedistribute {
                self.damping * dang_sum / n as f64
            } else {
                0.0
            };
            let mut l1_diff = 0.0f64;
            for v in 0..n {
                let self_dang =
                    if self.dangling_mode == DanglingMode::SelfLoop && self.adj[v].is_empty() {
                        self.damping * self.rank[v]
                    } else {
                        0.0
                    };
                let nr = base + uniform_dang + self_dang + self.damping * next_accum[v];
                l1_diff += (nr - self.rank[v]).abs();
                self.rank[v] = nr;
            }
            std::mem::swap(&mut self.accum, &mut next_accum);
            if l1_diff <= tol {
                break;
            }
        }

        // Exact final synchronization of `accum`, `last_emitted`, and `dangling_mass`.
        self.accum.fill(0.0);
        self.dangling_mass = 0.0;
        for u in 0..n {
            let deg = self.adj[u].len();
            if deg == 0 {
                self.last_emitted[u] = 0.0;
                self.dangling_mass += self.rank[u];
                continue;
            }
            let c = self.rank[u] / deg as f64;
            self.last_emitted[u] = c;
            for &v in &self.adj[u] {
                self.accum[v as usize] += c;
            }
        }
        DzigBatchStats {
            iterations,
            active_vertex_updates: (iterations as u64) * (n as u64),
            edges_processed,
            withheld_propagations: 0,
            interrupted: false,
        }
    }

    /// Apply a batch of edge insertions/deletions and incrementally update
    /// PageRank using true bulk-synchronous change-aware delta propagation.
    pub fn apply_batch(
        &mut self,
        mutations: &[EdgeMutation],
        delta_eps: f64,
        max_iters: u32,
    ) -> DzigBatchStats {
        assert!(delta_eps.is_finite() && delta_eps >= 0.0, "delta_eps must be finite >= 0");
        if self.n == 0 {
            return DzigBatchStats::default();
        }
        let gen = self.next_gen();
        self.frontier.clear();

        // Re-seed any unfinished frontier from an interrupted prior batch and
        // any vertices whose delta was previously withheld below threshold.
        let prev_pending = std::mem::take(&mut self.pending_frontier);
        for u in prev_pending {
            self.mark_active(u, gen);
        }
        let prev_withheld = std::mem::take(&mut self.withheld_nodes);
        for u in prev_withheld {
            self.mark_active(u, gen);
        }
        let mut dangling_changed = std::mem::replace(&mut self.withheld_dangling, false);

        // Phase 1 (DS-05 order-invariant topology commit): collect canonical sorted edits,
        // snapshot pre-batch out-degrees & `last_emitted` on touched sources, mutate `adj`
        // canonically, then reconcile `accum`, `last_emitted`, and `dangling_mass` purely
        // from pre-batch vs post-batch state (0.0 dependence on [Insert, Delete] order!).
        let mut touched_sources: Vec<u32> = Vec::new();
        let mut inserts: Vec<(u32, u32)> = Vec::new();
        let mut deletes: Vec<(u32, u32)> = Vec::new();
        for &m in mutations {
            match m {
                EdgeMutation::Insert(u, v) if (u as usize) < self.n && (v as usize) < self.n => {
                    inserts.push((u, v));
                    touched_sources.push(u);
                    self.mark_active(u, gen);
                    self.mark_active(v, gen);
                }
                EdgeMutation::Delete(u, v) if (u as usize) < self.n && (v as usize) < self.n => {
                    deletes.push((u, v));
                    touched_sources.push(u);
                    self.mark_active(u, gen);
                    self.mark_active(v, gen);
                }
                _ => {}
            }
        }
        inserts.sort_unstable();
        deletes.sort_unstable();
        touched_sources.sort_unstable();
        touched_sources.dedup();

        // Cancel identical (u, v) insert+delete pairs within the same batch so order cannot matter.
        let mut ins_clean = Vec::with_capacity(inserts.len());
        let mut del_clean = Vec::with_capacity(deletes.len());
        let (mut ii, mut di) = (0usize, 0usize);
        while ii < inserts.len() && di < deletes.len() {
            match inserts[ii].cmp(&deletes[di]) {
                std::cmp::Ordering::Equal => { ii += 1; di += 1; }
                std::cmp::Ordering::Less => { ins_clean.push(inserts[ii]); ii += 1; }
                std::cmp::Ordering::Greater => { del_clean.push(deletes[di]); di += 1; }
            }
        }
        ins_clean.extend_from_slice(&inserts[ii..]);
        del_clean.extend_from_slice(&deletes[di..]);

        // Subtract pre-batch contributions of all touched sources before editing `adj`.
        let mut pre_dangling: Vec<(u32, bool)> = Vec::with_capacity(touched_sources.len());
        for &u in &touched_sources {
            let ui = u as usize;
            let was_dang = self.adj[ui].is_empty();
            pre_dangling.push((u, was_dang));
            let old_c = self.last_emitted[ui];
            if old_c != 0.0 {
                for &v in &self.adj[ui] {
                    self.accum[v as usize] -= old_c;
                }
            }
        }
        for (u, v) in del_clean {
            let ui = u as usize;
            if let Some(pos) = self.adj[ui].iter().position(|&t| t == v) {
                self.adj[ui].swap_remove(pos);
            }
        }
        for (u, v) in ins_clean {
            self.adj[u as usize].push(v);
        }
        for (u, was_dang) in pre_dangling {
            let ui = u as usize;
            self.adj[ui].sort_unstable();
            let now_dang = self.adj[ui].is_empty();
            if was_dang && !now_dang {
                self.dangling_mass = (self.dangling_mass - self.rank[ui]).max(0.0);
                dangling_changed = true;
                self.last_emitted[ui] = 0.0;
            } else if !was_dang && now_dang {
                self.dangling_mass += self.rank[ui];
                dangling_changed = true;
                self.last_emitted[ui] = 0.0;
            } else if !now_dang {
                let old_c = self.last_emitted[ui];
                if old_c != 0.0 {
                    for &v in &self.adj[ui] {
                        self.accum[v as usize] += old_c;
                    }
                }
            }
        }

        if dangling_changed && self.dangling_mode == DanglingMode::UniformRedistribute {
            for u in 0..self.n as u32 {
                self.mark_active(u, gen);
            }
        }

        self.run_bsp_rounds(delta_eps, max_iters)
    }

    /// Resume any interrupted or withheld frontier work without applying new mutations.
    pub fn resume(&mut self, delta_eps: f64, max_iters: u32) -> DzigBatchStats {
        self.apply_batch(&[], delta_eps, max_iters)
    }

    fn run_bsp_rounds(&mut self, delta_eps: f64, max_iters: u32) -> DzigBatchStats {
        let base = (1.0 - self.damping) / self.n as f64;
        let mut stats = DzigBatchStats::default();
        let mut new_ranks: Vec<(usize, f64)> = Vec::new();
        let mut touched_targets: Vec<u32> = Vec::new();

        for iter in 0..max_iters {
            if self.frontier.is_empty() {
                break;
            }
            stats.iterations = iter + 1;
            let next_g = self.next_gen();
            let d_g = self.next_gen();
            let w_g = self.next_gen();
            self.next_frontier.clear();
            new_ranks.clear();
            touched_targets.clear();

            // Canonical ascending sort guarantees identical FP accumulation order
            // regardless of mutation order (closes ADV-02).
            self.frontier.sort_unstable();
            let cur_len = self.frontier.len();
            stats.active_vertex_updates += cur_len as u64;

            let uniform_dang = if self.dangling_mode == DanglingMode::UniformRedistribute {
                self.damping * self.dangling_mass / self.n as f64
            } else {
                0.0
            };

            // BSP Step A: read ONLY previous-round `accum` and compute new ranks & outgoing deltas.
            let mut dang_delta = 0.0f64;
            for idx in 0..cur_len {
                let u = self.frontier[idx];
                let ui = u as usize;
                let deg = self.adj[ui].len();
                let new_rank = if deg == 0 {
                    match self.dangling_mode {
                        DanglingMode::SelfLoop => {
                            // Fixed point of r = base + d * accum + d * r  =>  r = (base + d*accum)/(1 - d)
                            // Using single-step BSP update matches power iteration exactly:
                            (base + self.damping * self.accum[ui] + self.damping * self.rank[ui])
                                .max(0.0)
                        }
                        DanglingMode::Leaky | DanglingMode::UniformRedistribute => {
                            (base + uniform_dang + self.damping * self.accum[ui]).max(0.0)
                        }
                    }
                } else {
                    (base + uniform_dang + self.damping * self.accum[ui]).max(0.0)
                };

                if deg == 0 {
                    let dr = new_rank - self.rank[ui];
                    dang_delta += dr;
                    if self.dangling_mode == DanglingMode::SelfLoop {
                        if dr.abs() > delta_eps {
                            if self.active_gen[ui] != next_g {
                                self.active_gen[ui] = next_g;
                                self.next_frontier.push(u);
                            }
                        } else if dr != 0.0 && self.withheld_gen[ui] != w_g {
                            self.withheld_gen[ui] = w_g;
                            self.withheld_nodes.push(u);
                        }
                    }
                    new_ranks.push((ui, new_rank));
                    self.last_emitted[ui] = 0.0;
                    continue;
                }

                new_ranks.push((ui, new_rank));
                let new_c = new_rank / deg as f64;
                let diff = new_c - self.last_emitted[ui];
                if diff.abs() > delta_eps {
                    self.last_emitted[ui] = new_c;
                    stats.edges_processed += deg as u64;
                    for &v in &self.adj[ui] {
                        let vi = v as usize;
                        if self.delta_gen[vi] != d_g {
                            self.delta_gen[vi] = d_g;
                            self.delta_in[vi] = diff;
                            touched_targets.push(v);
                        } else {
                            self.delta_in[vi] += diff;
                        }
                    }
                } else if diff != 0.0 {
                    stats.withheld_propagations += 1;
                    if self.withheld_gen[ui] != w_g {
                        self.withheld_gen[ui] = w_g;
                        self.withheld_nodes.push(u);
                    }
                }
            }

            // BSP Step B (Barrier): commit all new ranks and accumulated deltas atomically.
            for &(ui, nr) in &new_ranks {
                self.rank[ui] = nr;
            }
            self.dangling_mass = (self.dangling_mass + dang_delta).max(0.0);

            for &v in &touched_targets {
                let vi = v as usize;
                self.accum[vi] += self.delta_in[vi];
                if self.active_gen[vi] != next_g {
                    self.active_gen[vi] = next_g;
                    self.next_frontier.push(v);
                }
            }

            if self.dangling_mode == DanglingMode::UniformRedistribute {
                if (dang_delta / self.n as f64).abs() > delta_eps {
                    for v in 0..self.n as u32 {
                        let vi = v as usize;
                        if self.active_gen[vi] != next_g {
                            self.active_gen[vi] = next_g;
                            self.next_frontier.push(v);
                        }
                    }
                } else if dang_delta != 0.0 {
                    self.withheld_dangling = true;
                }
            }

            std::mem::swap(&mut self.frontier, &mut self.next_frontier);
        }

        // Preserve any unfinished frontier if `max_iters` interrupted execution!
        if !self.frontier.is_empty() {
            stats.interrupted = true;
            self.pending_frontier.append(&mut self.frontier);
        }
        // Deduplicate withheld list cleanly.
        if self.withheld_nodes.len() > 1 {
            self.withheld_nodes.sort_unstable();
            self.withheld_nodes.dedup();
        }
        stats
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.active_gen.fill(0);
            self.delta_gen.fill(0);
            self.withheld_gen.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }

    #[inline]
    fn mark_active(&mut self, u: u32, gen: u32) {
        let ui = u as usize;
        if self.active_gen[ui] != gen {
            self.active_gen[ui] = gen;
            self.frontier.push(u);
        }
    }
}
