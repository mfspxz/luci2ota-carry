//! DZiG-style change-aware incremental propagation (Mariappan, Che, Vora,
//! EuroSys 2021) for dynamic graph PageRank under batch edge mutations.
//!
//! Core mechanism:
//! - Rather than recomputing the entire graph (or even every node in a
//!   topological dependency cone), each vertex tracks **`last_emitted[u]`** —
//!   the exact contribution (`rank[u] / out_deg[u]`) it last propagated to its
//!   outgoing neighbors — NOT merely its last calculated rank.
//! - On a batch of edge insertions/deletions:
//!   1. For every mutated source vertex `u`, adjust neighbors' accumulated sum
//!      `accum[v]` for removed/added edges using `last_emitted[u]`, then mark
//!      affected vertices active.
//!   2. In bulk-synchronous delta rounds, each active vertex `u` computes its
//!      new contribution `new_c = rank[u] / out_deg[u]`.
//!   3. If `|new_c - last_emitted[u]| > delta_eps`: propagate ONLY
//!      `delta = new_c - last_emitted[u]` to `out_edges(u)` and update
//!      `last_emitted[u] = new_c`.
//!   4. Otherwise: **withhold** propagation while leaving `last_emitted[u]`
//!      unchanged so future sub-threshold increments accumulate cleanly without
//!      silently dropping mass!

/// A single directed edge mutation in a dynamic batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeMutation {
    Insert(u32, u32),
    Delete(u32, u32),
}

/// Telemetry returned by [`DzigPageRank::apply_batch`] or [`DzigPageRank::recompute_full`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DzigBatchStats {
    pub iterations: u32,
    pub active_vertex_updates: u64,
    pub edges_processed: u64,
    pub withheld_propagations: u64,
}

/// Dynamic change-aware incremental PageRank engine (`DanglingMode::Leaky`
/// semantics: `rank[v] = (1 - d) / N + d * sum_{u -> v} rank[u] / out_deg[u]`).
#[derive(Clone, Debug)]
pub struct DzigPageRank {
    n: usize,
    damping: f64,
    adj: Vec<Vec<u32>>,
    rank: Vec<f64>,
    /// Maintained sum of `last_emitted[u]` over all incoming edges `u -> v`.
    accum: Vec<f64>,
    /// Exact contribution `rank[u] / out_deg[u]` last emitted to `adj[u]`.
    last_emitted: Vec<f64>,
    /// Reusable generation-stamped active frontier buffers.
    active_gen: Vec<u32>,
    cur_gen: u32,
    frontier: Vec<u32>,
    next_frontier: Vec<u32>,
}

impl DzigPageRank {
    /// Build from initial directed edges and converge to fixed point (`tol`).
    pub fn new(n: usize, edges: &[(u32, u32)], damping: f64, tol: f64, max_iters: u32) -> Self {
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if (u as usize) < n && (v as usize) < n {
                adj[u as usize].push(v);
            }
        }
        let mut eng = DzigPageRank {
            n,
            damping,
            adj,
            rank: vec![0.0; n],
            accum: vec![0.0; n],
            last_emitted: vec![0.0; n],
            active_gen: vec![0; n],
            cur_gen: 0,
            frontier: Vec::with_capacity(n.min(4096)),
            next_frontier: Vec::with_capacity(n.min(4096)),
        };
        let _ = eng.recompute_full(tol, max_iters);
        eng
    }

    pub fn ranks(&self) -> &[f64] {
        &self.rank
    }

    pub fn num_edges(&self) -> usize {
        self.adj.iter().map(Vec::len).sum()
    }

    /// Full from-scratch PageRank recomputation (independent baseline oracle
    /// and initial fixed-point builder). Resynchronizes `accum` and `last_emitted`.
    pub fn recompute_full(&mut self, tol: f64, max_iters: u32) -> DzigBatchStats {
        let n = self.n;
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
            for u in 0..n {
                let deg = self.adj[u].len();
                if deg == 0 {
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
            let mut l1_diff = 0.0f64;
            for v in 0..n {
                let nr = base + self.damping * next_accum[v];
                l1_diff += (nr - self.rank[v]).abs();
                self.rank[v] = nr;
            }
            std::mem::swap(&mut self.accum, &mut next_accum);
            if l1_diff <= tol {
                break;
            }
        }
        // Final sync so `accum` reflects exact `last_emitted` of the returned `rank`.
        self.accum.fill(0.0);
        for u in 0..n {
            let deg = self.adj[u].len();
            if deg == 0 {
                self.last_emitted[u] = 0.0;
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
        }
    }

    /// Apply a batch of edge insertions/deletions and incrementally update
    /// PageRank using change-aware `last_emitted` delta propagation.
    ///
    /// - `delta_eps`: minimum `|new_contrib - last_emitted[u]|` required to emit
    ///   a delta along `out_edges(u)` (`0.0` or `1e-12` for near-exact parity;
    ///   larger values withhold tiny changes until they accumulate past threshold).
    pub fn apply_batch(
        &mut self,
        mutations: &[EdgeMutation],
        delta_eps: f64,
        max_iters: u32,
    ) -> DzigBatchStats {
        if self.n == 0 || mutations.is_empty() {
            return DzigBatchStats::default();
        }
        let base = (1.0 - self.damping) / self.n as f64;
        let gen = self.next_gen();
        self.frontier.clear();

        // Phase 1: apply topology mutations and maintain exact `accum` invariant
        // relative to `last_emitted`.
        for &m in mutations {
            match m {
                EdgeMutation::Insert(u, v) => {
                    let (ui, vi) = (u as usize, v as usize);
                    if ui >= self.n || vi >= self.n {
                        continue;
                    }
                    self.adj[ui].push(v);
                    // Existing `last_emitted[u]` was never sent on this new edge;
                    // emit it now so `accum` stays exact for all current edges of `u`,
                    // and mark `u` (degree changed) + `v` (accum changed) active.
                    let old_c = self.last_emitted[ui];
                    if old_c != 0.0 {
                        self.accum[vi] += old_c;
                    }
                    self.mark_active(u, gen);
                    self.mark_active(v, gen);
                }
                EdgeMutation::Delete(u, v) => {
                    let (ui, vi) = (u as usize, v as usize);
                    if ui >= self.n || vi >= self.n {
                        continue;
                    }
                    if let Some(pos) = self.adj[ui].iter().position(|&t| t == v) {
                        self.adj[ui].swap_remove(pos);
                        let old_c = self.last_emitted[ui];
                        if old_c != 0.0 {
                            self.accum[vi] -= old_c;
                        }
                        self.mark_active(u, gen);
                        self.mark_active(v, gen);
                    }
                }
            }
        }

        // Phase 2: bulk-synchronous change-aware delta propagation.
        let mut stats = DzigBatchStats::default();
        for iter in 0..max_iters {
            if self.frontier.is_empty() {
                break;
            }
            stats.iterations = iter + 1;
            let next_g = self.next_gen();
            self.next_frontier.clear();

            // Recompute rank for every active vertex from exact `accum`, then
            // check whether `new_contrib - last_emitted[u]` crosses `delta_eps`.
            let cur_len = self.frontier.len();
            stats.active_vertex_updates += cur_len as u64;

            for idx in 0..cur_len {
                let u = self.frontier[idx];
                let ui = u as usize;
                let new_rank = (base + self.damping * self.accum[ui]).max(0.0);
                self.rank[ui] = new_rank;

                let deg = self.adj[ui].len();
                let new_c = if deg == 0 { 0.0 } else { new_rank / deg as f64 };
                let diff = new_c - self.last_emitted[ui];
                if diff.abs() > delta_eps {
                    self.last_emitted[ui] = new_c;
                    stats.edges_processed += deg as u64;
                    for &v in &self.adj[ui] {
                        let vi = v as usize;
                        self.accum[vi] += diff;
                        if self.active_gen[vi] != next_g {
                            self.active_gen[vi] = next_g;
                            self.next_frontier.push(v);
                        }
                    }
                } else {
                    // Withhold propagation: `last_emitted[ui]` stays at the last
                    // actually-propagated value so withheld delta is never lost.
                    stats.withheld_propagations += 1;
                }
            }
            std::mem::swap(&mut self.frontier, &mut self.next_frontier);
        }

        stats
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.active_gen.fill(0);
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
