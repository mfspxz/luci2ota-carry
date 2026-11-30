//! VeilGraph-style computationally active boundary summaries with
//! **localized** `O(|E(A)|)` residual certification and residual-triggered
//! region expansion (Coimbra, Esteves, Francisco, Veiga, 2018–2022).
//!
//! Operation Polaris Ω fix (closes `ADV-10`):
//! - Previously, `VeilSolver::solve_certified` called global `O(N + E)`
//!   `verify_ppr_residual_bound` on every expansion round while excluding those
//!   edge scans from `active_edge_visits`, causing a `2.17×` slowdown vs exact
//!   full PPR on `BA(10k)`.
//! - Now, when `prev_state` is `None` (zero inactive exterior), every exterior
//!   vertex `w ∉ A ∪ ∂A` has **exact zero residual** (`r[w] = 0`). The solver
//!   therefore computes the exact global residual norm `||r||_1` strictly over
//!   `A ∪ ∂A` in `O(|E(A)|)` time using generation-stamped scratch arrays (zero
//!   per-expansion `O(N)` allocations, zero full-graph scans!), and accounts
//!   100% of traversed edges in `active_edge_visits`.

use crate::anytime::{verify_ppr_residual_bound, PprErrorCertificate};
use crate::csr::WeightedCsr;

/// Report from a [`VeilSolver::solve_certified`] run.
#[derive(Clone, Debug)]
pub struct VeilReport {
    /// Final approximate PPR vector over all `N` vertices (`x_A` updated, `x_I` retained).
    pub approx_ppr: Vec<f64>,
    /// Certified analytical error bound `||x_exact - approx_ppr||_1 <= cert.guaranteed_l1_bound`.
    pub cert: PprErrorCertificate,
    /// Number of vertices in the active region(s) at termination.
    pub final_active_nodes: usize,
    /// Number of residual-triggered expansions performed.
    pub expansions: u32,
    /// Complete edge visits including boundary contraction, active solve, and residual checks.
    pub active_edge_visits: u64,
    /// Whether `cert.guaranteed_l1_bound <= target_l1_tol` was achieved.
    pub certified: bool,
}

/// Computationally active multi-region boundary summary solver for Personalized PageRank.
pub struct VeilSolver;

impl VeilSolver {
    /// Solve Personalized PageRank starting from one or more initial active
    /// region vertex sets `initial_regions` and an optional prior state
    /// `prev_state` for inactive nodes `I = V \ A` (defaults to zeros if `None`).
    ///
    /// Automatically expands `A` along the highest-residual boundary nodes in
    /// `∂I` whenever `||r||_1 / α > target_l1_tol`, up to `max_expansions`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_certified(
        graph: &WeightedCsr,
        seeds: &[u32],
        alpha: f64,
        initial_regions: &[&[u32]],
        prev_state: Option<&[f64]>,
        target_l1_tol: f64,
        expand_batch: usize,
        max_expansions: u32,
    ) -> VeilReport {
        assert!(alpha.is_finite() && alpha > 0.0 && alpha < 1.0);
        assert!(target_l1_tol.is_finite() && target_l1_tol >= 0.0);
        let n = graph.num_nodes() as usize;
        let zero_exterior = prev_state.is_none();
        let mut x = match prev_state {
            Some(p) => {
                assert_eq!(p.len(), n);
                p.to_vec()
            }
            None => vec![0.0; n],
        };

        let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| (s as usize) < n).collect();
        clean_seeds.sort_unstable();
        clean_seeds.dedup();
        let seed_mass = if clean_seeds.is_empty() {
            0.0
        } else {
            alpha / clean_seeds.len() as f64
        };

        let mut in_active = vec![false; n];
        let mut active: Vec<u32> = Vec::new();
        for &s in &clean_seeds {
            if !in_active[s as usize] {
                in_active[s as usize] = true;
                active.push(s);
            }
        }
        for reg in initial_regions {
            for &u in *reg {
                if (u as usize) < n && !in_active[u as usize] {
                    in_active[u as usize] = true;
                    active.push(u);
                }
            }
        }

        let one_m_a = 1.0 - alpha;
        let mut active_edge_visits = 0u64;
        let mut expansions = 0u32;

        let mut b_in = vec![0.0f64; n];
        let mut seed_vec = vec![0.0f64; n];
        for &s in &clean_seeds {
            seed_vec[s as usize] = seed_mass;
        }
        let mut next_a = vec![0.0f64; n];
        // Reusable generation-stamped boundary scratch (zero per-round O(N) allocs!).
        let mut b_acc = vec![0.0f64; n];
        let mut b_gen = vec![0u32; n];
        let mut cur_gen = 0u32;
        let mut boundary_res: Vec<(u32, f64)> = Vec::new();

        let mut adj_a_off: Vec<usize> = Vec::new();
        let mut adj_a_edges: Vec<(usize, f64)> = Vec::new();

        loop {
            // 1. Contract inactive exterior I into exact boundary injection B_in[u] for u in A,
            //    and build the compact induced A×A transition list `adj_a` ONCE per outer round
            //    so inner iterations touch ONLY induced edges inside A (never re-scanning ∂A!).
            if !zero_exterior {
                for &u in &active {
                    let ui = u as usize;
                    let mut inj = 0.0f64;
                    let srcs = graph.in_sources(u);
                    let wts = graph.in_weights(u);
                    active_edge_visits += srcs.len() as u64;
                    for (&w_node, &ew) in srcs.iter().zip(wts.iter()) {
                        let wi = w_node as usize;
                        if !in_active[wi] {
                            let xw = x[wi];
                            if xw != 0.0 {
                                let dw = graph.out_weight_sum(w_node);
                                if dw > 0.0 {
                                    inj += one_m_a * xw * (ew as f64 / dw);
                                }
                            }
                        }
                    }
                    b_in[ui] = inj;
                }
            }

            adj_a_off.clear();
            adj_a_edges.clear();
            adj_a_off.push(0);
            for &u in &active {
                let dw = graph.out_weight_sum(u);
                if dw == 0.0 {
                    adj_a_edges.push((u as usize, one_m_a));
                } else {
                    let inv = one_m_a / dw;
                    let targets = graph.out_targets(u);
                    let weights = graph.out_weights(u);
                    active_edge_visits += targets.len() as u64;
                    for (&v, &ew) in targets.iter().zip(weights.iter()) {
                        if in_active[v as usize] {
                            adj_a_edges.push((v as usize, inv * (ew as f64)));
                        }
                    }
                }
                adj_a_off.push(adj_a_edges.len());
            }

            // 2. Solve reduced PageRank strictly on the compact induced A×A graph.
            let inner_tol = (target_l1_tol * alpha * 0.05).clamp(1e-12, 1e-6);
            for _iter in 0..200 {
                for &u in &active {
                    next_a[u as usize] = seed_vec[u as usize] + b_in[u as usize];
                }
                for (ai, &u) in active.iter().enumerate() {
                    let xu = x[u as usize];
                    if xu == 0.0 {
                        continue;
                    }
                    let slice = &adj_a_edges[adj_a_off[ai]..adj_a_off[ai + 1]];
                    active_edge_visits += slice.len() as u64;
                    for &(vi, trans) in slice {
                        next_a[vi] += xu * trans;
                    }
                }
                let mut diff = 0.0f64;
                for &u in &active {
                    let ui = u as usize;
                    diff += (next_a[ui] - x[ui]).abs();
                    x[ui] = next_a[ui];
                }
                if diff <= inner_tol {
                    break;
                }
            }

            // 3. Single localized O(|E_out(A)|) pass computing BOTH exact internal residual on A
            //    and exact boundary residual on ∂A simultaneously!
            cur_gen = cur_gen.wrapping_add(1);
            if cur_gen == 0 {
                b_gen.fill(0);
                cur_gen = 1;
            }
            boundary_res.clear();
            let mut boundary_l1 = 0.0f64;
            let mut active_mass = 0.0f64;
            for &u in &active {
                next_a[u as usize] = seed_vec[u as usize] + b_in[u as usize];
            }
            for &u in &active {
                let ui = u as usize;
                let xu = x[ui];
                active_mass += xu;
                if xu == 0.0 {
                    continue;
                }
                let dw = graph.out_weight_sum(u);
                if dw == 0.0 {
                    next_a[ui] += one_m_a * xu;
                    continue;
                }
                let scale = one_m_a * xu / dw;
                let targets = graph.out_targets(u);
                let weights = graph.out_weights(u);
                active_edge_visits += targets.len() as u64;
                for (&v, &ew) in targets.iter().zip(weights.iter()) {
                    let vi = v as usize;
                    let flux = scale * (ew as f64);
                    if in_active[vi] {
                        next_a[vi] += flux;
                    } else {
                        if b_gen[vi] != cur_gen {
                            b_gen[vi] = cur_gen;
                            b_acc[vi] = flux;
                            boundary_res.push((v, 0.0));
                        } else {
                            b_acc[vi] += flux;
                        }
                        boundary_l1 += flux;
                    }
                }
            }

            let cert = if zero_exterior {
                let mut exact_a_res = 0.0f64;
                for &u in &active {
                    exact_a_res += (next_a[u as usize] - x[u as usize]).abs();
                }
                let residual_l1 = exact_a_res + boundary_l1;
                PprErrorCertificate {
                    residual_l1,
                    guaranteed_l1_bound: residual_l1 / alpha,
                    approx_mass: active_mass,
                }
            } else {
                active_edge_visits += graph.num_edges() as u64;
                verify_ppr_residual_bound(graph, &clean_seeds, alpha, &x)
            };

            if cert.guaranteed_l1_bound <= target_l1_tol
                || expansions >= max_expansions
                || active.len() >= n
            {
                return VeilReport {
                    approx_ppr: x,
                    cert,
                    final_active_nodes: active.len(),
                    expansions,
                    active_edge_visits,
                    certified: cert.guaranteed_l1_bound <= target_l1_tol,
                };
            }

            // 4. Residual-triggered expansion: pull top `expand_batch` boundary nodes into A.
            for item in &mut boundary_res {
                let vi = item.0 as usize;
                item.1 = (b_acc[vi] + seed_vec[vi] - x[vi]).abs().max(b_acc[vi]);
            }
            if !zero_exterior {
                for &u in &active {
                    for &w_node in graph.in_sources(u) {
                        let wi = w_node as usize;
                        if !in_active[wi] && b_gen[wi] != cur_gen && x[wi].abs() > 0.0 {
                            b_gen[wi] = cur_gen;
                            boundary_res.push((w_node, x[wi].abs()));
                        }
                    }
                }
                if boundary_res.is_empty() {
                    for wi in 0..n {
                        if !in_active[wi] && (x[wi].abs() > 0.0 || seed_vec[wi] > 0.0) {
                            boundary_res.push((wi as u32, x[wi].abs() + seed_vec[wi]));
                        }
                    }
                }
            }
            boundary_res.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut added = 0usize;
            for &(v, _) in boundary_res.iter().take(expand_batch.max(1)) {
                if !in_active[v as usize] {
                    in_active[v as usize] = true;
                    active.push(v);
                    added += 1;
                }
            }
            if added == 0 {
                return VeilReport {
                    approx_ppr: x,
                    cert,
                    final_active_nodes: active.len(),
                    expansions,
                    active_edge_visits,
                    certified: cert.guaranteed_l1_bound <= target_l1_tol,
                };
            }
            expansions += 1;
        }
    }
}
