//! VeilGraph-style computationally active boundary summaries with
//! residual-triggered region expansion and certified L1 error bounds
//! (Coimbra, Esteves, Francisco, Veiga, 2018–2022).
//!
//! Unlike passive structural summaries (used only for similarity filtering),
//! [`VeilSolver`] turns one or more active regions `A ⊆ V` into a reduced
//! computational graph:
//! - Inactive exterior `I = V \ A` retains its previous PageRank state `x_prev[I]`
//!   and is contracted into an exact **boundary injection vector**
//!   `B_in[u] = (1 - α) * sum_{w ∈ I, w -> u} x_prev[w] * W(w, u) / deg_w(w)`
//!   for every `u ∈ A`.
//! - PageRank is solved **only over the reduced active subgraph `A`**!
//! - **Exact Mathematical Verification Gate (no model required):**
//!   Compute the true residual `r = α s + (1 - α) P^T x̂ - x̂` across the full
//!   vector `x̂ = (x_A, x_prev[I])`. Since `||P^T||_1 <= 1`, the theorem
//!   `||x_exact - x̂||_1 <= ||r||_1 / α` certifies the worst-case L1 error.
//! - If `||r||_1 / α > target_l1_tol`, **residual-triggered expansion** pulls
//!   the highest-residual exterior boundary vertices from `∂I` into `A`,
//!   incrementally updates `B_in`, and re-solves until certified or budget stops.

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
    /// Total internal edges traversed inside active solves (excludes full verification pass).
    pub active_edge_visits: u64,
    /// Whether `cert.guaranteed_l1_bound <= target_l1_tol` was achieved.
    pub certified: bool,
}

/// Computationally active multi-region boundary summary solver for Personalized
/// PageRank (or general teleportation vector `s`).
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
        assert!(alpha > 0.0 && alpha < 1.0);
        let n = graph.num_nodes() as usize;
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

        loop {
            // 1. Contract inactive exterior I into exact boundary injection B_in[u] for u in A.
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

            // 2. Solve reduced PageRank strictly inside active region A!
            //    x[u] = seed_vec[u] + B_in[u] + (1 - α) * sum_{w ∈ A, w -> u} x[w] * W(w,u)/deg(w)
            let inner_tol = (target_l1_tol * alpha * 0.05).min(1e-10);
            for _iter in 0..200 {
                for &u in &active {
                    next_a[u as usize] = seed_vec[u as usize] + b_in[u as usize];
                }
                for &u in &active {
                    let ui = u as usize;
                    let xu = x[ui];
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
                        if in_active[v as usize] {
                            next_a[v as usize] += scale * (ew as f64);
                        }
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

            // 3. Exact mathematical residual certificate: ||x - x̂||_1 <= ||r||_1 / α.
            let cert = verify_ppr_residual_bound(graph, &clean_seeds, alpha, &x);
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

            // 4. Residual-triggered expansion: rank exterior boundary nodes ∂I
            //    by their outgoing flux residual from A and pull top `expand_batch` into A.
            let mut boundary_res: Vec<(u32, f64)> = Vec::new();
            let mut b_acc = vec![0.0f64; n];
            let mut b_seen = vec![false; n];
            for &u in &active {
                let xu = x[u as usize];
                if xu == 0.0 {
                    continue;
                }
                let dw = graph.out_weight_sum(u);
                if dw == 0.0 {
                    continue;
                }
                let scale = one_m_a * xu / dw;
                let targets = graph.out_targets(u);
                let weights = graph.out_weights(u);
                for (&v, &ew) in targets.iter().zip(weights.iter()) {
                    let vi = v as usize;
                    if !in_active[vi] {
                        b_acc[vi] += scale * (ew as f64);
                        if !b_seen[vi] {
                            b_seen[vi] = true;
                            boundary_res.push((v, 0.0));
                        }
                    }
                }
            }
            for item in &mut boundary_res {
                let vi = item.0 as usize;
                item.1 = (b_acc[vi] + seed_vec[vi] - x[vi]).abs().max(b_acc[vi]);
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
