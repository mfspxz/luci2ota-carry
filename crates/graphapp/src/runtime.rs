//! `AdaptiveGraphRuntime` — Unified, resource-bounded, portfolio-selecting execution
//! runtime composing `WeightedCsr`, `FocalLens`, `ChangeAwareDeltaPageRank`,
//! `DensePullPageRank`, `local_push_ppr_with_scratch`, `VeilSolver`,
//! `BlockCommitment`, `EvidenceRecord`, and `AttentionBag` (`std`-only).
//!
//! Every algorithm-selection rule is governed by an explicit, empirically measured
//! crossover constant rather than discretionary heuristics:
//! - **Global PageRank:** [`ChangeAwareDeltaPageRank`] when `delta_eps >= 1e-8` and
//!   `(mutations.len() + pending) * 1_000 <= num_edges` (`<= 0.1%` edge churn; measured
//!   `18x–331x` speedup on 10k-node BA in `research-bench §2`); otherwise full
//!   [`DensePullPageRank`] (auto-switching to persistent barrier workers above
//!   [`crate::kernels::PARALLEL_MIN_EDGES`] = `500,000` edges).
//! - **Local Personalized PageRank:** [`local_push_ppr_with_scratch`] (ACL local push;
//!   measured `~2x` faster than `ActiveSet-PCG` across `alpha in {0.01, 0.05, 0.15}`)
//!   by default; [`VeilSolver::solve_certified`] seeded with the active [`FocalLens`]
//!   ego-subgraph when `certified == true` and the seed is non-hub (`deg * 20 < E`;
//!   measured `275x` faster than full PPR on 10k-node small-world graphs).
//! - **State Commitment:** incremental BLAKE3 [`BlockCommitment`] when
//!   `dirty_indices.len() * 100 < states.len()` (`< 1.0%` dirty; measured `7x–420x`
//!   faster below `1.0%` in `spec0005-bench §5`), otherwise linear `full_state_hash`.

use crate::anytime::{
    local_push_ppr_with_scratch, verify_ppr_residual_bound, Budget, LocalPprResult,
    PprErrorCertificate, PprScratch,
};
use crate::commitment::{full_state_hash, BlockCommitment, HashAlg};
use crate::csr::{DanglingMode, WeightedCsr};
use crate::dzig::{ChangeAwareDeltaPageRank, EdgeMutation};
use crate::evidence::{
    AttentionBag, AttentionItem, EvidenceOverlap, EvidenceRecord, EvidenceVerdict,
};
use crate::focal::{FocalLens, FocalLensConfig, LaneHandle};
use crate::kernels::{DensePullPageRank, PARALLEL_MIN_EDGES};
use crate::veil::VeilSolver;

/// Empirically calibrated crossover constants exposed via [`RuntimeCapabilities`].
pub const DZIG_MAX_BATCH_PER_MILLE: usize = 1; // <= 0.1% of |E|
pub const DZIG_MIN_DELTA_EPS: f64 = 1e-8;
pub const MERKLE_MAX_DIRTY_PERCENT: usize = 1; // < 1.0% of |states|

/// User-configurable resource & execution policy enforced fail-closed by [`AdaptiveGraphRuntime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePolicy {
    pub max_nodes: u32,
    pub max_edges: usize,
    pub max_steps_per_query: u64,
    pub max_warm_lanes: usize,
    pub max_attention_items: usize,
    pub workers: usize,
    pub dangling_mode: DanglingMode,
}

impl Default for ResourcePolicy {
    fn default() -> Self {
        ResourcePolicy {
            max_nodes: 2_000_000,
            max_edges: 20_000_000,
            max_steps_per_query: 250_000,
            max_warm_lanes: 8,
            max_attention_items: 64,
            workers: 2,
            dangling_mode: DanglingMode::UniformRedistribute,
        }
    }
}

/// Machine-readable capability descriptor for operational discovery.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeCapabilities {
    pub algorithms: &'static [&'static str],
    pub parallel_min_edges: u64,
    pub dzig_max_batch_per_mille: usize,
    pub dzig_min_delta_eps: f64,
    pub merkle_max_dirty_percent: usize,
    pub policy: ResourcePolicy,
}

/// Fail-closed runtime errors enforcing [`ResourcePolicy`] and parameter contracts.
#[derive(Clone, Debug, PartialEq)]
pub enum RuntimeError {
    NodeBudgetExceeded { got: u32, max: u32 },
    EdgeBudgetExceeded { got: usize, max: usize },
    StepBudgetExceeded { got: u64, max: u64 },
    InvalidParameter(&'static str),
    StaleHandle,
    EvidenceConflict(EvidenceOverlap),
}

/// Selected global PageRank execution path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalSolverUsed {
    ChangeAwareDelta,
    DensePullCsr,
}

/// Report from [`AdaptiveGraphRuntime::apply_mutations_and_rank`].
#[derive(Clone, Debug)]
pub struct GlobalRankReport {
    pub solver: GlobalSolverUsed,
    pub graph_revision: u64,
    pub edges_processed: u64,
    pub top_ranked: Vec<(u32, f64)>,
    pub mass_sum: f64,
}

/// Selected local Personalized PageRank execution path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalSolverUsed {
    AclLocalPush,
    VeilBoundarySummary,
}

/// Report from [`AdaptiveGraphRuntime::query_local_ppr`].
#[derive(Clone, Debug)]
pub struct LocalQueryReport {
    pub solver: LocalSolverUsed,
    pub focal_lane_id: u64,
    pub warm_hit: bool,
    pub ranked_nodes: Vec<(u32, f64)>,
    pub sweep_cluster: Vec<u32>,
    pub sweep_conductance: f64,
    pub edge_visits: u64,
    pub certificate: Option<PprErrorCertificate>,
    pub verdict: EvidenceVerdict,
}

/// Unified stateful runtime composing CSR analytics, focal working sets, incremental
/// delta PageRank, Merkle commitments, and OpenNARS evidence stamps.
pub struct AdaptiveGraphRuntime {
    policy: ResourcePolicy,
    csr: WeightedCsr,
    edges: Vec<(u32, u32)>,
    lens: FocalLens,
    ppr_scratch: PprScratch,
    dzig: ChangeAwareDeltaPageRank,
    dzig_synced_rev: u64,
    merkle: Option<BlockCommitment>,
    evidence_ledger: Vec<EvidenceRecord>,
    attention: AttentionBag<u64>,
    next_obs_id: u64,
}

impl AdaptiveGraphRuntime {
    /// Construct a bounded runtime over `edges` (`0..n`). Fails closed if `policy` budgets are exceeded.
    pub fn new(
        n: u32,
        edges: &[(u32, u32)],
        damping: f64,
        policy: ResourcePolicy,
    ) -> Result<Self, RuntimeError> {
        if n > policy.max_nodes {
            return Err(RuntimeError::NodeBudgetExceeded {
                got: n,
                max: policy.max_nodes,
            });
        }
        if edges.len() > policy.max_edges {
            return Err(RuntimeError::EdgeBudgetExceeded {
                got: edges.len(),
                max: policy.max_edges,
            });
        }
        if !damping.is_finite() || damping <= 0.0 || damping >= 1.0 {
            return Err(RuntimeError::InvalidParameter("damping must be in (0, 1)"));
        }
        let clean_edges: Vec<(u32, u32)> = edges
            .iter()
            .copied()
            .filter(|&(u, v)| u < n && v < n)
            .collect();
        let weighted: Vec<(u32, u32, f32)> =
            clean_edges.iter().map(|&(u, v)| (u, v, 1.0f32)).collect();
        let csr = WeightedCsr::from_weighted_edges_rev(
            n,
            1,
            &weighted,
            vec![0u16; n as usize],
            vec![1.0f32; n as usize],
        );
        let mut lens = FocalLens::new(FocalLensConfig {
            max_warm_lanes: policy.max_warm_lanes.max(1),
            ..FocalLensConfig::default()
        });
        lens.preallocate_for_graph(&csr);
        let dzig = ChangeAwareDeltaPageRank::new_with_mode(
            n as usize,
            &clean_edges,
            damping,
            policy.dangling_mode,
            1e-10,
            100,
        );
        Ok(AdaptiveGraphRuntime {
            policy,
            ppr_scratch: PprScratch::with_capacity(n as usize),
            csr,
            edges: clean_edges,
            lens,
            dzig,
            dzig_synced_rev: 1,
            merkle: None,
            evidence_ledger: Vec::new(),
            attention: AttentionBag::new(policy.max_attention_items.max(1)),
            next_obs_id: 1,
        })
    }

    /// Operational capability & calibrated threshold discovery.
    pub fn capabilities(&self) -> RuntimeCapabilities {
        RuntimeCapabilities {
            algorithms: &[
                "focal_lens_context_switch",
                "acl_local_push_ppr",
                "veil_boundary_summary_ppr",
                "dzig_change_aware_delta_pr",
                "dense_pull_csr_pr",
                "blake3_incremental_merkle",
                "opennars_stamp_evidence",
            ],
            parallel_min_edges: PARALLEL_MIN_EDGES,
            dzig_max_batch_per_mille: DZIG_MAX_BATCH_PER_MILLE,
            dzig_min_delta_eps: DZIG_MIN_DELTA_EPS,
            merkle_max_dirty_percent: MERKLE_MAX_DIRTY_PERCENT,
            policy: self.policy,
        }
    }

    pub fn graph(&self) -> &WeightedCsr {
        &self.csr
    }

    pub fn policy(&self) -> ResourcePolicy {
        self.policy
    }

    pub fn active_handle(&self) -> Option<LaneHandle> {
        self.lens.active_handle()
    }

    /// Switch to a previously issued [`LaneHandle`]; fails closed with [`RuntimeError::StaleHandle`]
    /// if the lane was evicted or invalidated by a topology mutation.
    pub fn switch_context(&mut self, handle: LaneHandle) -> Result<u64, RuntimeError> {
        self.lens.switch_warm(handle).ok_or(RuntimeError::StaleHandle)
    }

    /// Apply topology mutations and compute updated global PageRank via the calibrated
    /// portfolio selector (`ChangeAwareDeltaPageRank` vs `DensePullPageRank`).
    pub fn apply_mutations_and_rank(
        &mut self,
        mutations: &[EdgeMutation],
        damping: f64,
        delta_eps: f64,
        max_iters: u32,
        top_k: usize,
    ) -> Result<GlobalRankReport, RuntimeError> {
        if !delta_eps.is_finite() || delta_eps < 0.0 || !damping.is_finite() || damping <= 0.0 || damping >= 1.0 {
            return Err(RuntimeError::InvalidParameter("invalid damping or delta_eps"));
        }
        if (max_iters as u64) > self.policy.max_steps_per_query {
            return Err(RuntimeError::StepBudgetExceeded {
                got: max_iters as u64,
                max: self.policy.max_steps_per_query,
            });
        }
        let n = self.csr.num_nodes();
        let mut next_rev = self.csr.revision();
        if !mutations.is_empty() {
            let mut staged = self.edges.clone();
            for &m in mutations {
                match m {
                    EdgeMutation::Insert(u, v) if u < n && v < n => {
                        if staged.len() >= self.policy.max_edges {
                            return Err(RuntimeError::EdgeBudgetExceeded {
                                got: staged.len() + 1,
                                max: self.policy.max_edges,
                            });
                        }
                        staged.push((u, v));
                    }
                    EdgeMutation::Delete(u, v) => {
                        if let Some(pos) = staged.iter().position(|&e| e == (u, v)) {
                            staged.swap_remove(pos);
                        }
                    }
                    _ => {}
                }
            }
            self.edges = staged;
            next_rev += 1;
            let weighted: Vec<(u32, u32, f32)> =
                self.edges.iter().map(|&(u, v)| (u, v, 1.0f32)).collect();
            self.csr = WeightedCsr::from_weighted_edges_rev(
                n,
                next_rev,
                &weighted,
                vec![0u16; n as usize],
                vec![1.0f32; n as usize],
            );
            // Automatically invalidate warm focal views from prior topology revision!
            self.lens.invalidate_for_revision(next_rev);
        }

        let e_count = self.edges.len().max(1);
        let same_damping = (damping - self.dzig.damping()).abs() == 0.0;
        let use_dzig = same_damping
            && self.dzig_synced_rev + 1 >= next_rev
            && delta_eps >= DZIG_MIN_DELTA_EPS
            && (mutations.len() + self.dzig.pending_count()) * 1_000
                <= e_count * DZIG_MAX_BATCH_PER_MILLE;

        let (solver, edges_processed, ranks_f64) = if use_dzig {
            let st = self.dzig.apply_batch(mutations, delta_eps, max_iters);
            self.dzig_synced_rev = next_rev;
            (
                GlobalSolverUsed::ChangeAwareDelta,
                st.edges_processed,
                self.dzig.ranks().to_vec(),
            )
        } else {
            let mut dp =
                DensePullPageRank::new(&self.csr, damping as f32).with_dangling_mode(self.policy.dangling_mode);
            let ticks = (max_iters as u64).clamp(1, 100);
            let ep = dp.run_parallel_simd(&self.csr, ticks, self.policy.workers);
            // Keep DZiG topology synchronized if future small batches arrive:
            if self.dzig_synced_rev != next_rev || !same_damping {
                self.dzig = ChangeAwareDeltaPageRank::new_with_mode(
                    n as usize,
                    &self.edges,
                    damping,
                    self.policy.dangling_mode,
                    1e-10,
                    max_iters.max(100),
                );
                self.dzig_synced_rev = next_rev;
            }
            (
                GlobalSolverUsed::DensePullCsr,
                ep,
                dp.ranks().iter().map(|&r| r as f64).collect(),
            )
        };

        let mass_sum: f64 = ranks_f64.iter().sum();
        let mut ranked: Vec<(u32, f64)> = ranks_f64
            .into_iter()
            .enumerate()
            .map(|(i, r)| (i as u32, r))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k.max(1));

        Ok(GlobalRankReport {
            solver,
            graph_revision: next_rev,
            edges_processed,
            top_ranked: ranked,
            mass_sum,
        })
    }

    /// Execute a bounded local Personalized PageRank query, warming/reusing [`FocalLens`],
    /// selecting ACL Local Push vs VeilGraph Boundary Summaries, and recording an OpenNARS
    /// [`EvidenceRecord`].
    pub fn query_local_ppr(
        &mut self,
        seeds: &[u32],
        alpha: f64,
        epsilon: f64,
        max_steps: u64,
        certified: bool,
    ) -> Result<LocalQueryReport, RuntimeError> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(RuntimeError::InvalidParameter("invalid alpha or epsilon"));
        }
        if max_steps > self.policy.max_steps_per_query {
            return Err(RuntimeError::StepBudgetExceeded {
                got: max_steps,
                max: self.policy.max_steps_per_query,
            });
        }
        let rev = self.csr.revision();
        let warm_hit = seeds.len() == 1 && self.lens.switch_by_seed(seeds[0], rev).is_some();
        let focal_lane_id = if warm_hit {
            self.lens.active_lane_id().unwrap()
        } else {
            self.lens.focus_on(&self.csr, seeds, Some(2), Some(128))
        };

        // Portfolio rule: use VeilSolver seeded with the focal ego-subgraph when `certified`
        // is requested AND seed degree is non-hub (`deg * 20 < E`); otherwise ACL local push.
        let e_total = self.csr.num_edges().max(1);
        let max_seed_deg = seeds
            .iter()
            .filter(|&&s| s < self.csr.num_nodes())
            .map(|&s| self.csr.out_degree(s) as usize)
            .max()
            .unwrap_or(0);
        let use_veil = certified && max_seed_deg * 20 < e_total && self.csr.num_nodes() <= 50_000;

        let (solver, ranked_nodes, sweep_cluster, sweep_conductance, edge_visits, cert, is_verified) =
            if use_veil {
                let ego_nodes = self
                    .lens
                    .active_lane()
                    .map(|l| l.nodes.clone())
                    .unwrap_or_default();
                let regions = [ego_nodes.as_slice()];
                let rep = VeilSolver::solve_certified(
                    &self.csr,
                    seeds,
                    alpha,
                    &regions,
                    None,
                    epsilon,
                    32,
                    10,
                );
                let mut rn: Vec<(u32, f64)> = rep
                    .approx_ppr
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v > 1e-6)
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                rn.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let cluster: Vec<u32> = rn.iter().take(16).map(|&(u, _)| u).collect();
                (
                    LocalSolverUsed::VeilBoundarySummary,
                    rn,
                    cluster,
                    0.0,
                    rep.active_edge_visits,
                    Some(rep.cert),
                    rep.certified,
                )
            } else {
                let res = local_push_ppr_with_scratch(
                    &self.csr,
                    seeds,
                    alpha,
                    epsilon,
                    Budget::steps(max_steps),
                    &mut self.ppr_scratch,
                );
                let LocalPprResult {
                    ranked_nodes,
                    sweep_cluster,
                    sweep_conductance,
                    edge_visits,
                    ..
                } = res.value;
                let cert = if certified {
                    let mut dense = vec![0.0f64; self.csr.num_nodes() as usize];
                    for &(u, p) in &ranked_nodes {
                        dense[u as usize] = p;
                    }
                    Some(verify_ppr_residual_bound(&self.csr, seeds, alpha, &dense))
                } else {
                    None
                };
                let ok = !res.truncated && cert.is_none_or(|c| c.guaranteed_l1_bound <= epsilon);
                (
                    LocalSolverUsed::AclLocalPush,
                    ranked_nodes,
                    sweep_cluster,
                    sweep_conductance,
                    edge_visits,
                    cert,
                    ok,
                )
            };

        let obs_id = self.next_obs_id;
        self.next_obs_id += 1;
        let ev = EvidenceRecord::atomic(obs_id, if is_verified { 1.0 } else { 0.0 }, 0.0, 1.0);
        let verdict = ev.ternary_verdict(is_verified);
        self.evidence_ledger.push(ev);
        let _ = self.attention.put(AttentionItem {
            id: focal_lane_id,
            priority: ranked_nodes.first().map(|x| x.1 as f32).unwrap_or(0.1),
            durability: 0.85,
            payload: obs_id,
        });

        Ok(LocalQueryReport {
            solver,
            focal_lane_id,
            warm_hit,
            ranked_nodes,
            sweep_cluster,
            sweep_conductance,
            edge_visits,
            certificate: cert,
            verdict,
        })
    }

    /// Revise two accumulated [`EvidenceRecord`] entries fail-closed (rejects overlapping or empty stamps).
    pub fn revise_evidence(&self, idx_a: usize, idx_b: usize) -> Result<EvidenceRecord, RuntimeError> {
        let a = self
            .evidence_ledger
            .get(idx_a)
            .ok_or(RuntimeError::InvalidParameter("evidence idx_a out of range"))?;
        let b = self
            .evidence_ledger
            .get(idx_b)
            .ok_or(RuntimeError::InvalidParameter("evidence idx_b out of range"))?;
        a.revise(b).map_err(RuntimeError::EvidenceConflict)
    }

    /// Commit `states` using the calibrated `< 1%` crossover between incremental BLAKE3
    /// Merkle update and linear BLAKE3 full-state hash.
    pub fn commit_state_words(
        &mut self,
        states: &[u64],
        dirty_indices: &[usize],
    ) -> Result<([u8; 32], &'static str), RuntimeError> {
        for &idx in dirty_indices {
            if idx >= states.len() {
                return Err(RuntimeError::InvalidParameter("dirty index out of bounds"));
            }
        }
        let use_incremental =
            !states.is_empty() && dirty_indices.len() * 100 < states.len() * MERKLE_MAX_DIRTY_PERCENT;
        if use_incremental {
            let cm = self
                .merkle
                .get_or_insert_with(|| BlockCommitment::build_full(states, 64, HashAlg::Blake3));
            if states.len() != cm.num_items() {
                *cm = BlockCommitment::build_full(states, 64, HashAlg::Blake3);
            } else {
                let _ = cm.update_dirty_indices(states, dirty_indices);
            }
            Ok((cm.root(), "blake3_incremental_merkle"))
        } else {
            self.merkle = None;
            Ok((full_state_hash(states, HashAlg::Blake3), "blake3_full_linear"))
        }
    }

    pub fn evidence_count(&self) -> usize {
        self.evidence_ledger.len()
    }
}

