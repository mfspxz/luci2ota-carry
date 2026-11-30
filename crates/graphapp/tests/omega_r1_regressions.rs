//! Polaris Ω round-1 regressions. Each test reproduces an audited counterexample
//! against an independent oracle (dense power iteration / brute-force cut).
use graphapp::anytime::{
    exact_ppr_power_iter, local_push_ppr_active_set, local_push_ppr_with_scratch, Budget,
    PprScratch, TspSession,
};
use graphapp::WeightedCsr;

fn dense(res: &graphapp::anytime::LocalPprResult, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for &(u, p) in &res.ranked_nodes {
        v[u as usize] = p;
    }
    v
}

fn l1(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

/// ChatGPT audit: weighted PCG L1=0.80952; isolated seed lost 85% mass (`d.max(1.0)`).
#[test]
fn active_set_pcg_matches_oracle_on_weighted_graph_with_isolated_seed() {
    // 0-1-2 weighted path with fractional weights (< 1), node 3 isolated, node 4-5 pair.
    let edges = [(0, 1, 0.25f32), (1, 2, 0.5), (4, 5, 3.0)];
    let g = WeightedCsr::from_undirected_edges(6, &edges, vec![0; 6], vec![1.0; 6]);
    let alpha = 0.15;
    for seeds in [vec![0u32], vec![3], vec![1, 3], vec![4]] {
        let mut sc = PprScratch::with_capacity(6);
        let r = local_push_ppr_active_set(&g, &seeds, alpha, 1e-9, Budget::steps(10_000), &mut sc)
            .expect("symmetric");
        let exact = exact_ppr_power_iter(&g, &seeds, alpha, 1e-14, 100_000);
        let err = l1(&dense(&r.value, 6), &exact);
        assert!(err < 1e-6, "seeds {seeds:?}: L1 vs oracle = {err}");
        let mass = r.value.probability_mass;
        assert!((mass - 1.0).abs() < 1e-6, "seeds {seeds:?}: mass {mass}");
    }
}

/// Directed sweep cut must equal brute-force directed cut(S, S̄) of the returned prefix.
#[test]
fn sweep_conductance_on_directed_graph_matches_bruteforce() {
    let g = WeightedCsr::synth_directed(60, 4, 1, 7);
    let mut sc = PprScratch::with_capacity(60);
    let r = local_push_ppr_with_scratch(&g, &[0], 0.15, 1e-7, Budget::steps(100_000), &mut sc);
    let s: std::collections::BTreeSet<u32> = r.value.sweep_cluster.iter().copied().collect();
    let (mut vol, mut cut) = (0.0f64, 0.0f64);
    for &u in &s {
        vol += g.out_weight_sum(u);
        for (&v, &w) in g.out_targets(u).iter().zip(g.out_weights(u)) {
            if !s.contains(&v) {
                cut += w as f64;
            }
        }
    }
    let denom = vol.min(g.total_weight() - vol);
    let expect = (cut / denom).clamp(0.0, 1.0);
    assert!(
        (expect - r.value.sweep_conductance).abs() < 1e-9,
        "directed conductance {} != brute force {expect}",
        r.value.sweep_conductance
    );
}

/// ADV-06: NaN coordinate previously panicked with an out-of-bounds `usize::MAX` index.
#[test]
#[should_panic(expected = "finite coordinates")]
fn tsp_rejects_nan_coordinates_explicitly() {
    let _ = TspSession::new(&[(0.0, 0.0), (f64::NAN, 1.0), (2.0, 2.0)], 0);
}

use graphapp::{FocalLens, FocalLensConfig};

fn two_lane_lens() -> (FocalLens, WeightedCsr) {
    let g = WeightedCsr::karate_club();
    let cfg = FocalLensConfig { max_warm_lanes: 2, ..FocalLensConfig::default() };
    (FocalLens::new(cfg), g)
}

/// ADV-07: evicting a lane that overlaps a survivor must not orphan the survivor's vertices.
#[test]
fn eviction_of_overlapping_lane_keeps_survivor_switchable() {
    let (mut lens, g) = two_lane_lens();
    // B opens first, A second so A owns the shared vertices; touching B makes A the
    // coldest lane, so opening C evicts A and (on the baseline) clears the shared slots.
    let b = lens.open_cold_view(&g, &[33], Some(2), Some(64));
    lens.open_cold_view(&g, &[0], Some(2), Some(64)); // overlaps B on karate
    let hb = lens.handle_of(b).unwrap();
    lens.switch_warm(hb).unwrap();
    lens.open_cold_view(&g, &[16], Some(1), Some(64)); // forces one eviction
    let rev = g.revision();
    let survivors: Vec<(u64, Vec<u32>)> =
        lens.warm_lanes().iter().map(|l| (l.lane_id, l.nodes.clone())).collect();
    assert_eq!(survivors.len(), 2);
    for (id, nodes) in survivors {
        for v in nodes {
            // Overlap vertices may resolve to either surviving lane, but never to a miss.
            assert!(lens.switch_by_seed(v, rev).is_some(), "vertex {v} of lane {id} orphaned");
        }
    }
}

/// ADV-08B: a handle to an evicted lane must be rejected, not alias the slot's new tenant.
#[test]
fn stale_lane_handle_is_rejected_after_eviction() {
    let (mut lens, g) = two_lane_lens();
    let a = lens.open_cold_view(&g, &[0], Some(1), Some(64));
    let handle_a = lens.handle_of(a).unwrap();
    lens.open_cold_view(&g, &[33], Some(1), Some(64));
    lens.open_cold_view(&g, &[16], Some(1), Some(64));
    lens.open_cold_view(&g, &[24], Some(1), Some(64));
    assert!(lens.handle_of(a).is_none(), "lane a must have been evicted");
    assert_eq!(lens.switch_warm(handle_a), None, "stale handle aliased a new lane");
    // After a revision bump every pre-bump handle is stale.
    let h = lens.active_handle().unwrap();
    lens.invalidate_for_revision(g.revision() + 1);
    assert_eq!(lens.switch_warm(h), None);
}

/// On a truncated active set the reported residual mass must bound the true L1 error
/// against the dense oracle (the property the original projected-CG clamp invalidated).
#[test]
fn truncated_active_set_residual_bounds_true_l1_error() {
    let g = WeightedCsr::synth_sbm(10, 25, 6, 1, 555);
    let n = g.num_nodes() as usize;
    let mut sc = PprScratch::with_capacity(n);
    let r = local_push_ppr_active_set(&g, &[77], 0.05, 1e-3, Budget::steps(50_000), &mut sc).unwrap();
    let exact = exact_ppr_power_iter(&g, &[77], 0.05, 1e-14, 100_000);
    let err = l1(&dense(&r.value, n), &exact);
    assert!(r.value.residual_mass > 0.0, "test must exercise a truncated solution");
    assert!(
        err <= r.value.residual_mass + 1e-9,
        "true L1 error {err} exceeds reported residual {}",
        r.value.residual_mass
    );
}

use graphapp::csr::DanglingMode;
use graphapp::{DensePullPageRank, DzigPageRank};

/// ADV-04 for the dense kernel: all three dangling semantics must agree with the
/// independent f64 DZiG full-recompute oracle, and the persistent-pool parallel path
/// must agree with the scalar path.
#[test]
fn dense_pull_dangling_modes_match_oracle_and_parallel_matches_scalar() {
    let n = 3000u32;
    let mut edges = Vec::new();
    let mut x = 12345u64;
    for u in 0..n {
        if u % 7 == 0 {
            continue; // dangling vertex
        }
        for _ in 0..5 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            edges.push((u, ((x >> 33) % n as u64) as u32, 1.0f32));
        }
    }
    let g = WeightedCsr::from_weighted_edges(n, &edges, vec![0; n as usize], vec![1.0; n as usize]);
    let pairs: Vec<(u32, u32)> = edges.iter().map(|&(u, v, _)| (u, v)).collect();
    for mode in [DanglingMode::Leaky, DanglingMode::SelfLoop, DanglingMode::UniformRedistribute] {
        let mut scalar = DensePullPageRank::new(&g, 0.85).with_dangling_mode(mode);
        let mut par = DensePullPageRank::new(&g, 0.85).with_dangling_mode(mode);
        scalar.run_scalar(&g, 101); // odd tick count exercises the buffer-parity swap
        par.run_parallel_simd(&g, 101, 3);
        assert_eq!(par.ticks_done(), 101);
        let sp: f64 = scalar.ranks().iter().zip(par.ranks()).map(|(a, b)| (a - b).abs() as f64).sum();
        assert!(sp < 1e-5, "{mode:?}: parallel vs scalar L1 {sp}");
        let mut oracle = DzigPageRank::new_with_mode(n as usize, &pairs, 0.85, mode, 1e-14, 500);
        let _ = oracle.recompute_full(1e-14, 500);
        let err: f64 = scalar.ranks().iter().zip(oracle.ranks()).map(|(a, b)| (*a as f64 - b).abs()).sum();
        assert!(err < 1e-3, "{mode:?}: dense vs oracle L1 {err}");
    }
}

use graphapp::commitment::{AdaptiveEncoder, BlockCommitment, HashAlg};
use graphapp::dzig::EdgeMutation;
use graphapp::evidence::{AttentionBag, AttentionItem, EvidenceRecord, Stamp, TruthValue};
use graphapp::veil::VeilSolver;

/// COMMIT-DIRTY-OOB: out-of-bounds dirty index previously got silently ignored (`b >= n_blocks`),
/// letting callers believe an invalid index was committed.
#[test]
#[should_panic(expected = "out of bounds")]
fn block_commitment_rejects_out_of_bounds_dirty_index() {
    let states = vec![10u64, 20, 30, 40];
    let mut cm = BlockCommitment::build_full(&states, 2, HashAlg::Blake3);
    let _ = cm.update_dirty_indices(&states, &[99]);
}

/// AdaptiveEncoder: comparing vectors produced under incompatible basis seeds must fail closed.
#[test]
#[should_panic(expected = "basis seed mismatch")]
fn adaptive_encoder_rejects_cross_seed_cosine() {
    let enc_a = AdaptiveEncoder { min_dim: 32, max_dim: 64, registry_size: 16, seed: 1 };
    let enc_b = AdaptiveEncoder { min_dim: 32, max_dim: 64, registry_size: 16, seed: 2 };
    let va = enc_a.encode_fixed(&[(1, 1.0)], 32);
    let vb = enc_b.encode_fixed(&[(1, 1.0)], 32);
    let _ = AdaptiveEncoder::cosine(&va, &vb);
}

/// ADV-01: deleting a vertex's sole outgoing edge while its rank change is below `delta_eps`,
/// followed by inserting a new outgoing edge, previously emitted stale `last_emitted` mass
/// (L1 = 1.204 corruption on baseline 59d2dcb).
#[test]
fn dzig_adv01_delete_to_zero_then_insert_matches_full_oracle() {
    let edges = vec![(0u32, 1u32), (1, 2), (2, 3), (3, 0)];
    let mut dz = DzigPageRank::new(4, &edges, 0.85, 1e-13, 500);
    let _ = dz.apply_batch(&[EdgeMutation::Delete(0, 1)], 0.30, 200);
    let _ = dz.apply_batch(&[EdgeMutation::Insert(0, 2)], 0.0, 500);

    let mut oracle = dz.clone();
    let _ = oracle.recompute_full(1e-13, 500);
    let err = l1(dz.ranks(), oracle.ranks());
    assert!(err < 1e-10, "ADV-01 stale-mass corruption reproduced: L1={err}");
}

/// ADV-02: mutation batch order must produce bit-identical BSP ranks.
#[test]
fn dzig_adv02_bsp_order_invariance() {
    let g = WeightedCsr::synth_directed(40, 4, 1, 99);
    let mut base_edges = Vec::new();
    for u in 0..g.num_nodes() {
        for &v in g.out_targets(u) {
            base_edges.push((u, v));
        }
    }
    let mut a = DzigPageRank::new(40, &base_edges, 0.85, 1e-13, 300);
    let mut b = a.clone();
    let batch_fwd = vec![
        EdgeMutation::Insert(0, 15),
        EdgeMutation::Insert(3, 22),
        EdgeMutation::Delete(5, g.out_targets(5)[0]),
    ];
    let mut batch_rev = batch_fwd.clone();
    batch_rev.reverse();

    let _ = a.apply_batch(&batch_fwd, 1e-12, 300);
    let _ = b.apply_batch(&batch_rev, 1e-12, 300);
    assert_eq!(a.ranks(), b.ranks(), "ADV-02 BSP order dependence");
}

/// ChatGPT audit: interrupted DZiG frontier (`max_iters=1`) followed by `apply_batch(&[], ...)`
/// must preserve the unfinished frontier and converge to the full oracle.
#[test]
fn dzig_interrupted_frontier_preserved_across_batches() {
    let g = WeightedCsr::synth_directed(40, 4, 1, 99);
    let mut base_edges = Vec::new();
    for u in 0..g.num_nodes() {
        for &v in g.out_targets(u) {
            base_edges.push((u, v));
        }
    }
    let mut intr = DzigPageRank::new(40, &base_edges, 0.85, 1e-13, 300);
    let batch = vec![EdgeMutation::Insert(0, 15), EdgeMutation::Insert(3, 22)];
    let _ = intr.apply_batch(&batch, 1e-13, 1);
    let _ = intr.apply_batch(&[], 1e-13, 400);
    let mut oracle = intr.clone();
    let _ = oracle.recompute_full(1e-13, 400);
    assert!(l1(intr.ranks(), oracle.ranks()) < 1e-9, "interrupted frontier lost");
}

/// ADV-09: empty stamp must be rejected on revise, and NaN priority must never enter AttentionBag.
#[test]
fn evidence_adv09_rejects_empty_stamp_and_nan_priority() {
    let valid = EvidenceRecord::atomic(1, 2.0, 0.0, 1.0);
    let empty_rec = EvidenceRecord {
        truth: TruthValue::new(2.0, 0.0, 1.0),
        stamp: Stamp::from_ids(Vec::new()),
    };
    assert!(valid.revise(&empty_rec).is_err(), "empty stamp inflated confidence");

    let mut bag: AttentionBag<u32> = AttentionBag::new(8);
    let _ = bag.put(AttentionItem { id: 1, priority: 0.5, durability: 0.9, payload: 10 });
    let _ = bag.put(AttentionItem { id: 2, priority: f32::NAN, durability: 0.9, payload: 99 });
    let top = bag.pop_highest().unwrap();
    assert_eq!(top.id, 1, "NaN priority hijacked pop_highest");
}

/// ADV-10: VeilSolver with induced A×A contraction must perform strictly sublinear edge visits
/// on localized queries AND certify an unconditionally sound L1 bound even on BA super-hubs.
#[test]
fn veil_adv10_cold_solve_is_sublinear_and_certifies_bound() {
    let sbm = WeightedCsr::synth_watts_strogatz(5_000, 6, 0.02, 2026);
    let rep = VeilSolver::solve_certified(&sbm, &[250], 0.20, &[], None, 0.10, 16, 12);
    let exact = exact_ppr_power_iter(&sbm, &[250], 0.20, 1e-13, 500);
    let err = l1(&rep.approx_ppr, &exact);
    assert!(rep.certified);
    assert!(err <= rep.cert.guaranteed_l1_bound + 1e-9);
    assert!(
        rep.active_edge_visits < sbm.num_edges() as u64,
        "ADV-10 localized query scanned too many edges: {} >= {}",
        rep.active_edge_visits,
        sbm.num_edges()
    );

    // Adversarial super-hub check (BA node 0): certificate must remain 100% sound.
    let ba = WeightedCsr::synth_barabasi_albert(2_000, 4, 2026);
    let hub = VeilSolver::solve_certified(&ba, &[0], 0.20, &[], None, 0.15, 32, 8);
    let exact_ba = exact_ppr_power_iter(&ba, &[0], 0.20, 1e-13, 500);
    assert!(l1(&hub.approx_ppr, &exact_ba) <= hub.cert.guaranteed_l1_bound + 1e-9);
}

use graphapp::{
    AdaptiveGraphRuntime, Engine, GlobalSolverUsed, LocalSolverUsed, ParallelBackend,
    ResourcePolicy, RuntimeError, SequentialBackend,
};
use graphapp::classes::{PageRank, PrState};
use graphapp::ActorClass;

/// Operational integration inside graphapp: AdaptiveGraphRuntime enforces resource bounds,
/// selects DZiG vs DensePull by calibrated churn threshold, invalidates stale focal handles
/// on topology mutation, and enforces OpenNARS anti-double-counting; Engine maintains an
/// exact incremental BLAKE3 Merkle state root identical across sequential and parallel backends.
#[test]
fn adaptive_runtime_and_engine_merkle_integration() {
    let g = WeightedCsr::synth_watts_strogatz(2_000, 6, 0.03, 42);
    let mut edges = Vec::new();
    for u in 0..g.num_nodes() {
        for &v in g.out_targets(u) {
            edges.push((u, v));
        }
    }
    let too_small = ResourcePolicy { max_nodes: 100, ..ResourcePolicy::default() };
    assert!(matches!(
        AdaptiveGraphRuntime::new(2_000, &edges, 0.85, too_small),
        Err(RuntimeError::NodeBudgetExceeded { .. })
    ));

    let mut rt = AdaptiveGraphRuntime::new(2_000, &edges, 0.85, ResourcePolicy::default()).unwrap();
    assert!(rt.capabilities().algorithms.len() >= 7);

    // Cold local query -> VeilSolver (certified + localized), then warm hit on repeat.
    let q1 = rt.query_local_ppr(&[50], 0.20, 0.08, 50_000, true).unwrap();
    assert_eq!(q1.solver, LocalSolverUsed::VeilBoundarySummary);
    assert!(!q1.warm_hit);
    let h = rt.active_handle().unwrap();
    let q2 = rt.query_local_ppr(&[50], 0.20, 0.08, 50_000, false).unwrap();
    assert_eq!(q2.solver, LocalSolverUsed::AclLocalPush);
    assert!(q2.warm_hit);

    // Distinct observations revise cleanly; revising an observation with itself fails closed!
    assert!(rt.revise_evidence(0, 1).is_ok());
    assert!(matches!(rt.revise_evidence(0, 0), Err(RuntimeError::EvidenceConflict(_))));

    // 1-edge mutation (<= 0.1% of 12,000 edges) selects ChangeAwareDelta AND invalidates handle `h`!
    let r_inc = rt.apply_mutations_and_rank(&[EdgeMutation::Insert(1, 500)], 0.85, 1e-7, 80, 5).unwrap();
    assert_eq!(r_inc.solver, GlobalSolverUsed::ChangeAwareDelta);
    assert!((r_inc.mass_sum - 1.0).abs() < 1e-2);
    assert_eq!(rt.switch_context(h), Err(RuntimeError::StaleHandle));

    // Tight tolerance (1e-11 < 1e-8) selects DensePullCsr!
    let r_dense = rt.apply_mutations_and_rank(&[], 0.85, 1e-11, 60, 5).unwrap();
    assert_eq!(r_dense.solver, GlobalSolverUsed::DensePullCsr);

    // State commitment crossover (<1% dirty -> incremental Merkle; >=1% -> full linear).
    let mut words: Vec<u64> = (0..1000).collect();
    words[7] = 9999;
    let (_, mode_inc) = rt.commit_state_words(&words, &[7]).unwrap();
    assert_eq!(mode_inc, "blake3_incremental_merkle");
    let dirty_many: Vec<usize> = (0..20).collect();
    let (_, mode_full) = rt.commit_state_words(&words, &dirty_many).unwrap();
    assert_eq!(mode_full, "blake3_full_linear");

    // Engine incremental BLAKE3 Merkle root matches build_full and is identical across backends.
    let pr = PageRank::from_edges(3, &[(0, 1), (1, 2), (2, 0), (0, 2)], 0.85);
    let mut e_seq: Engine<_, _, 64> = Engine::new(pr.clone(), SequentialBackend, 3, |_| PrState::default());
    let mut e_par: Engine<_, _, 64> = Engine::new(pr.clone(), ParallelBackend::new(2), 3, |_| PrState::default());
    e_seq.run(5);
    e_par.run(5);
    assert_eq!(e_seq.state_merkle_root(), e_par.state_merkle_root());
    let folds: Vec<u64> = e_seq.states().iter().map(|s| e_seq.class().state_fold(s)).collect();
    let full = BlockCommitment::build_full(&folds, 64, HashAlg::Blake3);
    assert_eq!(e_seq.state_merkle_root(), full.root());
}

/// DS-01: DensePullPageRank must panic safely on mismatched graph revision / node count
/// rather than executing an out-of-bounds AVX2 gather.
#[test]
#[should_panic(expected = "mismatch")]
fn ds01_dense_pull_rejects_mismatched_graph_revision() {
    let g1 = WeightedCsr::from_weighted_edges_rev(4, 1, &[(0, 1, 1.0)], vec![0; 4], vec![1.0; 4]);
    let g2 = WeightedCsr::from_weighted_edges_rev(4, 2, &[(0, 2, 1.0)], vec![0; 4], vec![1.0; 4]);
    let mut dp = DensePullPageRank::new(&g1, 0.85);
    let _ = dp.run_parallel_simd(&g2, 5, 2);
}

/// DS-04: AdaptiveGraphRuntime must not mutate `self.edges` on `EdgeBudgetExceeded`,
/// and must rebuild `DzigPageRank` when `damping` changes.
#[test]
fn ds04_runtime_stages_mutations_atomically_and_rebuilds_on_damping_change() {
    let pol = ResourcePolicy { max_edges: 3, ..ResourcePolicy::default() };
    let mut rt = AdaptiveGraphRuntime::new(4, &[(0, 1), (1, 2)], 0.85, pol).unwrap();
    let err = rt.apply_mutations_and_rank(
        &[EdgeMutation::Insert(2, 3), EdgeMutation::Insert(3, 0)],
        0.85,
        1e-7,
        50,
        4,
    );
    assert!(matches!(err, Err(RuntimeError::EdgeBudgetExceeded { .. })));
    assert_eq!(rt.graph().num_edges(), 2, "failed batch partially mutated runtime");

    let r_old = rt.apply_mutations_and_rank(&[], 0.50, 1e-7, 80, 4).unwrap();
    assert_eq!(r_old.solver, GlobalSolverUsed::DensePullCsr);
    let r_new = rt.apply_mutations_and_rank(&[], 0.50, 1e-11, 80, 4).unwrap();
    assert!((r_old.top_ranked[0].1 - r_new.top_ranked[0].1).abs() < 1e-4);
}

/// DS-05: DzigPageRank [Insert, Delete] == [Delete, Insert] bit-identically at high delta_eps,
/// and UniformRedistribute resume(0.0) converges to exact oracle after withheld dangling delta.
#[test]
fn ds05_dzig_mixed_insert_delete_order_invariant_and_uniform_resume() {
    let base = vec![(0u32, 1u32), (1, 2), (2, 3), (3, 0)];
    let mut a = DzigPageRank::new_with_mode(4, &base, 0.85, DanglingMode::UniformRedistribute, 1e-13, 300);
    let mut b = a.clone();
    let _ = a.apply_batch(&[EdgeMutation::Insert(0, 2), EdgeMutation::Delete(0, 1)], 0.30, 50);
    let _ = b.apply_batch(&[EdgeMutation::Delete(0, 1), EdgeMutation::Insert(0, 2)], 0.30, 50);
    assert_eq!(a.ranks(), b.ranks(), "DS-05 [Insert,Delete] != [Delete,Insert]");

    let _ = a.resume(0.0, 400);
    let mut oracle = a.clone();
    let _ = oracle.recompute_full(1e-13, 400);
    assert!(l1(a.ranks(), oracle.ranks()) < 1e-10, "DS-05 UniformRedistribute resume diverged");
}

/// DS-07: Mid-CG budget truncation in local_push_ppr_active_set must still conserve probability
/// mass and satisfy `||x* - p||_1 <= residual_mass`.
#[test]
fn ds07_active_set_mid_cg_truncation_preserves_mass_and_bound() {
    let g = WeightedCsr::synth_sbm(8, 20, 6, 1, 777);
    let n = g.num_nodes() as usize;
    let mut sc = PprScratch::with_capacity(n);
    let r = local_push_ppr_active_set(&g, &[0], 0.05, 1e-5, Budget::steps(14), &mut sc).unwrap();
    let exact = exact_ppr_power_iter(&g, &[0], 0.05, 1e-14, 100_000);
    let err = l1(&dense(&r.value, n), &exact);
    assert!(r.value.probability_mass + r.value.residual_mass >= 1.0 - 1e-9);
    assert!(err <= r.value.residual_mass + 1e-9, "DS-07 mid-CG L1 {err} > res {}", r.value.residual_mass);
}

/// DS-08: VeilSolver with nonzero exterior `prev_state` must pull exterior in_sources into A
/// rather than letting `b_in` diverge above 1.0.
#[test]
fn ds08_veil_nonzero_prev_state_converges_without_divergence() {
    let g = WeightedCsr::from_weighted_edges(2, &[(1, 0, 1.0)], vec![0; 2], vec![1.0; 2]);
    let prev = [0.0f64, 1.0f64];
    let rep = VeilSolver::solve_certified(&g, &[0], 0.15, &[&[0]], Some(&prev), 1e-6, 1, 4);
    assert!(rep.certified, "DS-08 VeilSolver failed to certify nonzero prev_state");
    assert!((rep.approx_ppr[0] - 1.0).abs() < 1e-5 && rep.approx_ppr[1].abs() < 1e-5);
}

/// DS-11: Evicting a light lane (no induced edges) after opening a full lane must archive a
/// light sketch without scanning induced edges.
#[test]
fn ds11_focal_light_lane_eviction_preserves_light_sketch() {
    let g = WeightedCsr::karate_club();
    let mut lens = FocalLens::new(FocalLensConfig { max_warm_lanes: 2, ..FocalLensConfig::default() });
    let light_id = lens.open_cold_view_light(&g, &[0], Some(1), Some(16));
    let _full_id = lens.open_cold_view(&g, &[33], Some(1), Some(16));
    let h_full = lens.active_handle().unwrap();
    lens.switch_warm(h_full).unwrap();
    let _third = lens.open_cold_view(&g, &[16], Some(1), Some(16));
    let sk = lens.archived_sketches().iter().find(|s| s.source_lane_id == light_id).unwrap();
    assert!(sk.superedges.is_empty(), "DS-11 light lane unexpectedly produced superedges");
}

