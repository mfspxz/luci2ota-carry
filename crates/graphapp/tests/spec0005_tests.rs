//! Verification tests for SPEC-0005 optimizations:
//! - Warm handle/seed switch & graph-revision invalidation;
//! - SparseBitset `compare_active_fast` exact equivalence with materialized `compare_lanes`;
//! - SIMD AVX2+FMA `dot32_simd` vs `dot32_scalar` numerical agreement;
//! - Active-Set PCG vs ACL Local Push PPR on small alpha + resumable `PprSession`/`TspSession`;
//! - `DensePullPageRank` numerical equivalence against actor-substrate `PageRank`;
//! - Ligra-style `bfs_adaptive` exact distance equivalence on skewed & disconnected graphs;
//! - `BlockCommitment` incremental root == from-scratch full rebuild (SHA-256 & BLAKE3);
//! - `AdaptiveEncoder` dimension rule, norm preservation, and quantization consistency.

use graphapp::classes::{PageRank, PrState};
use graphapp::{
    anytime_tsp_2opt, bfs_adaptive, bfs_pull_only, bfs_push_only, dot32_scalar, dot32_simd,
    local_push_ppr_active_set, local_push_ppr_with_scratch, AdaptiveEncoder, BlockCommitment,
    Budget, DensePullPageRank, Engine, FastOverlap, FocalLens, FocalLensConfig, HashAlg,
    PprScratch, PprSession, SequentialBackend, TspSession, WeightedCsr, SKETCH_DIM,
};

#[test]
fn warm_switch_and_revision_invalidation_are_exact() {
    let g_v1 = WeightedCsr::synth_sbm(6, 20, 4, 1, 77);
    let mut lens = FocalLens::new(FocalLensConfig::default());
    lens.preallocate_for_graph(&g_v1);

    let l1 = lens.open_cold_view(&g_v1, &[0], Some(2), Some(32));
    let l2 = lens.open_cold_view(&g_v1, &[40], Some(2), Some(32));
    let h1 = lens.handle_of(l1).unwrap();
    let h2 = lens.handle_of(l2).unwrap();

    // O(1) warm switches by handle and seed.
    assert_eq!(lens.switch_warm(h1), Some(l1));
    assert_eq!(lens.active_lane_id(), Some(l1));
    assert_eq!(lens.switch_by_seed(40, g_v1.revision()), Some(l2));
    assert_eq!(lens.active_lane_id(), Some(l2));
    assert_eq!(lens.switch_warm(h2), Some(l2));

    // Revision bump invalidates stale warm cache cleanly.
    let g_v2 = g_v1.with_revision(2);
    assert_eq!(lens.switch_by_seed(40, g_v2.revision()), None);
    let l3 = lens.focus_on(&g_v2, &[40], Some(2), Some(32));
    assert_ne!(l3, l2);
    assert_eq!(lens.warm_lanes().len(), 1);
    assert_eq!(lens.active_lane().unwrap().graph_revision, 2);
}

#[test]
fn sparse_bitset_fast_compare_matches_materialized_compare_exactly() {
    let g = WeightedCsr::synth_sbm(8, 25, 5, 2, 1234);
    let mut lens = FocalLens::new(FocalLensConfig {
        max_warm_lanes: 8,
        default_hops: 2,
        default_max_nodes: 60,
        ..FocalLensConfig::default()
    });
    for c in 0..8u32 {
        lens.open_cold_view(&g, &[c * 25 + 1], Some(2), Some(60));
    }

    let mut fast_out: Vec<FastOverlap> = Vec::new();
    lens.compare_active_fast(&mut fast_out);
    let mat_out = lens.compare_active_against_all();
    assert_eq!(fast_out.len(), mat_out.len());

    for f in &fast_out {
        let m = mat_out.iter().find(|x| x.lane_b == f.lane_b).unwrap();
        assert_eq!(f.shared_count as usize, m.shared_nodes.len());
        assert!((f.jaccard - m.jaccard).abs() < 1e-6);
        let mut unique_bridge_targets: Vec<u32> =
            m.one_hop_bridges.iter().map(|s| s.global_v).collect();
        unique_bridge_targets.sort_unstable();
        unique_bridge_targets.dedup();
        assert_eq!(f.one_hop_bridge_targets as usize, unique_bridge_targets.len());
    }
}

#[test]
fn simd_dot32_matches_scalar_within_float_tolerance() {
    let mut a = [0.0f32; SKETCH_DIM];
    let mut b = [0.0f32; SKETCH_DIM];
    for i in 0..SKETCH_DIM {
        a[i] = ((i as f32) * 0.37).sin();
        b[i] = ((i as f32) * 0.73).cos();
    }
    let s = dot32_scalar(&a, &b);
    let v = dot32_simd(&a, &b);
    assert!((s - v).abs() < 1e-5, "scalar={s} simd={v}");
}

#[test]
fn active_set_pcg_and_resumable_sessions_match_oracles() {
    let sbm = WeightedCsr::synth_sbm(10, 25, 6, 1, 555);
    let mut scratch = PprScratch::with_capacity(sbm.num_nodes() as usize);
    let seed = 3 * 25 + 2;

    // Resumable PprSession split into two chunks equals one-shot local_push_ppr_with_scratch.
    let oneshot = local_push_ppr_with_scratch(
        &sbm,
        &[seed],
        0.15,
        1e-4,
        Budget::steps(50_000),
        &mut scratch,
    );
    let mut sess = PprSession::new(&sbm, &[seed], 0.15, 1e-4);
    sess.advance(&sbm, Budget::steps(20));
    sess.advance(&sbm, Budget::steps(50_000));
    let resumed = sess.snapshot(&sbm);
    assert_eq!(oneshot.digest, resumed.digest);

    // Active-Set PCG on small alpha recovers planted community and conserves mass ≈ 1.0.
    let pcg = local_push_ppr_active_set(
        &sbm,
        &[seed],
        0.05,
        1e-4,
        Budget::steps(50_000),
        &mut scratch,
    )
    .expect("SBM is symmetric so Active-Set PCG must succeed");
    let mass = pcg.value.probability_mass + pcg.value.residual_mass;
    assert!((mass - 1.0).abs() < 1e-3, "pcg mass={mass}");
    let hits = pcg
        .value
        .sweep_cluster
        .iter()
        .filter(|&&v| sbm.node_kind(v) == 3)
        .count();
    let f1 = 2.0 * hits as f64 / (pcg.value.sweep_cluster.len() + 25) as f64;
    assert!(f1 >= 0.75, "pcg F1={f1:.3}");

    // Resumable TspSession split across budgets matches one-shot anytime_tsp_2opt and tracks init_steps > 0.
    let pts = WeightedCsr::synth_metric_points(50, 4, 19);
    let full = anytime_tsp_2opt(&pts, 0, Budget::steps(100_000));
    let mut ts = TspSession::new(&pts, 0);
    assert!(ts.snapshot().work.init_steps > 0);
    ts.advance(Budget::steps(250));
    ts.advance(Budget::steps(100_000));
    let res = ts.snapshot();
    assert_eq!(full.digest, res.digest);
    assert_eq!(full.value.tour, res.value.tour);
}

#[test]
fn dense_pull_pagerank_matches_actor_engine_pagerank() {
    let g = WeightedCsr::synth_directed(500, 8, 4, 2501);
    let mut edges = Vec::with_capacity(g.num_edges());
    for u in 0..g.num_nodes() {
        for &v in g.out_targets(u) {
            edges.push((u, v));
        }
    }
    let mut eng = Engine::<_, _, 64>::new(
        PageRank::from_edges(g.num_nodes(), &edges, 0.85),
        SequentialBackend,
        g.num_nodes(),
        |_| PrState::default(),
    );
    eng.run(15);

    let mut dense = DensePullPageRank::new(&g, 0.85);
    dense.run_parallel_simd(&g, 15, 2);

    let max_diff = eng
        .states()
        .iter()
        .zip(dense.ranks())
        .map(|(st, &r)| (st.rank - r).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "DensePullPageRank diverged from actor PageRank: max_diff={max_diff}"
    );
}

#[test]
fn adaptive_bfs_matches_push_and_pull_on_skewed_and_disconnected_graphs() {
    for g in [
        WeightedCsr::synth_skewed_hubs(2_000, 8, 4, 77),
        WeightedCsr::synth_disconnected(6, 50, 4, 88),
    ] {
        let r_push = bfs_push_only(&g, 0);
        let r_pull = bfs_pull_only(&g, 0);
        let r_adap = bfs_adaptive(&g, 0);
        assert_eq!(r_push.dist, r_pull.dist);
        assert_eq!(r_push.dist, r_adap.dist);
        assert_eq!(r_push.visited_count, r_adap.visited_count);
    }
}

#[test]
fn block_commitment_incremental_matches_full_rebuild_for_sha256_and_blake3() {
    let mut states: Vec<u64> = (0..1_000u64).map(|i| i * 31 + 7).collect();
    for alg in [HashAlg::Sha256, HashAlg::Blake3] {
        let mut cm = BlockCommitment::build_full(&states, 64, alg);
        assert_eq!(cm.root(), BlockCommitment::build_full(&states, 64, alg).root());

        // Sparse update across scattered blocks.
        let dirty = [0usize, 63, 64, 512, 999];
        for &idx in &dirty {
            states[idx] ^= 0xDEAD_BEEF_CAFE_BABE;
        }
        let stats = cm.update_dirty_indices(&states, &dirty);
        assert_eq!(stats.dirty_blocks, 4);
        assert_eq!(
            cm.root(),
            BlockCommitment::build_full(&states, 64, alg).root()
        );

        // No-op update re-hashes leaf but root stays identical.
        let root_before = cm.root();
        let _ = cm.update_dirty_indices(&states, &[64]);
        assert_eq!(cm.root(), root_before);
    }
}

#[test]
fn adaptive_encoder_respects_dim_bounds_and_quantization_sanity() {
    let enc = AdaptiveEncoder {
        min_dim: 16,
        max_dim: 128,
        registry_size: 256,
        seed: 99,
    };
    let a = vec![(1, 2.0), (2, 1.5), (3, 1.0)];
    let b = vec![(1, 2.0), (2, 1.5), (4, 1.0)];
    let c = vec![(50, 2.0), (51, 1.5), (52, 1.0)];

    let va = enc.encode_adaptive(&a, 1.2);
    assert!(va.dim >= 16 && va.dim <= 128);
    assert!(va.orig_norm > 0.0);

    let fa = enc.encode_fixed(&a, 128);
    let fb = enc.encode_fixed(&b, 128);
    let fc = enc.encode_fixed(&c, 128);
    assert!(AdaptiveEncoder::cosine(&fa, &fb) > AdaptiveEncoder::cosine(&fa, &fc));

    let ia = AdaptiveEncoder::quantize_int8(&fa);
    let ib = AdaptiveEncoder::quantize_int8(&fb);
    let ic = AdaptiveEncoder::quantize_int8(&fc);
    assert!(AdaptiveEncoder::cosine_int8(&ia, &ib) > AdaptiveEncoder::cosine_int8(&ia, &ic));

    let ba = AdaptiveEncoder::quantize_binary(&fa);
    let bb = AdaptiveEncoder::quantize_binary(&fb);
    let bc = AdaptiveEncoder::quantize_binary(&fc);
    assert!(
        AdaptiveEncoder::binary_similarity(&ba, &bb)
            > AdaptiveEncoder::binary_similarity(&ba, &bc)
    );
}
