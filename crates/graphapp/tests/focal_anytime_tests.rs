//! Comprehensive verification tests for:
//! 1. Sharded parallel delivery exact determinism under multi-shard overflow
//!    and `drop_returns` ordering;
//! 2. `FocalLens` bounded ego-subgraph extraction, warm-hit caching, decay
//!    eviction into `QuotientSketch`, cross-lane overlap & 1-hop bridges,
//!    seam-guided lane spawning, and structural sketch matching;
//! 3. Anytime approximation invariants: TSP tour validity + monotone 2-Opt
//!    improvement + strict truncation, deterministic Beam Search, ACL Local
//!    Push PPR exact probability conservation + SBM community recovery, UCB1
//!    best-arm concentration, and ALT Landmark triangle-inequality bounds +
//!    exact vs weighted A*.

use graphapp::classes::{AccountState, Ledger, PageRank, PrState, ENDOWMENT};
use graphapp::util::Rng;
use graphapp::{
    anytime_landmark_astar, anytime_tsp_2opt, anytime_tsp_multistart, beam_search_paths,
    local_push_ppr, tour_cost, ucb1_rollout_rank, ActorClass, BeamConfig, Budget, Engine, Env,
    FocalLens, FocalLensConfig, LandmarkIndex, Outbox, ParallelBackend, QuotientSketch,
    SequentialBackend, WeightedCsr,
};

// =========================================================================
// 1. Sharded parallel delivery stress test under cross-shard overflow
// =========================================================================

#[derive(Clone, Debug, Default)]
struct DropOrderState {
    received: Vec<u32>,
    dropped_back: Vec<u32>,
}

/// Every sender emits messages across *multiple* destination shards into tiny
/// capacity-2 mailboxes, forcing cross-shard overflows on the same sender.
/// If Phase C drop merging ever violated `(sender, emit_idx)` order,
/// `dropped_back` and the journal digest would diverge from SequentialBackend.
struct MultiShardOverflow {
    n: u32,
}

impl ActorClass for MultiShardOverflow {
    type State = DropOrderState;
    type Msg = u32;

    fn on_init(&self, id: u32, _s: &mut DropOrderState, _env: &Env, out: &mut Outbox<u32>) {
        // Send to 4 spread-out destinations so a single sender hits every shard.
        for k in 0..8u32 {
            let dst = (k * (self.n / 4)) % self.n;
            out.emit(dst, id * 100 + k);
        }
    }

    fn on_dropped(&self, _id: u32, s: &mut DropOrderState, msg: u32, _env: &Env) {
        s.dropped_back.push(msg);
    }

    fn on_message(
        &self,
        _id: u32,
        s: &mut DropOrderState,
        msg: u32,
        _env: &Env,
        _out: &mut Outbox<u32>,
    ) {
        s.received.push(msg);
    }

    fn on_commit(&self, id: u32, _s: &mut DropOrderState, env: &Env, out: &mut Outbox<u32>) {
        if env.tick() < 4 {
            for k in 0..6u32 {
                let dst = ((id + k * 7) % 4) * (self.n / 4);
                out.emit(dst, (env.tick() as u32) * 10_000 + id * 10 + k);
            }
        }
    }

    fn state_fold(&self, s: &DropOrderState) -> u64 {
        let mut acc = 0x517C_C1B7_2722_0A95u64;
        for &v in &s.received {
            acc = graphapp::util::mix(acc, v as u64);
        }
        for &v in &s.dropped_back {
            acc = graphapp::util::mix(acc, (v as u64) ^ 0xFFFF_0000);
        }
        acc
    }
}

#[test]
fn sharded_parallel_delivery_matches_sequential_under_heavy_cross_shard_overflow() {
    let n = 64u32;
    let mut seq = Engine::<_, _, 2>::new(
        MultiShardOverflow { n },
        SequentialBackend,
        n,
        |_| DropOrderState::default(),
    );
    let mut p2 = Engine::<_, _, 2>::new(
        MultiShardOverflow { n },
        ParallelBackend::new(2),
        n,
        |_| DropOrderState::default(),
    );
    let mut p4 = Engine::<_, _, 2>::new(
        MultiShardOverflow { n },
        ParallelBackend::new(4),
        n,
        |_| DropOrderState::default(),
    );
    let mut p7 = Engine::<_, _, 2>::new(
        MultiShardOverflow { n },
        ParallelBackend::new(7),
        n,
        |_| DropOrderState::default(),
    );

    seq.run(6);
    p2.run(6);
    p4.run(6);
    p7.run(6);

    assert!(seq.dropped_total() > 100, "test must trigger heavy overflows");
    assert_eq!(seq.journal(), p2.journal(), "seq vs p2 journal mismatch");
    assert_eq!(seq.journal(), p4.journal(), "seq vs p4 journal mismatch");
    assert_eq!(seq.journal(), p7.journal(), "seq vs p7 journal mismatch");
    for i in 0..n as usize {
        assert_eq!(seq.states()[i].received, p4.states()[i].received);
        assert_eq!(seq.states()[i].dropped_back, p4.states()[i].dropped_back);
        assert_eq!(seq.states()[i].dropped_back, p7.states()[i].dropped_back);
    }
}

#[test]
fn sharded_parallel_ledger_conserves_money_and_matches_sequential() {
    let n = 128u32;
    let mut seq = Engine::<_, _, 4>::new(Ledger::new(n), SequentialBackend, n, |_| {
        AccountState::endowed()
    });
    let mut p4 = Engine::<_, _, 4>::new(Ledger::new(n), ParallelBackend::new(4), n, |_| {
        AccountState::endowed()
    });
    seq.run(15);
    p4.run(15);
    assert_eq!(seq.journal(), p4.journal());
    // Stop generation and drain.
    seq.class()
        .generating
        .store(false, std::sync::atomic::Ordering::Relaxed);
    p4.class()
        .generating
        .store(false, std::sync::atomic::Ordering::Relaxed);
    seq.run(4);
    p4.run(4);
    assert_eq!(seq.journal(), p4.journal());
    let total: i64 = p4.states().iter().map(|s| s.balance).sum();
    assert_eq!(total, (n as i64) * ENDOWMENT);
}

#[test]
fn sharded_parallel_pagerank_matches_sequential_exact_digest() {
    let mut rng = Rng::new(2501);
    let n = 1_000u32;
    let mut edges = Vec::with_capacity(10_000);
    for i in 0..n {
        for _ in 0..10 {
            let mut t = (rng.next_u64() % n as u64) as u32;
            if t == i {
                t = (t + 1) % n;
            }
            edges.push((i, t));
        }
    }
    let mut seq = Engine::<_, _, 64>::new(
        PageRank::from_edges(n, &edges, 0.85),
        SequentialBackend,
        n,
        |_| PrState::default(),
    );
    let mut p4 = Engine::<_, _, 64>::new(
        PageRank::from_edges(n, &edges, 0.85),
        ParallelBackend::new(4),
        n,
        |_| PrState::default(),
    );
    seq.run(10);
    p4.run(10);
    assert_eq!(seq.journal(), p4.journal());
}

// =========================================================================
// 2. FocalLens + QuotientSketch tests
// =========================================================================

#[test]
fn focal_lens_respects_node_cap_warm_hits_decay_and_sketch_eviction() {
    let sbm = WeightedCsr::synth_sbm(12, 30, 5, 1, 101);
    let mut lens = FocalLens::new(FocalLensConfig {
        max_warm_lanes: 3,
        max_sketches: 16,
        default_hops: 2,
        default_max_nodes: 25,
        decay_rate: 0.5,
        eviction_threshold: 0.3,
        seam_weight_bonus: 1.5,
    });

    let l1 = lens.focus_on(&sbm, &[0], None, None);
    assert_eq!(lens.warm_lanes().len(), 1);
    assert!(lens.lane(l1).unwrap().nodes.len() <= 25);

    // Focusing on a node already inside l1 hits the warm cache without creating a new lane.
    let inside_l1 = lens.lane(l1).unwrap().nodes[1];
    let hit = lens.focus_on(&sbm, &[inside_l1], None, None);
    assert_eq!(hit, l1);
    assert_eq!(lens.warm_lanes().len(), 1);

    // Focus on 3 other communities -> exceeds max_warm_lanes=3 -> evicts oldest into sketch.
    let l2 = lens.focus_on(&sbm, &[60], None, None);
    let _l3 = lens.focus_on(&sbm, &[120], None, None);
    let l4 = lens.focus_on(&sbm, &[180], None, None);
    assert_eq!(lens.warm_lanes().len(), 3);
    assert_eq!(lens.archived_sketches().len(), 1);
    assert_eq!(lens.active_lane_id(), Some(l4));

    // Two decay ticks drop inactive lanes (1.0 -> 0.5 -> 0.25 < 0.3), evicting them to sketches.
    let ev1 = lens.tick_decay(&sbm);
    assert!(ev1.is_empty());
    let ev2 = lens.tick_decay(&sbm);
    assert_eq!(ev2.len(), 2);
    assert_eq!(lens.warm_lanes().len(), 1);
    assert_eq!(lens.active_lane_id(), Some(l4));
    assert_eq!(lens.archived_sketches().len(), 3);

    // Verify archived sketches contain valid digests and structural matching works.
    let matches = lens.match_archived_sketches(&sbm, l4, 3);
    assert_eq!(matches.len(), 3);
    assert!(matches.iter().all(|&(_, sim)| (0.0..=1.0).contains(&sim)));
    assert_ne!(l2, l4);
}

#[test]
fn focal_lens_overlap_and_seam_spawning_discover_bridges() {
    // Two 4-node cliques (0..4, kind 0) and (4..8, kind 1) joined by a single strong bridge (3 <-> 4).
    let edges = vec![
        (0, 1, 2.0),
        (1, 2, 2.0),
        (2, 3, 2.0),
        (0, 2, 2.0),
        (1, 3, 2.0),
        (0, 3, 2.0),
        (4, 5, 2.0),
        (5, 6, 2.0),
        (6, 7, 2.0),
        (4, 6, 2.0),
        (5, 7, 2.0),
        (4, 7, 2.0),
        (3, 4, 3.5), // cross-community bridge
    ];
    let kinds = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let weights = vec![1.0; 8];
    let g = WeightedCsr::from_undirected_edges(8, &edges, kinds, weights);

    let mut lens = FocalLens::new(FocalLensConfig::default());
    let l_left = lens.focus_on(&g, &[0], Some(1), Some(4));
    assert_eq!(lens.lane(l_left).unwrap().nodes, vec![0, 1, 2, 3]);
    assert_eq!(lens.lane(l_left).unwrap().boundary_seams.len(), 1);
    assert_eq!(lens.lane(l_left).unwrap().boundary_seams[0].global_v, 4);

    // Pivot along the seam edge into the right clique.
    let l_right = lens
        .spawn_along_seam(&g, l_left, 1, Some(1), Some(4))
        .expect("seam spawn should succeed");
    assert!(lens.lane(l_right).unwrap().contains_node(4));

    // Compare lanes: bridge edge (3 -> 4) must be detected.
    let ov = lens.compare_lanes(l_left, l_right).unwrap();
    assert!(!ov.one_hop_bridges.is_empty());
    assert_eq!(ov.one_hop_bridges[0].global_u, 3);
    assert_eq!(ov.one_hop_bridges[0].global_v, 4);

    // Identical structural shape with same class labels yields similarity == 1.0.
    let s1 = QuotientSketch::from_subgraph(&g, lens.lane(l_left).unwrap(), 1);
    let s1_copy = QuotientSketch::from_subgraph(&g, lens.lane(l_left).unwrap(), 2);
    assert!((s1.similarity(&s1_copy) - 1.0).abs() < 1e-6);
    assert_eq!(s1.digest, s1_copy.digest);
}

// =========================================================================
// 3. Anytime Approximation Suite Tests
// =========================================================================

#[test]
fn anytime_tsp_is_valid_monotone_and_deterministic() {
    let pts = WeightedCsr::synth_metric_points(80, 5, 42);
    let r0 = anytime_tsp_2opt(&pts, 0, Budget::steps(0));
    let r1 = anytime_tsp_2opt(&pts, 0, Budget::steps(500));
    let r2 = anytime_tsp_2opt(&pts, 0, Budget::steps(200_000));
    let r2_again = anytime_tsp_2opt(&pts, 0, Budget::steps(200_000));

    // Exact permutation validity.
    for r in [&r0, &r1, &r2] {
        let mut sorted = r.value.tour.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..80).collect::<Vec<_>>());
        assert!((tour_cost(&pts, &r.value.tour) - r.value.final_cost).abs() < 1e-9);
    }

    // Strict budget enforcement & monotone improvement.
    assert_eq!(r0.steps_used, 0);
    assert!(r0.truncated);
    assert!(r1.steps_used <= 500);
    assert!(r1.value.final_cost <= r0.value.final_cost + 1e-9);
    assert!(r2.value.final_cost <= r1.value.final_cost + 1e-9);
    assert!(r2.value.final_cost < r0.value.greedy_cost);

    // Bit-for-bit determinism.
    assert_eq!(r2.digest, r2_again.digest);
    assert_eq!(r2.value.tour, r2_again.value.tour);

    // Multistart returns a valid tour at least as good as single-start greedy.
    let ms = anytime_tsp_multistart(&pts, 4, 99, Budget::steps(100_000));
    assert!(ms.value.final_cost <= r0.value.greedy_cost);
}

#[test]
fn acl_local_push_ppr_conserves_mass_and_recovers_sbm_community() {
    let sbm = WeightedCsr::synth_sbm(40, 25, 6, 1, 31415);
    let seed_comm = 5u32;
    let seed = seed_comm * 25 + 2;

    // Truncated run STILL conserves total mass = 1.0 exactly.
    let trunc = local_push_ppr(&sbm, &[seed], 0.15, 1e-4, Budget::steps(25));
    assert!(trunc.truncated);
    assert_eq!(trunc.steps_used, 25);
    let mass_t = trunc.value.probability_mass + trunc.value.residual_mass;
    assert!((mass_t - 1.0).abs() < 1e-9, "mass_t={mass_t}");

    // Converged run conserves mass, stays sublinear, and recovers planted community.
    let conv = local_push_ppr(&sbm, &[seed], 0.15, 1e-4, Budget::steps(50_000));
    let conv_again = local_push_ppr(&sbm, &[seed], 0.15, 1e-4, Budget::steps(50_000));
    assert_eq!(conv.digest, conv_again.digest);
    let mass_c = conv.value.probability_mass + conv.value.residual_mass;
    assert!((mass_c - 1.0).abs() < 1e-9, "mass_c={mass_c}");
    assert!(conv.value.touched_nodes < sbm.num_nodes() as usize);

    let hits = conv
        .value
        .sweep_cluster
        .iter()
        .filter(|&&v| sbm.node_kind(v) == seed_comm as u16)
        .count();
    let f1 = 2.0 * hits as f64 / (conv.value.sweep_cluster.len() + 25) as f64;
    assert!(
        f1 >= 0.70,
        "expected strong SBM community recovery, got F1={f1:.3} (hits={hits}, size={})",
        conv.value.sweep_cluster.len()
    );
}

#[test]
fn beam_search_finds_planted_high_weight_path_deterministically() {
    // 0 -> 1 -> 2 -> 3 with weight 10.0 each, plus lower-weight distractor edges.
    let edges = vec![
        (0, 1, 10.0),
        (1, 2, 10.0),
        (2, 3, 10.0),
        (0, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
        (1, 4, 2.0),
        (2, 5, 2.0),
    ];
    let g = WeightedCsr::from_weighted_edges(6, &edges, vec![0; 6], vec![1.0; 6]);
    let cfg = BeamConfig {
        beam_width: 4,
        max_depth: 3,
        top_k: 3,
        length_penalty: 0.95,
        budget: Budget::steps(100),
    };
    let r1 = beam_search_paths(&g, &[0], cfg, |_, _, _, w, _| w as f64);
    let r2 = beam_search_paths(&g, &[0], cfg, |_, _, _, w, _| w as f64);
    assert_eq!(r1.digest, r2.digest);
    assert_eq!(r1.value[0].nodes, vec![0, 1, 2, 3]);
    assert!(!r1.truncated);

    // Strict truncation under tiny budget.
    let tiny = beam_search_paths(
        &g,
        &[0],
        BeamConfig {
            budget: Budget::steps(2),
            ..cfg
        },
        |_, _, _, w, _| w as f64,
    );
    assert!(tiny.truncated);
    assert_eq!(tiny.steps_used, 2);
}

#[test]
fn ucb1_rollout_concentrates_pulls_on_best_arm() {
    let means = [0.20, 0.35, 0.90, 0.45, 0.15];
    let res = ucb1_rollout_rank(5, 1.0, Budget::steps(1_000), 2026, |arm, _pull, s| {
        let jitter = (((s & 0xFFFF) as f64 / 65535.0) - 0.5) * 0.1;
        (means[arm] + jitter).clamp(0.0, 1.0)
    });
    let res2 = ucb1_rollout_rank(5, 1.0, Budget::steps(1_000), 2026, |arm, _pull, s| {
        let jitter = (((s & 0xFFFF) as f64 / 65535.0) - 0.5) * 0.1;
        (means[arm] + jitter).clamp(0.0, 1.0)
    });
    assert_eq!(res.digest, res2.digest);
    assert_eq!(res.steps_used, 1_000);
    assert_eq!(res.value[0].arm_id, 2);
    assert!(res.value[0].pulls > 700, "best arm should receive >70% of pulls");
    assert!(res.value[0].lcb <= res.value[0].mean && res.value[0].mean <= res.value[0].ucb);
}

#[test]
fn alt_landmark_bounds_and_weighted_astar_are_sound() {
    let g = WeightedCsr::synth_directed(400, 6, 4, 888);
    let lm = LandmarkIndex::build(&g, 12, 888);
    let mut rng = Rng::new(123);

    // Check triangle inequality lb <= exact <= ub on 50 random pairs.
    for _ in 0..50 {
        let u = (rng.next_u64() % 400) as u32;
        let v = (rng.next_u64() % 400) as u32;
        let lb = lm.lower_bound(u, v);
        let ub = lm.upper_bound(u, v);
        let exact = anytime_landmark_astar(&g, &lm, u, v, 1.0, Budget::steps(100_000));
        assert!(!exact.truncated);
        let dist = exact.value.cost;
        if dist.is_finite() {
            assert!(lb <= dist + 1e-9, "lb={lb} > dist={dist} for ({u},{v})");
            assert!(dist <= ub + 1e-9, "dist={dist} > ub={ub} for ({u},{v})");
            // Weighted A* (w=2.0) must satisfy bounded suboptimality cost <= 2.0 * exact.
            let weighted = anytime_landmark_astar(&g, &lm, u, v, 2.0, Budget::steps(100_000));
            assert!(
                weighted.value.cost <= 2.0 * dist + 1e-9,
                "weighted cost {} exceeded 2*OPT ({})",
                weighted.value.cost,
                dist
            );
        }
    }

    // Strict truncation check.
    let trunc = anytime_landmark_astar(&g, &lm, 0, 399, 1.0, Budget::steps(1));
    assert!(trunc.truncated);
    assert_eq!(trunc.steps_used, 1);
}
