//! `focal-bench` — Honest CPU benchmarks for `WeightedCsr`, `FocalLens`
//! (ego-subgraph switches, cross-lane overlap, seam pivoting, `QuotientSketch`
//! compression/matching), and the deterministic `anytime` approximation suite
//! (Greedy+2-Opt TSP, ACL Local Push PPR + Sweep Cut, Truncated Beam Search,
//! UCB1 Rollout Allocator, and ALT Landmark Weighted A*).

use graphapp::util::{hex32, Rng};
use graphapp::{
    anytime_landmark_astar, anytime_tsp_2opt, anytime_tsp_multistart, beam_search_paths,
    local_push_ppr, ucb1_rollout_rank, BeamConfig, Budget, FocalLens, FocalLensConfig,
    LandmarkIndex, WeightedCsr,
};
use std::time::Instant;

fn main() {
    println!("=== graphapp focal-bench (portable zero-dep CPU release measurements) ===\n");

    // 1. Build a 50,000-node, ~600k-edge Stochastic Block Model (500 communities × 100 nodes).
    let t0 = Instant::now();
    let sbm = WeightedCsr::synth_sbm(500, 100, 5, 1, 2026);
    println!(
        "[1] WeightedCsr SBM: nodes={} directed_edges={} footprint={:.2} MB build={:.3}s",
        sbm.num_nodes(),
        sbm.num_edges(),
        sbm.bytes_footprint() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    // 2. FocalLens: rapid ego-subgraph context switches, cross-lane comparison, decay & sketch matching.
    let mut lens = FocalLens::new(FocalLensConfig {
        max_warm_lanes: 8,
        max_sketches: 64,
        default_hops: 2,
        default_max_nodes: 128,
        decay_rate: 0.80,
        eviction_threshold: 0.25,
        seam_weight_bonus: 1.5,
    });
    let mut rng = Rng::new(77);
    let switches = 200usize;
    let t_sw = Instant::now();
    let mut last_lane = 0u64;
    for _ in 0..switches {
        let seed = (rng.next_u64() % sbm.num_nodes() as u64) as u32;
        last_lane = lens.focus_on(&sbm, &[seed], Some(2), Some(128));
        if rng.next_u64().is_multiple_of(4) {
            let _ = lens.tick_decay(&sbm);
        }
    }
    let sw_us = t_sw.elapsed().as_secs_f64() * 1e6 / switches as f64;

    let t_cmp = Instant::now();
    let cmp_iters = 500;
    let mut total_overlaps = 0usize;
    for _ in 0..cmp_iters {
        total_overlaps += lens.compare_active_against_all().len();
    }
    let cmp_us = t_cmp.elapsed().as_secs_f64() * 1e6 / cmp_iters as f64;

    let t_sk = Instant::now();
    let sk_iters = 500;
    let mut best_sim = 0.0f32;
    for _ in 0..sk_iters {
        let matches = lens.match_archived_sketches(&sbm, last_lane, 5);
        if let Some(&(_, sim)) = matches.first() {
            best_sim = sim;
        }
    }
    let sk_us = t_sk.elapsed().as_secs_f64() * 1e6 / sk_iters as f64;

    println!(
        "[2] FocalLens (50k-node SBM, cap=128): focus_switch={:.1} us/op  compare_all={:.1} us/op (lanes={})  sketch_match={:.1} us/op (archived={}, top_sim={:.3})  warm_ram={:.1} KB [{}]",
        sw_us,
        cmp_us,
        lens.warm_lanes().len(),
        sk_us,
        lens.archived_sketches().len(),
        best_sim,
        lens.warm_bytes() as f64 / 1024.0,
        total_overlaps
    );

    // 3. Sublinear ACL Local Push PPR + Conductance Sweep Cut on 50,000-node SBM.
    let seed_comm = 7u32;
    let seed_node = seed_comm * 100 + 3;
    let t_ppr = Instant::now();
    let ppr = local_push_ppr(&sbm, &[seed_node], 0.15, 1e-4, Budget::steps(50_000));
    let ppr_ms = t_ppr.elapsed().as_secs_f64() * 1e3;
    let in_planted = ppr
        .value
        .sweep_cluster
        .iter()
        .filter(|&&v| sbm.node_kind(v) == seed_comm as u16)
        .count();
    let precision = in_planted as f64 / ppr.value.sweep_cluster.len().max(1) as f64;
    let recall = in_planted as f64 / 100.0;
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    println!(
        "[3] ACL Local Push PPR (50k-node SBM): {:.2} ms  steps={}  touched={} ({:.2}% of graph)  mass={:.9}  sweep_size={}  cond={:.4}  planted_F1={:.3}  digest={}",
        ppr_ms,
        ppr.steps_used,
        ppr.value.touched_nodes,
        100.0 * ppr.value.touched_nodes as f64 / sbm.num_nodes() as f64,
        ppr.value.probability_mass + ppr.value.residual_mass,
        ppr.value.sweep_cluster.len(),
        ppr.value.sweep_conductance,
        f1,
        &hex32(&ppr.digest)[..12]
    );

    // 4. Anytime Greedy Nearest-Neighbor + Bounded 2-Opt TSP (N=400 cities).
    let pts = WeightedCsr::synth_metric_points(400, 12, 999);
    for &b in &[0u64, 5_000, 50_000, 5_000_000] {
        let t = Instant::now();
        let res = anytime_tsp_2opt(&pts, 0, Budget::steps(b));
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let impr = 100.0 * (1.0 - res.value.final_cost / res.value.greedy_cost);
        println!(
            "[4] Anytime TSP (N=400, budget={:<7}): {:.2} ms  greedy={:.1}  final={:.1}  impr={:+.2}%  swaps={}  truncated={}",
            b, ms, res.value.greedy_cost, res.value.final_cost, impr, res.value.swaps_applied, res.truncated
        );
    }
    let t_ms = Instant::now();
    let ms_res = anytime_tsp_multistart(&pts, 4, 42, Budget::steps(200_000));
    println!(
        "    Multistart TSP (4 starts, 200k steps): {:.2} ms  best_cost={:.1}  digest={}",
        t_ms.elapsed().as_secs_f64() * 1e3,
        ms_res.value.final_cost,
        &hex32(&ms_res.digest)[..12]
    );

    // 5. Truncated Beam Search on 50k-node SBM.
    let t_beam = Instant::now();
    let beam = beam_search_paths(
        &sbm,
        &[seed_node],
        BeamConfig {
            beam_width: 32,
            max_depth: 5,
            top_k: 5,
            length_penalty: 0.90,
            budget: Budget::steps(5_000),
        },
        |g, _u, v, w, _d| w as f64 * g.node_weight(v) as f64,
    );
    println!(
        "[5] Truncated Beam Search (50k-node SBM, width=32, depth=5): {:.2} ms  steps={}  truncated={}  top_score={:.3}  top_path={:?}",
        t_beam.elapsed().as_secs_f64() * 1e3,
        beam.steps_used,
        beam.truncated,
        beam.score,
        beam.value.first().map(|p| &p.nodes)
    );

    // 6. UCB1 Bandit Rollout Allocator (16 candidate arms, 10,000 probes).
    let true_means = [
        0.31, 0.45, 0.22, 0.78, 0.50, 0.61, 0.19, 0.89, 0.40, 0.55, 0.35, 0.72, 0.29, 0.64, 0.48,
        0.81,
    ];
    let t_ucb = Instant::now();
    let ucb = ucb1_rollout_rank(16, 1.414, Budget::steps(10_000), 1337, |arm, _pull, s| {
        let noise = ((s & 0xFFFF) as f64 / 65535.0) - 0.5;
        (true_means[arm] + 0.25 * noise).clamp(0.0, 1.0)
    });
    let top = ucb.value[0];
    println!(
        "[6] UCB1 Rollout (16 arms, 10k probes): {:.2} ms  winner=arm_{} (true=0.89, est={:.3} [{:.3},{:.3}], pulls={}/{})",
        t_ucb.elapsed().as_secs_f64() * 1e3,
        top.arm_id,
        top.mean,
        top.lcb,
        top.ucb,
        top.pulls,
        ucb.steps_used
    );

    // 7. ALT Landmark Index + Weighted Anytime A* (10k-node directed weighted graph).
    let g10k = WeightedCsr::synth_directed(10_000, 8, 16, 555);
    let t_lm = Instant::now();
    let lm = LandmarkIndex::build(&g10k, 16, 555);
    let lm_ms = t_lm.elapsed().as_secs_f64() * 1e3;

    let t_exact = Instant::now();
    let exact = anytime_landmark_astar(&g10k, &lm, 0, 7777, 1.0, Budget::steps(50_000));
    let exact_us = t_exact.elapsed().as_secs_f64() * 1e6;

    let t_weighted = Instant::now();
    let fast = anytime_landmark_astar(&g10k, &lm, 0, 7777, 1.8, Budget::steps(50_000));
    let fast_us = t_weighted.elapsed().as_secs_f64() * 1e6;

    println!(
        "[7] ALT Landmarks (10k nodes, L=16, build={:.1} ms): exact(w=1.0) cost={:.3} steps={} ({:.0} us) | fast(w=1.8) cost={:.3} steps={} ({:.0} us, {:.2}x fewer pops)",
        lm_ms,
        exact.value.cost,
        exact.steps_used,
        exact_us,
        fast.value.cost,
        fast.steps_used,
        fast_us,
        exact.steps_used as f64 / fast.steps_used.max(1) as f64
    );
}
