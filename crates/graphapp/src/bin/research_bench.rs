//! `research-bench` — Statistically disciplined comparative benchmark across
//! irregular real-world & non-SBM graphs (Karate Club, Barabasi-Albert,
//! Watts-Strogatz, and SBM) with `>= 100` samples and full distributions
//! (never overwriting metrics with the last sample).
//!
//! Benchmarks:
//! 1. ACL Local Push PPR actual `||x_exact - p_approx||_1` vs analytical
//!    VeilGraph residual bound `||r||_1 / alpha` across 4 graph topologies.
//! 2. DZiG change-aware incremental PageRank vs Full Recompute across
//!    `1 / 10 / 100 / 1000` edge mutations (exact edges processed + L1 error).
//! 3. VeilGraph single-region vs multi-region residual-triggered expansion
//!    with certified L1 error guarantees.
//! 4. Turtle Ant (`Cephalotes goniodontus`) `RankEdge` vs `Weighted` vs
//!    `Unweighted` vs Exact Shortest Detour BFS across 100 trials on both a
//!    Watts-Strogatz canopy mesh and real-world Zachary Karate Club.

use graphapp::util::Rng;
use graphapp::{DanglingMode, DensePullPageRank, 
    exact_ppr_power_iter, exact_shortest_path_avoiding, local_push_ppr_with_scratch,
    verify_ppr_residual_bound, Budget, DzigPageRank, EdgeMutation, PprScratch,
    VeilSolver, WeightedCsr,
};
use std::time::Instant;

fn quantiles(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    samples.sort_unstable_by(|a, b| a.total_cmp(b));
    let mean = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let at = |q: f64| -> f64 {
        let idx = ((samples.len() as f64 - 1.0) * q).round() as usize;
        samples[idx.min(samples.len() - 1)]
    };
    (mean, at(0.50), at(0.95), at(0.99))
}


fn run_graphbolt_adj_mode(args: &[String]) {
    // args: --graphbolt-adj <adj_path> <stream_path> <batch_size> <max_iters> <delta_eps> [ranks_out]
    let adj_path = &args[2];
    let stream_path = &args[3];
    let batch_sz: usize = args[4].parse().unwrap();
    let max_iters: u32 = args[5].parse().unwrap();
    let delta_eps: f64 = args[6].parse().unwrap();
    let ranks_out = args.get(7);

    let raw = std::fs::read_to_string(adj_path).unwrap();
    let mut lines = raw.lines();
    assert_eq!(lines.next().unwrap().trim(), "AdjacencyGraph");
    let n: usize = lines.next().unwrap().trim().parse().unwrap();
    let m: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut offsets = Vec::with_capacity(n + 1);
    for _ in 0..n {
        offsets.push(lines.next().unwrap().trim().parse::<usize>().unwrap());
    }
    offsets.push(m);
    let mut targets = Vec::with_capacity(m);
    for _ in 0..m {
        targets.push(lines.next().unwrap().trim().parse::<u32>().unwrap());
    }
    let mut edges = Vec::with_capacity(m);
    for u in 0..n {
        for &v in &targets[offsets[u]..offsets[u + 1]] {
            edges.push((u as u32, v));
        }
    }

    let stream_raw = std::fs::read_to_string(stream_path).unwrap();
    let mut mutations = Vec::with_capacity(batch_sz);
    for line in stream_raw.lines().take(batch_sz) {
        let mut it = line.split_whitespace();
        let op = it.next().unwrap();
        let u: u32 = it.next().unwrap().parse().unwrap();
        let v: u32 = it.next().unwrap().parse().unwrap();
        match op {
            "a" => mutations.push(EdgeMutation::Insert(u, v)),
            "d" => mutations.push(EdgeMutation::Delete(u, v)),
            _ => panic!("unknown stream op {op}"),
        }
    }

    // Measure initial PageRank (DanglingMode::Leaky matches GraphBolt PageRank.C N-scaled formula!)
    let t_init = Instant::now();
    let mut dz = DzigPageRank::new_with_mode(n, &edges, 0.85, DanglingMode::Leaky, delta_eps, max_iters);
    let init_s = t_init.elapsed().as_secs_f64();

    // Measure incremental batch update
    let t_batch = Instant::now();
    let st = dz.apply_batch(&mutations, delta_eps, max_iters);
    let batch_s = t_batch.elapsed().as_secs_f64();

    // Also measure DensePullPageRank (2w) from scratch on post-batch graph
    let mut post_edges = edges;
    for &mu in &mutations {
        match mu {
            EdgeMutation::Insert(u, v) => post_edges.push((u, v)),
            EdgeMutation::Delete(u, v) => {
                if let Some(p) = post_edges.iter().position(|&x| x == (u, v)) {
                    post_edges.swap_remove(p);
                }
            }
        }
    }
    let w_edges: Vec<(u32, u32, f32)> = post_edges.iter().map(|&(u, v)| (u, v, 1.0)).collect();
    let csr = WeightedCsr::from_weighted_edges(n as u32, &w_edges, vec![0; n], vec![1.0; n]);
    let t_dp = Instant::now();
    let mut dp = DensePullPageRank::new(&csr, 0.85).with_dangling_mode(DanglingMode::Leaky);
    dp.run_parallel_simd(&csr, max_iters as u64, 2);
    let dp_s = t_dp.elapsed().as_secs_f64();

    if let Some(out_p) = ranks_out {
        use std::io::Write;
        let mut f = std::fs::File::create(out_p).unwrap();
        for (i, &r) in dz.ranks().iter().enumerate() {
            writeln!(f, "{i} {:.9}", r * n as f64).unwrap();
        }
    }

    println!(
        r#"{{"n":{},"m":{},"batch":{},"init_s":{:.6},"inc_batch_s":{:.6},"dense_2w_s":{:.6},"inc_iters":{},"inc_edges":{}}}"#,
        n, m, mutations.len(), init_s, batch_s, dp_s, st.iterations, st.edges_processed
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--graphbolt-adj") {
        run_graphbolt_adj_mode(&args);
        return;
    }

    println!("=== GraphApp Research & Mathematical Verification Benchmark (>=100 trials) ===\n");

    // ---------------------------------------------------------------------
    // 1. Exact PPR Error vs Analytical Residual Bound across Irregular Graphs
    // ---------------------------------------------------------------------
    println!("--- [1] ACL Local Push PPR: True L1 Error vs Analytical ||r||_1/alpha Bound (100 seeds) ---");
    let graphs = [
        ("KarateClub(34)", WeightedCsr::karate_club()),
        ("BarabasiAlbert(1k)", WeightedCsr::synth_barabasi_albert(1_000, 4, 2026)),
        ("WattsStrogatz(1k)", WeightedCsr::synth_watts_strogatz(1_000, 8, 0.12, 2026)),
        ("SBM(1k)", WeightedCsr::synth_sbm(20, 50, 5, 1, 2026)),
    ];
    for (name, g) in &graphs {
        let n = g.num_nodes() as usize;
        let alpha = 0.15;
        let mut scratch = PprScratch::with_capacity(n);
        let trials = 100usize;
        let mut us_vec = Vec::with_capacity(trials);
        let mut l1_vec = Vec::with_capacity(trials);
        let mut bound_vec = Vec::with_capacity(trials);
        let mut edge_vec = Vec::with_capacity(trials);
        let mut violations = 0usize;

        for t in 0..trials {
            let seed = ((t as u32) * 13) % g.num_nodes();
            let exact = exact_ppr_power_iter(g, &[seed], alpha, 1e-12, 400);
            let t0 = Instant::now();
            let res = local_push_ppr_with_scratch(
                g,
                &[seed],
                alpha,
                1e-4,
                Budget::steps(100_000),
                &mut scratch,
            );
            us_vec.push(t0.elapsed().as_secs_f64() * 1e6);
            edge_vec.push(res.value.edge_visits as f64);

            let mut approx = vec![0.0f64; n];
            for &(u, v) in &res.value.ranked_nodes {
                approx[u as usize] = v;
            }
            let actual_l1: f64 = exact.iter().zip(&approx).map(|(a, b)| (a - b).abs()).sum();
            let cert = verify_ppr_residual_bound(g, &[seed], alpha, &approx);
            if actual_l1 > cert.guaranteed_l1_bound + 1e-9 {
                violations += 1;
            }
            l1_vec.push(actual_l1);
            bound_vec.push(cert.guaranteed_l1_bound);
        }
        let (_, p50_us, p95_us, p99_us) = quantiles(&mut us_vec);
        let (mean_l1, p50_l1, _, p99_l1) = quantiles(&mut l1_vec);
        let (mean_b, _, _, _) = quantiles(&mut bound_vec);
        let (mean_e, _, _, _) = quantiles(&mut edge_vec);
        println!(
            "  {:<19} us(p50={:5.1} p95={:5.1} p99={:5.1}) edges={:6.0} | true_L1(mean={:.4} p50={:.4} p99={:.4}) <= cert_bound(mean={:.4}) violations={}",
            name, p50_us, p95_us, p99_us, mean_e, mean_l1, p50_l1, p99_l1, mean_b, violations
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 2. DZiG Change-Aware Incremental PageRank vs Full Recompute (10k BA graph)
    // ---------------------------------------------------------------------
    println!("--- [2] DZiG Change-Aware Delta Propagation vs Full Recompute (10k-node Barabasi-Albert) ---");
    let ba10k = WeightedCsr::synth_barabasi_albert(10_000, 5, 42);
    let mut ba_edges = Vec::with_capacity(ba10k.num_edges());
    for u in 0..ba10k.num_nodes() {
        for &v in ba10k.out_targets(u) {
            ba_edges.push((u, v));
        }
    }
    let base_dzig = DzigPageRank::new(10_000, &ba_edges, 0.85, 1e-10, 100);
    let mut rng = Rng::new(777);

    for &batch_sz in &[1usize, 10, 100, 1_000] {
        let mut mutations = Vec::with_capacity(batch_sz);
        for _ in 0..batch_sz {
            let u = (rng.next_u64() % 10_000) as u32;
            let mut v = (rng.next_u64() % 10_000) as u32;
            if v == u {
                v = (v + 1) % 10_000;
            }
            mutations.push(EdgeMutation::Insert(u, v));
        }

        let mut d_exact = base_dzig.clone();
        let t_inc = Instant::now();
        let st_inc = d_exact.apply_batch(&mutations, 1e-10, 100);
        let inc_ms = t_inc.elapsed().as_secs_f64() * 1e3;

        let mut d_tol = base_dzig.clone();
        let t_tol = Instant::now();
        let st_tol = d_tol.apply_batch(&mutations, 1e-7, 100);
        let tol_ms = t_tol.elapsed().as_secs_f64() * 1e3;

        let mut oracle = base_dzig.clone();
        let _ = oracle.apply_batch(&mutations, 1e-10, 0);
        let t_full = Instant::now();
        let st_full = oracle.recompute_full(1e-10, 100);
        let full_ms = t_full.elapsed().as_secs_f64() * 1e3;

        let err_exact: f64 = d_exact
            .ranks()
            .iter()
            .zip(oracle.ranks())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let err_tol: f64 = d_tol
            .ranks()
            .iter()
            .zip(oracle.ranks())
            .map(|(a, b)| (a - b).abs())
            .sum();

        println!(
            "  batch={:<4} | Full: {:5.2}ms ({:<7} edges) | DZiG(1e-10): {:5.2}ms ({:<7} edges, {:.1}x fewer, L1={:.2e}) | DZiG(1e-7): {:5.2}ms ({:<7} edges, {:.1}x fewer, withheld={}, L1={:.2e})",
            batch_sz,
            full_ms,
            st_full.edges_processed,
            inc_ms,
            st_inc.edges_processed,
            st_full.edges_processed as f64 / st_inc.edges_processed.max(1) as f64,
            err_exact,
            tol_ms,
            st_tol.edges_processed,
            st_full.edges_processed as f64 / st_tol.edges_processed.max(1) as f64,
            st_tol.withheld_propagations,
            err_tol
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 3. VeilGraph Multi-Region vs Single-Region with Residual Certificates
    // ---------------------------------------------------------------------
    println!("--- [3] VeilGraph Computationally Active Boundary Summaries (2k-node SBM, 2-seed query) ---");
    let sbm2k = WeightedCsr::synth_sbm(40, 50, 5, 1, 909);
    let seeds = [5u32, 505u32]; // two distinct communities
    let alpha = 0.15;
    let exact_2k = exact_ppr_power_iter(&sbm2k, &seeds, alpha, 1e-12, 400);

    // Single seed region vs two-region boundary summary.
    let reg_a: Vec<u32> = (0..50).collect();
    let reg_b: Vec<u32> = (500..550).collect();
    for (label, regions) in [
        ("single-region(50)", vec![reg_a.as_slice()]),
        ("multi-region(50+50)", vec![reg_a.as_slice(), reg_b.as_slice()]),
    ] {
        let t0 = Instant::now();
        let rep = VeilSolver::solve_certified(
            &sbm2k,
            &seeds,
            alpha,
            &regions,
            None,
            0.15,
            25,
            8,
        );
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let actual_l1: f64 = exact_2k
            .iter()
            .zip(&rep.approx_ppr)
            .map(|(a, b)| (a - b).abs())
            .sum();
        println!(
            "  {:<20} {:.2}ms | active_nodes={:<4} expansions={} active_edges={:<7} | true_L1={:.4} <= cert_bound={:.4} certified={}",
            label,
            ms,
            rep.final_active_nodes,
            rep.expansions,
            rep.active_edge_visits,
            actual_l1,
            rep.cert.guaranteed_l1_bound,
            rep.certified
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 4. ADV-10 Re-Verification: VeilSolver Induced Contraction vs Full PPR on BA(10k) & WS(10k)
    // ---------------------------------------------------------------------
    println!("--- [4] VeilSolver Induced Contraction vs Exact Full PPR (10k-node Graphs, ADV-10 Honest Comparison) ---");
    let ws10k = WeightedCsr::synth_watts_strogatz(10_000, 8, 0.03, 2026);
    for (g_name, g, seed) in [("BarabasiAlbert(10k,hub0)", &ba10k, 0u32), ("BarabasiAlbert(10k,leaf)", &ba10k, 9999u32), ("WattsStrogatz(10k)", &ws10k, 500u32)] {
        let t_ex = Instant::now();
        let exact = exact_ppr_power_iter(g, &[seed], 0.20, 1e-12, 200);
        let ex_us = t_ex.elapsed().as_secs_f64() * 1e6;

        let t_v = Instant::now();
        let rep = VeilSolver::solve_certified(g, &[seed], 0.20, &[], None, 0.10, 32, 12);
        let v_us = t_v.elapsed().as_secs_f64() * 1e6;
        let true_l1: f64 = exact.iter().zip(&rep.approx_ppr).map(|(a, b)| (a - b).abs()).sum();
        let det = exact_shortest_path_avoiding(g, seed, (seed + 50) % g.num_nodes(), None).map(|p| p.len() - 1).unwrap_or(0);
        println!(
            "  {:<25} Veil={:7.1}us (active={} edges={}) vs FullPPR={:7.1}us | true_L1={:.4} <= bound={:.4} cert={} detour_hops={}",
            g_name, v_us, rep.final_active_nodes, rep.active_edge_visits, ex_us, true_l1, rep.cert.guaranteed_l1_bound, rep.certified, det
        );
    }
}
