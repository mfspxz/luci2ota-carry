//! `spec0005-bench` — Controlled, phase-separated CPU benchmark suite for
//! SPEC-0005: reports p50/p95/p99 latency, CPU cycles (`rdtsc` on x86_64),
//! memory footprint, throughput, and approximation error across scales
//! (`1k`, `10k`, `100k`, `1M` nodes), skewed hubs, and disconnected graphs.
//!
//! Explicitly separates: graph construction, pre-indexing, warm switches,
//! cold bounded views, fast bitset comparison, SIMD vs scalar summary screen,
//! dense-pull vs sparse-push kernels, ACL vs Active-Set PCG local PageRank,
//! SHA-256 vs BLAKE3 block-commitment crossover, and adaptive feature encoding.

use graphapp::util::Rng;
use graphapp::{
    anytime_landmark_astar_with_scratch, bfs_adaptive, bfs_pull_only, bfs_push_only,
    full_state_hash, local_push_ppr_active_set, local_push_ppr_with_scratch, AdaptiveEncoder,
    AstarScratch, BlockCommitment, Budget, DensePullPageRank, FastOverlap, FocalLens,
    FocalLensConfig, HashAlg, LandmarkIndex, PprScratch, TspSession, WeightedCsr,
};
use std::hint::black_box;
use std::time::Instant;

#[inline]
fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

struct LatencyStats {
    p50_ns: f64,
    p95_ns: f64,
    p99_ns: f64,
    mean_cycles: f64,
}

fn measure_samples<F: FnMut(usize)>(iters: usize, mut f: F) -> LatencyStats {
    let mut ns_samples = Vec::with_capacity(iters);
    let mut total_cycles = 0u64;
    for i in 0..iters {
        let c0 = rdtsc();
        let t0 = Instant::now();
        f(i);
        let dt = t0.elapsed().as_nanos() as f64;
        let dc = rdtsc().wrapping_sub(c0);
        ns_samples.push(dt);
        total_cycles = total_cycles.wrapping_add(dc);
    }
    ns_samples.sort_unstable_by(|a, b| a.total_cmp(b));
    let at = |q: f64| -> f64 {
        let idx = ((ns_samples.len() as f64 - 1.0) * q).round() as usize;
        ns_samples[idx.min(ns_samples.len() - 1)]
    };
    LatencyStats {
        p50_ns: at(0.50),
        p95_ns: at(0.95),
        p99_ns: at(0.99),
        mean_cycles: total_cycles as f64 / iters.max(1) as f64,
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    let simd_label = if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        "x86_64 AVX2+FMA"
    } else {
        "x86_64 scalar"
    };
    #[cfg(not(target_arch = "x86_64"))]
    let simd_label = "scalar";

    println!("=== SPEC-0005 Controlled Performance Benchmark ({simd_label}) ===\n");

    // ---------------------------------------------------------------------
    // 1. FocalLens: Warm Switch vs Cold 128-Node View vs Bitset Compare vs SIMD Summaries
    // ---------------------------------------------------------------------
    println!("--- [1] FocalLens (100k-node, 1.2M-edge SBM, cap=128) ---");
    let t_build = Instant::now();
    let sbm100k = WeightedCsr::synth_sbm(1_000, 100, 5, 1, 2026);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let mut lens = FocalLens::new(FocalLensConfig {
        max_warm_lanes: 8,
        max_sketches: 64,
        default_hops: 2,
        default_max_nodes: 128,
        decay_rate: 0.85,
        eviction_threshold: 0.15,
        seam_weight_bonus: 1.5,
    });
    let t_pre = Instant::now();
    lens.preallocate_for_graph(&sbm100k);
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
    println!(
        "  setup: build_sbm={:.1} ms ({:.1} MB, {} directed edges) | preallocate_scratch={:.2} ms",
        build_ms,
        sbm100k.bytes_footprint() as f64 / (1024.0 * 1024.0),
        sbm100k.num_edges(),
        pre_ms
    );

    // Populate 64 archived sketches + 8 warm lanes first.
    let mut rng = Rng::new(42);
    for c in 0..72u32 {
        let seed = (c * 13 % 1_000) * 100 + 3;
        lens.open_cold_view(&sbm100k, &[seed], Some(2), Some(128));
    }
    let warm_handles: Vec<_> = lens
        .warm_lanes()
        .iter()
        .map(|l| lens.handle_of(l.lane_id).expect("warm lane has a handle"))
        .collect();
    let warm_seeds: Vec<u32> = lens.warm_lanes().iter().map(|l| l.seeds[0]).collect();
    let rev = sbm100k.revision();

    // 1a. Warm switch by integer handle (target: 50-500 ns)
    let warm_handle_stats = measure_samples(5_000, |i| {
        let h = warm_handles[i % warm_handles.len()];
        black_box(lens.switch_warm(h));
    });
    // 1b. Warm switch by seed vertex ID (target: 50-500 ns)
    let warm_seed_stats = measure_samples(5_000, |i| {
        let s = warm_seeds[i % warm_seeds.len()];
        black_box(lens.switch_by_seed(s, rev));
    });
    // 1c. Cold 128-node view extraction: lightweight (target: 5-20 us) vs full induced+seams
    let cold_seeds: Vec<u32> = (0..400)
        .map(|_| (rng.next_u64() % sbm100k.num_nodes() as u64) as u32)
        .collect();
    let mut lens_light = lens.clone();
    let cold_light_stats = measure_samples(400, |i| {
        black_box(lens_light.open_cold_view_light(&sbm100k, &[cold_seeds[i]], Some(2), Some(128)));
    });
    let cold_stats = measure_samples(400, |i| {
        black_box(lens.open_cold_view(&sbm100k, &[cold_seeds[i]], Some(2), Some(128)));
    });
    // 1d. Compare active lane vs 7-8 warm lanes (zero-alloc bitset vs materialized)
    let mut fast_ov_buf: Vec<FastOverlap> = Vec::with_capacity(8);
    let cmp_fast_stats = measure_samples(2_000, |_| {
        lens.compare_active_fast(&mut fast_ov_buf);
        black_box(fast_ov_buf.len());
    });
    let cmp_mat_stats = measure_samples(500, |_| {
        black_box(lens.compare_active_against_all());
    });
    // 1e. Compare 64 structural summaries: AVX2+FMA SIMD vs Scalar
    let probe_sig = lens.active_lane().unwrap().sig_vec;
    let mut sk_buf: Vec<(u64, f32)> = Vec::with_capacity(64);
    let sk_simd_stats = measure_samples(5_000, |_| {
        lens.match_archived_sketches_fast(&probe_sig, 5, true, &mut sk_buf);
        black_box(sk_buf.len());
    });
    let sk_scalar_stats = measure_samples(5_000, |_| {
        lens.match_archived_sketches_fast(&probe_sig, 5, false, &mut sk_buf);
        black_box(sk_buf.len());
    });

    println!(
        "  warm switch (handle):        p50={:6.0} ns  p95={:6.0} ns  p99={:6.0} ns  cycles={:.0}",
        warm_handle_stats.p50_ns,
        warm_handle_stats.p95_ns,
        warm_handle_stats.p99_ns,
        warm_handle_stats.mean_cycles
    );
    println!(
        "  warm switch (seed lookup):   p50={:6.0} ns  p95={:6.0} ns  p99={:6.0} ns  cycles={:.0}",
        warm_seed_stats.p50_ns,
        warm_seed_stats.p95_ns,
        warm_seed_stats.p99_ns,
        warm_seed_stats.mean_cycles
    );
    println!(
        "  cold 128-node view (light):  p50={:6.2} us  p95={:6.2} us  p99={:6.2} us  cycles={:.0}",
        cold_light_stats.p50_ns / 1e3,
        cold_light_stats.p95_ns / 1e3,
        cold_light_stats.p99_ns / 1e3,
        cold_light_stats.mean_cycles
    );
    println!(
        "  cold 128-node view (full):   p50={:6.2} us  p95={:6.2} us  p99={:6.2} us  cycles={:.0}",
        cold_stats.p50_ns / 1e3,
        cold_stats.p95_ns / 1e3,
        cold_stats.p99_ns / 1e3,
        cold_stats.mean_cycles
    );
    println!(
        "  compare 8 contexts (bitset): p50={:6.2} us  p95={:6.2} us  p99={:6.2} us  cycles={:.0}",
        cmp_fast_stats.p50_ns / 1e3,
        cmp_fast_stats.p95_ns / 1e3,
        cmp_fast_stats.p99_ns / 1e3,
        cmp_fast_stats.mean_cycles
    );
    println!(
        "  compare 8 contexts (mat):    p50={:6.2} us  p95={:6.2} us  p99={:6.2} us",
        cmp_mat_stats.p50_ns / 1e3,
        cmp_mat_stats.p95_ns / 1e3,
        cmp_mat_stats.p99_ns / 1e3
    );
    println!(
        "  64 summaries (SIMD AVX2):    p50={:6.2} us  p95={:6.2} us  p99={:6.2} us  cycles={:.0}",
        sk_simd_stats.p50_ns / 1e3,
        sk_simd_stats.p95_ns / 1e3,
        sk_simd_stats.p99_ns / 1e3,
        sk_simd_stats.mean_cycles
    );
    println!(
        "  64 summaries (scalar):       p50={:6.2} us  p95={:6.2} us  p99={:6.2} us  cycles={:.0}\n",
        sk_scalar_stats.p50_ns / 1e3,
        sk_scalar_stats.p95_ns / 1e3,
        sk_scalar_stats.p99_ns / 1e3,
        sk_scalar_stats.mean_cycles
    );

    // ---------------------------------------------------------------------
    // 2. Local PageRank: Generation-Stamped ACL vs Active-Set PCG (alpha sweep)
    // ---------------------------------------------------------------------
    println!("--- [2] Local PageRank: ACL (gen-scratch) vs Active-Set PCG (arXiv:2609.12076 arm) ---");
    let mut ppr_scratch = PprScratch::with_capacity(sbm100k.num_nodes() as usize);
    for &(alpha, eps) in &[(0.15, 1e-4), (0.05, 1e-4), (0.01, 2e-4)] {
        let mut acl_edges = 0u64;
        let mut acl_f1 = 0.0f64;
        let mut acl_mass = 0.0f64;
        let acl_stats = measure_samples(30, |i| {
            let comm = (i as u32 * 17) % 1_000;
            let seed = comm * 100 + 5;
            let res = local_push_ppr_with_scratch(
                &sbm100k,
                &[seed],
                alpha,
                eps,
                Budget::steps(200_000),
                &mut ppr_scratch,
            );
            acl_edges = res.value.edge_visits;
            acl_mass = res.value.probability_mass + res.value.residual_mass;
            let hits = res
                .value
                .sweep_cluster
                .iter()
                .filter(|&&v| sbm100k.node_kind(v) == comm as u16)
                .count();
            acl_f1 = 2.0 * hits as f64 / (res.value.sweep_cluster.len() + 100) as f64;
            black_box(res.score);
        });

        let mut pcg_edges = 0u64;
        let mut pcg_f1 = 0.0f64;
        let mut pcg_mass = 0.0f64;
        let pcg_stats = measure_samples(10, |i| {
            let comm = (i as u32 * 17) % 1_000;
            let seed = comm * 100 + 5;
            let res = local_push_ppr_active_set(
                &sbm100k,
                &[seed],
                alpha,
                eps,
                Budget::steps(50_000),
                &mut ppr_scratch,
            )
            .expect("SBM is symmetric");
            pcg_edges = res.value.edge_visits;
            pcg_mass = res.value.probability_mass + res.value.residual_mass;
            let hits = res
                .value
                .sweep_cluster
                .iter()
                .filter(|&&v| sbm100k.node_kind(v) == comm as u16)
                .count();
            pcg_f1 = 2.0 * hits as f64 / (res.value.sweep_cluster.len() + 100) as f64;
            black_box(res.score);
        });

        println!(
            "  alpha={:.2} eps={:.0e} | ACL: p50={:6.1} us p99={:6.1} us edges={:<7} mass={:.6} F1={:.3} | ActiveSet-PCG: p50={:7.1} us edges={:<7} mass={:.6} F1={:.3}",
            alpha,
            eps,
            acl_stats.p50_ns / 1e3,
            acl_stats.p99_ns / 1e3,
            acl_edges,
            acl_mass,
            acl_f1,
            pcg_stats.p50_ns / 1e3,
            pcg_edges,
            pcg_mass,
            pcg_f1
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 3. Dense-Pull CSR SIMD PageRank vs Scalar across 1k, 10k, 100k, 1M + Skewed Hubs
    // ---------------------------------------------------------------------
    println!("--- [3] Dense-Pull CSR PageRank (Numerical Kernel, Target >= 100M edges/s) ---");
    for &(label, n, deg, ticks, skewed) in &[
        ("1k-uniform", 1_000u32, 10u32, 50u64, false),
        ("10k-uniform", 10_000, 10, 50, false),
        ("100k-uniform", 100_000, 10, 40, false),
        ("100k-skew-hub", 100_000, 10, 40, true),
        ("1M-uniform", 1_000_000, 10, 10, false),
    ] {
        let t_g = Instant::now();
        let g = if skewed {
            WeightedCsr::synth_skewed_hubs(n, deg, 16, 2501)
        } else {
            WeightedCsr::synth_directed(n, deg, 16, 2501)
        };
        let g_ms = t_g.elapsed().as_secs_f64() * 1e3;

        let trials = if n >= 1_000_000 { 5usize } else { 11usize };
        let e_per_run = (g.num_edges() as u64) * ticks;
        let mut pr_scalar = DensePullPageRank::new(&g, 0.85);
        let st_s = measure_samples(trials, |_| {
            pr_scalar = DensePullPageRank::new(&g, 0.85);
            black_box(pr_scalar.run_scalar(&g, ticks));
        });
        let mut pr_p2 = DensePullPageRank::new(&g, 0.85);
        let st_p2 = measure_samples(trials, |_| {
            pr_p2 = DensePullPageRank::new(&g, 0.85);
            black_box(pr_p2.run_parallel_simd(&g, ticks, 2));
        });

        let max_diff = pr_scalar
            .ranks()
            .iter()
            .zip(pr_p2.ranks())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!(
            "  {:<14} N={:<7} E={:<8} trials={:<2} build={:6.1}ms | scalar(p50={:5.1}M p95={:5.1}M/s) | simd-2w(p50={:5.1}M p95={:5.1}M/s) | max_diff={:.1e} ram={:.1}MB",
            label,
            n,
            g.num_edges(),
            trials,
            g_ms,
            e_per_run as f64 / (st_s.p50_ns.max(1.0) * 1e-9) / 1e6,
            e_per_run as f64 / (st_s.p95_ns.max(1.0) * 1e-9) / 1e6,
            e_per_run as f64 / (st_p2.p50_ns.max(1.0) * 1e-9) / 1e6,
            e_per_run as f64 / (st_p2.p95_ns.max(1.0) * 1e-9) / 1e6,
            max_diff,
            g.bytes_footprint() as f64 / (1024.0 * 1024.0)
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 4. Ligra Adaptive Direction-Switching BFS vs Push-Only vs Pull-Only
    // ---------------------------------------------------------------------
    println!("--- [4] Adaptive Frontier BFS (Push vs Pull vs Direction-Switching, 100k-node skewed) ---");
    let g_skew = WeightedCsr::synth_skewed_hubs(100_000, 10, 8, 909);
    let mut r_push = bfs_push_only(&g_skew, 0);
    let st_push = measure_samples(15, |_| { r_push = black_box(bfs_push_only(&g_skew, 0)); });
    let mut r_pull = bfs_pull_only(&g_skew, 0);
    let st_pull = measure_samples(15, |_| { r_pull = black_box(bfs_pull_only(&g_skew, 0)); });
    let mut r_adap = bfs_adaptive(&g_skew, 0);
    let st_adap = measure_samples(15, |_| { r_adap = black_box(bfs_adaptive(&g_skew, 0)); });
    assert_eq!(r_push.dist, r_pull.dist);
    assert_eq!(r_push.dist, r_adap.dist);
    println!(
        "  15-trial p50(p95): push={:.2}({:.2})ms [{} chk] | pull={:.2}({:.2})ms [{} chk] | adaptive={:.2}({:.2})ms [{} chk, push={} pull={}]",
        st_push.p50_ns / 1e6, st_push.p95_ns / 1e6, r_push.edge_checks,
        st_pull.p50_ns / 1e6, st_pull.p95_ns / 1e6, r_pull.edge_checks,
        st_adap.p50_ns / 1e6, st_adap.p95_ns / 1e6, r_adap.edge_checks, r_adap.push_levels, r_adap.pull_levels
    );
    println!();

    // ---------------------------------------------------------------------
    // 5. Block-Level Incremental Commitment Crossover (SHA-256 vs BLAKE3, N=100,000)
    // ---------------------------------------------------------------------
    println!("--- [5] Block Commitment Crossover (N=100,000 states, block_size=64: SHA-256 vs BLAKE3) ---");
    let mut states: Vec<u64> = (0..100_000u64).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let st_fs = measure_samples(25, |_| { black_box(full_state_hash(&states, HashAlg::Sha256)); });
    let st_fb = measure_samples(25, |_| { black_box(full_state_hash(&states, HashAlg::Blake3)); });
    let full_sha_us = st_fs.p50_ns / 1e3;
    let full_b3_us = st_fb.p50_ns / 1e3;
    println!(
        "  full-state linear hash (25-trial p50/p95): SHA-256={:.1}/{:.1} us | BLAKE3={:.1}/{:.1} us ({:.2}x faster)",
        full_sha_us, st_fs.p95_ns / 1e3,
        full_b3_us, st_fb.p95_ns / 1e3,
        full_sha_us / full_b3_us.max(0.01)
    );

    let mut cm_sha = BlockCommitment::build_full(&states, 64, HashAlg::Sha256);
    let mut cm_b3 = BlockCommitment::build_full(&states, 64, HashAlg::Blake3);
    for &dirty_cnt in &[1usize, 10, 100, 1_000, 10_000, 50_000] {
        let step = (100_000 / dirty_cnt).max(1);
        let dirty: Vec<usize> = (0..dirty_cnt).map(|k| (k * step) % 100_000).collect();
        let mut st_sha_rep = Default::default();
        let m_sha = measure_samples(25, |_| {
            for &idx in &dirty { states[idx] = states[idx].wrapping_add(1); }
            st_sha_rep = cm_sha.update_dirty_indices(&states, &dirty);
        });
        let mut st_b3_rep = Default::default();
        let m_b3 = measure_samples(25, |_| {
            for &idx in &dirty { states[idx] = states[idx].wrapping_add(1); }
            st_b3_rep = cm_b3.update_dirty_indices(&states, &dirty);
        });
        let us_sha = m_sha.p50_ns / 1e3;
        let us_b3 = m_b3.p50_ns / 1e3;

        println!(
            "  dirty={:<6} ({:5.2}%): SHA256 p50={:7.1}us p95={:7.1}us ({:4} blk) | BLAKE3 p50={:7.1}us p95={:7.1}us ({:4} h) | vs full-B3={:.2}x",
            dirty_cnt,
            100.0 * dirty_cnt as f64 / 100_000.0,
            us_sha, m_sha.p95_ns / 1e3, st_sha_rep.dirty_blocks,
            us_b3, m_b3.p95_ns / 1e3, st_b3_rep.hashes_computed,
            full_b3_us / us_b3.max(0.05)
        );
    }
    println!();

    // ---------------------------------------------------------------------
    // 6. Recovered Adaptive Feature Encoder (RFC §4) + Quantization Trade-Off
    // ---------------------------------------------------------------------
    println!("--- [6] Adaptive Feature Encoder (RFC §4): Exact vs Float32 vs Int8 vs 1-bit Binary ---");
    let enc = AdaptiveEncoder {
        min_dim: 16,
        max_dim: 256,
        registry_size: 4096,
        seed: 2026,
    };
    let mut docs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(200);
    for d in 0..200u32 {
        let base_topic = (d % 20) * 16;
        let mut feats = Vec::with_capacity(12);
        for k in 0..8u32 {
            feats.push((base_topic + k, 1.0 + (k as f32) * 0.2));
        }
        for _ in 0..4 {
            feats.push(((rng.next_u64() % 512) as u32, 0.5));
        }
        docs.push(feats);
    }
    // Exact top-10 oracle for query doc 0.
    let mut exact_scores: Vec<(usize, f32)> = (1..docs.len())
        .map(|i| (i, AdaptiveEncoder::exact_sparse_cosine(&docs[0], &docs[i])))
        .collect();
    exact_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let oracle_top10: Vec<usize> = exact_scores.iter().take(10).map(|&(i, _)| i).collect();

    for &dim in &[32usize, 64, 128, 256] {
        let mut vecs = Vec::new();
        let m_enc = measure_samples(25, |_| {
            vecs = black_box(docs.iter().map(|d| enc.encode_fixed(d, dim)).collect());
        });
        let enc_ns = m_enc.p50_ns / docs.len() as f64;
        let i8s: Vec<_> = vecs.iter().map(AdaptiveEncoder::quantize_int8).collect();
        let bins: Vec<_> = vecs.iter().map(AdaptiveEncoder::quantize_binary).collect();

        let recall_of = |mut scores: Vec<(usize, f32)>| -> f64 {
            scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let hits = scores
                .iter()
                .take(10)
                .filter(|&&(i, _)| oracle_top10.contains(&i))
                .count();
            hits as f64 / 10.0
        };
        let r_f32 = recall_of(
            (1..vecs.len())
                .map(|i| (i, AdaptiveEncoder::cosine(&vecs[0], &vecs[i])))
                .collect(),
        );
        let r_i8 = recall_of(
            (1..i8s.len())
                .map(|i| (i, AdaptiveEncoder::cosine_int8(&i8s[0], &i8s[i])))
                .collect(),
        );
        let r_bin = recall_of(
            (1..bins.len())
                .map(|i| (i, AdaptiveEncoder::binary_similarity(&bins[0], &bins[i])))
                .collect(),
        );
        println!(
            "  dim={:<3} | encode={:5.0} ns/doc | recall@10: f32={:.2} ({}B)  int8={:.2} ({}B)  1-bit={:.2} ({}B)",
            dim,
            enc_ns,
            r_f32,
            dim * 4,
            r_i8,
            dim,
            r_bin,
            dim.div_ceil(8)
        );
    }

    // ---------------------------------------------------------------------
    // 7. Resumable TspSession + Zero-BTreeMap ALT A* Verification
    // ---------------------------------------------------------------------
    let pts = WeightedCsr::synth_metric_points(400, 12, 999);
    let mut tsp = TspSession::new(&pts, 0);
    let s0 = tsp.snapshot();
    tsp.advance(Budget::steps(50_000));
    let s1 = tsp.snapshot();
    tsp.advance(Budget::steps(5_000_000));
    let s2 = tsp.snapshot();
    println!(
        "\n--- [7] Resumable Sessions & Generation-Stamped ALT A* ---\n  TspSession (N=400): init_steps={} (greedy={:.1}) -> +50k refine={:.1} -> converged={:.1} (total_work={})",
        s0.work.init_steps,
        s0.value.greedy_cost,
        s1.value.final_cost,
        s2.value.final_cost,
        s2.work.total_steps()
    );

    let g10k = WeightedCsr::synth_directed(10_000, 8, 16, 555);
    let lm = LandmarkIndex::build(&g10k, 16, 555);
    let mut astar_scratch = AstarScratch::with_capacity(10_000);
    let astar_stats = measure_samples(200, |i| {
        let dst = ((i as u32 * 97 + 13) % 10_000).max(1);
        let r = anytime_landmark_astar_with_scratch(
            &g10k,
            &lm,
            0,
            dst,
            1.0,
            Budget::steps(50_000),
            &mut astar_scratch,
        );
        black_box(r.value.cost);
    });
    println!(
        "  ALT A* (10k nodes, gen-scratch, exact w=1.0): p50={:.1} us  p95={:.1} us  p99={:.1} us",
        astar_stats.p50_ns / 1e3,
        astar_stats.p95_ns / 1e3,
        astar_stats.p99_ns / 1e3
    );
}
