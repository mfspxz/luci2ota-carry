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
