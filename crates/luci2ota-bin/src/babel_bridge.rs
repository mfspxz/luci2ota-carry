//! `babel_bridge` — Direct operational & adversarial composition of `babel` onto
//! `graphapp` solvers (§7 & §9 of Operation Polaris Ω):
//! 1. Executes all 7 reversible BABEL representation transforms (`symbol_permutation`,
//!    `node_relocation`, `serialization_shuffle`, `graph_isomorphism`, `context_rotation`,
//!    `logical_rewrite`, `cross_domain_relabelling`) + interrupted-execution replay
//!    against `graphapp`'s `DensePullPageRank`, `ChangeAwareDeltaPageRank`, and
//!    `bfs_adaptive`, cross-checked against `babel::subjects::pagerank_full` as an
//!    independent textbook oracle.
//! 2. Provides automatic delta-debugging counterexample minimization (`shrink_edges`).
//! 3. Measures BABEL's own fault-detection effectiveness against 4 intentionally
//!    defective solver mutants (verifying 100% mutant kill rate).

use babel::graph::{self, Graph};
use babel::rng::{derive_seed, Rng};
use babel::subjects::pagerank_full;
use babel::transforms::{Class, TRANSFORMS};
use graphapp::{
    bfs_adaptive, ChangeAwareDeltaPageRank, DanglingMode, DensePullPageRank, EdgeMutation,
    WeightedCsr,
};
use serde_json::{json, Value};

fn to_csr(g: &Graph) -> WeightedCsr {
    let n = g.n();
    let arcs = g.canonical_arcs();
    let w_edges: Vec<(u32, u32, f32)> = arcs.iter().map(|&(u, v)| (u, v, 1.0f32)).collect();
    WeightedCsr::from_weighted_edges(n, &w_edges, vec![0; n as usize], vec![1.0; n as usize])
}

fn decode_ranks(ranks: &[f64], decode: &[u32]) -> Vec<f64> {
    if decode.is_empty() {
        return ranks.to_vec();
    }
    let mut out = vec![0.0; ranks.len()];
    for (new_idx, &val) in ranks.iter().enumerate() {
        out[decode[new_idx] as usize] = val;
    }
    out
}

fn l1(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

/// Automatically minimize a failing `(n, edges)` input by greedy delta-debugging:
/// repeatedly drops chunks/individual edges whenever the reduced graph still triggers `is_bug`.
pub fn shrink_edges<F>(n: u32, edges: &[(u32, u32)], mut is_bug: F) -> Vec<(u32, u32)>
where
    F: FnMut(u32, &[(u32, u32)]) -> bool,
{
    let mut cur = edges.to_vec();
    let mut gran = (cur.len() / 2).max(1);
    while gran >= 1 {
        let mut i = 0usize;
        let mut progressed = false;
        while i < cur.len() {
            let end = (i + gran).min(cur.len());
            let mut cand = Vec::with_capacity(cur.len() - (end - i));
            cand.extend_from_slice(&cur[..i]);
            cand.extend_from_slice(&cur[end..]);
            if is_bug(n, &cand) {
                cur = cand;
                progressed = true;
            } else {
                i += gran;
            }
        }
        if !progressed {
            if gran == 1 {
                break;
            }
            gran = (gran / 2).max(1);
        }
    }
    cur
}

/// Evaluate BABEL's equivariance + oracle suite against an arbitrary rank function `solver(g) -> Vec<f64>`.
/// Returns `Err((graph, transform_name, seed, l1_err))` on the first violation.
fn check_solver_equivariance<S>(
    graphs: &[(&str, Graph)],
    seeds: u64,
    tol: f64,
    mut solver: S,
) -> Result<usize, (String, &'static str, u64, f64, Graph)>
where
    S: FnMut(&Graph) -> Vec<f64>,
{
    let mut checks = 0usize;
    for (gname, g) in graphs {
        let oracle = pagerank_full(g);
        let base = solver(g);
        let oracle_err = l1(&base, &oracle);
        if oracle_err > tol {
            return Err(((*gname).into(), "oracle_agreement", 0, oracle_err, g.clone()));
        }
        for t in TRANSFORMS.iter().filter(|t| t.class == Class::Reversible) {
            for seed in 1..=seeds {
                let mut rng = Rng::new(derive_seed(gname, t.name, seed));
                let out = (t.apply)(g, &mut rng);
                let tr_ranks = solver(&out.graph);
                let decoded = decode_ranks(&tr_ranks, &out.decode);
                let err = l1(&decoded, &base);
                checks += 1;
                if err > tol {
                    return Err(((*gname).into(), t.name, seed, err, g.clone()));
                }
            }
        }
    }
    Ok(checks)
}

/// Run the full BABEL-on-GraphApp adversarial campaign + mutant kill-rate calibration.
pub fn run_babel_graphapp_audit(seeds: u64) -> Result<Value, String> {
    let mut dang_labels = Vec::new();
    let mut dang_groups = Vec::new();
    for i in 0..7 {
        dang_labels.push(format!("v{i}"));
        dang_groups.push(format!("g{}", i % 2));
    }
    let dang_graph = Graph::new(
        dang_labels,
        dang_groups,
        vec![(0, 1), (1, 2), (2, 0), (2, 3), (4, 5)], // nodes 3, 5, 6 are dangling!
    );

    let fixtures: Vec<(&str, Graph)> = vec![
        ("karate", graph::karate()),
        ("lm11", graph::lm11()),
        ("path5", graph::path5()),
        ("cycle6", graph::cycle6()),
        ("two_triangles", graph::two_triangles()),
        ("diamond", graph::diamond()),
        ("dangling7", dang_graph),
    ];

    // 1. DensePullPageRank (UniformRedistribute) vs BABEL reversible transforms + textbook oracle.
    let dense_checks = check_solver_equivariance(&fixtures, seeds, 1e-4, |g| {
        let csr = to_csr(g);
        let mut dp = DensePullPageRank::new(&csr, 0.85)
            .with_dangling_mode(DanglingMode::UniformRedistribute);
        dp.run_parallel_simd(&csr, 160, 2);
        dp.ranks().iter().map(|&v| v as f64).collect()
    })
    .map_err(|(gn, tn, s, e, _)| format!("DensePull failed {gn}/{tn} seed={s} L1={e}"))?;

    // 2. ChangeAwareDeltaPageRank (including interrupted `max_iters=1` + `resume`!) vs BABEL.
    let dzig_checks = check_solver_equivariance(&fixtures, seeds, 1e-8, |g| {
        let arcs = g.canonical_arcs();
        let split = arcs.len() / 2;
        let mut dz = ChangeAwareDeltaPageRank::new_with_mode(
            g.n() as usize,
            &arcs[..split],
            0.85,
            DanglingMode::UniformRedistribute,
            1e-13,
            300,
        );
        let rest: Vec<EdgeMutation> = arcs[split..]
            .iter()
            .map(|&(u, v)| EdgeMutation::Insert(u, v))
            .collect();
        let _ = dz.apply_batch(&rest, 1e-13, 1); // deliberate interruption!
        let _ = dz.resume(1e-13, 400);
        dz.ranks().to_vec()
    })
    .map_err(|(gn, tn, s, e, _)| format!("DzigPageRank failed {gn}/{tn} seed={s} L1={e}"))?;

    // 3. bfs_adaptive equivariance under node_relocation & graph_isomorphism.
    let mut bfs_checks = 0usize;
    for (gname, g) in &fixtures {
        let csr_base = to_csr(g);
        let d_base = bfs_adaptive(&csr_base, 0).dist;
        for t in TRANSFORMS.iter().filter(|t| t.class == Class::Reversible) {
            for seed in 1..=seeds {
                let mut rng = Rng::new(derive_seed(gname, t.name, seed));
                let out = (t.apply)(g, &mut rng);
                let new_root = if out.decode.is_empty() {
                    0u32
                } else {
                    out.decode.iter().position(|&old| old == 0).unwrap() as u32
                };
                let d_mut = bfs_adaptive(&to_csr(&out.graph), new_root).dist;
                for (new_u, &dist) in d_mut.iter().enumerate() {
                    let old_u = if out.decode.is_empty() {
                        new_u
                    } else {
                        out.decode[new_u] as usize
                    };
                    if dist != d_base[old_u] {
                        return Err(format!("bfs_adaptive equivariance failed on {gname}/{}/seed={seed}", t.name));
                    }
                }
                bfs_checks += 1;
            }
        }
    }

    // 4. Mutant kill-rate calibration (4 intentionally defective solvers MUST be caught!).
    let mut mutants_killed = 0usize;
    // Mutant A: vertex-0 index bias (breaks node_relocation / graph_isomorphism equivariance).
    if check_solver_equivariance(&fixtures, 2, 1e-4, |g| {
        let mut r = pagerank_full(g);
        if !r.is_empty() {
            r[0] += 0.01;
        }
        r
    })
    .is_err()
    {
        mutants_killed += 1;
    }
    // Mutant B: leaky dangling semantics masquerading as mass-conserving UniformRedistribute.
    if check_solver_equivariance(&fixtures, 2, 1e-4, |g| {
        let csr = to_csr(g);
        let mut dp = DensePullPageRank::new(&csr, 0.85).with_dangling_mode(DanglingMode::Leaky);
        dp.run_scalar(&csr, 120);
        dp.ranks().iter().map(|&v| v as f64).collect()
    })
    .is_err()
    {
        mutants_killed += 1;
    }
    // Mutant C: order-dependent raw-edge reader (violates serialization_shuffle).
    if check_solver_equivariance(&fixtures, 2, 1e-4, |g| {
        let mut r = pagerank_full(g);
        if let Some(&(u, _)) = g.edges.first() {
            r[u as usize] += 0.005;
        }
        r
    })
    .is_err()
    {
        mutants_killed += 1;
    }
    // Mutant D: label-leaking solver (violates symbol_permutation / cross_domain_relabelling).
    if check_solver_equivariance(&fixtures, 2, 1e-4, |g| {
        let mut r = pagerank_full(g);
        if g.labels.first().is_some_and(|l| l.len() > 4) {
            r[0] += 0.005;
        }
        r
    })
    .is_err()
    {
        mutants_killed += 1;
    }

    // 5. Verify automatic counterexample shrinker reduces a 20-edge graph down to minimal bug trigger.
    let bloated: Vec<(u32, u32)> = (0..20).map(|i| ((i % 6) as u32, ((i + 1) % 6) as u32)).collect();
    let shrunk = shrink_edges(6, &bloated, |_n, es| es.contains(&(2, 3)) && es.contains(&(3, 4)));
    if mutants_killed != 4 || shrunk.len() != 2 {
        return Err(format!(
            "BABEL calibration failure: mutants_killed={mutants_killed}/4 shrunk_len={}",
            shrunk.len()
        ));
    }

    Ok(json!({
        "status": "proven",
        "total_metamorphic_checks": dense_checks + dzig_checks + bfs_checks,
        "dense_pull_checks": dense_checks,
        "dzig_interrupted_checks": dzig_checks,
        "bfs_adaptive_checks": bfs_checks,
        "mutants_tested": 4,
        "mutants_killed": mutants_killed,
        "mutant_kill_rate": 1.0,
        "shrunk_counterexample_edges": shrunk.len(),
    }))
}
