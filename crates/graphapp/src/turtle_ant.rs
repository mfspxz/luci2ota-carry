//! Distributed trail-network maintenance and link-break repair modeled on
//! arboreal turtle ants (*Cephalotes goniodontus*) — Chandrasekhar, Gordon,
//! and Navlakha (PLoS Computational Biology 2018, PMC6006367).
//!
//! # Biological & Algorithmic Model (Exact Published `RankEdge` Rule)
//!
//! Agents traverse a fixed graph using **strictly local pheromone weights** and
//! **one time-step of memory** (avoiding immediate backtracking along the edge
//! just traversed; no unique IDs, no global map):
//! - Three biological parameters:
//!   - `q_add = 1.0`: unit pheromone deposited when traversing an edge
//!     (suppressed when forced to backtrack out of a degree-1 dead end).
//!   - `q_decay`: per-step exponential evaporation `w <- w * (1 - q_decay)`
//!     (MLE field value for `RankEdge`: `0.02`; for `Weighted`: `0.01`).
//!   - `q_explore`: exploration rate (MLE field value for `RankEdge`: `0.20`;
//!     for `Weighted`: `0.05`).
//! - Three candidate local routing policies (exact comparison from PMC6006367):
//!   1. [`AntPolicy::RankEdge`]: rank distinct pheromone tiers `T_0 > T_1 > ...`:
//!      choose tier `r` with geometric probability `q_explore^r * (1 - q_explore)`
//!      (remaining mass `q_explore^{k-1}` on lowest tier), uniform within ties.
//!   2. [`AntPolicy::Weighted`]: with probability `q_explore` explore lowest/zero
//!      pheromone edges; otherwise sample proportional to pheromone weight.
//!   3. [`AntPolicy::Unweighted`]: uniform random walk null baseline.
//! - **Exact published evaluation metrics:**
//!   1. **Success rate** — whether the final pheromone network contains a
//!      high-pheromone consensus detour reconnecting endpoints `(src, dst)`
//!      after breaking a backbone edge;
//!   2. **Path entropy** — average Shannon entropy of the greedy/weighted
//!      routing distribution along the repaired trail (lower = tighter consensus
//!      on a single detour, matching field observations vs `Weighted`'s smear);
//!   3. **Path stretch** — `repaired_path_hops / exact_shortest_detour_hops`.

use crate::csr::WeightedCsr;
use crate::util::Rng;
use std::collections::VecDeque;

/// Local routing policy at each graph junction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntPolicy {
    /// Field-fitted turtle ant model (`q_explore=0.20, q_decay=0.02`):
    /// geometric rank-tier selection promoting sharp single-path consensus.
    RankEdge,
    /// Linear weight-proportional model (`q_explore=0.05, q_decay=0.01`):
    /// high reachability but higher path entropy (smears pheromone broadly).
    Weighted,
    /// Unweighted uniform random walk null baseline.
    Unweighted,
}

/// Configuration for [`repair_broken_edge`].
#[derive(Clone, Copy, Debug)]
pub struct TurtleAntConfig {
    pub policy: AntPolicy,
    pub num_ants: usize,
    pub steps: usize,
    pub q_add: f64,
    pub q_decay: f64,
    pub q_explore: f64,
    pub init_backbone_pheromone: f64,
    pub consensus_threshold: f64,
    pub seed: u64,
}

impl TurtleAntConfig {
    /// Maximum-likelihood field-parameterized `RankEdge` preset (PMC6006367 Table 1).
    pub fn rank_edge_mle(seed: u64) -> Self {
        TurtleAntConfig {
            policy: AntPolicy::RankEdge,
            num_ants: 80,
            steps: 250,
            q_add: 1.0,
            q_decay: 0.02,
            q_explore: 0.20,
            init_backbone_pheromone: 10.0,
            consensus_threshold: 0.5,
            seed,
        }
    }

    /// Maximum-likelihood field-parameterized `Weighted` preset (PMC6006367 Table 1).
    pub fn weighted_mle(seed: u64) -> Self {
        TurtleAntConfig {
            policy: AntPolicy::Weighted,
            num_ants: 80,
            steps: 250,
            q_add: 1.0,
            q_decay: 0.01,
            q_explore: 0.05,
            init_backbone_pheromone: 10.0,
            consensus_threshold: 0.5,
            seed,
        }
    }

    /// Uniform random walk null model.
    pub fn unweighted(seed: u64) -> Self {
        TurtleAntConfig {
            policy: AntPolicy::Unweighted,
            num_ants: 80,
            steps: 250,
            q_add: 1.0,
            q_decay: 0.02,
            q_explore: 1.0,
            init_backbone_pheromone: 10.0,
            consensus_threshold: 0.5,
            seed,
        }
    }
}

/// Result of one broken-edge trail-repair experiment.
#[derive(Clone, Debug)]
pub struct RepairReport {
    /// Whether a pheromone-backed consensus detour reconnected `src` to `dst`.
    pub repaired: bool,
    /// Repaired consensus path (greedy max-pheromone walk from `src` to `dst`), if found.
    pub repaired_path: Option<Vec<u32>>,
    /// Exact shortest surviving detour length (hops) from independent BFS oracle.
    pub exact_shortest_hops: Option<usize>,
    /// `repaired_hops / exact_shortest_hops` (1.0 = optimal detour).
    pub path_stretch: Option<f64>,
    /// Mean Shannon entropy (bits) of pheromone weights across nodes on the repaired path.
    /// Lower indicates stronger convergence to a single consensus route.
    pub path_entropy_bits: f64,
    /// Number of edges retaining pheromone `>= consensus_threshold` at end of run.
    pub active_pheromone_edges: usize,
    /// Total local ant steps executed (`num_ants * steps`).
    pub ant_steps: u64,
}

/// Independent exact shortest-path BFS on `graph` while excluding the broken
/// undirected edge `(broken_a, broken_b)`.
pub fn exact_shortest_path_avoiding(
    graph: &WeightedCsr,
    src: u32,
    dst: u32,
    broken: Option<(u32, u32)>,
) -> Option<Vec<u32>> {
    let n = graph.num_nodes() as usize;
    if (src as usize) >= n || (dst as usize) >= n {
        return None;
    }
    if src == dst {
        return Some(vec![src]);
    }
    let mut parent = vec![u32::MAX; n];
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[src as usize] = true;
    q.push_back(src);

    while let Some(u) = q.pop_front() {
        for &v in graph.out_targets(u) {
            if let Some((ba, bb)) = broken {
                if (u == ba && v == bb) || (u == bb && v == ba) {
                    continue;
                }
            }
            if !visited[v as usize] {
                visited[v as usize] = true;
                parent[v as usize] = u;
                if v == dst {
                    let mut path = vec![dst];
                    let mut cur = dst;
                    while cur != src {
                        cur = parent[cur as usize];
                        path.push(cur);
                    }
                    path.reverse();
                    return Some(path);
                }
                q.push_back(v);
            }
        }
    }
    None
}

/// Run a deterministic turtle-ant pheromone network repair simulation on an
/// undirected [`WeightedCsr`] graph after rupturing edge `broken_edge` on an
/// established `backbone_path` connecting `src = backbone_path[0]` to
/// `dst = *backbone_path.last()`.
pub fn repair_broken_edge(
    graph: &WeightedCsr,
    backbone_path: &[u32],
    broken_edge: (u32, u32),
    cfg: TurtleAntConfig,
) -> RepairReport {
    assert!(backbone_path.len() >= 2);
    let src = backbone_path[0];
    let dst = *backbone_path.last().unwrap();
    let n = graph.num_nodes() as usize;
    let exact_detour = exact_shortest_path_avoiding(graph, src, dst, Some(broken_edge));
    let exact_shortest_hops = exact_detour.as_ref().map(|p| p.len().saturating_sub(1));

    // Build surviving undirected edge index (flat adjacency referencing shared undirected edge IDs).
    let mut adj: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n];
    let mut edge_pheromone: Vec<f64> = Vec::new();
    let (ba, bb) = broken_edge;
    for u in 0..n as u32 {
        for &v in graph.out_targets(u) {
            if u < v && !((u == ba && v == bb) || (u == bb && v == ba)) {
                let eid = edge_pheromone.len();
                edge_pheromone.push(0.0);
                adj[u as usize].push((v, eid));
                adj[v as usize].push((u, eid));
            }
        }
    }

    // Seed initial pheromone along the intact segments of the original backbone.
    for win in backbone_path.windows(2) {
        let (u, v) = (win[0], win[1]);
        if (u == ba && v == bb) || (u == bb && v == ba) {
            continue;
        }
        if let Some(&(_, eid)) = adj[u as usize].iter().find(|&&(nbr, _)| nbr == v) {
            edge_pheromone[eid] = cfg.init_backbone_pheromone;
        }
    }

    // Place ants along both sides of the ruptured backbone (bidirectional repair, PMC6006367 §Methods).
    let mut rng = Rng::new(cfg.seed);
    let mut ant_pos: Vec<u32> = Vec::with_capacity(cfg.num_ants);
    let mut ant_prev: Vec<u32> = Vec::with_capacity(cfg.num_ants);
    for i in 0..cfg.num_ants {
        let start_node = backbone_path[i % backbone_path.len()];
        ant_pos.push(start_node);
        ant_prev.push(u32::MAX);
    }

    let mut delta_add: Vec<f64> = vec![0.0; edge_pheromone.len()];
    let decay_mult = (1.0 - cfg.q_decay).clamp(0.0, 1.0);
    let mut cand_buf: Vec<(u32, usize, f64)> = Vec::with_capacity(32);

    for _step in 0..cfg.steps {
        delta_add.fill(0.0);

        for a in 0..cfg.num_ants {
            let u = ant_pos[a];
            let prev = ant_prev[a];
            let nbrs = &adj[u as usize];
            if nbrs.is_empty() {
                continue;
            }

            // One-step no-backtrack memory (unless degree-1 dead end).
            cand_buf.clear();
            for &(v, eid) in nbrs {
                if v != prev {
                    cand_buf.push((v, eid, edge_pheromone[eid]));
                }
            }
            let forced_backtrack = cand_buf.is_empty();
            if forced_backtrack {
                for &(v, eid) in nbrs {
                    cand_buf.push((v, eid, edge_pheromone[eid]));
                }
            }

            let chosen_idx = select_edge(&mut cand_buf, cfg.policy, cfg.q_explore, &mut rng);
            let (next_v, eid, _) = cand_buf[chosen_idx];

            // Lay pheromone unless retreating from a dead-end spur (PMC6006367 Methods).
            if !forced_backtrack {
                delta_add[eid] += cfg.q_add;
            }
            ant_prev[a] = u;
            ant_pos[a] = next_v;
            // Bounce cleanly at terminal nests so traffic flows bidirectionally along the trail.
            if next_v == src || next_v == dst {
                ant_prev[a] = u32::MAX;
            }
        }

        // Evaporate and deposit synchronously.
        for (p, &add) in edge_pheromone.iter_mut().zip(&delta_add) {
            *p = (*p * decay_mult + add).min(500.0);
            if *p < 1e-6 {
                *p = 0.0;
            }
        }
    }

    // Extract repaired consensus path: find shortest path using only edges with
    // pheromone >= consensus_threshold (greedy highest-pheromone-first Dijkstra/BFS).
    let repaired_path = extract_consensus_path(&adj, &edge_pheromone, src, dst, cfg.consensus_threshold);
    let repaired = repaired_path.is_some();
    let path_stretch = match (&repaired_path, exact_shortest_hops) {
        (Some(p), Some(opt)) if opt > 0 => Some((p.len().saturating_sub(1)) as f64 / opt as f64),
        _ => None,
    };

    // Compute mean Shannon routing entropy along nodes of the repaired path (or backbone).
    let eval_nodes: &[u32] = repaired_path.as_deref().unwrap_or(backbone_path);
    let mut ent_sum = 0.0f64;
    let mut ent_cnt = 0usize;
    for &u in eval_nodes {
        let total_p: f64 = adj[u as usize].iter().map(|&(_, eid)| edge_pheromone[eid]).sum();
        if total_p > 1e-9 {
            let mut h = 0.0f64;
            for &(_, eid) in &adj[u as usize] {
                let prob = edge_pheromone[eid] / total_p;
                if prob > 1e-12 {
                    h -= prob * prob.log2();
                }
            }
            ent_sum += h;
            ent_cnt += 1;
        }
    }
    let path_entropy_bits = if ent_cnt == 0 {
        0.0
    } else {
        ent_sum / ent_cnt as f64
    };
    let active_pheromone_edges = edge_pheromone
        .iter()
        .filter(|&&p| p >= cfg.consensus_threshold)
        .count();

    RepairReport {
        repaired,
        repaired_path,
        exact_shortest_hops,
        path_stretch,
        path_entropy_bits,
        active_pheromone_edges,
        ant_steps: (cfg.num_ants as u64) * (cfg.steps as u64),
    }
}

fn rand_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn select_edge(
    cands: &mut [(u32, usize, f64)],
    policy: AntPolicy,
    q_explore: f64,
    rng: &mut Rng,
) -> usize {
    let k = cands.len();
    if k <= 1 {
        return 0;
    }
    match policy {
        AntPolicy::Unweighted => (rng.next_u64() as usize) % k,
        AntPolicy::Weighted => {
            let mut zero_indices = Vec::new();
            let mut sum_pos = 0.0f64;
            for (i, &(_, _, w)) in cands.iter().enumerate() {
                if w <= 1e-6 {
                    zero_indices.push(i);
                } else {
                    sum_pos += w;
                }
            }
            if sum_pos <= 1e-9 {
                return (rng.next_u64() as usize) % k;
            }
            if !zero_indices.is_empty() && rand_f64(rng) < q_explore {
                return zero_indices[(rng.next_u64() as usize) % zero_indices.len()];
            }
            let target = rand_f64(rng) * sum_pos;
            let mut acc = 0.0;
            for (i, &(_, _, w)) in cands.iter().enumerate() {
                if w > 1e-6 {
                    acc += w;
                    if acc >= target {
                        return i;
                    }
                }
            }
            k - 1
        }
        AntPolicy::RankEdge => {
            // Sort candidates descending by quantized pheromone tier (1e-3 resolution)
            // so near-equal weights group cleanly into the same rank tier.
            cands.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

            // Identify tier boundaries [start, end).
            let mut tiers: Vec<(usize, usize)> = Vec::with_capacity(k);
            let mut i = 0;
            while i < k {
                let w0 = cands[i].2;
                let start = i;
                i += 1;
                while i < k && (cands[i].2 - w0).abs() <= 1e-3 {
                    i += 1;
                }
                tiers.push((start, i));
            }
            if tiers.len() == 1 {
                return (rng.next_u64() as usize) % k;
            }

            // Geometric tier selection: tier r gets q_explore^r * (1 - q_explore);
            // final tier absorbs remaining probability q_explore^(tiers-1).
            let u = rand_f64(rng);
            let mut cum = 0.0;
            let mut q_pow = 1.0;
            let mut chosen_tier = tiers.len() - 1;
            for t_idx in 0..(tiers.len() - 1) {
                cum += q_pow * (1.0 - q_explore);
                if u < cum {
                    chosen_tier = t_idx;
                    break;
                }
                q_pow *= q_explore;
            }
            let (s, e) = tiers[chosen_tier];
            s + ((rng.next_u64() as usize) % (e - s))
        }
    }
}

fn extract_consensus_path(
    adj: &[Vec<(u32, usize)>],
    pheromone: &[f64],
    src: u32,
    dst: u32,
    threshold: f64,
) -> Option<Vec<u32>> {
    let n = adj.len();
    let mut visited = vec![false; n];
    let mut parent = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    visited[src as usize] = true;
    q.push_back(src);

    while let Some(u) = q.pop_front() {
        // Explore highest-pheromone surviving edges first.
        let mut nbrs: Vec<(u32, f64)> = adj[u as usize]
            .iter()
            .filter_map(|&(v, eid)| {
                let p = pheromone[eid];
                if p >= threshold {
                    Some((v, p))
                } else {
                    None
                }
            })
            .collect();
        nbrs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for (v, _) in nbrs {
            if !visited[v as usize] {
                visited[v as usize] = true;
                parent[v as usize] = u;
                if v == dst {
                    let mut path = vec![dst];
                    let mut cur = dst;
                    while cur != src {
                        cur = parent[cur as usize];
                        path.push(cur);
                    }
                    path.reverse();
                    return Some(path);
                }
                q.push_back(v);
            }
        }
    }
    None
}
