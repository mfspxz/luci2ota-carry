//! Portable, deterministic anytime & truncated approximation algorithms.
//!
//! Every algorithm in this module:
//! - Uses zero external dependencies (`std` only) and deterministic `splitmix64`
//!   seeding (no OS randomness, no `HashMap` iteration order).
//! - Accepts an explicit [`Budget`] (`max_steps`) so callers can truncate
//!   computation cleanly at any cost ceiling ("hop off early") and still receive
//!   a valid incumbent solution plus honest `truncated` metadata.
//! - Emits a canonical SHA-256 `digest` inside [`AnytimeResult`] for replay
//!   verification.
//!
//! Included algorithms:
//! 1. [`anytime_tsp_2opt`] / [`anytime_tsp_multistart`] — Greedy Nearest-Neighbor
//!    + monotone bounded-budget 2-Opt local refinement.
//! 2. [`beam_search_paths`] — Deterministic bounded-width, bounded-depth beam
//!    search for weighted multi-hop path ranking.
//! 3. [`local_push_ppr`] — Andersen–Chung–Lang (ACL) sublinear local-push
//!    Personalized PageRank with exact mass conservation (`Σp + Σr == 1`) and
//!    minimum-conductance sweep cut.
//! 4. [`ucb1_rollout_rank`] — Deterministic UCB1 bandit allocator with explicit
//!    `[lcb, mean, ucb]` confidence bounds.
//! 5. [`LandmarkIndex`] + [`anytime_landmark_astar`] — ALT (A*, Landmarks,
//!    Triangle Inequality) distance oracle and weighted anytime A*.

use crate::csr::WeightedCsr;
use crate::sha256::sha256;
use crate::util::{splitmix64, Rng};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

/// Deterministic work budget controlling early truncation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub max_steps: u64,
}

impl Budget {
    pub const fn steps(max_steps: u64) -> Self {
        Budget { max_steps }
    }
}

/// Uniform envelope returned by every anytime algorithm.
#[derive(Clone, Debug)]
pub struct AnytimeResult<T> {
    pub value: T,
    /// Primary objective score (lower is better for TSP/A*/conductance;
    /// higher is better for Beam Search / UCB1).
    pub score: f64,
    /// Exact work units consumed (guaranteed `<= budget.max_steps`).
    pub steps_used: u64,
    /// `true` iff execution halted because `Budget` was exhausted before
    /// natural convergence.
    pub truncated: bool,
    /// Canonical SHA-256 digest of the deterministic output.
    pub digest: [u8; 32],
}

// =========================================================================
// 1. Anytime Greedy Nearest-Neighbor + Bounded 2-Opt TSP
// =========================================================================

/// Solution returned by [`anytime_tsp_2opt`] and [`anytime_tsp_multistart`].
#[derive(Clone, Debug)]
pub struct TspSolution {
    /// Permutation of `0..n` representing the Hamiltonian cycle.
    pub tour: Vec<usize>,
    /// Tour length right after the initial Greedy Nearest-Neighbor pass.
    pub greedy_cost: f64,
    /// Tour length after bounded 2-Opt refinement (`<= greedy_cost`).
    pub final_cost: f64,
    /// Number of improving 2-Opt swaps applied.
    pub swaps_applied: u64,
}

#[inline]
fn euclid(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// Compute closed Hamiltonian cycle length over 2D Euclidean coordinates.
pub fn tour_cost(coords: &[(f64, f64)], tour: &[usize]) -> f64 {
    let n = tour.len();
    if n <= 1 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += euclid(coords[tour[i]], coords[tour[(i + 1) % n]]);
    }
    sum
}

/// Phase 1 Greedy Nearest-Neighbor + Phase 2 bounded-budget 2-Opt refinement.
///
/// Always returns a valid tour over all `n` coordinates. Setting
/// `Budget::steps(0)` returns the pure Greedy Nearest-Neighbor tour with zero
/// 2-Opt steps; increasing `budget.max_steps` monotonically improves (or
/// preserves) `final_cost`.
pub fn anytime_tsp_2opt(
    coords: &[(f64, f64)],
    start: usize,
    budget: Budget,
) -> AnytimeResult<TspSolution> {
    let n = coords.len();
    if n == 0 {
        let digest = sha256(b"graphapp-tsp-empty");
        return AnytimeResult {
            value: TspSolution {
                tour: Vec::new(),
                greedy_cost: 0.0,
                final_cost: 0.0,
                swaps_applied: 0,
            },
            score: 0.0,
            steps_used: 0,
            truncated: false,
            digest,
        };
    }

    let start = start % n;
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut cur = start;
    visited[cur] = true;
    tour.push(cur);

    for _ in 1..n {
        let mut best_next = usize::MAX;
        let mut best_dist = f64::INFINITY;
        let p_cur = coords[cur];
        for cand in 0..n {
            if !visited[cand] {
                let d = euclid(p_cur, coords[cand]);
                if d < best_dist {
                    best_dist = d;
                    best_next = cand;
                }
            }
        }
        visited[best_next] = true;
        tour.push(best_next);
        cur = best_next;
    }

    let greedy_cost = tour_cost(coords, &tour);
    let mut steps_used = 0u64;
    let mut swaps_applied = 0u64;
    let mut truncated = false;

    if n >= 4 && budget.max_steps > 0 {
        'outer: loop {
            let mut improved = false;
            for i in 0..(n - 2) {
                let a = coords[tour[i]];
                let b = coords[tour[i + 1]];
                let ab = euclid(a, b);
                let j_end = if i == 0 { n - 1 } else { n };
                for j in (i + 2)..j_end {
                    if steps_used >= budget.max_steps {
                        truncated = true;
                        break 'outer;
                    }
                    steps_used += 1;
                    let c = coords[tour[j]];
                    let d = coords[tour[(j + 1) % n]];
                    let cur_len = ab + euclid(c, d);
                    let new_len = euclid(a, c) + euclid(b, d);
                    if new_len + 1e-12 < cur_len {
                        tour[i + 1..=j].reverse();
                        swaps_applied += 1;
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    } else if n >= 4 {
        truncated = true;
    }

    let final_cost = tour_cost(coords, &tour);
    let digest = digest_tsp(&tour, final_cost);
    AnytimeResult {
        value: TspSolution {
            tour,
            greedy_cost,
            final_cost,
            swaps_applied,
        },
        score: final_cost,
        steps_used,
        truncated,
        digest,
    }
}

/// Multi-start anytime TSP: runs `starts` seeded Greedy+2-Opt restarts sharing
/// `budget.max_steps` evenly and returns the best tour found.
pub fn anytime_tsp_multistart(
    coords: &[(f64, f64)],
    starts: usize,
    seed: u64,
    budget: Budget,
) -> AnytimeResult<TspSolution> {
    let n = coords.len();
    if n == 0 {
        return anytime_tsp_2opt(coords, 0, budget);
    }
    let k = starts.max(1).min(n);
    let per_start = budget.max_steps / k as u64;
    let mut rem = budget.max_steps % k as u64;
    let mut rng = Rng::new(seed);

    let mut chosen_starts = Vec::with_capacity(k);
    for idx in 0..k {
        let mut s = if idx == 0 {
            0
        } else {
            (rng.next_u64() as usize) % n
        };
        while chosen_starts.contains(&s) {
            s = (s + 1) % n;
        }
        chosen_starts.push(s);
    }

    let mut best: Option<TspSolution> = None;
    let mut total_steps = 0u64;
    let mut any_truncated = false;

    for s in chosen_starts {
        let extra = if rem > 0 {
            rem -= 1;
            1
        } else {
            0
        };
        let res = anytime_tsp_2opt(coords, s, Budget::steps(per_start + extra));
        total_steps += res.steps_used;
        any_truncated |= res.truncated;
        if best
            .as_ref()
            .is_none_or(|b| res.value.final_cost < b.final_cost)
        {
            best = Some(res.value);
        }
    }

    let best = best.unwrap();
    let score = best.final_cost;
    let digest = digest_tsp(&best.tour, score);
    AnytimeResult {
        value: best,
        score,
        steps_used: total_steps,
        truncated: any_truncated,
        digest,
    }
}

fn digest_tsp(tour: &[usize], cost: f64) -> [u8; 32] {
    let mut buf = Vec::with_capacity(32 + tour.len() * 4);
    buf.extend_from_slice(b"graphapp-tsp-v1");
    buf.extend_from_slice(&cost.to_bits().to_le_bytes());
    for &v in tour {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    sha256(&buf)
}

// =========================================================================
// 2. Deterministic Truncated Beam Search for Multi-Hop Paths
// =========================================================================

/// Configuration for [`beam_search_paths`].
#[derive(Clone, Copy, Debug)]
pub struct BeamConfig {
    pub beam_width: usize,
    pub max_depth: u8,
    pub top_k: usize,
    /// Multiplicative discount per hop (`0 < length_penalty <= 1.0`).
    pub length_penalty: f64,
    pub budget: Budget,
}

impl Default for BeamConfig {
    fn default() -> Self {
        BeamConfig {
            beam_width: 32,
            max_depth: 4,
            top_k: 10,
            length_penalty: 0.92,
            budget: Budget::steps(10_000),
        }
    }
}

/// One ranked simple path returned by [`beam_search_paths`].
#[derive(Clone, Debug, PartialEq)]
pub struct RankedPath {
    pub nodes: Vec<u32>,
    pub total_weight: f64,
    pub score: f64,
}

/// Deterministic bounded-width beam search over `graph` starting from `seeds`.
///
/// `edge_scorer(graph, src, dst, edge_weight, depth)` returns the additive step
/// utility for traversing `(src -> dst)` at `depth` (1-indexed). Simple-path
/// constraint prevents cycles; ties break deterministically by canonical path
/// vertex sequence.
pub fn beam_search_paths<F>(
    graph: &WeightedCsr,
    seeds: &[u32],
    config: BeamConfig,
    mut edge_scorer: F,
) -> AnytimeResult<Vec<RankedPath>>
where
    F: FnMut(&WeightedCsr, u32, u32, f32, u8) -> f64,
{
    let n = graph.num_nodes();
    let width = config.beam_width.max(1);
    let top_k = config.top_k.max(1);

    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();

    let mut beam: Vec<RankedPath> = clean_seeds
        .into_iter()
        .map(|s| RankedPath {
            nodes: vec![s],
            total_weight: 0.0,
            score: 0.0,
        })
        .collect();

    let mut completed: Vec<RankedPath> = Vec::new();
    let mut steps_used = 0u64;
    let mut truncated = false;

    for depth in 1..=config.max_depth {
        if beam.is_empty() {
            break;
        }
        let discount = config.length_penalty.powi((depth - 1) as i32);
        let mut next_candidates: Vec<RankedPath> = Vec::new();

        'expand: for state in &beam {
            let u = *state.nodes.last().unwrap();
            let targets = graph.out_targets(u);
            let weights = graph.out_weights(u);
            for (&v, &w) in targets.iter().zip(weights.iter()) {
                if steps_used >= config.budget.max_steps {
                    truncated = true;
                    break 'expand;
                }
                steps_used += 1;
                if state.nodes.contains(&v) {
                    continue;
                }
                let step_util = edge_scorer(graph, u, v, w, depth);
                let mut nodes = Vec::with_capacity(state.nodes.len() + 1);
                nodes.extend_from_slice(&state.nodes);
                nodes.push(v);
                next_candidates.push(RankedPath {
                    nodes,
                    total_weight: state.total_weight + w as f64,
                    score: state.score + discount * step_util,
                });
            }
        }

        if next_candidates.is_empty() {
            break;
        }
        sort_paths_desc(&mut next_candidates);
        next_candidates.truncate(width);
        completed.extend(next_candidates.iter().cloned());
        beam = next_candidates;
        if truncated {
            break;
        }
    }

    sort_paths_desc(&mut completed);
    completed.truncate(top_k);

    let best_score = completed.first().map(|p| p.score).unwrap_or(0.0);
    let mut buf = Vec::with_capacity(32 + completed.len() * 24);
    buf.extend_from_slice(b"graphapp-beam-v1");
    for p in &completed {
        buf.extend_from_slice(&p.score.to_bits().to_le_bytes());
        buf.extend_from_slice(&(p.nodes.len() as u32).to_le_bytes());
        for &v in &p.nodes {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let digest = sha256(&buf);

    AnytimeResult {
        value: completed,
        score: best_score,
        steps_used,
        truncated,
        digest,
    }
}

fn sort_paths_desc(paths: &mut [RankedPath]) {
    paths.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.nodes.cmp(&b.nodes))
    });
}

// =========================================================================
// 3. Andersen–Chung–Lang (ACL) Sublinear Local Push PPR + Sweep Cut
// =========================================================================

/// Output of [`local_push_ppr`].
#[derive(Clone, Debug)]
pub struct LocalPprResult {
    /// Sparse Personalized PageRank vector `(node_id, p_score)` sorted
    /// descending by `p_score`.
    pub ranked_nodes: Vec<(u32, f64)>,
    /// Minimum-conductance prefix cluster found by degree-normalized sweep cut.
    pub sweep_cluster: Vec<u32>,
    /// Conductance `cut(S) / min(vol(S), vol(G) - vol(S))` of `sweep_cluster`.
    pub sweep_conductance: f64,
    /// Total mass banked in `p` (`Σ p[u]`).
    pub probability_mass: f64,
    /// Total unpushed residual mass (`Σ r[u]`). Invariant: `p + r == 1.0`.
    pub residual_mass: f64,
    /// Distinct vertices touched (sublinear in `N`).
    pub touched_nodes: usize,
}

/// Sublinear Andersen–Chung–Lang local push Personalized PageRank around `seeds`,
/// followed by a minimum-conductance sweep cut.
///
/// Work depends only on `O(1 / (alpha * epsilon))` (or `budget.max_steps`),
/// **independent of total graph size `N`**. Probability mass conservation
/// `probability_mass + residual_mass == 1.0` holds at every step, even on
/// truncated runs and graphs with dangling vertices.
pub fn local_push_ppr(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    epsilon: f64,
    budget: Budget,
) -> AnytimeResult<LocalPprResult> {
    assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0, 1)");
    assert!(epsilon > 0.0, "epsilon must be > 0");

    let n = graph.num_nodes();
    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();

    if clean_seeds.is_empty() {
        let digest = sha256(b"graphapp-ppr-empty");
        return AnytimeResult {
            value: LocalPprResult {
                ranked_nodes: Vec::new(),
                sweep_cluster: Vec::new(),
                sweep_conductance: 1.0,
                probability_mass: 0.0,
                residual_mass: 0.0,
                touched_nodes: 0,
            },
            score: 1.0,
            steps_used: 0,
            truncated: false,
            digest,
        };
    }

    let mut p: BTreeMap<u32, f64> = BTreeMap::new();
    let mut r: BTreeMap<u32, f64> = BTreeMap::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut in_queue: BTreeMap<u32, bool> = BTreeMap::new();
    let mut deg_cache: BTreeMap<u32, f64> = BTreeMap::new();

    let get_deg = |u: u32, cache: &mut BTreeMap<u32, f64>| -> f64 {
        *cache.entry(u).or_insert_with(|| graph.out_weight_sum(u))
    };

    let init_mass = 1.0 / clean_seeds.len() as f64;
    for &s in &clean_seeds {
        r.insert(s, init_mass);
        let d = get_deg(s, &mut deg_cache).max(1.0);
        if init_mass / d >= epsilon {
            queue.push_back(s);
            in_queue.insert(s, true);
        }
    }

    let mut steps_used = 0u64;
    let mut truncated = false;

    while let Some(u) = queue.pop_front() {
        in_queue.insert(u, false);
        let ru = *r.get(&u).unwrap_or(&0.0);
        let deg_w = get_deg(u, &mut deg_cache);
        let denom = deg_w.max(1.0);
        if ru / denom < epsilon {
            continue;
        }
        if steps_used >= budget.max_steps {
            truncated = true;
            break;
        }
        steps_used += 1;

        if deg_w == 0.0 {
            // Dangling node: bank full residual into p[u] to conserve total mass = 1.0.
            *p.entry(u).or_insert(0.0) += ru;
            r.insert(u, 0.0);
            continue;
        }

        *p.entry(u).or_insert(0.0) += alpha * ru;
        r.insert(u, 0.0);
        let push_mass = (1.0 - alpha) * ru;

        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            let add = push_mass * (w as f64 / deg_w);
            let rv = r.entry(v).or_insert(0.0);
            *rv += add;
            let dv = get_deg(v, &mut deg_cache).max(1.0);
            if *rv / dv >= epsilon && !*in_queue.get(&v).unwrap_or(&false) {
                queue.push_back(v);
                in_queue.insert(v, true);
            }
        }
    }

    let probability_mass: f64 = p.values().sum();
    let residual_mass: f64 = r.values().sum();
    let touched_nodes = {
        let mut keys: Vec<u32> = p.keys().chain(r.keys()).copied().collect();
        keys.sort_unstable();
        keys.dedup();
        keys.len()
    };

    // Build ranked node list sorted descending by raw p[u].
    let mut ranked_nodes: Vec<(u32, f64)> = p
        .iter()
        .filter(|(_, &val)| val > 0.0)
        .map(|(&u, &val)| (u, val))
        .collect();
    ranked_nodes.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Degree-normalized sweep cut over nonzero support of `p`.
    let mut sweep_order: Vec<(u32, f64)> = ranked_nodes
        .iter()
        .map(|&(u, val)| {
            let dw = get_deg(u, &mut deg_cache).max(1e-9);
            (u, val / dw)
        })
        .collect();
    sweep_order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // O(1) graph volume lookup: keeps local_push_ppr strictly sublinear in N.
    let total_vol = graph.total_weight();

    let mut in_set: BTreeMap<u32, bool> = BTreeMap::new();
    let mut vol_s = 0.0f64;
    let mut cut_s = 0.0f64;
    let mut best_cond = 1.0f64;
    let mut best_prefix_len = 0usize;

    for (idx, &(u, _)) in sweep_order.iter().enumerate() {
        let du = get_deg(u, &mut deg_cache);
        vol_s += du;
        // Incremental cut update for undirected/directed out-edges:
        // edges from u to existing S leave the cut; edges from u to outside S enter the cut.
        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            if v == u {
                continue;
            }
            if *in_set.get(&v).unwrap_or(&false) {
                cut_s -= w as f64;
            } else {
                cut_s += w as f64;
            }
        }
        in_set.insert(u, true);

        let denom = vol_s.min((total_vol - vol_s).max(0.0));
        if denom > 1e-12 {
            let cond = (cut_s.max(0.0) / denom).clamp(0.0, 1.0);
            if cond < best_cond {
                best_cond = cond;
                best_prefix_len = idx + 1;
            }
        }
    }

    let mut sweep_cluster: Vec<u32> = sweep_order
        .iter()
        .take(best_prefix_len.max(usize::from(!sweep_order.is_empty())))
        .map(|&(u, _)| u)
        .collect();
    sweep_cluster.sort_unstable();

    let mut buf = Vec::with_capacity(64 + ranked_nodes.len() * 12);
    buf.extend_from_slice(b"graphapp-ppr-v1");
    buf.extend_from_slice(&best_cond.to_bits().to_le_bytes());
    for &(u, val) in ranked_nodes.iter().take(64) {
        buf.extend_from_slice(&u.to_le_bytes());
        buf.extend_from_slice(&val.to_bits().to_le_bytes());
    }
    let digest = sha256(&buf);

    AnytimeResult {
        value: LocalPprResult {
            ranked_nodes,
            sweep_cluster,
            sweep_conductance: best_cond,
            probability_mass,
            residual_mass,
            touched_nodes,
        },
        score: best_cond,
        steps_used,
        truncated,
        digest,
    }
}

// =========================================================================
// 4. Deterministic UCB1 Bandit Rollout Allocator
// =========================================================================

/// Confidence-bounded estimate for one candidate arm/hypothesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmEstimate {
    pub arm_id: usize,
    pub pulls: u64,
    pub mean: f64,
    /// Lower confidence bound (`mean - radius`).
    pub lcb: f64,
    /// Upper confidence bound (`mean + radius`).
    pub ucb: f64,
}

/// Deterministic UCB1 bandit allocator over `num_arms` candidates.
///
/// Concentrates a finite `Budget` of stochastic/approximate probes on the most
/// promising candidates while reporting explicit `[lcb, mean, ucb]` bounds.
/// `eval_arm(arm_id, pull_idx, deterministic_seed) -> f64` should return a
/// bounded score (nominally in `[0.0, 1.0]`).
pub fn ucb1_rollout_rank<F>(
    num_arms: usize,
    exploration_c: f64,
    budget: Budget,
    seed: u64,
    mut eval_arm: F,
) -> AnytimeResult<Vec<ArmEstimate>>
where
    F: FnMut(usize, u64, u64) -> f64,
{
    if num_arms == 0 || budget.max_steps == 0 {
        let digest = sha256(b"graphapp-ucb1-empty");
        return AnytimeResult {
            value: Vec::new(),
            score: 0.0,
            steps_used: 0,
            truncated: num_arms > 0,
            digest,
        };
    }

    let mut pulls = vec![0u64; num_arms];
    let mut sum = vec![0.0f64; num_arms];
    let mut steps_used = 0u64;

    // Warmup: pull each arm once while budget permits.
    for arm in 0..num_arms {
        if steps_used >= budget.max_steps {
            break;
        }
        let s = splitmix64(seed ^ ((arm as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let r = eval_arm(arm, 0, s);
        pulls[arm] = 1;
        sum[arm] = r;
        steps_used += 1;
    }

    // UCB1 loop for remaining budget.
    while steps_used < budget.max_steps {
        let ln_t = (steps_used as f64).ln().max(0.0);
        let mut best_arm = 0usize;
        let mut best_ucb = f64::NEG_INFINITY;
        for arm in 0..num_arms {
            let n_i = pulls[arm] as f64;
            let ucb = if pulls[arm] == 0 {
                f64::INFINITY
            } else {
                (sum[arm] / n_i) + exploration_c * (ln_t / n_i).sqrt()
            };
            if ucb > best_ucb {
                best_ucb = ucb;
                best_arm = arm;
            }
        }
        let p_idx = pulls[best_arm];
        let s = splitmix64(
            seed ^ ((best_arm as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (p_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );
        let r = eval_arm(best_arm, p_idx, s);
        pulls[best_arm] += 1;
        sum[best_arm] += r;
        steps_used += 1;
    }

    let ln_t = (steps_used.max(1) as f64).ln().max(0.0);
    let mut estimates: Vec<ArmEstimate> = (0..num_arms)
        .map(|arm_id| {
            let n_i = pulls[arm_id];
            if n_i == 0 {
                ArmEstimate {
                    arm_id,
                    pulls: 0,
                    mean: 0.0,
                    lcb: f64::NEG_INFINITY,
                    ucb: f64::INFINITY,
                }
            } else {
                let mean = sum[arm_id] / n_i as f64;
                let radius = exploration_c * (ln_t / n_i as f64).sqrt();
                ArmEstimate {
                    arm_id,
                    pulls: n_i,
                    mean,
                    lcb: mean - radius,
                    ucb: mean + radius,
                }
            }
        })
        .collect();

    estimates.sort_unstable_by(|a, b| {
        b.mean
            .total_cmp(&a.mean)
            .then_with(|| b.pulls.cmp(&a.pulls))
            .then_with(|| a.arm_id.cmp(&b.arm_id))
    });

    let best_score = estimates.first().map(|e| e.mean).unwrap_or(0.0);
    let mut buf = Vec::with_capacity(32 + estimates.len() * 24);
    buf.extend_from_slice(b"graphapp-ucb1-v1");
    for e in &estimates {
        buf.extend_from_slice(&(e.arm_id as u32).to_le_bytes());
        buf.extend_from_slice(&e.pulls.to_le_bytes());
        buf.extend_from_slice(&e.mean.to_bits().to_le_bytes());
    }
    let digest = sha256(&buf);

    AnytimeResult {
        value: estimates,
        score: best_score,
        steps_used,
        // UCB1 always runs to its full allocated sample budget.
        truncated: false,
        digest,
    }
}

// =========================================================================
// 5. Landmark Triangle-Inequality Index + Weighted Anytime A* (ALT)
// =========================================================================

/// Precomputed landmark distance tables supporting `O(L)` admissible lower
/// bounds and upper bounds between any two vertices of a [`WeightedCsr`].
#[derive(Clone, Debug)]
pub struct LandmarkIndex {
    pub landmarks: Vec<u32>,
    /// `from_landmark[l][v]` = shortest directed distance `landmarks[l] -> v`.
    from_landmark: Vec<Vec<f64>>,
    /// `to_landmark[l][v]` = shortest directed distance `v -> landmarks[l]`.
    to_landmark: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, Debug)]
struct HeapItem {
    key: f64,
    node: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.key.to_bits() == other.key.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order with deterministic ascending vertex tie-break.
        other
            .key
            .total_cmp(&self.key)
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn dijkstra_all(graph: &WeightedCsr, src: u32, reverse: bool) -> Vec<f64> {
    let n = graph.num_nodes() as usize;
    let mut dist = vec![f64::INFINITY; n];
    dist[src as usize] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(HeapItem {
        key: 0.0,
        node: src,
    });

    while let Some(HeapItem { key: d, node: u }) = heap.pop() {
        if d > dist[u as usize] {
            continue;
        }
        let (nbrs, weights) = if reverse {
            (graph.in_sources(u), graph.in_weights(u))
        } else {
            (graph.out_targets(u), graph.out_weights(u))
        };
        for (&v, &w) in nbrs.iter().zip(weights.iter()) {
            let nd = d + w as f64;
            if nd < dist[v as usize] {
                dist[v as usize] = nd;
                heap.push(HeapItem { key: nd, node: v });
            }
        }
    }
    dist
}

impl LandmarkIndex {
    /// Build an ALT landmark index with `num_landmarks` well-spaced deterministic
    /// landmarks using greedy furthest-point selection seeded by `seed`.
    pub fn build(graph: &WeightedCsr, num_landmarks: usize, seed: u64) -> Self {
        let n = graph.num_nodes();
        if n == 0 || num_landmarks == 0 {
            return LandmarkIndex {
                landmarks: Vec::new(),
                from_landmark: Vec::new(),
                to_landmark: Vec::new(),
            };
        }
        let k = num_landmarks.min(n as usize);
        let mut rng = Rng::new(seed);
        let first = (rng.next_u64() % n as u64) as u32;

        let mut landmarks = Vec::with_capacity(k);
        let mut from_landmark = Vec::with_capacity(k);
        let mut to_landmark = Vec::with_capacity(k);
        let mut min_dist_to_set = vec![f64::INFINITY; n as usize];

        let mut cur = first;
        for _ in 0..k {
            let fwd = dijkstra_all(graph, cur, false);
            let rev = dijkstra_all(graph, cur, true);
            for v in 0..n as usize {
                let d = fwd[v].min(rev[v]);
                if d < min_dist_to_set[v] {
                    min_dist_to_set[v] = d;
                }
            }
            landmarks.push(cur);
            from_landmark.push(fwd);
            to_landmark.push(rev);

            // Next landmark: furthest finite vertex from existing landmarks.
            let mut next_l = None;
            let mut best_d = -1.0f64;
            for (v, &d) in min_dist_to_set.iter().enumerate() {
                if d.is_finite() && d > best_d && !landmarks.contains(&(v as u32)) {
                    best_d = d;
                    next_l = Some(v as u32);
                }
            }
            match next_l {
                Some(nl) => cur = nl,
                None => {
                    // Disconnected component fallback: pick next unchosen vertex.
                    let mut found = None;
                    for offset in 0..n {
                        let cand = ((rng.next_u64() % n as u64) as u32 + offset) % n;
                        if !landmarks.contains(&cand) {
                            found = Some(cand);
                            break;
                        }
                    }
                    match found {
                        Some(c) => cur = c,
                        None => break,
                    }
                }
            }
        }

        LandmarkIndex {
            landmarks,
            from_landmark,
            to_landmark,
        }
    }

    /// Admissible triangle-inequality lower bound on directed shortest path
    /// distance `dist(u -> v)` in `O(L)` time.
    #[inline]
    pub fn lower_bound(&self, u: u32, v: u32) -> f64 {
        if u == v {
            return 0.0;
        }
        let (ui, vi) = (u as usize, v as usize);
        let mut lb = 0.0f64;
        for l in 0..self.landmarks.len() {
            let d_lu = self.from_landmark[l][ui];
            let d_lv = self.from_landmark[l][vi];
            if d_lu.is_finite() && d_lv.is_finite() {
                let diff = d_lv - d_lu;
                if diff > lb {
                    lb = diff;
                }
            }
            let d_ul = self.to_landmark[l][ui];
            let d_vl = self.to_landmark[l][vi];
            if d_ul.is_finite() && d_vl.is_finite() {
                let diff = d_ul - d_vl;
                if diff > lb {
                    lb = diff;
                }
            }
        }
        lb
    }

    /// Triangle-inequality upper bound `min_l (dist(u -> l) + dist(l -> v))`
    /// in `O(L)` time (`f64::INFINITY` if no landmark bridges `u` and `v`).
    #[inline]
    pub fn upper_bound(&self, u: u32, v: u32) -> f64 {
        if u == v {
            return 0.0;
        }
        let (ui, vi) = (u as usize, v as usize);
        let mut ub = f64::INFINITY;
        for l in 0..self.landmarks.len() {
            let sum = self.to_landmark[l][ui] + self.from_landmark[l][vi];
            if sum < ub {
                ub = sum;
            }
        }
        ub
    }
}

/// Output of [`anytime_landmark_astar`].
#[derive(Clone, Debug)]
pub struct PathSolution {
    /// Shortest/approximate path from `src` to `dst`, or `None` if unreachable
    /// or truncated before reaching `dst`.
    pub path: Option<Vec<u32>>,
    /// Exact path cost (`f64::INFINITY` if `path` is `None`).
    pub cost: f64,
    /// Best admissible lower bound at termination.
    pub lower_bound: f64,
}

/// Weighted anytime ALT A* from `src` to `dst`.
///
/// - `heuristic_weight == 1.0`: exact optimal shortest path when not truncated.
/// - `heuristic_weight > 1.0` (e.g. `1.5` or `2.0`): bounded-suboptimality fast
///   search (`cost <= heuristic_weight * OPT`) with far fewer expansions.
/// - Strictly honors `budget.max_steps` node pops.
pub fn anytime_landmark_astar(
    graph: &WeightedCsr,
    landmarks: &LandmarkIndex,
    src: u32,
    dst: u32,
    heuristic_weight: f64,
    budget: Budget,
) -> AnytimeResult<PathSolution> {
    assert!(
        heuristic_weight >= 1.0 && heuristic_weight.is_finite(),
        "heuristic_weight must be >= 1.0"
    );
    let n = graph.num_nodes();
    assert!(src < n && dst < n);
    let lb0 = landmarks.lower_bound(src, dst);

    if src == dst {
        let digest = sha256(&src.to_le_bytes());
        return AnytimeResult {
            value: PathSolution {
                path: Some(vec![src]),
                cost: 0.0,
                lower_bound: 0.0,
            },
            score: 0.0,
            steps_used: 0,
            truncated: false,
            digest,
        };
    }

    let mut g_score: BTreeMap<u32, f64> = BTreeMap::new();
    let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
    let mut heap = BinaryHeap::new();
    g_score.insert(src, 0.0);
    heap.push(HeapItem {
        key: heuristic_weight * lb0,
        node: src,
    });

    let mut steps_used = 0u64;
    let mut truncated = false;
    let mut found = false;

    while let Some(HeapItem { key: _, node: u }) = heap.pop() {
        if steps_used >= budget.max_steps {
            truncated = true;
            break;
        }
        steps_used += 1;
        if u == dst {
            found = true;
            break;
        }
        let gu = *g_score.get(&u).unwrap_or(&f64::INFINITY);
        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            let cand_g = gu + w as f64;
            if cand_g < *g_score.get(&v).unwrap_or(&f64::INFINITY) {
                g_score.insert(v, cand_g);
                parent.insert(v, u);
                let f = cand_g + heuristic_weight * landmarks.lower_bound(v, dst);
                heap.push(HeapItem { key: f, node: v });
            }
        }
    }

    let (path, cost) = if found {
        let mut p = vec![dst];
        let mut cur = dst;
        while let Some(&prev) = parent.get(&cur) {
            p.push(prev);
            cur = prev;
            if cur == src {
                break;
            }
        }
        p.reverse();
        let c = *g_score.get(&dst).unwrap_or(&f64::INFINITY);
        (Some(p), c)
    } else {
        (None, f64::INFINITY)
    };

    let mut buf = Vec::with_capacity(48);
    buf.extend_from_slice(b"graphapp-alt-v1");
    buf.extend_from_slice(&cost.to_bits().to_le_bytes());
    if let Some(ref p) = path {
        for &v in p {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let digest = sha256(&buf);

    AnytimeResult {
        value: PathSolution {
            path,
            cost,
            lower_bound: lb0,
        },
        score: cost,
        steps_used,
        truncated,
        digest,
    }
}
