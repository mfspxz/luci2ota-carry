//! Portable, deterministic anytime & truncated approximation algorithms
//! optimized with generation-stamped scratch arrays, resumable sessions,
//! honest multi-phase work accounting, and Active-Set PCG Local PageRank
//! (SPEC-0005).
//!
//! Included algorithms:
//! 1. [`anytime_tsp_2opt`] / [`anytime_tsp_multistart`] / [`TspSession`] —
//!    Greedy Nearest-Neighbor + resumable bounded 2-Opt refinement with explicit
//!    `init_steps` vs `refine_steps` accounting.
//! 2. [`beam_search_paths`] — Deterministic bounded-width, bounded-depth beam
//!    search for weighted multi-hop path ranking.
//! 3. [`local_push_ppr`] / [`local_push_ppr_with_scratch`] / [`PprSession`] —
//!    Zero-`BTreeMap`, generation-stamped Andersen–Chung–Lang (ACL) sublinear
//!    local push Personalized PageRank + conductance sweep cut.
//! 4. [`local_push_ppr_active_set`] — Active-Set SDD / Jacobi-Preconditioned
//!    Conjugate Gradient local PageRank (motivated by Cui–Wei–Yang,
//!    arXiv:2609.12076) targeting `O(1/sqrt(alpha))` dependence for small `alpha`.
//! 5. [`ucb1_rollout_rank`] — Deterministic UCB1 bandit allocator with explicit
//!    `[lcb, mean, ucb]` confidence bounds.
//! 6. [`LandmarkIndex`] / [`anytime_landmark_astar`] / [`anytime_landmark_astar_with_scratch`] —
//!    ALT triangle-inequality oracle and generation-stamped weighted anytime A*.

use crate::csr::WeightedCsr;
use crate::sha256::sha256;
use crate::util::{splitmix64, Rng};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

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

/// Separate work accounting across algorithm phases (SPEC-0005).
/// Ensures a zero refinement budget never reports zero total computation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkAccounting {
    pub init_steps: u64,
    pub refine_steps: u64,
    pub verify_steps: u64,
}

impl WorkAccounting {
    #[inline]
    pub fn total_steps(&self) -> u64 {
        self.init_steps + self.refine_steps + self.verify_steps
    }
}

/// Uniform envelope returned by every anytime algorithm.
#[derive(Clone, Debug)]
pub struct AnytimeResult<T> {
    pub value: T,
    pub score: f64,
    /// Refinement/main-loop work units consumed (guaranteed `<= budget.max_steps`).
    pub steps_used: u64,
    /// Full phase-separated accounting (`init_steps + refine_steps + verify_steps`).
    pub work: WorkAccounting,
    /// `true` iff execution halted because `Budget` was exhausted before convergence.
    pub truncated: bool,
    /// Canonical SHA-256 digest of the deterministic output.
    pub digest: [u8; 32],
}

// =========================================================================
// 1. Anytime Greedy Nearest-Neighbor + Resumable Bounded 2-Opt TSP
// =========================================================================

/// Solution returned by [`anytime_tsp_2opt`], [`anytime_tsp_multistart`], and [`TspSession`].
#[derive(Clone, Debug)]
pub struct TspSolution {
    pub tour: Vec<usize>,
    pub greedy_cost: f64,
    pub final_cost: f64,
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

/// Resumable Greedy + 2-Opt TSP session retaining intermediate tour state
/// across repeated `advance(Budget)` calls without redoing Greedy NN.
#[derive(Clone, Debug)]
pub struct TspSession {
    coords: Vec<(f64, f64)>,
    tour: Vec<usize>,
    greedy_cost: f64,
    swaps_applied: u64,
    init_steps: u64,
    refine_steps: u64,
    converged: bool,
    cur_i: usize,
    cur_j: usize,
    improved_in_pass: bool,
}

impl TspSession {
    /// Initialize with Phase-1 Greedy Nearest-Neighbor (explicitly counted in `init_steps`).
    pub fn new(coords: &[(f64, f64)], start: usize) -> Self {
        let n = coords.len();
        assert!(
            coords.iter().all(|&(x, y)| x.is_finite() && y.is_finite()),
            "TspSession::new requires finite coordinates (NaN/inf would corrupt nearest-neighbour selection)"
        );
        if n == 0 {
            return TspSession {
                coords: Vec::new(),
                tour: Vec::new(),
                greedy_cost: 0.0,
                swaps_applied: 0,
                init_steps: 0,
                refine_steps: 0,
                converged: true,
                cur_i: 0,
                cur_j: 2,
                improved_in_pass: false,
            };
        }

        let start = start % n;
        let mut visited = vec![false; n];
        let mut tour = Vec::with_capacity(n);
        let mut cur = start;
        visited[cur] = true;
        tour.push(cur);
        let mut init_steps = 0u64;

        for _ in 1..n {
            let mut best_next = usize::MAX;
            let mut best_dist = f64::INFINITY;
            let p_cur = coords[cur];
            for cand in 0..n {
                if !visited[cand] {
                    init_steps += 1;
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
        TspSession {
            coords: coords.to_vec(),
            tour,
            greedy_cost,
            swaps_applied: 0,
            init_steps,
            refine_steps: 0,
            converged: n < 4,
            cur_i: 0,
            cur_j: 2,
            improved_in_pass: false,
        }
    }

    /// Spend up to `budget.max_steps` 2-Opt pair checks resuming from the exact
    /// cursor where the previous `advance` stopped.
    pub fn advance(&mut self, budget: Budget) -> u64 {
        let n = self.tour.len();
        if self.converged || n < 4 || budget.max_steps == 0 {
            return 0;
        }
        let mut spent = 0u64;
        while spent < budget.max_steps {
            if self.cur_i >= n - 2 {
                if !self.improved_in_pass {
                    self.converged = true;
                    break;
                }
                self.cur_i = 0;
                self.cur_j = 2;
                self.improved_in_pass = false;
            }
            let i = self.cur_i;
            let j_end = if i == 0 { n - 1 } else { n };
            if self.cur_j >= j_end {
                self.cur_i += 1;
                self.cur_j = self.cur_i + 2;
                continue;
            }
            let j = self.cur_j;
            self.cur_j += 1;
            spent += 1;
            self.refine_steps += 1;

            let a = self.coords[self.tour[i]];
            let b = self.coords[self.tour[i + 1]];
            let c = self.coords[self.tour[j]];
            let d = self.coords[self.tour[(j + 1) % n]];
            let cur_len = euclid(a, b) + euclid(c, d);
            let new_len = euclid(a, c) + euclid(b, d);
            if new_len + 1e-12 < cur_len {
                self.tour[i + 1..=j].reverse();
                self.swaps_applied += 1;
                self.improved_in_pass = true;
                self.cur_i += 1;
                self.cur_j = self.cur_i + 2;
            }
        }
        spent
    }

    pub fn snapshot(&self) -> AnytimeResult<TspSolution> {
        let final_cost = tour_cost(&self.coords, &self.tour);
        let digest = digest_tsp(&self.tour, final_cost);
        AnytimeResult {
            value: TspSolution {
                tour: self.tour.clone(),
                greedy_cost: self.greedy_cost,
                final_cost,
                swaps_applied: self.swaps_applied,
            },
            score: final_cost,
            steps_used: self.refine_steps,
            work: WorkAccounting {
                init_steps: self.init_steps,
                refine_steps: self.refine_steps,
                verify_steps: self.tour.len() as u64,
            },
            truncated: !self.converged,
            digest,
        }
    }
}

/// Phase 1 Greedy Nearest-Neighbor + Phase 2 bounded-budget 2-Opt refinement.
pub fn anytime_tsp_2opt(
    coords: &[(f64, f64)],
    start: usize,
    budget: Budget,
) -> AnytimeResult<TspSolution> {
    let mut sess = TspSession::new(coords, start);
    sess.advance(budget);
    sess.snapshot()
}

/// Multi-start anytime TSP sharing `budget.max_steps` evenly across `starts`.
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
    let mut total_work = WorkAccounting::default();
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
        total_work.init_steps += res.work.init_steps;
        total_work.refine_steps += res.work.refine_steps;
        total_work.verify_steps += res.work.verify_steps;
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
        work: total_work,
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

#[derive(Clone, Copy, Debug)]
pub struct BeamConfig {
    pub beam_width: usize,
    pub max_depth: u8,
    pub top_k: usize,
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

#[derive(Clone, Debug, PartialEq)]
pub struct RankedPath {
    pub nodes: Vec<u32>,
    pub total_weight: f64,
    pub score: f64,
}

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
    let init_steps = clean_seeds.len() as u64;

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
        let mut next_candidates: Vec<RankedPath> = Vec::with_capacity(beam.len() * 8);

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
        work: WorkAccounting {
            init_steps,
            refine_steps: steps_used,
            verify_steps: 0,
        },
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
// 3. Zero-BTreeMap Generation-Stamped ACL Local Push PPR + Active-Set PCG
// =========================================================================

/// Reusable generation-stamped scratch arrays for [`local_push_ppr_with_scratch`].
/// Eliminates all `BTreeMap` lookups and per-query heap allocations (`O(1)` reset).
#[derive(Clone, Debug, Default)]
pub struct PprScratch {
    seen_gen: Vec<u32>,
    in_queue_gen: Vec<u32>,
    in_set_gen: Vec<u32>,
    act_gen: Vec<u32>,
    act_idx: Vec<u32>,
    p: Vec<f64>,
    r: Vec<f64>,
    queue: Vec<u32>,
    touched: Vec<u32>,
    cur_gen: u32,
}

impl PprScratch {
    pub fn with_capacity(n: usize) -> Self {
        PprScratch {
            seen_gen: vec![0; n],
            in_queue_gen: vec![0; n],
            in_set_gen: vec![0; n],
            act_gen: vec![0; n],
            act_idx: vec![0; n],
            p: vec![0.0; n],
            r: vec![0.0; n],
            queue: Vec::with_capacity(1024),
            touched: Vec::with_capacity(1024),
            cur_gen: 0,
        }
    }

    #[inline]
    fn prepare(&mut self, n: usize) -> u32 {
        if self.seen_gen.len() < n {
            self.seen_gen.resize(n, 0);
            self.in_queue_gen.resize(n, 0);
            self.in_set_gen.resize(n, 0);
            self.act_gen.resize(n, 0);
            self.act_idx.resize(n, 0);
            self.p.resize(n, 0.0);
            self.r.resize(n, 0.0);
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.in_queue_gen.fill(0);
            self.in_set_gen.fill(0);
            self.act_gen.fill(0);
            self.cur_gen = 1;
        }
        self.queue.clear();
        self.touched.clear();
        self.cur_gen
    }

    #[inline]
    fn touch(&mut self, u: u32, gen: u32) {
        let ui = u as usize;
        if self.seen_gen[ui] != gen {
            self.seen_gen[ui] = gen;
            self.p[ui] = 0.0;
            self.r[ui] = 0.0;
            self.touched.push(u);
        }
    }
}

/// Output of [`local_push_ppr`] and [`local_push_ppr_active_set`].
#[derive(Clone, Debug)]
pub struct LocalPprResult {
    pub ranked_nodes: Vec<(u32, f64)>,
    pub sweep_cluster: Vec<u32>,
    pub sweep_conductance: f64,
    pub probability_mass: f64,
    pub residual_mass: f64,
    pub touched_nodes: usize,
    pub edge_visits: u64,
}

/// Zero-`BTreeMap` generation-stamped ACL local push Personalized PageRank
/// using caller-provided [`PprScratch`] (target: `50–250 µs` on 50k–100k nodes).
///
/// Exact mass conservation `probability_mass + residual_mass == 1.0` holds at
/// every step, even on truncated runs and graphs with dangling vertices.
pub fn local_push_ppr_with_scratch(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    epsilon: f64,
    budget: Budget,
    scratch: &mut PprScratch,
) -> AnytimeResult<LocalPprResult> {
    assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0, 1)");
    assert!(epsilon > 0.0, "epsilon must be > 0");

    let n = graph.num_nodes();
    let gen = scratch.prepare(n as usize);

    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();

    if clean_seeds.is_empty() {
        return empty_ppr();
    }

    let init_mass = 1.0 / clean_seeds.len() as f64;
    for &s in &clean_seeds {
        scratch.touch(s, gen);
        scratch.r[s as usize] = init_mass;
        let d = graph.out_weight_sum(s).max(1.0);
        if init_mass / d >= epsilon {
            scratch.queue.push(s);
            scratch.in_queue_gen[s as usize] = gen;
        }
    }

    let mut q_head = 0usize;
    let mut steps_used = 0u64;
    let mut edge_visits = 0u64;
    let mut truncated = false;

    while q_head < scratch.queue.len() {
        let u = scratch.queue[q_head];
        q_head += 1;
        let ui = u as usize;
        scratch.in_queue_gen[ui] = 0;

        let ru = scratch.r[ui];
        let deg_w = graph.out_weight_sum(u);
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
            scratch.p[ui] += ru;
            scratch.r[ui] = 0.0;
            continue;
        }

        scratch.p[ui] += alpha * ru;
        scratch.r[ui] = 0.0;
        let push_over_deg = (1.0 - alpha) * ru / deg_w;

        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        edge_visits += targets.len() as u64;
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            let vi = v as usize;
            if scratch.seen_gen[vi] != gen {
                scratch.seen_gen[vi] = gen;
                scratch.p[vi] = 0.0;
                scratch.r[vi] = 0.0;
                scratch.touched.push(v);
            }
            let rv = scratch.r[vi] + push_over_deg * (w as f64);
            scratch.r[vi] = rv;
            let dv = graph.out_weight_sum(v).max(1.0);
            if rv / dv >= epsilon && scratch.in_queue_gen[vi] != gen {
                scratch.queue.push(v);
                scratch.in_queue_gen[vi] = gen;
            }
        }
    }

    finalize_ppr_from_scratch(
        graph,
        scratch,
        gen,
        clean_seeds.len() as u64,
        steps_used,
        edge_visits,
        truncated,
    )
}

/// Convenience wrapper allocating a one-shot [`PprScratch`].
pub fn local_push_ppr(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    epsilon: f64,
    budget: Budget,
) -> AnytimeResult<LocalPprResult> {
    let mut scratch = PprScratch::with_capacity(graph.num_nodes() as usize);
    local_push_ppr_with_scratch(graph, seeds, alpha, epsilon, budget, &mut scratch)
}

/// Resumable ACL Local Push session retaining `PprScratch` state across calls
/// to [`PprSession::advance`].
#[derive(Clone, Debug)]
pub struct PprSession {
    scratch: PprScratch,
    gen: u32,
    alpha: f64,
    epsilon: f64,
    q_head: usize,
    init_steps: u64,
    steps_used: u64,
    edge_visits: u64,
    converged: bool,
}

impl PprSession {
    pub fn new(graph: &WeightedCsr, seeds: &[u32], alpha: f64, epsilon: f64) -> Self {
        let mut scratch = PprScratch::with_capacity(graph.num_nodes() as usize);
        let gen = scratch.prepare(graph.num_nodes() as usize);
        let n = graph.num_nodes();
        let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
        clean_seeds.sort_unstable();
        clean_seeds.dedup();
        if !clean_seeds.is_empty() {
            let init_mass = 1.0 / clean_seeds.len() as f64;
            for &s in &clean_seeds {
                scratch.touch(s, gen);
                scratch.r[s as usize] = init_mass;
                let d = graph.out_weight_sum(s).max(1.0);
                if init_mass / d >= epsilon {
                    scratch.queue.push(s);
                    scratch.in_queue_gen[s as usize] = gen;
                }
            }
        }
        let converged = scratch.queue.is_empty();
        PprSession {
            scratch,
            gen,
            alpha,
            epsilon,
            q_head: 0,
            init_steps: clean_seeds.len() as u64,
            steps_used: 0,
            edge_visits: 0,
            converged,
        }
    }

    pub fn advance(&mut self, graph: &WeightedCsr, budget: Budget) -> u64 {
        let mut spent = 0u64;
        while self.q_head < self.scratch.queue.len() {
            let u = self.scratch.queue[self.q_head];
            let ui = u as usize;
            let ru = self.scratch.r[ui];
            let deg_w = graph.out_weight_sum(u);
            let denom = deg_w.max(1.0);
            if ru / denom < self.epsilon {
                self.q_head += 1;
                self.scratch.in_queue_gen[ui] = 0;
                continue;
            }
            if spent >= budget.max_steps {
                return spent;
            }
            self.q_head += 1;
            self.scratch.in_queue_gen[ui] = 0;
            spent += 1;
            self.steps_used += 1;

            if deg_w == 0.0 {
                self.scratch.p[ui] += ru;
                self.scratch.r[ui] = 0.0;
                continue;
            }
            self.scratch.p[ui] += self.alpha * ru;
            self.scratch.r[ui] = 0.0;
            let push_over_deg = (1.0 - self.alpha) * ru / deg_w;
            let targets = graph.out_targets(u);
            let weights = graph.out_weights(u);
            self.edge_visits += targets.len() as u64;
            for (&v, &w) in targets.iter().zip(weights.iter()) {
                let vi = v as usize;
                if self.scratch.seen_gen[vi] != self.gen {
                    self.scratch.seen_gen[vi] = self.gen;
                    self.scratch.p[vi] = 0.0;
                    self.scratch.r[vi] = 0.0;
                    self.scratch.touched.push(v);
                }
                let rv = self.scratch.r[vi] + push_over_deg * (w as f64);
                self.scratch.r[vi] = rv;
                let dv = graph.out_weight_sum(v).max(1.0);
                if rv / dv >= self.epsilon && self.scratch.in_queue_gen[vi] != self.gen {
                    self.scratch.queue.push(v);
                    self.scratch.in_queue_gen[vi] = self.gen;
                }
            }
        }
        self.converged = true;
        spent
    }

    pub fn snapshot(&mut self, graph: &WeightedCsr) -> AnytimeResult<LocalPprResult> {
        finalize_ppr_from_scratch(
            graph,
            &mut self.scratch,
            self.gen,
            self.init_steps,
            self.steps_used,
            self.edge_visits,
            !self.converged,
        )
    }
}

/// Active-Set SDD / Jacobi-Preconditioned Conjugate Gradient Local PageRank
/// (motivated by Cui–Wei–Yang, arXiv:2609.12076).
///
/// # Mathematical Validity & Precondition (FAIL-CLOSED)
///
/// Preconditioned Conjugate Gradient requires a **symmetric positive-definite
/// (SPD)** system. General directed PageRank is NOT symmetric. Therefore this
/// solver **fails closed** with `Err(...)` whenever `!graph.is_symmetric()`.
///
/// **Proof of SPD validity on symmetric nonnegative weighted graphs (`W = W^T >= 0`):**
/// Let `D = diag(W 1)` and graph Laplacian `L = D - W` (positive semidefinite:
/// `x^T L x = 1/2 Σ_{u,v} W_{uv}(x_u - x_v)^2 >= 0`). Then
/// `M = D - (1 - α) W = α D + (1 - α) L`. On any active set `S` of vertices
/// with positive degree (`D_uu > 0`), the principal submatrix `M_SS` is
/// symmetric and satisfies `x_S^T M_SS x_S >= α min_{u∈S}(D_uu) ||x_S||_2^2 > 0`
/// for all nonzero `x_S`, hence `M_SS` is strictly SPD with Jacobi-preconditioned
/// condition number `κ(D_SS^{-1/2} M_SS D_SS^{-1/2}) <= (2 - α) / α`.
///
/// Solving `M_SS x_S = s_S`, setting `p[u] = α D_uu x_u` on `S`, and boundary
/// residual `r[v] = (1 - α) Σ_{u∈S} W_{uv} x_u` on `∂S` yields exact
/// probability conservation `Σ p + Σ r = 1` up to solver tolerance (derivation:
/// summing the equations over `S` gives `α Σ_S D x + (1-α) Σ_{u∈S,v∉S} W_uv x_u = 1 - Σ r_cg`,
/// so the boundary term `(1-α) Σ W x` IS the L1 error bound of the truncated solution).
pub fn local_push_ppr_active_set(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    epsilon: f64,
    budget: Budget,
    scratch: &mut PprScratch,
) -> Result<AnytimeResult<LocalPprResult>, &'static str> {
    assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0, 1)");
    assert!(epsilon > 0.0, "epsilon must be > 0");
    if !graph.is_symmetric() {
        return Err(
            "Active-Set PCG requires a symmetric nonnegative weighted graph (W = W^T); \
             use local_push_ppr_with_scratch for general directed graphs",
        );
    }

    let n = graph.num_nodes();
    let gen = scratch.prepare(n as usize);
    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();
    if clean_seeds.is_empty() {
        return Ok(empty_ppr());
    }

    // Active set `active` + O(1) membership via `scratch.in_queue_gen[u] == gen`
    // and local index stored in `scratch.p[u]` temporarily? Better: separate tiny local_idx vec.
    let mut active: Vec<u32> = Vec::with_capacity(256);
    let mut x_s: Vec<f64> = Vec::with_capacity(256);
    let mut b_s: Vec<f64> = Vec::with_capacity(256);
    let mut d_s: Vec<f64> = Vec::with_capacity(256);

    let init_mass = 1.0 / clean_seeds.len() as f64;
    for &s in &clean_seeds {
        scratch.act_gen[s as usize] = gen;
        scratch.act_idx[s as usize] = active.len() as u32;
        active.push(s);
        x_s.push(0.0);
        b_s.push(init_mass);
        d_s.push(effective_degree(graph, s));
        scratch.touch(s, gen);
    }

    let one_m_a = 1.0 - alpha;
    let mut steps_used = 0u64;
    let mut edge_visits = 0u64;
    let mut truncated = false;

    // Reusable PCG buffers.
    let mut r_cg: Vec<f64> = Vec::new();
    let mut z_cg: Vec<f64> = Vec::new();
    let mut p_cg: Vec<f64> = Vec::new();
    let mut ap_cg: Vec<f64> = Vec::new();
    let mut boundary_list: Vec<u32> = Vec::new();

    // Active-set expansion loop (outer iterations bounded in O(1/sqrt(alpha)) in theory).
    let max_cg_per_solve = ((3.0 / alpha.sqrt()).ceil() as usize).clamp(8, 128);
    let cg_tol_sq = (0.05 * alpha * epsilon).powi(2).max(1e-22);

    'outer: loop {
        let m = active.len();
        r_cg.resize(m, 0.0);
        z_cg.resize(m, 0.0);
        p_cg.resize(m, 0.0);
        ap_cg.resize(m, 0.0);

        // Compute initial residual r_cg = b_s - M_SS * x_s.
        for i in 0..m {
            let u = active[i];
            let mut mx = d_s[i] * x_s[i];
            if graph.out_weight_sum(u) == 0.0 {
                mx -= one_m_a * x_s[i]; // isolated vertex: unit self-loop
            }
            let targets = graph.out_targets(u);
            let weights = graph.out_weights(u);
            edge_visits += targets.len() as u64;
            for (&v, &w) in targets.iter().zip(weights.iter()) {
                if scratch.act_gen[v as usize] == gen {
                    mx -= one_m_a * (w as f64) * x_s[scratch.act_idx[v as usize] as usize];
                }
            }
            r_cg[i] = b_s[i] - mx;
            z_cg[i] = r_cg[i] / d_s[i];
            p_cg[i] = z_cg[i];
        }

        let mut rz_old: f64 = r_cg.iter().zip(&z_cg).map(|(&a, &b)| a * b).sum();
        for _cg_iter in 0..max_cg_per_solve {
            let r_norm_sq: f64 = r_cg.iter().map(|&v| v * v).sum();
            if r_norm_sq <= cg_tol_sq || rz_old <= 1e-30 {
                break;
            }
            if steps_used >= budget.max_steps {
                truncated = true;
                break 'outer;
            }
            steps_used += 1;

            // ap_cg = M_SS * p_cg
            let mut pap = 0.0f64;
            for i in 0..m {
                let u = active[i];
                let mut val = d_s[i] * p_cg[i];
                if graph.out_weight_sum(u) == 0.0 {
                    val -= one_m_a * p_cg[i];
                }
                let targets = graph.out_targets(u);
                let weights = graph.out_weights(u);
                edge_visits += targets.len() as u64;
                for (&v, &w) in targets.iter().zip(weights.iter()) {
                    if scratch.act_gen[v as usize] == gen {
                        val -= one_m_a * (w as f64) * p_cg[scratch.act_idx[v as usize] as usize];
                    }
                }
                ap_cg[i] = val;
                pap += p_cg[i] * val;
            }
            if pap <= 1e-30 {
                break;
            }
            let step = rz_old / pap;
            let mut rz_new = 0.0f64;
            for i in 0..m {
                x_s[i] += step * p_cg[i];
                r_cg[i] -= step * ap_cg[i];
                z_cg[i] = r_cg[i] / d_s[i];
                rz_new += r_cg[i] * z_cg[i];
            }
            let beta = rz_new / rz_old;
            for i in 0..m {
                p_cg[i] = z_cg[i] + beta * p_cg[i];
            }
            rz_old = rz_new;
        }

        // Compute boundary residuals r[v] for v in ∂S and check expansion criterion.
        boundary_list.clear();
        for i in 0..m {
            let u = active[i];
            let xu = x_s[i];
            if xu == 0.0 {
                continue;
            }
            let targets = graph.out_targets(u);
            let weights = graph.out_weights(u);
            edge_visits += targets.len() as u64;
            for (&v, &w) in targets.iter().zip(weights.iter()) {
                if scratch.act_gen[v as usize] != gen {
                    let vi = v as usize;
                    if scratch.seen_gen[vi] != gen {
                        scratch.seen_gen[vi] = gen;
                        scratch.p[vi] = 0.0;
                        scratch.r[vi] = 0.0;
                        scratch.touched.push(v);
                    }
                    if scratch.in_queue_gen[vi] != gen {
                        scratch.in_queue_gen[vi] = gen;
                        scratch.r[vi] = 0.0;
                        boundary_list.push(v);
                    }
                    scratch.r[vi] += one_m_a * (w as f64) * xu;
                }
            }
        }

        let mut added = 0usize;
        for &v in &boundary_list {
            let vi = v as usize;
            scratch.in_queue_gen[vi] = 0;
            let dv = effective_degree(graph, v);
            if scratch.r[vi] / dv >= epsilon {
                scratch.act_gen[vi] = gen;
                scratch.act_idx[vi] = active.len() as u32;
                active.push(v);
                x_s.push(0.0);
                b_s.push(0.0);
                d_s.push(dv);
                added += 1;
            }
        }

        if added == 0 {
            break;
        }
        if steps_used >= budget.max_steps {
            truncated = true;
            break;
        }
    }

    // DS-07: unconditionally recompute clean internal + boundary residuals from final `x_s`
    // (including when `budget.max_steps` truncated mid-CG!) so mass conservation and the L1
    // error bound hold at every step budget.
    for &w in &scratch.touched {
        scratch.p[w as usize] = 0.0;
        scratch.r[w as usize] = 0.0;
    }
    for i in 0..active.len() {
        let u = active[i];
        let ui = u as usize;
        let xu = x_s[i];
        scratch.p[ui] = alpha * d_s[i] * xu;
        // Recompute exact internal CG residual r_cg[i] = b_s[i] - (M_SS x_s)[i]
        let mut mx = d_s[i] * xu;
        if graph.out_weight_sum(u) == 0.0 {
            mx -= one_m_a * xu;
        }
        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        edge_visits += targets.len() as u64;
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            let vi = v as usize;
            if scratch.act_gen[vi] == gen {
                mx -= one_m_a * (w as f64) * x_s[scratch.act_idx[vi] as usize];
            } else if xu != 0.0 {
                if scratch.seen_gen[vi] != gen {
                    scratch.seen_gen[vi] = gen;
                    scratch.p[vi] = 0.0;
                    scratch.r[vi] = 0.0;
                    scratch.touched.push(v);
                }
                scratch.r[vi] += one_m_a * (w as f64) * xu;
            }
        }
        scratch.r[ui] = b_s[i] - mx;
    }

    Ok(finalize_ppr_from_scratch(
        graph,
        scratch,
        gen,
        clean_seeds.len() as u64,
        steps_used,
        edge_visits,
        truncated,
    ))
}

/// Analytical L1 error certificate for an approximate Personalized PageRank vector `x_hat`.
///
/// For `x = alpha * s + (1 - alpha) * P^T * x` with residual
/// `r = alpha * s + (1 - alpha) * P^T * x_hat - x_hat`, since `||P^T||_1 <= 1`,
/// `||x - x_hat||_1 <= ||r||_1 / alpha` holds unconditionally (VeilGraph verification bound).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PprErrorCertificate {
    pub residual_l1: f64,
    /// Mathematically guaranteed upper bound on `||x_exact - x_hat||_1`.
    pub guaranteed_l1_bound: f64,
    pub approx_mass: f64,
}

/// Compute the exact analytical residual `r = alpha * s + (1 - alpha) * P^T * x_hat - x_hat`
/// and certified L1 error upper bound `||r||_1 / alpha`.
pub fn verify_ppr_residual_bound(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    approx_p: &[f64],
) -> PprErrorCertificate {
    let n = graph.num_nodes() as usize;
    assert_eq!(approx_p.len(), n);
    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| (s as usize) < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();

    let mut rhs = vec![0.0f64; n];
    if !clean_seeds.is_empty() {
        let sm = alpha / clean_seeds.len() as f64;
        for &s in &clean_seeds {
            rhs[s as usize] += sm;
        }
    }

    let one_m_a = 1.0 - alpha;
    for (u, &xu) in approx_p.iter().enumerate() {
        if xu == 0.0 {
            continue;
        }
        let deg_w = graph.out_weight_sum(u as u32);
        if deg_w == 0.0 {
            rhs[u] += one_m_a * xu;
            continue;
        }
        let scale = one_m_a * xu / deg_w;
        let targets = graph.out_targets(u as u32);
        let weights = graph.out_weights(u as u32);
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            rhs[v as usize] += scale * (w as f64);
        }
    }

    let mut residual_l1 = 0.0f64;
    let mut approx_mass = 0.0f64;
    for u in 0..n {
        residual_l1 += (rhs[u] - approx_p[u]).abs();
        approx_mass += approx_p[u];
    }
    PprErrorCertificate {
        residual_l1,
        guaranteed_l1_bound: residual_l1 / alpha,
        approx_mass,
    }
}

/// Independent converged dense power-iteration reference oracle for Personalized
/// PageRank (`x = alpha * s + (1 - alpha) * P^T * x`), used to measure true
/// `||x_exact - x_hat||_1` and validate residual bounds.
pub fn exact_ppr_power_iter(
    graph: &WeightedCsr,
    seeds: &[u32],
    alpha: f64,
    tol: f64,
    max_iters: usize,
) -> Vec<f64> {
    let n = graph.num_nodes() as usize;
    let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| (s as usize) < n).collect();
    clean_seeds.sort_unstable();
    clean_seeds.dedup();
    let mut x = vec![0.0f64; n];
    if clean_seeds.is_empty() {
        return x;
    }
    let s_mass = 1.0 / clean_seeds.len() as f64;
    for &s in &clean_seeds {
        x[s as usize] = s_mass;
    }

    let one_m_a = 1.0 - alpha;
    let mut next = vec![0.0f64; n];
    for _ in 0..max_iters {
        next.fill(0.0);
        for &s in &clean_seeds {
            next[s as usize] += alpha * s_mass;
        }
        for (u, &xu) in x.iter().enumerate() {
            if xu == 0.0 {
                continue;
            }
            let deg_w = graph.out_weight_sum(u as u32);
            if deg_w == 0.0 {
                next[u] += one_m_a * xu;
                continue;
            }
            let scale = one_m_a * xu / deg_w;
            let targets = graph.out_targets(u as u32);
            let weights = graph.out_weights(u as u32);
            for (&v, &w) in targets.iter().zip(weights.iter()) {
                next[v as usize] += scale * (w as f64);
            }
        }
        let diff: f64 = x.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
        std::mem::swap(&mut x, &mut next);
        if diff <= tol {
            break;
        }
    }
    x
}

/// Out-weight sum of `u`, or `1.0` for an isolated vertex. An isolated vertex is
/// treated as carrying a unit self-loop, which matches [`exact_ppr_power_iter`]
/// (dangling mass stays put) and conserves probability mass.
fn effective_degree(graph: &WeightedCsr, u: u32) -> f64 {
    let d = graph.out_weight_sum(u);
    if d == 0.0 { 1.0 } else { d }
}

fn empty_ppr() -> AnytimeResult<LocalPprResult> {
    AnytimeResult {
        value: LocalPprResult {
            ranked_nodes: Vec::new(),
            sweep_cluster: Vec::new(),
            sweep_conductance: 1.0,
            probability_mass: 0.0,
            residual_mass: 0.0,
            touched_nodes: 0,
            edge_visits: 0,
        },
        score: 1.0,
        steps_used: 0,
        work: WorkAccounting::default(),
        truncated: false,
        digest: sha256(b"graphapp-ppr-empty"),
    }
}

fn finalize_ppr_from_scratch(
    graph: &WeightedCsr,
    scratch: &mut PprScratch,
    gen: u32,
    init_steps: u64,
    steps_used: u64,
    edge_visits: u64,
    truncated: bool,
) -> AnytimeResult<LocalPprResult> {
    let mut probability_mass = 0.0f64;
    let mut residual_mass = 0.0f64;
    let mut ranked_nodes: Vec<(u32, f64)> = Vec::with_capacity(scratch.touched.len());
    let mut sweep_order: Vec<(u32, f64)> = Vec::with_capacity(scratch.touched.len());

    for &u in &scratch.touched {
        let ui = u as usize;
        let pu = scratch.p[ui];
        let ru = scratch.r[ui];
        probability_mass += pu;
        residual_mass += ru.abs();
        if pu > 0.0 {
            ranked_nodes.push((u, pu));
            let dw = graph.out_weight_sum(u).max(1e-9);
            sweep_order.push((u, pu / dw));
        }
    }

    ranked_nodes.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sweep_order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let total_vol = graph.total_weight();
    let mut vol_s = 0.0f64;
    let mut cut_s = 0.0f64;
    let mut best_cond = 1.0f64;
    let mut best_prefix_len = 0usize;
    let mut sweep_edges = 0u64;

    let symmetric = graph.is_symmetric();
    // Zero-BTreeMap sweep cut using `scratch.in_set_gen[v] == gen`!
    for (idx, &(u, _)) in sweep_order.iter().enumerate() {
        let du = graph.out_weight_sum(u);
        vol_s += du;
        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        sweep_edges += targets.len() as u64;
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            if v == u {
                continue;
            }
            if scratch.in_set_gen[v as usize] == gen {
                if symmetric {
                    cut_s -= w as f64; // W = W^T: u->v equals the counted v->u
                }
            } else {
                cut_s += w as f64;
            }
        }
        if !symmetric {
            // Directed cut(S, S̄) = Σ_{a∈S, b∉S} w(a→b): adding u un-cuts every v→u with v∈S.
            let srcs = graph.in_sources(u);
            let ws = graph.in_weights(u);
            sweep_edges += srcs.len() as u64;
            for (&v, &w) in srcs.iter().zip(ws.iter()) {
                if v != u && scratch.in_set_gen[v as usize] == gen {
                    cut_s -= w as f64;
                }
            }
        }
        scratch.in_set_gen[u as usize] = gen;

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

    let mut buf = Vec::with_capacity(64 + ranked_nodes.len().min(64) * 12);
    buf.extend_from_slice(b"graphapp-ppr-v1");
    buf.extend_from_slice(&best_cond.to_bits().to_le_bytes());
    for &(u, val) in ranked_nodes.iter().take(64) {
        buf.extend_from_slice(&u.to_le_bytes());
        buf.extend_from_slice(&val.to_bits().to_le_bytes());
    }
    let digest = sha256(&buf);
    let touched_nodes = scratch.touched.len();

    AnytimeResult {
        value: LocalPprResult {
            ranked_nodes,
            sweep_cluster,
            sweep_conductance: best_cond,
            probability_mass,
            residual_mass,
            touched_nodes,
            edge_visits: edge_visits + sweep_edges,
        },
        score: best_cond,
        steps_used,
        work: WorkAccounting {
            init_steps,
            refine_steps: steps_used,
            verify_steps: sweep_edges,
        },
        truncated,
        digest,
    }
}

// =========================================================================
// 4. Deterministic UCB1 Bandit Rollout Allocator
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmEstimate {
    pub arm_id: usize,
    pub pulls: u64,
    pub mean: f64,
    pub lcb: f64,
    pub ucb: f64,
}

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
            work: WorkAccounting::default(),
            truncated: num_arms > 0,
            digest,
        };
    }

    let mut pulls = vec![0u64; num_arms];
    let mut sum = vec![0.0f64; num_arms];
    let mut steps_used = 0u64;
    let mut init_steps = 0u64;

    for arm in 0..num_arms {
        if steps_used >= budget.max_steps {
            break;
        }
        let s = splitmix64(seed ^ ((arm as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let r = eval_arm(arm, 0, s);
        pulls[arm] = 1;
        sum[arm] = r;
        steps_used += 1;
        init_steps += 1;
    }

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
        work: WorkAccounting {
            init_steps,
            refine_steps: steps_used - init_steps,
            verify_steps: 0,
        },
        truncated: false,
        digest,
    }
}

// =========================================================================
// 5. ALT Landmark Index + Generation-Stamped Weighted Anytime A*
// =========================================================================

#[derive(Clone, Debug)]
pub struct LandmarkIndex {
    pub landmarks: Vec<u32>,
    from_landmark: Vec<Vec<f64>>,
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

/// Reusable generation-stamped scratch buffer for zero-`BTreeMap` ALT A*.
#[derive(Clone, Debug, Default)]
pub struct AstarScratch {
    seen_gen: Vec<u32>,
    g_score: Vec<f64>,
    parent: Vec<u32>,
    heap: BinaryHeap<HeapItem>,
    cur_gen: u32,
}

impl AstarScratch {
    pub fn with_capacity(n: usize) -> Self {
        AstarScratch {
            seen_gen: vec![0; n],
            g_score: vec![f64::INFINITY; n],
            parent: vec![u32::MAX; n],
            heap: BinaryHeap::with_capacity(256),
            cur_gen: 0,
        }
    }

    #[inline]
    fn prepare(&mut self, n: usize) -> u32 {
        if self.seen_gen.len() < n {
            self.seen_gen.resize(n, 0);
            self.g_score.resize(n, f64::INFINITY);
            self.parent.resize(n, u32::MAX);
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        self.heap.clear();
        self.cur_gen
    }
}

#[derive(Clone, Debug)]
pub struct PathSolution {
    pub path: Option<Vec<u32>>,
    pub cost: f64,
    pub lower_bound: f64,
}

/// Zero-`BTreeMap` weighted anytime ALT A* using reusable [`AstarScratch`].
pub fn anytime_landmark_astar_with_scratch(
    graph: &WeightedCsr,
    landmarks: &LandmarkIndex,
    src: u32,
    dst: u32,
    heuristic_weight: f64,
    budget: Budget,
    scratch: &mut AstarScratch,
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
            work: WorkAccounting {
                init_steps: 1,
                refine_steps: 0,
                verify_steps: 0,
            },
            truncated: false,
            digest,
        };
    }

    let gen = scratch.prepare(n as usize);
    scratch.seen_gen[src as usize] = gen;
    scratch.g_score[src as usize] = 0.0;
    scratch.parent[src as usize] = u32::MAX;
    scratch.heap.push(HeapItem {
        key: heuristic_weight * lb0,
        node: src,
    });

    let mut steps_used = 0u64;
    let mut edge_visits = 0u64;
    let mut truncated = false;
    let mut found = false;

    while let Some(HeapItem { key: _, node: u }) = scratch.heap.pop() {
        if steps_used >= budget.max_steps {
            truncated = true;
            break;
        }
        steps_used += 1;
        if u == dst {
            found = true;
            break;
        }
        let gu = scratch.g_score[u as usize];
        let targets = graph.out_targets(u);
        let weights = graph.out_weights(u);
        edge_visits += targets.len() as u64;
        for (&v, &w) in targets.iter().zip(weights.iter()) {
            let vi = v as usize;
            let cand_g = gu + w as f64;
            let old_g = if scratch.seen_gen[vi] == gen {
                scratch.g_score[vi]
            } else {
                f64::INFINITY
            };
            if cand_g < old_g {
                scratch.seen_gen[vi] = gen;
                scratch.g_score[vi] = cand_g;
                scratch.parent[vi] = u;
                let f = cand_g + heuristic_weight * landmarks.lower_bound(v, dst);
                scratch.heap.push(HeapItem { key: f, node: v });
            }
        }
    }

    let (path, cost) = if found {
        let mut p = vec![dst];
        let mut cur = dst;
        while cur != src {
            let prev = scratch.parent[cur as usize];
            if prev == u32::MAX {
                break;
            }
            p.push(prev);
            cur = prev;
        }
        p.reverse();
        (Some(p), scratch.g_score[dst as usize])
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
        work: WorkAccounting {
            init_steps: 1,
            refine_steps: edge_visits,
            verify_steps: 0,
        },
        truncated,
        digest,
    }
}

/// Convenience wrapper allocating a one-shot [`AstarScratch`].
pub fn anytime_landmark_astar(
    graph: &WeightedCsr,
    landmarks: &LandmarkIndex,
    src: u32,
    dst: u32,
    heuristic_weight: f64,
    budget: Budget,
) -> AnytimeResult<PathSolution> {
    let mut scratch = AstarScratch::with_capacity(graph.num_nodes() as usize);
    anytime_landmark_astar_with_scratch(
        graph,
        landmarks,
        src,
        dst,
        heuristic_weight,
        budget,
        &mut scratch,
    )
}

/// Exact deterministic BFS shortest path from `src` to `dst` on `graph` while
/// excluding an optional broken undirected/directed link `broken = Some((a, b))`.
/// Supersedes the retired stochastic `turtle_ant` biological routing module on
/// single-host graphs (`O(V + E)` deterministic vs `O(ants * steps)` stochastic).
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
    let mut q = std::collections::VecDeque::new();
    visited[src as usize] = true;
    q.push_back(src);

    while let Some(u) = q.pop_front() {
        for &v in graph.out_targets(u) {
            if let Some((ba, bb)) = broken {
                if (u == ba && v == bb) || (graph.is_symmetric() && u == bb && v == ba) {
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
