//! Portable, zero-dependency, dual-indexed weighted CSR graph (`WeightedCsr`).
//!
//! Stores both forward (out-edges) and reverse (in-edges) adjacency in flat
//! contiguous arrays, with every vertex's outgoing adjacency pre-sorted ONCE at
//! build time by descending finite positive weight (tie-broken by ascending
//! target vertex ID) so hot traversal paths never allocate or re-sort.
//!
//! Also caches `out_weight_sum: Vec<f32>` (O(1) weighted degree), `total_weight`,
//! and a monotone `revision: u64` for graph-version cache invalidation.

use crate::util::Rng;

/// Unified dangling-node (zero out-degree) probability semantics shared across
/// all PageRank and Personalized PageRank solvers in `graphapp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DanglingMode {
    /// Drop mass leaving zero out-degree vertices (sub-stochastic / leaky).
    Leaky,
    /// Retain `(1 - alpha) * x[u]` at dangling vertex `u` (absorbing self-loop).
    SelfLoop,
    /// Redistribute total dangling mass uniformly across all `N` vertices
    /// (standard LDBC Graphalytics / Brin-Page PageRank semantics).
    UniformRedistribute,
}

impl DanglingMode {
    /// Alias matching `classes::PageRank`'s textbook redistribution name.
    #[allow(non_upper_case_globals)]
    pub const Redistribute: Self = Self::UniformRedistribute;
}

/// Compact weighted directed graph in dual CSR (forward + reverse).
///
/// Outgoing neighbors per vertex are pre-sorted descending by `weight.total_cmp()`,
/// then ascending by target vertex ID. Structural symmetry (`W = W^T`) is
/// verified once at build time and cached for `O(1)` precondition checks.
#[derive(Clone, Debug)]
pub struct WeightedCsr {
    n: u32,
    revision: u64,
    is_symmetric: bool,
    out_offsets: Vec<u32>,
    out_targets: Vec<u32>,
    out_weights: Vec<f32>,
    out_weight_sum: Vec<f64>,
    in_offsets: Vec<u32>,
    in_sources: Vec<u32>,
    in_weights: Vec<f32>,
    node_kind: Vec<u16>,
    node_weight: Vec<f32>,
    total_weight: f64,
}

impl WeightedCsr {
    /// Build a `WeightedCsr` from directed weighted edges `(src, dst, weight)`.
    ///
    /// Out-of-range endpoints or non-positive/non-finite weights are rejected.
    /// Outgoing adjacency per vertex is pre-sorted once by descending weight,
    /// tie-broken by ascending destination ID.
    pub fn from_weighted_edges(
        n: u32,
        edges: &[(u32, u32, f32)],
        node_kind: Vec<u16>,
        node_weight: Vec<f32>,
    ) -> Self {
        Self::from_weighted_edges_rev(n, 1, edges, node_kind, node_weight)
    }

    /// Build a `WeightedCsr` with an explicit graph `revision`.
    pub fn from_weighted_edges_rev(
        n: u32,
        revision: u64,
        edges: &[(u32, u32, f32)],
        node_kind: Vec<u16>,
        node_weight: Vec<f32>,
    ) -> Self {
        let nu = n as usize;
        assert_eq!(node_kind.len(), nu, "node_kind length must equal n");
        assert_eq!(node_weight.len(), nu, "node_weight length must equal n");
        for (idx, &nw) in node_weight.iter().enumerate() {
            assert!(
                nw.is_finite() && nw >= 0.0,
                "node_weight[{idx}] must be finite and >= 0.0, got {nw}"
            );
        }

        let mut out_deg = vec![0u32; nu];
        let mut in_deg = vec![0u32; nu];
        let mut out_weight_sum = vec![0.0f64; nu];
        let mut total_weight = 0.0f64;

        for &(s, t, w) in edges {
            assert!(s < n && t < n, "edge endpoint ({s}, {t}) out of range 0..{n}");
            assert!(
                w.is_finite() && w > 0.0,
                "edge weight must be finite and > 0.0, got {w}"
            );
            out_deg[s as usize] += 1;
            in_deg[t as usize] += 1;
            out_weight_sum[s as usize] += w as f64;
            total_weight += w as f64;
        }

        let mut out_offsets = vec![0u32; nu + 1];
        let mut in_offsets = vec![0u32; nu + 1];
        for i in 0..nu {
            out_offsets[i + 1] = out_offsets[i] + out_deg[i];
            in_offsets[i + 1] = in_offsets[i] + in_deg[i];
        }

        let e = edges.len();
        let mut out_targets = vec![0u32; e];
        let mut out_weights = vec![0.0f32; e];
        let mut in_sources = vec![0u32; e];
        let mut in_weights = vec![0.0f32; e];

        let mut out_cur = out_offsets[..nu].to_vec();
        let mut in_cur = in_offsets[..nu].to_vec();
        for &(s, t, w) in edges {
            let oi = out_cur[s as usize] as usize;
            out_targets[oi] = t;
            out_weights[oi] = w;
            out_cur[s as usize] += 1;

            let ii = in_cur[t as usize] as usize;
            in_sources[ii] = s;
            in_weights[ii] = w;
            in_cur[t as usize] += 1;
        }

        // Pre-sort every vertex's outgoing adjacency ONCE by descending weight,
        // tie-broken by ascending target ID, eliminating per-query sorting.
        let mut tmp: Vec<(u32, f32)> = Vec::new();
        for u in 0..nu {
            let start = out_offsets[u] as usize;
            let end = out_offsets[u + 1] as usize;
            let len = end - start;
            if len <= 1 {
                continue;
            }
            tmp.clear();
            for k in start..end {
                tmp.push((out_targets[k], out_weights[k]));
            }
            tmp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (offset, &(t, w)) in tmp.iter().enumerate() {
                out_targets[start + offset] = t;
                out_weights[start + offset] = w;
            }
        }

        // Compute exact symmetry (`W = W^T`) ONCE at build time with two reusable
        // scratch buffers (O(N + E) build, O(1) per query — fixes REG-PCG-253X).
        let mut is_symmetric = true;
        let mut a_buf: Vec<(u32, u32)> = Vec::new();
        let mut b_buf: Vec<(u32, u32)> = Vec::new();
        for u in 0..nu {
            let os = out_offsets[u] as usize;
            let oe = out_offsets[u + 1] as usize;
            let is_ = in_offsets[u] as usize;
            let ie = in_offsets[u + 1] as usize;
            if oe - os != ie - is_ {
                is_symmetric = false;
                break;
            }
            a_buf.clear();
            b_buf.clear();
            for k in os..oe {
                a_buf.push((out_targets[k], out_weights[k].to_bits()));
            }
            for k in is_..ie {
                b_buf.push((in_sources[k], in_weights[k].to_bits()));
            }
            a_buf.sort_unstable();
            b_buf.sort_unstable();
            if a_buf != b_buf {
                is_symmetric = false;
                break;
            }
        }

        WeightedCsr {
            n,
            revision,
            is_symmetric,
            out_offsets,
            out_targets,
            out_weights,
            out_weight_sum,
            in_offsets,
            in_sources,
            in_weights,
            node_kind,
            node_weight,
            total_weight,
        }
    }

    /// Build a symmetric (undirected) weighted graph by inserting both
    /// `(u, v, w)` and `(v, u, w)` for each undirected edge.
    pub fn from_undirected_edges(
        n: u32,
        edges: &[(u32, u32, f32)],
        node_kind: Vec<u16>,
        node_weight: Vec<f32>,
    ) -> Self {
        let mut directed = Vec::with_capacity(edges.len() * 2);
        for &(u, v, w) in edges {
            directed.push((u, v, w));
            if u != v {
                directed.push((v, u, w));
            }
        }
        Self::from_weighted_edges(n, &directed, node_kind, node_weight)
    }

    /// Return a shallow-cloned view bumped to a new `revision` (for version
    /// invalidation tests without rebuilding adjacency).
    pub fn with_revision(&self, revision: u64) -> Self {
        let mut g = self.clone();
        g.revision = revision;
        g
    }

    /// Deterministic random directed graph with fixed out-degree `deg` and
    /// positive weights in `[0.25, 4.0]`.
    pub fn synth_directed(n: u32, deg: u32, num_kinds: u16, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let kinds = num_kinds.max(1);
        let mut node_kind = Vec::with_capacity(n as usize);
        let mut node_weight = Vec::with_capacity(n as usize);
        for i in 0..n {
            node_kind.push((i as u16) % kinds);
            let w = 0.5 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 1.5;
            node_weight.push(w);
        }
        let mut edges = Vec::with_capacity((n as usize) * (deg as usize));
        for i in 0..n {
            for _ in 0..deg {
                let mut t = (rng.next_u64() % n as u64) as u32;
                if t == i && n > 1 {
                    t = (t + 1) % n;
                }
                let w = 0.25 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 3.75;
                edges.push((i, t, w));
            }
        }
        Self::from_weighted_edges(n, &edges, node_kind, node_weight)
    }

    /// Deterministic Stochastic Block Model (SBM) undirected graph with
    /// `num_communities` planted communities of equal size `community_size`.
    pub fn synth_sbm(
        num_communities: u32,
        community_size: u32,
        intra_deg: u32,
        inter_deg: u32,
        seed: u64,
    ) -> Self {
        assert!(num_communities >= 1 && community_size >= 2);
        let n = num_communities * community_size;
        let mut rng = Rng::new(seed);
        let mut node_kind = Vec::with_capacity(n as usize);
        let mut node_weight = vec![1.0f32; n as usize];
        for c in 0..num_communities {
            for _ in 0..community_size {
                node_kind.push(c as u16);
            }
        }
        for w in &mut node_weight {
            *w = 0.5 + ((rng.next_u64() & 0xFF) as f32 / 255.0);
        }

        let mut edges = Vec::with_capacity(n as usize * (intra_deg + inter_deg) as usize);
        for u in 0..n {
            let comm = u / community_size;
            let base = comm * community_size;
            for _ in 0..intra_deg {
                let mut v = base + (rng.next_u64() % community_size as u64) as u32;
                if v == u {
                    v = base + ((u - base + 1) % community_size);
                }
                let w = 1.5 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 1.5;
                edges.push((u, v, w));
            }
            if num_communities > 1 {
                for _ in 0..inter_deg {
                    let mut other_comm = (rng.next_u64() % num_communities as u64) as u32;
                    if other_comm == comm {
                        other_comm = (other_comm + 1) % num_communities;
                    }
                    let v = other_comm * community_size
                        + (rng.next_u64() % community_size as u64) as u32;
                    let w = 0.2 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 0.6;
                    edges.push((u, v, w));
                }
            }
        }
        Self::from_undirected_edges(n, &edges, node_kind, node_weight)
    }

    /// Skewed hub-heavy power-law-like directed graph (RMAT/Zipf style):
    /// 1% super-hub vertices absorb ~35% of destinations and emit high fan-out,
    /// stress-testing degree skew and hub cache behavior.
    pub fn synth_skewed_hubs(n: u32, avg_deg: u32, num_kinds: u16, seed: u64) -> Self {
        assert!(n >= 16);
        let mut rng = Rng::new(seed);
        let kinds = num_kinds.max(1);
        let hubs = (n / 100).max(4);
        let mut node_kind = Vec::with_capacity(n as usize);
        let mut node_weight = Vec::with_capacity(n as usize);
        for i in 0..n {
            node_kind.push((i as u16) % kinds);
            node_weight.push(if i < hubs { 3.0 } else { 1.0 });
        }
        let mut edges = Vec::with_capacity(n as usize * avg_deg as usize);
        for u in 0..n {
            let deg = if u < hubs {
                (avg_deg * 8).min(n - 1)
            } else if u % 5 == 0 {
                // Deliberate low/zero-degree tail nodes
                1
            } else {
                avg_deg
            };
            for _ in 0..deg {
                let r = rng.next_u64();
                let mut t = if r % 100 < 35 {
                    (rng.next_u64() % hubs as u64) as u32
                } else {
                    (rng.next_u64() % n as u64) as u32
                };
                if t == u {
                    t = (t + 1) % n;
                }
                let w = 0.25 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 3.75;
                edges.push((u, t, w));
            }
        }
        Self::from_weighted_edges(n, &edges, node_kind, node_weight)
    }

    /// Disconnected multi-component graph with isolated nodes for edge-case testing.
    pub fn synth_disconnected(components: u32, comp_size: u32, deg: u32, seed: u64) -> Self {
        assert!(components >= 2 && comp_size >= 4);
        let n = components * comp_size + 4; // +4 completely isolated vertices
        let mut rng = Rng::new(seed);
        let mut node_kind = vec![0u16; n as usize];
        let node_weight = vec![1.0f32; n as usize];
        let mut edges = Vec::new();
        for c in 0..components {
            let base = c * comp_size;
            for offset in 0..comp_size {
                let u = base + offset;
                node_kind[u as usize] = c as u16;
                for _ in 0..deg {
                    let mut v = base + (rng.next_u64() % comp_size as u64) as u32;
                    if v == u {
                        v = base + ((offset + 1) % comp_size);
                    }
                    edges.push((u, v, 1.0));
                }
            }
        }
        Self::from_undirected_edges(n, &edges, node_kind, node_weight)
    }

    /// Deterministic 2D clustered metric coordinates for TSP / spatial routing
    /// benchmarks (`splitmix64` seeded).
    pub fn synth_metric_points(n: usize, clusters: usize, seed: u64) -> Vec<(f64, f64)> {
        let mut rng = Rng::new(seed);
        let k = clusters.max(1);
        let mut centers = Vec::with_capacity(k);
        for _ in 0..k {
            let cx = ((rng.next_u64() & 0xFFFF_FFFF) as f64 / u32::MAX as f64) * 1000.0;
            let cy = ((rng.next_u64() & 0xFFFF_FFFF) as f64 / u32::MAX as f64) * 1000.0;
            centers.push((cx, cy));
        }
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let (cx, cy) = centers[i % k];
            let dx = (((rng.next_u64() & 0xFFFF_FFFF) as f64 / u32::MAX as f64) - 0.5) * 120.0;
            let dy = (((rng.next_u64() & 0xFFFF_FFFF) as f64 / u32::MAX as f64) - 0.5) * 120.0;
            pts.push((cx + dx, cy + dy));
        }
        pts
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.out_targets.len()
    }

    #[inline]
    pub fn out_offsets(&self) -> &[u32] {
        &self.out_offsets
    }

    #[inline]
    pub fn out_targets_all(&self) -> &[u32] {
        &self.out_targets
    }

    #[inline]
    pub fn in_offsets(&self) -> &[u32] {
        &self.in_offsets
    }

    #[inline]
    pub fn in_sources_all(&self) -> &[u32] {
        &self.in_sources
    }

    #[inline]
    pub fn out_targets(&self, u: u32) -> &[u32] {
        let i = u as usize;
        &self.out_targets[self.out_offsets[i] as usize..self.out_offsets[i + 1] as usize]
    }

    #[inline]
    pub fn out_weights(&self, u: u32) -> &[f32] {
        let i = u as usize;
        &self.out_weights[self.out_offsets[i] as usize..self.out_offsets[i + 1] as usize]
    }

    #[inline]
    pub fn in_sources(&self, u: u32) -> &[u32] {
        let i = u as usize;
        &self.in_sources[self.in_offsets[i] as usize..self.in_offsets[i + 1] as usize]
    }

    #[inline]
    pub fn in_weights(&self, u: u32) -> &[f32] {
        let i = u as usize;
        &self.in_weights[self.in_offsets[i] as usize..self.in_offsets[i + 1] as usize]
    }

    #[inline]
    pub fn out_degree(&self, u: u32) -> u32 {
        let i = u as usize;
        self.out_offsets[i + 1] - self.out_offsets[i]
    }

    #[inline]
    pub fn in_degree(&self, u: u32) -> u32 {
        let i = u as usize;
        self.in_offsets[i + 1] - self.in_offsets[i]
    }

    #[inline]
    pub fn node_kind(&self, u: u32) -> u16 {
        self.node_kind[u as usize]
    }

    #[inline]
    pub fn node_weight(&self, u: u32) -> f32 {
        self.node_weight[u as usize]
    }

    /// Precomputed outgoing total edge weight sum in `O(1)` (`f64` exact).
    #[inline]
    pub fn out_weight_sum(&self, u: u32) -> f64 {
        self.out_weight_sum[u as usize]
    }

    /// Precomputed outgoing total edge weight sum as `f32` in `O(1)`.
    #[inline]
    pub fn out_weight_sum_f32(&self, u: u32) -> f32 {
        self.out_weight_sum[u as usize] as f32
    }

    /// Total sum of all directed edge weights (graph volume) in `O(1)`.
    #[inline]
    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// Exact structural symmetry check (`W[u][v] == W[v][u]` for all edges) in `O(1)`.
    /// Computed once at CSR construction time; required precondition for SPD solvers.
    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric
    }

    /// Barabasi-Albert preferential-attachment undirected scale-free graph
    /// (irregular heavy-tailed degree distribution; non-SBM benchmark workload).
    pub fn synth_barabasi_albert(n: u32, m_attach: usize, seed: u64) -> Self {
        let m = m_attach.max(1);
        let init = (m + 1).min(n as usize);
        let mut rng = Rng::new(seed);
        let mut edges: Vec<(u32, u32, f32)> = Vec::with_capacity(n as usize * m);
        // Stub pool: vertex u appears deg(u) times for O(1) preferential sampling.
        let mut stubs: Vec<u32> = Vec::with_capacity(n as usize * m * 2);

        for u in 0..init as u32 {
            for v in (u + 1)..init as u32 {
                edges.push((u, v, 1.0));
                stubs.push(u);
                stubs.push(v);
            }
        }

        let mut chosen = Vec::with_capacity(m);
        for u in init as u32..n {
            chosen.clear();
            let mut tries = 0usize;
            while chosen.len() < m && tries < m * 16 {
                tries += 1;
                let target = if stubs.is_empty() {
                    (rng.next_u64() % u as u64) as u32
                } else {
                    stubs[(rng.next_u64() as usize) % stubs.len()]
                };
                if target != u && !chosen.contains(&target) {
                    chosen.push(target);
                }
            }
            for &t in &chosen {
                edges.push((u, t, 1.0));
                stubs.push(u);
                stubs.push(t);
            }
        }

        let node_kind = (0..n).map(|i| (i % 8) as u16).collect();
        let node_weight = vec![1.0f32; n as usize];
        Self::from_undirected_edges(n, &edges, node_kind, node_weight)
    }

    /// Watts-Strogatz small-world undirected graph (high clustering + short
    /// random shortcuts — irregular non-SBM topology for routing & clustering).
    pub fn synth_watts_strogatz(n: u32, k_even: u32, rewire_prob: f64, seed: u64) -> Self {
        assert!(n >= 6);
        let half_k = (k_even / 2).max(1).min((n - 1) / 2);
        let mut rng = Rng::new(seed);
        let mut edges: Vec<(u32, u32, f32)> = Vec::with_capacity(n as usize * half_k as usize);
        for u in 0..n {
            for step in 1..=half_k {
                let mut v = (u + step) % n;
                let p = (rng.next_u64() & 0xFFFF_FFFF) as f64 / u32::MAX as f64;
                if p < rewire_prob {
                    let mut cand = (rng.next_u64() % n as u64) as u32;
                    if cand == u {
                        cand = (cand + 1) % n;
                    }
                    v = cand;
                }
                edges.push((u, v, 1.0));
            }
        }
        let node_kind = (0..n).map(|i| (i % 8) as u16).collect();
        let node_weight = vec![1.0f32; n as usize];
        Self::from_undirected_edges(n, &edges, node_kind, node_weight)
    }

    /// Canonical real-world Zachary Karate Club undirected network (34 nodes,
    /// 78 undirected edges — famous real-world irregular social graph benchmark).
    pub fn karate_club() -> Self {
        const EDGES: &[(u32, u32)] = &[
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11),
            (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31), (1, 2), (1, 3), (1, 7), (1, 13),
            (1, 17), (1, 19), (1, 21), (1, 30), (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27),
            (2, 28), (2, 32), (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
            (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32),
            (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32), (22, 33),
            (23, 25), (23, 27), (23, 29), (23, 32), (23, 33), (24, 25), (24, 27), (24, 31),
            (25, 31), (26, 29), (26, 33), (27, 33), (28, 31), (28, 33), (29, 32), (29, 33),
            (30, 32), (30, 33), (31, 32), (31, 33), (32, 33),
        ];
        let weighted: Vec<(u32, u32, f32)> = EDGES.iter().map(|&(u, v)| (u, v, 1.0)).collect();
        Self::from_undirected_edges(34, &weighted, vec![0; 34], vec![1.0; 34])
    }

    /// Approximate heap footprint in bytes.
    pub fn bytes_footprint(&self) -> usize {
        self.out_offsets.len() * 4
            + self.out_targets.len() * 4
            + self.out_weights.len() * 4
            + self.out_weight_sum.len() * 8
            + self.in_offsets.len() * 4
            + self.in_sources.len() * 4
            + self.in_weights.len() * 4
            + self.node_kind.len() * 2
            + self.node_weight.len() * 4
    }
}
