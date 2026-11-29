//! Portable, zero-dependency, dual-indexed weighted CSR graph (`WeightedCsr`).
//!
//! Stores both forward (out-edges) and reverse (in-edges) adjacency in flat
//! contiguous arrays, plus per-vertex `node_kind: u16` (ontology / community
//! class tag) and `node_weight: f32`. All synthetic graph builders use the
//! crate's deterministic `splitmix64` [`Rng`].

use crate::util::Rng;

/// Compact weighted directed graph in dual CSR (forward + reverse).
///
/// Memory footprint is `16 * N + 16 * E` bytes (~17.6 MB for 100k nodes and
/// 1M directed edges), making it portable across servers, edge devices, and
/// embedded targets.
#[derive(Clone, Debug)]
pub struct WeightedCsr {
    n: u32,
    out_offsets: Vec<u32>,
    out_targets: Vec<u32>,
    out_weights: Vec<f32>,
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
    /// Preserves edge order per source vertex; out-of-range endpoints or
    /// non-positive weights are rejected via assertion so downstream
    /// probabilistic/shortest-path routines can rely on strictly positive
    /// finite edge weights.
    pub fn from_weighted_edges(
        n: u32,
        edges: &[(u32, u32, f32)],
        node_kind: Vec<u16>,
        node_weight: Vec<f32>,
    ) -> Self {
        let nu = n as usize;
        assert_eq!(node_kind.len(), nu, "node_kind length must equal n");
        assert_eq!(node_weight.len(), nu, "node_weight length must equal n");

        let mut out_deg = vec![0u32; nu];
        let mut in_deg = vec![0u32; nu];
        let mut total_weight = 0.0f64;
        for &(s, t, w) in edges {
            assert!(s < n && t < n, "edge endpoint ({s}, {t}) out of range 0..{n}");
            assert!(
                w.is_finite() && w > 0.0,
                "edge weight must be finite and > 0.0, got {w}"
            );
            out_deg[s as usize] += 1;
            in_deg[t as usize] += 1;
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

        WeightedCsr {
            n,
            out_offsets,
            out_targets,
            out_weights,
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
    ///
    /// Each vertex connects to `intra_deg` random peers in its own community
    /// (higher weight `[1.5, 3.0]`) and `inter_deg` cross-community bridge
    /// peers (lower weight `[0.2, 0.8]`). Node `u`'s `node_kind` encodes its
    /// community id `(u / community_size) as u16`.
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
    pub fn num_edges(&self) -> usize {
        self.out_targets.len()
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

    /// Outgoing total edge weight sum (weighted degree) for vertex `u`.
    #[inline]
    pub fn out_weight_sum(&self, u: u32) -> f64 {
        self.out_weights(u).iter().map(|&w| w as f64).sum()
    }

    /// Total sum of all directed edge weights (graph volume) in `O(1)`.
    #[inline]
    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// Approximate heap footprint in bytes.
    pub fn bytes_footprint(&self) -> usize {
        self.out_offsets.len() * 4
            + self.out_targets.len() * 4
            + self.out_weights.len() * 4
            + self.in_offsets.len() * 4
            + self.in_sources.len() * 4
            + self.in_weights.len() * 4
            + self.node_kind.len() * 2
            + self.node_weight.len() * 4
    }
}
