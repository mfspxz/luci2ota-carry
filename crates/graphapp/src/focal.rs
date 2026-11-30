//! `FocalLens` — Zero-allocation hot-path multi-lane local subgraph cache,
//! bitset-accelerated context comparison, seam-line pivoting, decay eviction,
//! and SIMD-accelerated `QuotientSketch` structural matching (SPEC-0005).
//!
//! Key architectural separations:
//! - **Warm context switch (`switch_warm`, `switch_by_seed`):** `O(1)` integer
//!   handle / slot swap — tens of nanoseconds, zero graph traversal.
//! - **Cold bounded view (`open_cold_view`, `focus_on`):** generation-stamped
//!   flat integer arrays + reusable [`FocalScratch`] + pre-sorted [`WeightedCsr`]
//!   adjacency + `O(1)` local-ID mapping (no `BTreeMap`, no per-query neighbor
//!   sorting, no `binary_search` on edges, lazy SHA-256 commitment).
//! - **Fast zero-allocation context comparison (`compare_lanes_fast`,
//!   `compare_active_fast`):** 256-bit Bloom prefilter (`POPCNT`) followed by
//!   exact sorted sparse-bitset `(word_idx, u64)` word intersection.
//! - **Two-stage structural summary matching (`match_sketches_simd`):**
//!   Stage 1 scans pre-normalized 32-float `SketchVec` signatures via AVX2+FMA
//!   (with scalar fallback); Stage 2 optionally reranks top candidates with
//!   exact class/superedge cosine similarity.
//! - **Graph-version safety:** warm caches track `graph.revision()` and
//!   automatically invalidate on revision changes.

use crate::csr::WeightedCsr;
use crate::sha256::sha256;
use crate::util::splitmix64;

/// Opaque warm-slot handle for `O(1)` context switching. It pins the slot to the
/// unique, never-reused `lane_id` it was issued for, so a handle that outlives its
/// lane (eviction or graph-revision invalidation) is rejected rather than silently
/// aliasing whichever lane now occupies the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneHandle {
    slot: usize,
    lane_id: u64,
}

/// Compact 32-float L2-normalized structural signature (128 bytes = 2 cache lines).
pub const SKETCH_DIM: usize = 32;

/// Scalar 32-float dot product (portable fallback & reference oracle).
#[inline]
pub fn dot32_scalar(a: &[f32; SKETCH_DIM], b: &[f32; SKETCH_DIM]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < SKETCH_DIM {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

/// AVX2+FMA 32-float dot product (4× 8-wide fused multiply-add + horizontal sum).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot32_avx2_fma_inner(a: &[f32; SKETCH_DIM], b: &[f32; SKETCH_DIM]) -> f32 {
    use std::arch::x86_64::*;
    let ptr_a = a.as_ptr();
    let ptr_b = b.as_ptr();

    let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr_a), _mm256_loadu_ps(ptr_b));
    let v1 = _mm256_mul_ps(_mm256_loadu_ps(ptr_a.add(8)), _mm256_loadu_ps(ptr_b.add(8)));
    let v2 = _mm256_fmadd_ps(
        _mm256_loadu_ps(ptr_a.add(16)),
        _mm256_loadu_ps(ptr_b.add(16)),
        v0,
    );
    let v3 = _mm256_fmadd_ps(
        _mm256_loadu_ps(ptr_a.add(24)),
        _mm256_loadu_ps(ptr_b.add(24)),
        v1,
    );
    let sum256 = _mm256_add_ps(v2, v3);
    let hi = _mm256_extractf128_ps(sum256, 1);
    let lo = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Runtime-dispatched SIMD 32-float dot product (AVX2+FMA on x86_64 when
/// available, scalar fallback otherwise).
#[inline]
pub fn dot32_simd(a: &[f32; SKETCH_DIM], b: &[f32; SKETCH_DIM]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA availability verified dynamically above;
            // `a` and `b` are fixed `[f32; 32]` references.
            return unsafe { dot32_avx2_fma_inner(a, b) };
        }
    }
    dot32_scalar(a, b)
}

/// Reusable generation-stamped traversal scratch buffer (`O(1)` reset per query).
#[derive(Clone, Debug, Default)]
pub struct FocalScratch {
    seen_gen: Vec<u32>,
    local_id: Vec<u32>,
    bfs_queue: Vec<(u32, u8)>,
    seam_dst_buf: Vec<u32>,
    cur_gen: u32,
}

impl FocalScratch {
    pub fn with_capacity(num_nodes: usize) -> Self {
        FocalScratch {
            seen_gen: vec![0; num_nodes],
            local_id: vec![0; num_nodes],
            bfs_queue: Vec::with_capacity(256),
            seam_dst_buf: Vec::with_capacity(512),
            cur_gen: 0,
        }
    }

    #[inline]
    fn prepare(&mut self, n: usize) -> u32 {
        if self.seen_gen.len() < n {
            self.seen_gen.resize(n, 0);
            self.local_id.resize(n, 0);
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        self.bfs_queue.clear();
        self.seam_dst_buf.clear();
        self.cur_gen
    }
}

/// An edge crossing *out* of a [`FocalSubgraph`] into the ambient graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamEdge {
    pub local_u: u32,
    pub global_u: u32,
    pub global_v: u32,
    pub weight: f32,
    pub dst_kind: u16,
    pub bridge_score: f32,
}

/// Compact sorted sparse bitset: `(word_index = node / 64, bitmask: u64)`.
/// Supports zero-allocation exact `|A ∩ B|` via hardware `POPCNT`.
#[derive(Clone, Debug, Default)]
pub struct SparseBitset {
    /// Fixed 256-bit hash signature for 3 ns disjointness rejection.
    pub sig: [u64; 4],
    /// Sorted `(word_idx, non-zero u64 mask)` words.
    pub words: Vec<(u32, u64)>,
}

impl SparseBitset {
    #[inline]
    fn sig_bit(v: u32) -> (usize, u64) {
        let h = splitmix64(v as u64);
        let word = ((h >> 6) & 3) as usize;
        let bit = 1u64 << (h & 63);
        (word, bit)
    }

    /// Build from an already-sorted slice of vertex IDs in `O(|V|)`.
    pub fn from_sorted_nodes(sorted_nodes: &[u32]) -> Self {
        let mut sig = [0u64; 4];
        let mut words: Vec<(u32, u64)> = Vec::with_capacity(sorted_nodes.len().min(64));
        for &v in sorted_nodes {
            let (sw, sb) = Self::sig_bit(v);
            sig[sw] |= sb;
            let w_idx = v >> 6;
            let mask = 1u64 << (v & 63);
            if let Some(last) = words.last_mut() {
                if last.0 == w_idx {
                    last.1 |= mask;
                    continue;
                }
            }
            words.push((w_idx, mask));
        }
        SparseBitset { sig, words }
    }

    /// `O(1)` 256-bit signature prefilter: returns `false` if disjoint is guaranteed.
    #[inline]
    pub fn may_intersect(&self, other: &SparseBitset) -> bool {
        ((self.sig[0] & other.sig[0])
            | (self.sig[1] & other.sig[1])
            | (self.sig[2] & other.sig[2])
            | (self.sig[3] & other.sig[3]))
            != 0
    }

    /// Zero-allocation exact intersection cardinality `|A ∩ B|` using `POPCNT`.
    #[inline]
    pub fn intersect_count(&self, other: &SparseBitset) -> u32 {
        if !self.may_intersect(other) {
            return 0;
        }
        let a = &self.words;
        let b = &other.words;
        let (mut i, mut j) = (0usize, 0usize);
        let mut count = 0u32;
        while i < a.len() && j < b.len() {
            let wa = a[i].0;
            let wb = b[j].0;
            if wa == wb {
                count += (a[i].1 & b[j].1).count_ones();
                i += 1;
                j += 1;
            } else if wa < wb {
                i += 1;
            } else {
                j += 1;
            }
        }
        count
    }

    /// `O(log W)` membership test.
    #[inline]
    pub fn contains(&self, v: u32) -> bool {
        let w_idx = v >> 6;
        let mask = 1u64 << (v & 63);
        match self.words.binary_search_by_key(&w_idx, |&(w, _)| w) {
            Ok(idx) => (self.words[idx].1 & mask) != 0,
            Err(_) => false,
        }
    }
}

/// Zero-allocation overlap summary returned by [`FocalLens::compare_lanes_fast`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FastOverlap {
    pub lane_a: u64,
    pub lane_b: u64,
    pub shared_count: u32,
    pub jaccard: f32,
    /// Number of distinct external seam targets of `lane_a` that land in `lane_b`.
    pub one_hop_bridge_targets: u32,
}

/// One bounded, warm `k`-hop induced ego-subgraph ("working lane").
#[derive(Clone, Debug)]
pub struct FocalSubgraph {
    pub lane_id: u64,
    pub graph_revision: u64,
    /// Canonical sorted seed vertices that anchored this lane.
    pub seeds: Vec<u32>,
    /// Canonical sorted global vertex IDs included in this lane.
    pub nodes: Vec<u32>,
    /// Hop distance from nearest seed, parallel to `nodes`.
    pub distances: Vec<u8>,
    /// Compact induced edges `(local_u, local_v, weight)` using indices into `nodes`.
    pub induced_edges: Vec<(u32, u32, f32)>,
    /// Boundary seam edges exiting this lane, sorted descending by `bridge_score`.
    pub boundary_seams: Vec<SeamEdge>,
    /// Sparse bitset + 256-bit signature of `nodes` for zero-alloc intersection.
    pub node_bits: SparseBitset,
    /// Sparse bitset + 256-bit signature of unique external seam target vertices.
    pub seam_target_bits: SparseBitset,
    /// Pre-normalized 32-float structural signature for instant SIMD matching.
    pub sig_vec: [f32; SKETCH_DIM],
    /// Exact edges scanned during cold extraction (explicit work accounting).
    pub edges_scanned: u64,
    /// Whether full induced edges and boundary seams were materialized for this lane.
    pub has_induced_edges: bool,
    /// Whether extraction hit `max_nodes` cap before exhausting `max_hops`.
    pub truncated: bool,
    pub salience: f32,
    pub created_tick: u64,
    pub last_active_tick: u64,
}

impl FocalSubgraph {
    /// Extract a bounded `k`-hop ego-subgraph using generation-stamped
    /// [`FocalScratch`] arrays and pre-sorted [`WeightedCsr`] adjacency.
    ///
    /// Zero `BTreeMap`, zero per-query neighbor sorting, zero `binary_search`
    /// during edge extraction, lazy SHA-256 commitment.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_with_scratch(
        lane_id: u64,
        graph: &WeightedCsr,
        seeds: &[u32],
        max_hops: u8,
        max_nodes: usize,
        tick: u64,
        seam_weight_bonus: f32,
        scratch: &mut FocalScratch,
    ) -> Self {
        let cap = max_nodes.max(1);
        let n = graph.num_nodes();
        let gen = scratch.prepare(n as usize);

        let mut clean_seeds: Vec<u32> = Vec::with_capacity(seeds.len());
        for &s in seeds {
            if s < n && !clean_seeds.contains(&s) {
                clean_seeds.push(s);
            }
        }
        clean_seeds.sort_unstable();
        clean_seeds.truncate(cap);

        let mut raw_nodes: Vec<(u32, u8)> = Vec::with_capacity(cap.min(256));
        for &s in &clean_seeds {
            if raw_nodes.len() >= cap {
                break;
            }
            scratch.seen_gen[s as usize] = gen;
            raw_nodes.push((s, 0));
            scratch.bfs_queue.push((s, 0));
        }

        let mut q_head = 0usize;
        let mut edges_scanned = 0u64;
        let mut truncated = false;

        // Adjacency lists in WeightedCsr are already pre-sorted descending by weight!
        while q_head < scratch.bfs_queue.len() {
            let (u, dist) = scratch.bfs_queue[q_head];
            q_head += 1;
            if dist >= max_hops {
                continue;
            }
            let targets = graph.out_targets(u);
            for &v in targets {
                edges_scanned += 1;
                let vi = v as usize;
                if scratch.seen_gen[vi] != gen {
                    if raw_nodes.len() >= cap {
                        truncated = true;
                        break;
                    }
                    scratch.seen_gen[vi] = gen;
                    raw_nodes.push((v, dist + 1));
                    scratch.bfs_queue.push((v, dist + 1));
                }
            }
            if raw_nodes.len() >= cap && truncated {
                break;
            }
        }

        // Canonical global vertex ordering.
        raw_nodes.sort_unstable_by_key(|&(v, _)| v);
        let m = raw_nodes.len();
        let mut nodes = Vec::with_capacity(m);
        let mut distances = Vec::with_capacity(m);
        for (local, &(gv, d)) in raw_nodes.iter().enumerate() {
            nodes.push(gv);
            distances.push(d);
            scratch.local_id[gv as usize] = local as u32;
        }

        let mut induced_edges = Vec::with_capacity(m * 4);
        let mut boundary_seams = Vec::with_capacity(m * 2);
        let mut sig_raw = [0.0f32; SKETCH_DIM];

        for (local_u, &global_u) in nodes.iter().enumerate() {
            let src_kind = graph.node_kind(global_u);
            // Hash node class into lower 16 lanes of structural signature.
            let kh = splitmix64(src_kind as u64);
            let k_lane = (kh & 15) as usize;
            let k_sign = if (kh & 16) == 0 { 1.0f32 } else { -1.0f32 };
            sig_raw[k_lane] += k_sign;

            let targets = graph.out_targets(global_u);
            let weights = graph.out_weights(global_u);
            for (&global_v, &w) in targets.iter().zip(weights.iter()) {
                edges_scanned += 1;
                let vi = global_v as usize;
                if scratch.seen_gen[vi] == gen {
                    let local_v = scratch.local_id[vi];
                    induced_edges.push((local_u as u32, local_v, w));
                    let dst_kind = graph.node_kind(global_v);
                    let eh = splitmix64(((src_kind as u64) << 16) | (dst_kind as u64));
                    let e_lane = 16 + ((eh % 12) as usize);
                    let e_sign = if (eh & 64) == 0 { 1.0f32 } else { -1.0f32 };
                    sig_raw[e_lane] += e_sign * w;
                } else {
                    let dst_kind = graph.node_kind(global_v);
                    let bonus = if dst_kind != src_kind {
                        seam_weight_bonus
                    } else {
                        1.0
                    };
                    let bridge_score = w * graph.node_weight(global_v) * bonus;
                    boundary_seams.push(SeamEdge {
                        local_u: local_u as u32,
                        global_u,
                        global_v,
                        weight: w,
                        dst_kind,
                        bridge_score,
                    });
                    scratch.seam_dst_buf.push(global_v);
                }
            }
        }

        boundary_seams.sort_unstable_by(|a, b| {
            b.bridge_score
                .total_cmp(&a.bridge_score)
                .then_with(|| a.global_u.cmp(&b.global_u))
                .then_with(|| a.global_v.cmp(&b.global_v))
        });

        let node_bits = SparseBitset::from_sorted_nodes(&nodes);
        scratch.seam_dst_buf.sort_unstable();
        scratch.seam_dst_buf.dedup();
        let seam_target_bits = SparseBitset::from_sorted_nodes(&scratch.seam_dst_buf);

        // Last 4 lanes encode log-scaled motif counts.
        sig_raw[28] = (nodes.len() as f32 + 1.0).ln();
        sig_raw[29] = (induced_edges.len() as f32 + 1.0).ln();
        sig_raw[30] = (boundary_seams.len() as f32 + 1.0).ln();
        sig_raw[31] = (scratch.seam_dst_buf.len() as f32 + 1.0).ln();
        normalize_sketch_vec(&mut sig_raw);

        FocalSubgraph {
            lane_id,
            graph_revision: graph.revision(),
            seeds: clean_seeds,
            nodes,
            distances,
            induced_edges,
            boundary_seams,
            node_bits,
            seam_target_bits,
            sig_vec: sig_raw,
            edges_scanned,
            has_induced_edges: true,
            truncated,
            salience: 1.0,
            created_tick: tick,
            last_active_tick: tick,
        }
    }

    /// Lightweight cold view extraction with BOTH `max_nodes` and hard
    /// `max_edge_scans` caps so a single high-degree hub vertex cannot exceed
    /// the caller's edge-processing work budget.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_light_bounded(
        lane_id: u64,
        graph: &WeightedCsr,
        seeds: &[u32],
        max_hops: u8,
        max_nodes: usize,
        max_edge_scans: u64,
        tick: u64,
        scratch: &mut FocalScratch,
    ) -> Self {
        let cap = max_nodes.max(1);
        let n = graph.num_nodes();
        let gen = scratch.prepare(n as usize);

        let mut clean_seeds: Vec<u32> = Vec::with_capacity(seeds.len());
        for &s in seeds {
            if s < n && !clean_seeds.contains(&s) {
                clean_seeds.push(s);
            }
        }
        clean_seeds.sort_unstable();
        clean_seeds.truncate(cap);

        let mut raw_nodes: Vec<(u32, u8)> = Vec::with_capacity(cap.min(256));
        for &s in &clean_seeds {
            if raw_nodes.len() >= cap {
                break;
            }
            scratch.seen_gen[s as usize] = gen;
            raw_nodes.push((s, 0));
            scratch.bfs_queue.push((s, 0));
        }

        let mut q_head = 0usize;
        let mut edges_scanned = 0u64;
        let mut truncated = false;

        'bfs: while q_head < scratch.bfs_queue.len() {
            let (u, dist) = scratch.bfs_queue[q_head];
            q_head += 1;
            if dist >= max_hops {
                continue;
            }
            let targets = graph.out_targets(u);
            for &v in targets {
                if edges_scanned >= max_edge_scans {
                    truncated = true;
                    break 'bfs;
                }
                edges_scanned += 1;
                let vi = v as usize;
                if scratch.seen_gen[vi] != gen {
                    if raw_nodes.len() >= cap {
                        truncated = true;
                        break 'bfs;
                    }
                    scratch.seen_gen[vi] = gen;
                    raw_nodes.push((v, dist + 1));
                    scratch.bfs_queue.push((v, dist + 1));
                }
            }
        }

        raw_nodes.sort_unstable_by_key(|&(v, _)| v);
        let m = raw_nodes.len();
        let mut nodes = Vec::with_capacity(m);
        let mut distances = Vec::with_capacity(m);
        let mut sig_raw = [0.0f32; SKETCH_DIM];
        for &(gv, d) in &raw_nodes {
            nodes.push(gv);
            distances.push(d);
            let kh = splitmix64(graph.node_kind(gv) as u64);
            let k_lane = (kh & 15) as usize;
            let k_sign = if (kh & 16) == 0 { 1.0f32 } else { -1.0f32 };
            sig_raw[k_lane] += k_sign;
        }
        sig_raw[28] = (m as f32 + 1.0).ln();
        normalize_sketch_vec(&mut sig_raw);
        let node_bits = SparseBitset::from_sorted_nodes(&nodes);

        FocalSubgraph {
            lane_id,
            graph_revision: graph.revision(),
            seeds: clean_seeds,
            nodes,
            distances,
            induced_edges: Vec::new(),
            boundary_seams: Vec::new(),
            node_bits,
            seam_target_bits: SparseBitset::default(),
            sig_vec: sig_raw,
            edges_scanned,
            has_induced_edges: false,
            truncated,
            salience: 1.0,
            created_tick: tick,
            last_active_tick: tick,
        }
    }

    /// Lightweight cold view extraction (bounded BFS + sorted `nodes` +
    /// `distances` + `SparseBitset` + `sig_vec`, skipping full induced-edge
    /// and seam materialization until explicitly requested).
    pub fn extract_light_with_scratch(
        lane_id: u64,
        graph: &WeightedCsr,
        seeds: &[u32],
        max_hops: u8,
        max_nodes: usize,
        tick: u64,
        scratch: &mut FocalScratch,
    ) -> Self {
        Self::extract_light_bounded(
            lane_id,
            graph,
            seeds,
            max_hops,
            max_nodes,
            u64::MAX,
            tick,
            scratch,
        )
    }

    /// Convenience wrapper allocating a fresh temporary scratch buffer.
    pub fn extract(
        lane_id: u64,
        graph: &WeightedCsr,
        seeds: &[u32],
        max_hops: u8,
        max_nodes: usize,
        tick: u64,
        seam_weight_bonus: f32,
    ) -> Self {
        let mut scratch = FocalScratch::with_capacity(graph.num_nodes() as usize);
        Self::extract_with_scratch(
            lane_id,
            graph,
            seeds,
            max_hops,
            max_nodes,
            tick,
            seam_weight_bonus,
            &mut scratch,
        )
    }

    /// Compute canonical SHA-256 commitment on demand (kept off the cold hot path).
    pub fn content_digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(
            32 + self.seeds.len() * 4 + self.nodes.len() * 4 + self.induced_edges.len() * 12,
        );
        buf.extend_from_slice(b"graphapp-focal-v2");
        buf.extend_from_slice(&self.graph_revision.to_le_bytes());
        buf.extend_from_slice(&(self.seeds.len() as u32).to_le_bytes());
        for &s in &self.seeds {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for &v in &self.nodes {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(self.induced_edges.len() as u32).to_le_bytes());
        for &(u, v, w) in &self.induced_edges {
            buf.extend_from_slice(&u.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            buf.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        sha256(&buf)
    }

    #[inline]
    pub fn covers_all_seeds(&self, seeds: &[u32]) -> bool {
        !seeds.is_empty() && seeds.iter().all(|&s| self.node_bits.contains(s))
    }

    #[inline]
    pub fn contains_node(&self, global_v: u32) -> bool {
        self.node_bits.contains(global_v)
    }

    pub fn bytes_footprint(&self) -> usize {
        self.seeds.len() * 4
            + self.nodes.len() * 4
            + self.distances.len()
            + self.induced_edges.len() * 12
            + self.boundary_seams.len() * std::mem::size_of::<SeamEdge>()
            + (self.node_bits.words.len() + self.seam_target_bits.words.len()) * 12
            + SKETCH_DIM * 4
    }
}

#[inline]
fn normalize_sketch_vec(v: &mut [f32; SKETCH_DIM]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// One contracted class supernode inside a [`QuotientSketch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperNode {
    pub class_id: u16,
    pub member_count: u32,
    pub total_weight: f32,
    pub exemplar_global_id: u32,
    /// `[min_deg, median_deg, max_deg, sum_deg]` within the induced subgraph.
    pub degree_signature: [u32; 4],
}

/// Aggregated directed superedge between two class IDs in a [`QuotientSketch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperEdge {
    pub src_class: u16,
    pub dst_class: u16,
    pub edge_count: u32,
    pub weight_sum: f32,
}

/// Compact class-contracted structural summary of a [`FocalSubgraph`].
///
/// Carries both a pre-normalized 32-float `sig_vec` (for sub-microsecond SIMD
/// candidate screening) and exact class-level `supernodes`/`superedges` (for
/// Stage-2 exact reranking and SHA-256 verification).
#[derive(Clone, Debug)]
pub struct QuotientSketch {
    pub source_lane_id: u64,
    pub archived_tick: u64,
    pub seeds: Vec<u32>,
    pub sig_vec: [f32; SKETCH_DIM],
    pub supernodes: Vec<SuperNode>,
    pub superedges: Vec<SuperEdge>,
    pub motif_signature: [u32; 4],
    pub digest: [u8; 32],
}

impl QuotientSketch {
    /// Contract a [`FocalSubgraph`] by vertex `node_kind` into a deterministic
    /// [`QuotientSketch`]. Uses sorted flat `Vec` grouping (zero `BTreeMap`).
    pub fn from_subgraph(graph: &WeightedCsr, sub: &FocalSubgraph, tick: u64) -> Self {
        let m = sub.nodes.len();
        let mut local_deg = vec![0u32; m];
        for &(u, v, _) in &sub.induced_edges {
            local_deg[u as usize] += 1;
            local_deg[v as usize] += 1;
        }

        // Sort local indices by (node_kind, local_idx) to avoid BTreeMap overhead.
        let mut by_kind: Vec<(u16, usize)> = (0..m)
            .map(|i| (graph.node_kind(sub.nodes[i]), i))
            .collect();
        by_kind.sort_unstable();

        let mut supernodes = Vec::new();
        let mut deg_scratch = Vec::new();
        let mut idx = 0usize;
        while idx < by_kind.len() {
            let class_id = by_kind[idx].0;
            let start = idx;
            while idx < by_kind.len() && by_kind[idx].0 == class_id {
                idx += 1;
            }
            let slice = &by_kind[start..idx];
            deg_scratch.clear();
            let mut total_weight = 0.0f32;
            let mut best_exemplar = sub.nodes[slice[0].1];
            let mut best_dist = u8::MAX;
            let mut best_w = f32::NEG_INFINITY;

            for &(_, li) in slice {
                deg_scratch.push(local_deg[li]);
                let gv = sub.nodes[li];
                let w = graph.node_weight(gv);
                let d = sub.distances[li];
                total_weight += w;
                let better = d < best_dist
                    || (d == best_dist
                        && (w.total_cmp(&best_w).is_gt()
                            || (w.total_cmp(&best_w).is_eq() && gv < best_exemplar)));
                if better {
                    best_dist = d;
                    best_w = w;
                    best_exemplar = gv;
                }
            }
            deg_scratch.sort_unstable();
            let min_d = deg_scratch[0];
            let med_d = deg_scratch[deg_scratch.len() / 2];
            let max_d = *deg_scratch.last().unwrap();
            let sum_d: u32 = deg_scratch.iter().sum();

            supernodes.push(SuperNode {
                class_id,
                member_count: slice.len() as u32,
                total_weight,
                exemplar_global_id: best_exemplar,
                degree_signature: [min_d, med_d, max_d, sum_d],
            });
        }

        let mut raw_se: Vec<(u16, u16, f32)> = Vec::with_capacity(sub.induced_edges.len());
        for &(lu, lv, w) in &sub.induced_edges {
            let cu = graph.node_kind(sub.nodes[lu as usize]);
            let cv = graph.node_kind(sub.nodes[lv as usize]);
            raw_se.push((cu, cv, w));
        }
        raw_se.sort_unstable_by_key(|&(a, b, _)| (a, b));
        let mut superedges = Vec::new();
        let mut ei = 0usize;
        while ei < raw_se.len() {
            let (sc, dc, _) = raw_se[ei];
            let mut count = 0u32;
            let mut wsum = 0.0f32;
            while ei < raw_se.len() && raw_se[ei].0 == sc && raw_se[ei].1 == dc {
                count += 1;
                wsum += raw_se[ei].2;
                ei += 1;
            }
            superedges.push(SuperEdge {
                src_class: sc,
                dst_class: dc,
                edge_count: count,
                weight_sum: wsum,
            });
        }

        let motif_signature = [
            sub.nodes.len() as u32,
            sub.induced_edges.len() as u32,
            sub.boundary_seams.len() as u32,
            supernodes.len() as u32,
        ];
        let digest = compute_sketch_digest(&supernodes, &superedges, motif_signature);

        QuotientSketch {
            source_lane_id: sub.lane_id,
            archived_tick: tick,
            seeds: sub.seeds.clone(),
            sig_vec: sub.sig_vec,
            supernodes,
            superedges,
            motif_signature,
            digest,
        }
    }

    /// Stage-1 fast SIMD similarity in `[-1.0, 1.0]` (clamped `[0.0, 1.0]`).
    #[inline]
    pub fn fast_similarity_simd(&self, probe_sig: &[f32; SKETCH_DIM]) -> f32 {
        dot32_simd(probe_sig, &self.sig_vec).clamp(0.0, 1.0)
    }

    /// Stage-1 scalar similarity (reference for SIMD differential check).
    #[inline]
    pub fn fast_similarity_scalar(&self, probe_sig: &[f32; SKETCH_DIM]) -> f32 {
        dot32_scalar(probe_sig, &self.sig_vec).clamp(0.0, 1.0)
    }

    /// Stage-2 exact class-distribution + superedge-weight cosine similarity in `[0.0, 1.0]`,
    /// using zero-allocation sorted merge over `supernodes` and `superedges`.
    pub fn similarity(&self, other: &QuotientSketch) -> f32 {
        let node_sim = {
            let a = &self.supernodes;
            let b = &other.supernodes;
            let (mut i, mut j) = (0usize, 0usize);
            let mut dot = 0.0f64;
            let na: f64 = a.iter().map(|s| (s.member_count as f64).powi(2)).sum();
            let nb: f64 = b.iter().map(|s| (s.member_count as f64).powi(2)).sum();
            if na == 0.0 || nb == 0.0 {
                0.0
            } else {
                while i < a.len() && j < b.len() {
                    match a[i].class_id.cmp(&b[j].class_id) {
                        std::cmp::Ordering::Equal => {
                            dot += (a[i].member_count as f64) * (b[j].member_count as f64);
                            i += 1;
                            j += 1;
                        }
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                    }
                }
                (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
            }
        };

        if self.superedges.is_empty() && other.superedges.is_empty() {
            return node_sim as f32;
        }

        let edge_sim = {
            let a = &self.superedges;
            let b = &other.superedges;
            let (mut i, mut j) = (0usize, 0usize);
            let mut dot = 0.0f64;
            let na: f64 = a.iter().map(|e| (e.weight_sum as f64).powi(2)).sum();
            let nb: f64 = b.iter().map(|e| (e.weight_sum as f64).powi(2)).sum();
            if na == 0.0 || nb == 0.0 {
                0.0
            } else {
                while i < a.len() && j < b.len() {
                    match (a[i].src_class, a[i].dst_class).cmp(&(b[j].src_class, b[j].dst_class)) {
                        std::cmp::Ordering::Equal => {
                            dot += (a[i].weight_sum as f64) * (b[j].weight_sum as f64);
                            i += 1;
                            j += 1;
                        }
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                    }
                }
                (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
            }
        };

        (0.5 * node_sim + 0.5 * edge_sim) as f32
    }

    pub fn bytes_footprint(&self) -> usize {
        self.seeds.len() * 4
            + SKETCH_DIM * 4
            + self.supernodes.len() * std::mem::size_of::<SuperNode>()
            + self.superedges.len() * std::mem::size_of::<SuperEdge>()
            + 64
    }
}

fn compute_sketch_digest(
    supernodes: &[SuperNode],
    superedges: &[SuperEdge],
    motif: [u32; 4],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + supernodes.len() * 32 + superedges.len() * 16);
    buf.extend_from_slice(b"graphapp-sketch-v2");
    for m in motif {
        buf.extend_from_slice(&m.to_le_bytes());
    }
    buf.extend_from_slice(&(supernodes.len() as u32).to_le_bytes());
    for sn in supernodes {
        buf.extend_from_slice(&sn.class_id.to_le_bytes());
        buf.extend_from_slice(&sn.member_count.to_le_bytes());
        buf.extend_from_slice(&sn.total_weight.to_bits().to_le_bytes());
        buf.extend_from_slice(&sn.exemplar_global_id.to_le_bytes());
        for d in sn.degree_signature {
            buf.extend_from_slice(&d.to_le_bytes());
        }
    }
    buf.extend_from_slice(&(superedges.len() as u32).to_le_bytes());
    for se in superedges {
        buf.extend_from_slice(&se.src_class.to_le_bytes());
        buf.extend_from_slice(&se.dst_class.to_le_bytes());
        buf.extend_from_slice(&se.edge_count.to_le_bytes());
        buf.extend_from_slice(&se.weight_sum.to_bits().to_le_bytes());
    }
    sha256(&buf)
}

/// Materialized cross-lane structural overlap and 1-hop bridge report.
#[derive(Clone, Debug)]
pub struct LaneOverlap {
    pub lane_a: u64,
    pub lane_b: u64,
    pub shared_nodes: Vec<u32>,
    pub jaccard: f32,
    pub one_hop_bridges: Vec<SeamEdge>,
}

/// Configuration for [`FocalLens`].
#[derive(Clone, Copy, Debug)]
pub struct FocalLensConfig {
    pub max_warm_lanes: usize,
    pub max_sketches: usize,
    pub default_hops: u8,
    pub default_max_nodes: usize,
    pub decay_rate: f32,
    pub eviction_threshold: f32,
    pub seam_weight_bonus: f32,
}

impl Default for FocalLensConfig {
    fn default() -> Self {
        FocalLensConfig {
            max_warm_lanes: 8,
            max_sketches: 64,
            default_hops: 2,
            default_max_nodes: 128,
            decay_rate: 0.85,
            eviction_threshold: 0.15,
            seam_weight_bonus: 1.5,
        }
    }
}

/// Multi-lane local working-graph manager with reusable scratch arrays,
/// `O(1)` warm handle switching, bitset comparison, and SIMD sketch screening.
#[derive(Clone, Debug)]
pub struct FocalLens {
    config: FocalLensConfig,
    tick: u64,
    next_lane_id: u64,
    active_slot: Option<usize>,
    cached_revision: u64,
    warm_lanes: Vec<FocalSubgraph>,
    /// Flat `O(1)` seed → warm slot index (`u16::MAX` = not cached).
    seed_to_slot: Vec<u16>,
    /// Contiguous SoA copy of archived `sig_vec`s for L1-hot SIMD scanning.
    archived_sigs: Vec<[f32; SKETCH_DIM]>,
    archived_sketches: Vec<QuotientSketch>,
    scratch: FocalScratch,
}

impl FocalLens {
    pub fn new(config: FocalLensConfig) -> Self {
        assert!(config.max_warm_lanes >= 1, "max_warm_lanes must be >= 1");
        assert!(
            config.max_warm_lanes < u16::MAX as usize,
            "max_warm_lanes must fit in u16"
        );
        assert!(
            config.decay_rate > 0.0 && config.decay_rate <= 1.0,
            "decay_rate must be in (0.0, 1.0]"
        );
        FocalLens {
            config,
            tick: 0,
            next_lane_id: 1,
            active_slot: None,
            cached_revision: 0,
            warm_lanes: Vec::with_capacity(config.max_warm_lanes),
            seed_to_slot: Vec::new(),
            archived_sigs: Vec::with_capacity(config.max_sketches),
            archived_sketches: Vec::with_capacity(config.max_sketches),
            scratch: FocalScratch::default(),
        }
    }

    /// Pre-size internal scratch and `O(1)` seed-lookup index for a graph of `n` nodes.
    /// Separates one-time indexing cost from per-query latency measurements.
    pub fn preallocate_for_graph(&mut self, graph: &WeightedCsr) {
        let n = graph.num_nodes() as usize;
        if self.seed_to_slot.len() < n {
            self.seed_to_slot.resize(n, u16::MAX);
        }
        if self.scratch.seen_gen.len() < n {
            self.scratch = FocalScratch::with_capacity(n);
        }
        if self.cached_revision != graph.revision() {
            self.invalidate_for_revision(graph.revision());
        }
    }

    /// Invalidate warm lanes when the underlying graph revision changes.
    pub fn invalidate_for_revision(&mut self, new_revision: u64) {
        if self.cached_revision == new_revision {
            return;
        }
        for lane in &self.warm_lanes {
            for &v in &lane.nodes {
                if (v as usize) < self.seed_to_slot.len() {
                    self.seed_to_slot[v as usize] = u16::MAX;
                }
            }
        }
        self.warm_lanes.clear();
        self.active_slot = None;
        self.cached_revision = new_revision;
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn active_lane_id(&self) -> Option<u64> {
        self.active_slot.map(|s| self.warm_lanes[s].lane_id)
    }

    pub fn active_handle(&self) -> Option<LaneHandle> {
        self.active_slot.map(|s| LaneHandle { slot: s, lane_id: self.warm_lanes[s].lane_id })
    }

    pub fn active_lane(&self) -> Option<&FocalSubgraph> {
        self.active_slot.map(|s| &self.warm_lanes[s])
    }

    pub fn lane(&self, lane_id: u64) -> Option<&FocalSubgraph> {
        self.warm_lanes.iter().find(|l| l.lane_id == lane_id)
    }

    pub fn handle_of(&self, lane_id: u64) -> Option<LaneHandle> {
        self.warm_lanes
            .iter()
            .position(|l| l.lane_id == lane_id)
            .map(|slot| LaneHandle { slot, lane_id })
    }

    pub fn warm_lanes(&self) -> &[FocalSubgraph] {
        &self.warm_lanes
    }

    pub fn archived_sketches(&self) -> &[QuotientSketch] {
        &self.archived_sketches
    }

    pub fn warm_bytes(&self) -> usize {
        self.warm_lanes.iter().map(|l| l.bytes_footprint()).sum()
    }

    /// **Warm `O(1)` context switch by integer handle (target: 50–500 ns).**
    /// Zero graph access, zero allocation, just updates active slot and salience.
    #[inline]
    pub fn switch_warm(&mut self, handle: LaneHandle) -> Option<u64> {
        let lane = self.warm_lanes.get_mut(handle.slot)?;
        if lane.lane_id != handle.lane_id {
            return None; // stale handle: its lane was evicted or invalidated
        }
        self.tick += 1;
        lane.salience = 1.0;
        lane.last_active_tick = self.tick;
        self.active_slot = Some(handle.slot);
        Some(lane.lane_id)
    }

    /// **Warm `O(1)` context switch by single seed vertex ID (target: 50–500 ns).**
    /// Returns `Some(lane_id)` if `seed` is already covered by a warm lane for
    /// `graph_revision`; returns `None` on cold miss without touching the graph.
    #[inline]
    pub fn switch_by_seed(&mut self, seed: u32, graph_revision: u64) -> Option<u64> {
        if self.cached_revision != graph_revision {
            return None;
        }
        let slot = *self.seed_to_slot.get(seed as usize)? as usize;
        if slot == u16::MAX as usize || slot >= self.warm_lanes.len() {
            return None;
        }
        let lane_id = self.warm_lanes[slot].lane_id;
        self.switch_warm(LaneHandle { slot, lane_id })
    }

    /// **Cold bounded ego-subgraph materialization (full induced edges + seams).**
    /// Extracts a fresh view using reusable generation-stamped scratch arrays,
    /// overwriting the coldest slot in place when `warm_lanes` is full.
    pub fn open_cold_view(
        &mut self,
        graph: &WeightedCsr,
        seeds: &[u32],
        hops: Option<u8>,
        max_nodes: Option<usize>,
    ) -> u64 {
        self.preallocate_for_graph(graph);
        self.tick += 1;

        let lane_id = self.next_lane_id;
        self.next_lane_id += 1;
        let sub = FocalSubgraph::extract_with_scratch(
            lane_id,
            graph,
            seeds,
            hops.unwrap_or(self.config.default_hops),
            max_nodes.unwrap_or(self.config.default_max_nodes),
            self.tick,
            self.config.seam_weight_bonus,
            &mut self.scratch,
        );
        self.install_lane(graph, sub)
    }

    /// **Lightweight cold bounded view (target: 5–20 µs for 128 nodes).**
    /// Extracts bounded `k`-hop node set, distances, `SparseBitset`, and
    /// `sig_vec` without materializing induced edges or full `QuotientSketch`
    /// on eviction (archives compact `sig_vec` directly).
    pub fn open_cold_view_light(
        &mut self,
        graph: &WeightedCsr,
        seeds: &[u32],
        hops: Option<u8>,
        max_nodes: Option<usize>,
    ) -> u64 {
        self.preallocate_for_graph(graph);
        self.tick += 1;

        let lane_id = self.next_lane_id;
        self.next_lane_id += 1;
        let sub = FocalSubgraph::extract_light_with_scratch(
            lane_id,
            graph,
            seeds,
            hops.unwrap_or(self.config.default_hops),
            max_nodes.unwrap_or(self.config.default_max_nodes),
            self.tick,
            &mut self.scratch,
        );
        self.install_lane(graph, sub)
    }

    fn install_lane(&mut self, graph: &WeightedCsr, sub: FocalSubgraph) -> u64 {
        let lane_id = sub.lane_id;
        let slot = if self.warm_lanes.len() >= self.config.max_warm_lanes {
            let cold_idx = self.find_coldest_slot();
            // Clear only the evicted lane's entries in seed_to_slot (no full rebuild!).
            for &v in &self.warm_lanes[cold_idx].nodes {
                if (v as usize) < self.seed_to_slot.len()
                    && self.seed_to_slot[v as usize] == cold_idx as u16
                {
                    self.seed_to_slot[v as usize] = u16::MAX;
                }
            }
            let evicted = std::mem::replace(&mut self.warm_lanes[cold_idx], sub);
            // ADV-07: vertices shared with a surviving lane were just cleared above;
            // restore ownership for every surviving lane (most recently active wins).
            let mut order: Vec<usize> = (0..self.warm_lanes.len()).filter(|&i| i != cold_idx).collect();
            order.sort_by_key(|&i| self.warm_lanes[i].last_active_tick);
            for i in order {
                for &v in &self.warm_lanes[i].nodes {
                    self.seed_to_slot[v as usize] = i as u16;
                }
            }
            let sketch = if evicted.has_induced_edges {
                QuotientSketch::from_subgraph(graph, &evicted, self.tick)
            } else {
                QuotientSketch {
                    source_lane_id: evicted.lane_id,
                    archived_tick: self.tick,
                    seeds: evicted.seeds,
                    sig_vec: evicted.sig_vec,
                    supernodes: Vec::new(),
                    superedges: Vec::new(),
                    motif_signature: [evicted.nodes.len() as u32, 0, 0, 0],
                    digest: [0u8; 32],
                }
            };
            self.push_sketch(sketch);
            cold_idx
        } else {
            let s = self.warm_lanes.len();
            self.warm_lanes.push(sub);
            s
        };

        for &v in &self.warm_lanes[slot].nodes {
            self.seed_to_slot[v as usize] = slot as u16;
        }
        self.active_slot = Some(slot);
        lane_id
    }

    fn find_coldest_slot(&self) -> usize {
        let mut cold_idx = 0usize;
        for i in 1..self.warm_lanes.len() {
            let a = &self.warm_lanes[i];
            let b = &self.warm_lanes[cold_idx];
            let cmp = a
                .salience
                .total_cmp(&b.salience)
                .then_with(|| a.last_active_tick.cmp(&b.last_active_tick))
                .then_with(|| a.lane_id.cmp(&b.lane_id));
            if cmp.is_lt() {
                cold_idx = i;
            }
        }
        cold_idx
    }

    /// Unified focus API: takes the `O(1)` warm path if already cached for
    /// `graph.revision()`, otherwise falls back to [`FocalLens::open_cold_view`].
    pub fn focus_on(
        &mut self,
        graph: &WeightedCsr,
        seeds: &[u32],
        hops: Option<u8>,
        max_nodes: Option<usize>,
    ) -> u64 {
        if self.cached_revision == graph.revision() {
            if seeds.len() == 1 {
                if let Some(id) = self.switch_by_seed(seeds[0], graph.revision()) {
                    return id;
                }
            } else if !seeds.is_empty() {
                let mut best_hit: Option<(usize, f32)> = None;
                for (idx, lane) in self.warm_lanes.iter().enumerate() {
                    if lane.covers_all_seeds(seeds)
                        && best_hit.is_none_or(|(_, best_s)| lane.salience.total_cmp(&best_s).is_gt())
                    {
                        best_hit = Some((idx, lane.salience));
                    }
                }
                if let Some((idx, _)) = best_hit {
                    let lane_id = self.warm_lanes[idx].lane_id;
                    return self.switch_warm(LaneHandle { slot: idx, lane_id }).unwrap();
                }
            }
        }
        self.open_cold_view(graph, seeds, hops, max_nodes)
    }

    /// Decay salience of inactive lanes by `decay_rate`, evicting lanes below
    /// `eviction_threshold` into `archived_sketches`.
    pub fn tick_decay(&mut self, graph: &WeightedCsr) -> Vec<u64> {
        self.tick += 1;
        let active_id = self.active_lane_id();
        let mut evicted_ids = Vec::new();
        let mut keep = Vec::with_capacity(self.warm_lanes.len());

        let lanes = std::mem::take(&mut self.warm_lanes);
        for mut lane in lanes {
            let is_active = Some(lane.lane_id) == active_id;
            if !is_active {
                lane.salience *= self.config.decay_rate;
            }
            if !is_active && lane.salience < self.config.eviction_threshold {
                evicted_ids.push(lane.lane_id);
                for &v in &lane.nodes {
                    if (v as usize) < self.seed_to_slot.len() {
                        self.seed_to_slot[v as usize] = u16::MAX;
                    }
                }
                let sketch = if lane.has_induced_edges {
                    QuotientSketch::from_subgraph(graph, &lane, self.tick)
                } else {
                    QuotientSketch {
                        source_lane_id: lane.lane_id,
                        archived_tick: self.tick,
                        seeds: lane.seeds,
                        sig_vec: lane.sig_vec,
                        supernodes: Vec::new(),
                        superedges: Vec::new(),
                        motif_signature: [lane.nodes.len() as u32, 0, 0, 0],
                        digest: [0u8; 32],
                    }
                };
                self.push_sketch(sketch);
            } else {
                keep.push(lane);
            }
        }

        self.warm_lanes = keep;
        self.rebuild_seed_slots(active_id);
        evicted_ids
    }

    /// Pivot along the top `top_k_seams` outgoing boundary seam targets of `from_lane_id`.
    pub fn spawn_along_seam(
        &mut self,
        graph: &WeightedCsr,
        from_lane_id: u64,
        top_k_seams: usize,
        hops: Option<u8>,
        max_nodes: Option<usize>,
    ) -> Option<u64> {
        let seeds: Vec<u32> = {
            let lane = self.lane(from_lane_id)?;
            if lane.boundary_seams.is_empty() {
                return None;
            }
            let mut targets = Vec::new();
            for seam in &lane.boundary_seams {
                if !targets.contains(&seam.global_v) {
                    targets.push(seam.global_v);
                    if targets.len() >= top_k_seams.max(1) {
                        break;
                    }
                }
            }
            targets
        };
        if seeds.is_empty() {
            return None;
        }
        Some(self.focus_on(graph, &seeds, hops, max_nodes))
    }

    /// **Zero-allocation fast context comparison (target: 1–5 µs for 8 lanes).**
    /// Uses 256-bit signature prefilter + exact sparse-bitset `POPCNT` merge.
    #[inline]
    pub fn compare_slots_fast(&self, slot_a: usize, slot_b: usize) -> Option<FastOverlap> {
        let a = self.warm_lanes.get(slot_a)?;
        let b = self.warm_lanes.get(slot_b)?;
        let shared = a.node_bits.intersect_count(&b.node_bits);
        let union_len = (a.nodes.len() + b.nodes.len()) as u32 - shared;
        let jaccard = if union_len == 0 {
            0.0
        } else {
            shared as f32 / union_len as f32
        };
        let bridges = a.seam_target_bits.intersect_count(&b.node_bits);
        Some(FastOverlap {
            lane_a: a.lane_id,
            lane_b: b.lane_id,
            shared_count: shared,
            jaccard,
            one_hop_bridge_targets: bridges,
        })
    }

    /// Compare active lane against all other warm lanes into a caller-supplied
    /// output buffer (**zero heap allocations**).
    pub fn compare_active_fast(&self, out: &mut Vec<FastOverlap>) {
        out.clear();
        let Some(active_slot) = self.active_slot else {
            return;
        };
        for slot in 0..self.warm_lanes.len() {
            if slot != active_slot {
                if let Some(ov) = self.compare_slots_fast(active_slot, slot) {
                    out.push(ov);
                }
            }
        }
        out.sort_unstable_by(|a, b| {
            b.jaccard
                .total_cmp(&a.jaccard)
                .then_with(|| b.one_hop_bridge_targets.cmp(&a.one_hop_bridge_targets))
                .then_with(|| a.lane_b.cmp(&b.lane_b))
        });
    }

    /// Materialized exact comparison returning shared node IDs and `SeamEdge`s.
    pub fn compare_lanes(&self, lane_a_id: u64, lane_b_id: u64) -> Option<LaneOverlap> {
        let a = self.lane(lane_a_id)?;
        let b = self.lane(lane_b_id)?;

        let mut shared_nodes = Vec::new();
        if a.node_bits.may_intersect(&b.node_bits) {
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.nodes.len() && j < b.nodes.len() {
                match a.nodes[i].cmp(&b.nodes[j]) {
                    std::cmp::Ordering::Equal => {
                        shared_nodes.push(a.nodes[i]);
                        i += 1;
                        j += 1;
                    }
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                }
            }
        }
        let union_len = a.nodes.len() + b.nodes.len() - shared_nodes.len();
        let jaccard = if union_len == 0 {
            0.0
        } else {
            shared_nodes.len() as f32 / union_len as f32
        };

        let one_hop_bridges: Vec<SeamEdge> = if a.seam_target_bits.may_intersect(&b.node_bits) {
            a.boundary_seams
                .iter()
                .copied()
                .filter(|s| b.contains_node(s.global_v))
                .collect()
        } else {
            Vec::new()
        };

        Some(LaneOverlap {
            lane_a: lane_a_id,
            lane_b: lane_b_id,
            shared_nodes,
            jaccard,
            one_hop_bridges,
        })
    }

    /// Materialized comparison of active lane against all other warm lanes.
    pub fn compare_active_against_all(&self) -> Vec<LaneOverlap> {
        let Some(active_id) = self.active_lane_id() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for lane in &self.warm_lanes {
            if lane.lane_id != active_id {
                if let Some(ov) = self.compare_lanes(active_id, lane.lane_id) {
                    out.push(ov);
                }
            }
        }
        out.sort_unstable_by(|a, b| {
            b.jaccard
                .total_cmp(&a.jaccard)
                .then_with(|| b.one_hop_bridges.len().cmp(&a.one_hop_bridges.len()))
                .then_with(|| a.lane_b.cmp(&b.lane_b))
        });
        out
    }

    /// Explicitly compute a [`QuotientSketch`] for a warm lane (without evicting it).
    pub fn compress_to_sketch(&self, graph: &WeightedCsr, lane_id: u64) -> Option<QuotientSketch> {
        let lane = self.lane(lane_id)?;
        Some(QuotientSketch::from_subgraph(graph, lane, self.tick))
    }

    /// **Stage-1 SIMD structural summary screen (target: 1–10 µs for 64 summaries).**
    /// Scans the contiguous SoA `archived_sigs` array using AVX2+FMA (or scalar
    /// fallback if `use_simd == false`), writing `(source_lane_id, sim)` into `out`
    /// with zero heap allocations.
    pub fn match_archived_sketches_fast(
        &self,
        probe_sig: &[f32; SKETCH_DIM],
        top_k: usize,
        use_simd: bool,
        out: &mut Vec<(u64, f32)>,
    ) {
        out.clear();
        for (idx, sig) in self.archived_sigs.iter().enumerate() {
            let s = if use_simd {
                dot32_simd(probe_sig, sig)
            } else {
                dot32_scalar(probe_sig, sig)
            }
            .clamp(0.0, 1.0);
            out.push((self.archived_sketches[idx].source_lane_id, s));
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(top_k);
    }

    /// Two-stage funnel: Stage 1 SIMD shortlist of `shortlist_k` sketches,
    /// Stage 2 exact `QuotientSketch::similarity` rerank to `top_k`.
    pub fn match_archived_sketches(
        &self,
        graph: &WeightedCsr,
        lane_id: u64,
        top_k: usize,
    ) -> Vec<(u64, f32)> {
        let Some(lane) = self.lane(lane_id) else {
            return Vec::new();
        };
        if self.archived_sketches.is_empty() {
            return Vec::new();
        }
        let shortlist_k = (top_k * 4).max(8).min(self.archived_sketches.len());
        let mut stage1: Vec<(usize, f32)> = self
            .archived_sigs
            .iter()
            .enumerate()
            .map(|(idx, sig)| (idx, dot32_simd(&lane.sig_vec, sig).clamp(0.0, 1.0)))
            .collect();
        stage1.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        stage1.truncate(shortlist_k);

        let probe = QuotientSketch::from_subgraph(graph, lane, self.tick);
        let mut scored: Vec<(u64, f32)> = stage1
            .into_iter()
            .map(|(idx, _)| {
                let sk = &self.archived_sketches[idx];
                (sk.source_lane_id, probe.similarity(sk))
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    fn rebuild_seed_slots(&mut self, active_id: Option<u64>) {
        self.active_slot = None;
        for (slot, lane) in self.warm_lanes.iter().enumerate() {
            if Some(lane.lane_id) == active_id {
                self.active_slot = Some(slot);
            }
            for &v in &lane.nodes {
                if (v as usize) < self.seed_to_slot.len() {
                    self.seed_to_slot[v as usize] = slot as u16;
                }
            }
        }
    }

    fn push_sketch(&mut self, sketch: QuotientSketch) {
        if self.config.max_sketches == 0 {
            return;
        }
        if self.archived_sketches.len() >= self.config.max_sketches {
            self.archived_sketches.remove(0);
            self.archived_sigs.remove(0);
        }
        self.archived_sigs.push(sketch.sig_vec);
        self.archived_sketches.push(sketch);
    }
}
