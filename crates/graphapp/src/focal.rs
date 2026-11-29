//! `FocalLens` — Multi-lane bounded local subgraph cache, seam-line pivoting,
//! tick-based decay eviction, and `QuotientSketch` structural coarsening.
//!
//! Instead of scanning a full graph on every context switch, `FocalLens` keeps
//! up to `max_warm_lanes` compact `k`-hop induced ego-subgraphs warm in RAM:
//!
//! - **Fast focus switch (`focus_on`):** `O(1)` warm-lane hit if an existing
//!   lane already covers the requested seeds, otherwise `O(max_nodes * avg_deg)`
//!   bounded BFS extraction (microseconds even on million-node graphs).
//! - **Controlled decay behind the cursor (`tick_decay`):** inactive lanes
//!   decay exponentially (`salience *= decay_rate`) and automatically compress
//!   into a compact [`QuotientSketch`] upon eviction.
//! - **Continuous cross-lane comparison (`compare_lanes`,
//!   `compare_active_against_all`):** linear `O(|V_a| + |V_b|)` sorted-merge
//!   intersection, Jaccard similarity, and 1-hop bridge discovery.
//! - **Seam-line pivoting (`spawn_along_seam`):** materializes a new adjacent
//!   working subgraph seeded from the highest-scoring outgoing boundary seams.
//! - **Structural coarsening (`QuotientSketch`):** contracts a subgraph by
//!   `node_kind` into a fixed-size SHA-256 content-addressed summary with fast
//!   cosine+Jaccard shape matching (`sketch_similarity`).
//!
//! Zero external dependencies; strictly deterministic (no `HashMap` iteration
//! order anywhere on the semantic path).

use crate::csr::WeightedCsr;
use crate::sha256::sha256;
use std::collections::{BTreeMap, VecDeque};

/// An edge crossing *out* of a [`FocalSubgraph`] into the ambient graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamEdge {
    /// Source vertex index local to `FocalSubgraph::nodes`.
    pub local_u: u32,
    /// Source global vertex ID.
    pub global_u: u32,
    /// Destination global vertex ID outside the lane.
    pub global_v: u32,
    /// Edge weight.
    pub weight: f32,
    /// `node_kind` of the external destination vertex.
    pub dst_kind: u16,
    /// Deterministic ranking score combining edge weight and destination prior.
    pub bridge_score: f32,
}

/// One bounded, warm `k`-hop induced ego-subgraph ("working lane").
#[derive(Clone, Debug)]
pub struct FocalSubgraph {
    pub lane_id: u64,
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
    /// Current salience score (decays per tick when inactive; boosted on focus).
    pub salience: f32,
    pub created_tick: u64,
    pub last_active_tick: u64,
    /// Canonical SHA-256 digest of `(seeds, nodes, induced_edges)`.
    pub content_digest: [u8; 32],
}

impl FocalSubgraph {
    /// Extract a bounded `k`-hop ego-subgraph around `seeds` from `graph`.
    ///
    /// Hard-capped at `max_nodes` vertices so extraction latency is strictly
    /// bounded regardless of total graph size `N`.
    pub fn extract(
        lane_id: u64,
        graph: &WeightedCsr,
        seeds: &[u32],
        max_hops: u8,
        max_nodes: usize,
        tick: u64,
        seam_weight_bonus: f32,
    ) -> Self {
        let cap = max_nodes.max(1);
        let n = graph.num_nodes();

        let mut clean_seeds: Vec<u32> = seeds.iter().copied().filter(|&s| s < n).collect();
        clean_seeds.sort_unstable();
        clean_seeds.dedup();
        clean_seeds.truncate(cap);

        // Bounded BFS using BTreeMap for deterministic small working sets.
        let mut visited: BTreeMap<u32, u8> = BTreeMap::new();
        let mut queue: VecDeque<(u32, u8)> = VecDeque::new();
        for &s in &clean_seeds {
            if visited.len() >= cap {
                break;
            }
            visited.insert(s, 0);
            queue.push_back((s, 0));
        }

        while let Some((u, dist)) = queue.pop_front() {
            if dist >= max_hops || visited.len() >= cap {
                continue;
            }
            let targets = graph.out_targets(u);
            let weights = graph.out_weights(u);
            // Deterministic neighbor expansion prioritized by descending weight,
            // tie-broken by ascending vertex ID so bounded caps prefer strong ties.
            let mut nbrs: Vec<(u32, f32)> = targets
                .iter()
                .copied()
                .zip(weights.iter().copied())
                .collect();
            nbrs.sort_unstable_by(|a, b| {
                b.1.to_bits()
                    .cmp(&a.1.to_bits())
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (v, _) in nbrs {
                if visited.len() >= cap {
                    break;
                }
                if let std::collections::btree_map::Entry::Vacant(e) = visited.entry(v) {
                    e.insert(dist + 1);
                    queue.push_back((v, dist + 1));
                }
            }
        }

        let mut nodes = Vec::with_capacity(visited.len());
        let mut distances = Vec::with_capacity(visited.len());
        for (node, dist) in visited {
            nodes.push(node);
            distances.push(dist);
        }

        let mut induced_edges = Vec::new();
        let mut boundary_seams = Vec::new();

        for (local_u, &global_u) in nodes.iter().enumerate() {
            let targets = graph.out_targets(global_u);
            let weights = graph.out_weights(global_u);
            let src_kind = graph.node_kind(global_u);
            for (&global_v, &w) in targets.iter().zip(weights.iter()) {
                if let Ok(local_v) = nodes.binary_search(&global_v) {
                    induced_edges.push((local_u as u32, local_v as u32, w));
                } else {
                    let dst_kind = graph.node_kind(global_v);
                    let cross_kind_bonus = if dst_kind != src_kind {
                        seam_weight_bonus
                    } else {
                        1.0
                    };
                    let bridge_score = w * graph.node_weight(global_v) * cross_kind_bonus;
                    boundary_seams.push(SeamEdge {
                        local_u: local_u as u32,
                        global_u,
                        global_v,
                        weight: w,
                        dst_kind,
                        bridge_score,
                    });
                }
            }
        }

        boundary_seams.sort_unstable_by(|a, b| {
            b.bridge_score
                .to_bits()
                .cmp(&a.bridge_score.to_bits())
                .then_with(|| a.global_u.cmp(&b.global_u))
                .then_with(|| a.global_v.cmp(&b.global_v))
        });

        let content_digest = compute_subgraph_digest(&clean_seeds, &nodes, &induced_edges);

        FocalSubgraph {
            lane_id,
            seeds: clean_seeds,
            nodes,
            distances,
            induced_edges,
            boundary_seams,
            salience: 1.0,
            created_tick: tick,
            last_active_tick: tick,
            content_digest,
        }
    }

    /// Check whether this lane contains every requested seed vertex.
    pub fn covers_all_seeds(&self, seeds: &[u32]) -> bool {
        !seeds.is_empty() && seeds.iter().all(|s| self.nodes.binary_search(s).is_ok())
    }

    /// Check whether `global_v` is present in this lane.
    #[inline]
    pub fn contains_node(&self, global_v: u32) -> bool {
        self.nodes.binary_search(&global_v).is_ok()
    }

    /// Approximate heap memory footprint of this lane in bytes.
    pub fn bytes_footprint(&self) -> usize {
        self.seeds.len() * 4
            + self.nodes.len() * 4
            + self.distances.len()
            + self.induced_edges.len() * 12
            + self.boundary_seams.len() * std::mem::size_of::<SeamEdge>()
    }
}

fn compute_subgraph_digest(
    seeds: &[u32],
    nodes: &[u32],
    edges: &[(u32, u32, f32)],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(24 + seeds.len() * 4 + nodes.len() * 4 + edges.len() * 12);
    buf.extend_from_slice(b"graphapp-focal-v1");
    buf.extend_from_slice(&(seeds.len() as u32).to_le_bytes());
    for &s in seeds {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
    for &v in nodes {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(edges.len() as u32).to_le_bytes());
    for &(u, v, w) in edges {
        buf.extend_from_slice(&u.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        buf.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    sha256(&buf)
}

/// One contracted class supernode inside a [`QuotientSketch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperNode {
    pub class_id: u16,
    pub member_count: u32,
    pub total_weight: f32,
    /// Lowest-distance (tie-broken by highest weight / lowest ID) representative vertex.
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
/// Retains the coarse topological shape (class distribution, inter-class
/// transition weights, degree quartiles, motif counts) in a few hundred bytes
/// so cold lanes can be evicted while remaining searchable by shape.
#[derive(Clone, Debug)]
pub struct QuotientSketch {
    pub source_lane_id: u64,
    pub archived_tick: u64,
    pub seeds: Vec<u32>,
    pub supernodes: Vec<SuperNode>,
    pub superedges: Vec<SuperEdge>,
    /// `[num_nodes, num_edges, boundary_seams, distinct_classes]`.
    pub motif_signature: [u32; 4],
    pub digest: [u8; 32],
}

impl QuotientSketch {
    /// Contract a [`FocalSubgraph`] by vertex `node_kind` into a deterministic
    /// [`QuotientSketch`].
    pub fn from_subgraph(graph: &WeightedCsr, sub: &FocalSubgraph, tick: u64) -> Self {
        let mut local_deg = vec![0u32; sub.nodes.len()];
        for &(u, v, _) in &sub.induced_edges {
            local_deg[u as usize] += 1;
            local_deg[v as usize] += 1;
        }

        // Group local vertices by node_kind.
        let mut by_class: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
        for (local_idx, &global_v) in sub.nodes.iter().enumerate() {
            by_class
                .entry(graph.node_kind(global_v))
                .or_default()
                .push(local_idx);
        }

        let mut supernodes = Vec::with_capacity(by_class.len());
        for (class_id, members) in &by_class {
            let mut degs: Vec<u32> = members.iter().map(|&i| local_deg[i]).collect();
            degs.sort_unstable();
            let min_d = *degs.first().unwrap_or(&0);
            let med_d = degs[degs.len() / 2];
            let max_d = *degs.last().unwrap_or(&0);
            let sum_d: u32 = degs.iter().sum();

            let mut total_weight = 0.0f32;
            let mut best_exemplar = sub.nodes[members[0]];
            let mut best_key = (u8::MAX, 0u32, u32::MAX); // (dist, !weight_bits, global_id)
            for &local_idx in members {
                let gv = sub.nodes[local_idx];
                let w = graph.node_weight(gv);
                total_weight += w;
                let key = (sub.distances[local_idx], !w.to_bits(), gv);
                if key < best_key {
                    best_key = key;
                    best_exemplar = gv;
                }
            }

            supernodes.push(SuperNode {
                class_id: *class_id,
                member_count: members.len() as u32,
                total_weight,
                exemplar_global_id: best_exemplar,
                degree_signature: [min_d, med_d, max_d, sum_d],
            });
        }

        let mut edge_acc: BTreeMap<(u16, u16), (u32, f32)> = BTreeMap::new();
        for &(lu, lv, w) in &sub.induced_edges {
            let cu = graph.node_kind(sub.nodes[lu as usize]);
            let cv = graph.node_kind(sub.nodes[lv as usize]);
            let entry = edge_acc.entry((cu, cv)).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += w;
        }
        let superedges: Vec<SuperEdge> = edge_acc
            .into_iter()
            .map(|((src_class, dst_class), (edge_count, weight_sum))| SuperEdge {
                src_class,
                dst_class,
                edge_count,
                weight_sum,
            })
            .collect();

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
            supernodes,
            superedges,
            motif_signature,
            digest,
        }
    }

    /// Structural similarity in `[0.0, 1.0]` combining class-count cosine
    /// similarity (50%) and superedge-weight cosine similarity (50%).
    pub fn similarity(&self, other: &QuotientSketch) -> f32 {
        let node_sim = cosine_sorted_u16(
            self.supernodes
                .iter()
                .map(|s| (s.class_id, s.member_count as f64)),
            other
                .supernodes
                .iter()
                .map(|s| (s.class_id, s.member_count as f64)),
        );
        let edge_sim = cosine_sorted_pair(
            self.superedges
                .iter()
                .map(|e| ((e.src_class, e.dst_class), e.weight_sum as f64)),
            other
                .superedges
                .iter()
                .map(|e| ((e.src_class, e.dst_class), e.weight_sum as f64)),
        );
        if self.superedges.is_empty() && other.superedges.is_empty() {
            node_sim as f32
        } else {
            (0.5 * node_sim + 0.5 * edge_sim) as f32
        }
    }

    pub fn bytes_footprint(&self) -> usize {
        self.seeds.len() * 4
            + self.supernodes.len() * std::mem::size_of::<SuperNode>()
            + self.superedges.len() * std::mem::size_of::<SuperEdge>()
            + 64
    }
}

fn cosine_sorted_u16(
    a: impl Iterator<Item = (u16, f64)>,
    b: impl Iterator<Item = (u16, f64)>,
) -> f64 {
    let va: Vec<(u16, f64)> = a.collect();
    let vb: Vec<(u16, f64)> = b.collect();
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0f64;
    let na: f64 = va.iter().map(|(_, x)| x * x).sum();
    let nb: f64 = vb.iter().map(|(_, x)| x * x).sum();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    while i < va.len() && j < vb.len() {
        match va[i].0.cmp(&vb[j].0) {
            std::cmp::Ordering::Equal => {
                dot += va[i].1 * vb[j].1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
}

fn cosine_sorted_pair(
    a: impl Iterator<Item = ((u16, u16), f64)>,
    b: impl Iterator<Item = ((u16, u16), f64)>,
) -> f64 {
    let va: Vec<((u16, u16), f64)> = a.collect();
    let vb: Vec<((u16, u16), f64)> = b.collect();
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0f64;
    let na: f64 = va.iter().map(|(_, x)| x * x).sum();
    let nb: f64 = vb.iter().map(|(_, x)| x * x).sum();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    while i < va.len() && j < vb.len() {
        match va[i].0.cmp(&vb[j].0) {
            std::cmp::Ordering::Equal => {
                dot += va[i].1 * vb[j].1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
}

fn compute_sketch_digest(
    supernodes: &[SuperNode],
    superedges: &[SuperEdge],
    motif: [u32; 4],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + supernodes.len() * 32 + superedges.len() * 16);
    buf.extend_from_slice(b"graphapp-sketch-v1");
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

/// Cross-lane structural overlap and 1-hop bridge report.
#[derive(Clone, Debug)]
pub struct LaneOverlap {
    pub lane_a: u64,
    pub lane_b: u64,
    /// Global vertices present in both lanes (sorted).
    pub shared_nodes: Vec<u32>,
    /// `|A ∩ B| / |A ∪ B|`.
    pub jaccard: f32,
    /// Seam edges from `lane_a` that land directly inside `lane_b`.
    pub one_hop_bridges: Vec<SeamEdge>,
}

/// Configuration for [`FocalLens`].
#[derive(Clone, Copy, Debug)]
pub struct FocalLensConfig {
    pub max_warm_lanes: usize,
    pub max_sketches: usize,
    pub default_hops: u8,
    pub default_max_nodes: usize,
    /// Multiplicative salience decay applied per tick to inactive lanes (`0 < decay_rate < 1`).
    pub decay_rate: f32,
    /// Lanes decaying below this salience are automatically evicted to a [`QuotientSketch`].
    pub eviction_threshold: f32,
    /// Multiplier applied to seam edges crossing into a different `node_kind`.
    pub seam_weight_bonus: f32,
}

impl Default for FocalLensConfig {
    fn default() -> Self {
        FocalLensConfig {
            max_warm_lanes: 8,
            max_sketches: 64,
            default_hops: 2,
            default_max_nodes: 256,
            decay_rate: 0.85,
            eviction_threshold: 0.15,
            seam_weight_bonus: 1.5,
        }
    }
}

/// Multi-lane local working-graph manager with decay eviction and sketch archive.
#[derive(Clone, Debug)]
pub struct FocalLens {
    config: FocalLensConfig,
    tick: u64,
    next_lane_id: u64,
    active_lane_id: Option<u64>,
    warm_lanes: Vec<FocalSubgraph>,
    archived_sketches: Vec<QuotientSketch>,
}

impl FocalLens {
    pub fn new(config: FocalLensConfig) -> Self {
        assert!(config.max_warm_lanes >= 1, "max_warm_lanes must be >= 1");
        assert!(
            config.decay_rate > 0.0 && config.decay_rate <= 1.0,
            "decay_rate must be in (0.0, 1.0]"
        );
        FocalLens {
            config,
            tick: 0,
            next_lane_id: 1,
            active_lane_id: None,
            warm_lanes: Vec::with_capacity(config.max_warm_lanes),
            archived_sketches: Vec::new(),
        }
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn active_lane_id(&self) -> Option<u64> {
        self.active_lane_id
    }

    pub fn active_lane(&self) -> Option<&FocalSubgraph> {
        let id = self.active_lane_id?;
        self.warm_lanes.iter().find(|l| l.lane_id == id)
    }

    pub fn lane(&self, lane_id: u64) -> Option<&FocalSubgraph> {
        self.warm_lanes.iter().find(|l| l.lane_id == lane_id)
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

    /// Focus on `seeds`: returns an existing warm lane ID on cache hit (boosting
    /// its salience to `1.0`), or extracts a new bounded ego-subgraph in
    /// `O(max_nodes * avg_deg)`, evicting the coldest lane into a [`QuotientSketch`]
    /// if `warm_lanes` is at capacity.
    pub fn focus_on(
        &mut self,
        graph: &WeightedCsr,
        seeds: &[u32],
        hops: Option<u8>,
        max_nodes: Option<usize>,
    ) -> u64 {
        self.tick += 1;

        // Check for a warm hit covering all seeds (prefer highest salience).
        let mut best_hit: Option<(usize, u32)> = None;
        for (idx, lane) in self.warm_lanes.iter().enumerate() {
            if lane.covers_all_seeds(seeds) {
                let bits = lane.salience.to_bits();
                if best_hit.is_none_or(|(_, best_bits)| bits > best_bits) {
                    best_hit = Some((idx, bits));
                }
            }
        }
        if let Some((idx, _)) = best_hit {
            let lane = &mut self.warm_lanes[idx];
            lane.salience = 1.0;
            lane.last_active_tick = self.tick;
            let id = lane.lane_id;
            self.active_lane_id = Some(id);
            return id;
        }

        // Evict coldest lane if at capacity.
        if self.warm_lanes.len() >= self.config.max_warm_lanes {
            self.evict_coldest(graph);
        }

        let lane_id = self.next_lane_id;
        self.next_lane_id += 1;
        let sub = FocalSubgraph::extract(
            lane_id,
            graph,
            seeds,
            hops.unwrap_or(self.config.default_hops),
            max_nodes.unwrap_or(self.config.default_max_nodes),
            self.tick,
            self.config.seam_weight_bonus,
        );
        self.warm_lanes.push(sub);
        self.active_lane_id = Some(lane_id);
        lane_id
    }

    /// Advance one time step: decay salience of every non-active warm lane by
    /// `decay_rate`, automatically compressing & evicting any lane that falls
    /// below `eviction_threshold` into `archived_sketches`.
    ///
    /// Returns the IDs of evicted lanes.
    pub fn tick_decay(&mut self, graph: &WeightedCsr) -> Vec<u64> {
        self.tick += 1;
        let active = self.active_lane_id;
        let mut evicted_ids = Vec::new();
        let mut keep = Vec::with_capacity(self.warm_lanes.len());

        let lanes = std::mem::take(&mut self.warm_lanes);
        for mut lane in lanes {
            if Some(lane.lane_id) != active {
                lane.salience *= self.config.decay_rate;
            }
            if Some(lane.lane_id) != active && lane.salience < self.config.eviction_threshold {
                evicted_ids.push(lane.lane_id);
                let sketch = QuotientSketch::from_subgraph(graph, &lane, self.tick);
                self.push_sketch(sketch);
            } else {
                keep.push(lane);
            }
        }
        self.warm_lanes = keep;
        evicted_ids
    }

    /// Spawn a new working lane seeded from the top `top_k_seams` outgoing
    /// boundary seam targets of `from_lane_id`.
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

    /// Compare two warm lanes in linear `O(|V_a| + |V_b|)` time via sorted-merge
    /// intersection plus 1-hop seam bridge lookup.
    pub fn compare_lanes(&self, lane_a_id: u64, lane_b_id: u64) -> Option<LaneOverlap> {
        let a = self.lane(lane_a_id)?;
        let b = self.lane(lane_b_id)?;

        let mut shared_nodes = Vec::new();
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
        let union_len = a.nodes.len() + b.nodes.len() - shared_nodes.len();
        let jaccard = if union_len == 0 {
            0.0
        } else {
            shared_nodes.len() as f32 / union_len as f32
        };

        let one_hop_bridges: Vec<SeamEdge> = a
            .boundary_seams
            .iter()
            .copied()
            .filter(|s| b.contains_node(s.global_v))
            .collect();

        Some(LaneOverlap {
            lane_a: lane_a_id,
            lane_b: lane_b_id,
            shared_nodes,
            jaccard,
            one_hop_bridges,
        })
    }

    /// Compare the currently active lane against every other warm background lane.
    pub fn compare_active_against_all(&self) -> Vec<LaneOverlap> {
        let Some(active_id) = self.active_lane_id else {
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
                .to_bits()
                .cmp(&a.jaccard.to_bits())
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

    /// Match a warm lane's shape against all archived [`QuotientSketch`]es,
    /// returning up to `top_k` `(source_lane_id, similarity)` pairs sorted
    /// descending by similarity.
    pub fn match_archived_sketches(
        &self,
        graph: &WeightedCsr,
        lane_id: u64,
        top_k: usize,
    ) -> Vec<(u64, f32)> {
        let Some(probe) = self.compress_to_sketch(graph, lane_id) else {
            return Vec::new();
        };
        let mut scored: Vec<(u64, f32)> = self
            .archived_sketches
            .iter()
            .map(|sk| (sk.source_lane_id, probe.similarity(sk)))
            .collect();
        scored.sort_unstable_by(|a, b| {
            b.1.to_bits()
                .cmp(&a.1.to_bits())
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
        scored
    }

    fn evict_coldest(&mut self, graph: &WeightedCsr) {
        if self.warm_lanes.is_empty() {
            return;
        }
        let mut cold_idx = 0usize;
        let mut cold_key = (
            self.warm_lanes[0].salience.to_bits(),
            self.warm_lanes[0].last_active_tick,
            self.warm_lanes[0].lane_id,
        );
        for (i, lane) in self.warm_lanes.iter().enumerate().skip(1) {
            let key = (lane.salience.to_bits(), lane.last_active_tick, lane.lane_id);
            if key < cold_key {
                cold_key = key;
                cold_idx = i;
            }
        }
        let evicted = self.warm_lanes.remove(cold_idx);
        if self.active_lane_id == Some(evicted.lane_id) {
            self.active_lane_id = None;
        }
        let sketch = QuotientSketch::from_subgraph(graph, &evicted, self.tick);
        self.push_sketch(sketch);
    }

    fn push_sketch(&mut self, sketch: QuotientSketch) {
        if self.config.max_sketches == 0 {
            return;
        }
        if self.archived_sketches.len() >= self.config.max_sketches {
            self.archived_sketches.remove(0);
        }
        self.archived_sketches.push(sketch);
    }
}
