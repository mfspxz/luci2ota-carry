//! Specialized numerical graph kernels separating numerical state from actor
//! metadata (SPEC-0005 §1, #4, #5, #6, #7):
//!
//! - [`DensePullPageRank`]: pure CSR dense-pull PageRank (zero mailboxes, zero
//!   random writes, sequential output slices) with runtime-dispatched AVX2+FMA
//!   and scalar fallback, plus multi-worker parallel execution.
//! - [`bfs_adaptive`] / [`bfs_push_only`] / [`bfs_pull_only`]: Ligra-style
//!   direction-switching traversal that picks sparse-push vs dense-pull based
//!   on active frontier volume while producing identical exact BFS distances.

use crate::csr::{DanglingMode, WeightedCsr};

/// Raw pointer wrapper so persistent workers can share disjointly-written buffers.
/// Soundness rests on the barrier protocol in [`DensePullPageRank::run_parallel_simd`]:
/// within a phase each worker writes only its own chunk, and cross-chunk reads happen
/// only after a barrier that follows every write to the buffer being read.
#[derive(Clone, Copy)]
struct SharedBuf(*mut f32);
impl SharedBuf {
    /// Accessor (not field access) so closures capture the `Send` wrapper, not the raw pointer.
    fn ptr(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: see type docs; access is partitioned by chunk and ordered by `Barrier`.
unsafe impl Send for SharedBuf {}
unsafe impl Sync for SharedBuf {}

/// Measured crossover (release bench, 2 workers, spec0005 §3, round 1g): barrier cost beats the
/// parallel gain at 10k nodes / 100k edges (0.95x) but wins at 100k / 1M edges (1.42x). Below this
/// edge count the sequential SIMD path is used.
pub const PARALLEL_MIN_EDGES: u64 = 500_000;

/// Pure numerical CSR state for dense-pull PageRank (no actor mailboxes, no
/// message allocation, sequential writes only).
#[derive(Clone, Debug)]
pub struct DensePullPageRank {
    n: usize,
    graph_revision: u64,
    damping: f32,
    dangling_mode: DanglingMode,
    inv_out_deg: Vec<f32>,
    rank: Vec<f32>,
    contrib: Vec<f32>,
    next_rank: Vec<f32>,
    ticks_done: u64,
}

impl DensePullPageRank {
    /// Allocate numerical arrays for `graph` (`16 * N` bytes total). Dangling vertices
    /// use [`DanglingMode::Leaky`] unless changed with [`Self::with_dangling_mode`].
    pub fn new(graph: &WeightedCsr, damping: f32) -> Self {
        let n = graph.num_nodes() as usize;
        assert!(n <= i32::MAX as usize, "DensePullPageRank requires n <= i32::MAX for AVX2 gather");
        let init_rank = if n == 0 { 0.0 } else { 1.0 / n as f32 };
        let mut inv_out_deg = vec![0.0f32; n];
        for (u, slot) in inv_out_deg.iter_mut().enumerate() {
            let deg = graph.out_degree(u as u32);
            if deg > 0 {
                *slot = 1.0 / deg as f32;
            }
        }
        DensePullPageRank {
            n,
            graph_revision: graph.revision(),
            damping,
            dangling_mode: DanglingMode::Leaky,
            inv_out_deg,
            rank: vec![init_rank; n],
            contrib: vec![0.0; n],
            next_rank: vec![0.0; n],
            ticks_done: 0,
        }
    }

    /// Select the dangling-vertex semantics (shared with `DzigPageRank` and the exact oracle).
    pub fn with_dangling_mode(mut self, mode: DanglingMode) -> Self {
        self.dangling_mode = mode;
        self
    }

    pub fn ranks(&self) -> &[f32] {
        &self.rank
    }

    pub fn ticks_done(&self) -> u64 {
        self.ticks_done
    }

    /// Run `ticks` iterations using sequential scalar dense-pull.
    /// Returns total edge traversals (`ticks * E`).
    pub fn run_scalar(&mut self, graph: &WeightedCsr, ticks: u64) -> u64 {
        assert_eq!(graph.num_nodes() as usize, self.n, "DensePullPageRank node count mismatch");
        assert_eq!(graph.revision(), self.graph_revision, "DensePullPageRank graph revision mismatch");
        let e = graph.num_edges() as u64;
        for _ in 0..ticks {
            self.step_inner(graph, false);
        }
        ticks * e
    }

    /// Run `ticks` iterations using AVX2 (where available) and `workers` persistent
    /// threads over disjoint destination ranges. Threads are spawned once per call and
    /// synchronized with two barriers per tick, so spawn cost is amortized over all ticks.
    /// Returns total edge traversals (`ticks * E`).
    pub fn run_parallel_simd(&mut self, graph: &WeightedCsr, ticks: u64, workers: usize) -> u64 {
        assert_eq!(graph.num_nodes() as usize, self.n, "DensePullPageRank node count mismatch");
        assert_eq!(graph.revision(), self.graph_revision, "DensePullPageRank graph revision mismatch");
        let e = graph.num_edges() as u64;
        let n = self.n;
        if workers <= 1 || n < 1024 || e < PARALLEL_MIN_EDGES || ticks == 0 {
            for _ in 0..ticks {
                self.step_inner(graph, true);
            }
            return ticks * e;
        }
        let chunk = n.div_ceil(workers.min(n));
        let w = n.div_ceil(chunk);
        let barrier = std::sync::Barrier::new(w);
        let partials: Vec<std::sync::atomic::AtomicU64> =
            (0..w).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        let (base, d, mode) = ((1.0 - self.damping) / n as f32, self.damping, self.dangling_mode);
        let in_offsets = graph.in_offsets();
        let in_sources = graph.in_sources_all();
        let inv = &self.inv_out_deg[..];
        let contrib_p = SharedBuf(self.contrib.as_mut_ptr());
        let (rank_p, next_p) = (SharedBuf(self.rank.as_mut_ptr()), SharedBuf(self.next_rank.as_mut_ptr()));
        let (barrier, partials) = (&barrier, &partials[..]);

        std::thread::scope(|scope| {
            for idx in 0..w {
                scope.spawn(move || {
                    let (start, end) = (idx * chunk, ((idx + 1) * chunk).min(n));
                    let (mut cur, mut nxt) = (rank_p, next_p);
                    for _ in 0..ticks {
                        // SAFETY: phase 1 touches only this worker's chunk of `contrib`
                        // and reads only its own chunk of `cur`.
                        let (cur_c, contrib_c) = unsafe {
                            (
                                std::slice::from_raw_parts(cur.ptr().add(start), end - start),
                                std::slice::from_raw_parts_mut(contrib_p.ptr().add(start), end - start),
                            )
                        };
                        mul_slice_simd(cur_c, &inv[start..end], contrib_c);
                        if mode == DanglingMode::UniformRedistribute {
                            let part = dangling_sum(cur_c, &inv[start..end]);
                            partials[idx].store(part.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        }
                        barrier.wait(); // every `contrib` chunk (and partial) is now written
                        let uniform_term = if mode == DanglingMode::UniformRedistribute {
                            let total: f64 = partials
                                .iter()
                                .map(|p| f64::from_bits(p.load(std::sync::atomic::Ordering::Relaxed)))
                                .sum();
                            d * (total as f32) / n as f32
                        } else {
                            0.0
                        };
                        // SAFETY: all writes to `contrib` happened-before the barrier and none
                        // happen again until after the second barrier; `nxt` is written only in
                        // this worker's chunk.
                        let (contrib_all, dst) = unsafe {
                            (
                                std::slice::from_raw_parts(contrib_p.ptr() as *const f32, n),
                                std::slice::from_raw_parts_mut(nxt.ptr().add(start), end - start),
                            )
                        };
                        pull_range(start, in_offsets, in_sources, contrib_all, dst, base, d, true);
                        finish_chunk(mode, d, uniform_term, dst, cur_c, &inv[start..end]);
                        barrier.wait(); // all `nxt` chunks written; `contrib` free for reuse
                        std::mem::swap(&mut cur, &mut nxt);
                    }
                });
            }
        });
        if ticks % 2 == 1 {
            std::mem::swap(&mut self.rank, &mut self.next_rank);
        }
        self.ticks_done += ticks;
        ticks * e
    }

    fn step_inner(&mut self, graph: &WeightedCsr, use_simd: bool) {
        let n = self.n;
        if n == 0 {
            self.ticks_done += 1;
            return;
        }
        let base = (1.0 - self.damping) / n as f32;
        let d = self.damping;

        if use_simd {
            mul_slice_simd(&self.rank, &self.inv_out_deg, &mut self.contrib);
        } else {
            mul_slice_scalar(&self.rank, &self.inv_out_deg, &mut self.contrib);
        }
        let uniform_term = if self.dangling_mode == DanglingMode::UniformRedistribute {
            d * (dangling_sum(&self.rank, &self.inv_out_deg) as f32) / n as f32
        } else {
            0.0
        };
        pull_range(
            0,
            graph.in_offsets(),
            graph.in_sources_all(),
            &self.contrib,
            &mut self.next_rank,
            base,
            d,
            use_simd,
        );
        finish_chunk(
            self.dangling_mode,
            d,
            uniform_term,
            &mut self.next_rank,
            &self.rank,
            &self.inv_out_deg,
        );
        std::mem::swap(&mut self.rank, &mut self.next_rank);
        self.ticks_done += 1;
    }
}

/// Total rank held by dangling vertices (`inv_out_deg == 0`), accumulated in `f64`.
fn dangling_sum(rank: &[f32], inv: &[f32]) -> f64 {
    rank.iter().zip(inv).filter(|(_, &i)| i == 0.0).map(|(&r, _)| r as f64).sum()
}

/// Apply dangling semantics after the pull: uniform redistribution adds the same term to
/// every vertex; a self-loop returns a dangling vertex's damped rank to itself.
fn finish_chunk(
    mode: DanglingMode,
    d: f32,
    uniform_term: f32,
    dst: &mut [f32],
    cur: &[f32],
    inv: &[f32],
) {
    match mode {
        DanglingMode::Leaky => {}
        DanglingMode::UniformRedistribute => dst.iter_mut().for_each(|x| *x += uniform_term),
        DanglingMode::SelfLoop => {
            for ((x, &r), &i) in dst.iter_mut().zip(cur).zip(inv) {
                if i == 0.0 {
                    *x += d * r;
                }
            }
        }
    }
}

#[inline]
fn mul_slice_scalar(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = x * y;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_slice_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let po = out.as_mut_ptr();
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        _mm256_storeu_ps(po.add(i), _mm256_mul_ps(va, vb));
        i += 8;
    }
    while i < n {
        *po.add(i) = *pa.add(i) * *pb.add(i);
        i += 1;
    }
}

#[inline]
fn mul_slice_simd(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime; slices have identical lengths.
            unsafe {
                mul_slice_avx2(a, b, out);
            }
            return;
        }
    }
    mul_slice_scalar(a, b, out);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pull_range(
    start_v: usize,
    in_offsets: &[u32],
    in_sources: &[u32],
    contrib: &[f32],
    dst_chunk: &mut [f32],
    base: f32,
    damping: f32,
    use_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_simd && contrib.len() >= 16_384 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected at runtime; all source indices are valid CSR vertices < contrib.len().
        unsafe {
            pull_range_avx2(
                start_v, in_offsets, in_sources, contrib, dst_chunk, base, damping,
            );
        }
        return;
    }
    let _ = use_simd;
    for (offset, out) in dst_chunk.iter_mut().enumerate() {
        let v = start_v + offset;
        let s = in_offsets[v] as usize;
        let e = in_offsets[v + 1] as usize;
        let mut acc = 0.0f32;
        for &src in &in_sources[s..e] {
            acc += contrib[src as usize];
        }
        *out = base + damping * acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pull_range_avx2(
    start_v: usize,
    in_offsets: &[u32],
    in_sources: &[u32],
    contrib: &[f32],
    dst_chunk: &mut [f32],
    base: f32,
    damping: f32,
) {
    use std::arch::x86_64::*;
    let c_ptr = contrib.as_ptr();
    let src_ptr = in_sources.as_ptr();

    for (offset, out) in dst_chunk.iter_mut().enumerate() {
        let v = start_v + offset;
        let mut k = in_offsets[v] as usize;
        let end = in_offsets[v + 1] as usize;
        let mut acc = 0.0f32;
        if end - k >= 8 {
            let mut vsum = _mm256_setzero_ps();
            while k + 8 <= end {
                let idx = _mm256_loadu_si256(src_ptr.add(k) as *const __m256i);
                let vals = _mm256_i32gather_ps::<4>(c_ptr, idx);
                vsum = _mm256_add_ps(vsum, vals);
                k += 8;
            }
            let hi = _mm256_extractf128_ps(vsum, 1);
            let lo = _mm256_castps256_ps128(vsum);
            let sum128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        }
        while k < end {
            acc += *c_ptr.add(*src_ptr.add(k) as usize);
            k += 1;
        }
        *out = base + damping * acc;
    }
}

// =========================================================================
// Ligra-style Direction-Switching Adaptive Frontier BFS (Push vs Pull)
// =========================================================================

/// Telemetry returned by adaptive / push / pull BFS runs.
#[derive(Clone, Debug)]
pub struct BfsReport {
    /// Exact hop distance from `root` (`u32::MAX` if unreachable).
    pub dist: Vec<u32>,
    pub visited_count: usize,
    pub edge_checks: u64,
    pub push_levels: u32,
    pub pull_levels: u32,
}

/// Pure sparse-push BFS baseline.
pub fn bfs_push_only(graph: &WeightedCsr, root: u32) -> BfsReport {
    bfs_direction_switching(graph, root, u64::MAX)
}

/// Pure dense-pull BFS baseline (after level 0).
pub fn bfs_pull_only(graph: &WeightedCsr, root: u32) -> BfsReport {
    bfs_direction_switching(graph, root, 0)
}

/// Ligra-style adaptive direction-switching BFS: uses sparse push when
/// `frontier_edges * alpha_threshold < E`, switching automatically to dense
/// pull (scanning unvisited nodes' incoming edges and breaking on the first
/// visited parent!) when the frontier becomes dense.
pub fn bfs_adaptive(graph: &WeightedCsr, root: u32) -> BfsReport {
    bfs_direction_switching(graph, root, 12)
}

fn bfs_direction_switching(graph: &WeightedCsr, root: u32, switch_divisor: u64) -> BfsReport {
    let n = graph.num_nodes() as usize;
    let e_total = graph.num_edges() as u64;
    let mut dist = vec![u32::MAX; n];
    if n == 0 || (root as usize) >= n {
        return BfsReport {
            dist,
            visited_count: 0,
            edge_checks: 0,
            push_levels: 0,
            pull_levels: 0,
        };
    }

    dist[root as usize] = 0;
    let mut frontier: Vec<u32> = vec![root];
    let mut next_frontier: Vec<u32> = Vec::with_capacity(256);
    // Dense bitset for O(1) parent check during pull levels.
    let n_words = n.div_ceil(64);
    let mut frontier_bits = vec![0u64; n_words];
    frontier_bits[(root >> 6) as usize] |= 1u64 << (root & 63);

    let mut level = 0u32;
    let mut visited_count = 1usize;
    let mut edge_checks = 0u64;
    let mut push_levels = 0u32;
    let mut pull_levels = 0u32;

    while !frontier.is_empty() {
        let next_level = level + 1;
        next_frontier.clear();

        let frontier_out_edges: u64 = frontier
            .iter()
            .map(|&u| graph.out_degree(u) as u64)
            .sum();

        let use_pull = if switch_divisor == u64::MAX {
            false
        } else if switch_divisor == 0 {
            true
        } else {
            frontier_out_edges.saturating_mul(switch_divisor) > e_total
        };

        if !use_pull {
            push_levels += 1;
            for &u in &frontier {
                let targets = graph.out_targets(u);
                edge_checks += targets.len() as u64;
                for &v in targets {
                    if dist[v as usize] == u32::MAX {
                        dist[v as usize] = next_level;
                        next_frontier.push(v);
                    }
                }
            }
        } else {
            pull_levels += 1;
            for (v, d_slot) in dist.iter_mut().enumerate() {
                if *d_slot != u32::MAX {
                    continue;
                }
                let sources = graph.in_sources(v as u32);
                for &u in sources {
                    edge_checks += 1;
                    if (frontier_bits[(u >> 6) as usize] & (1u64 << (u & 63))) != 0 {
                        *d_slot = next_level;
                        next_frontier.push(v as u32);
                        break; // Early exit on first active parent!
                    }
                }
            }
        }

        // Clear old frontier bits and set new frontier bits (only touched vertices).
        for &u in &frontier {
            frontier_bits[(u >> 6) as usize] = 0;
        }
        for &v in &next_frontier {
            frontier_bits[(v >> 6) as usize] |= 1u64 << (v & 63);
        }

        visited_count += next_frontier.len();
        std::mem::swap(&mut frontier, &mut next_frontier);
        level = next_level;
    }

    BfsReport {
        dist,
        visited_count,
        edge_checks,
        push_levels,
        pull_levels,
    }
}
