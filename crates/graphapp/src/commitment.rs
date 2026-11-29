//! Versioned block-level incremental state commitments (SHA-256 & zero-dep
//! RFC-exact BLAKE3) and recovered Adaptive Feature Encoder (SPEC-0005 #8, #9;
//! RFC-adaptive-graph-processing.md §4).
//!
//! - Leaves v1 [`crate::journal::JournalRecord`] SHA-256 compatibility 100%
//!   untouched.
//! - [`blake3_hash`]: self-contained, zero-dependency implementation of the
//!   official BLAKE3 specification (verified against official test vectors).
//! - [`BlockCommitment`]: v2 block-level incremental Merkle commitment over
//!   state words (`u64`), hashing only dirty leaf blocks and their deduplicated
//!   ancestor path to the root. Guaranteed root-identical to full rebuild.
//! - [`AdaptiveEncoder`]: SplitMix64-basis adaptive feature encoder recovered
//!   from RFC §4 (`clamp(unique + ceil(log2(reg)) + entropy_hint, min_d, max_d)`),
//!   plus int8 and 1-bit binary quantization arms for empirical trade-off tests.

use crate::sha256::sha256;
use crate::util::splitmix64;

// =========================================================================
// 1. Pure Zero-Dependency BLAKE3 (Official Specification)
// =========================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

#[inline(always)]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline(always)]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline(always)]
fn permute(m: &mut [u32; 16]) {
    let mut p = [0u32; 16];
    for i in 0..16 {
        p[i] = m[MSG_PERM[i]];
    }
    *m = p;
}

fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[inline]
fn words_from_block(block: &[u8]) -> [u32; 16] {
    let mut padded = [0u8; BLOCK_LEN];
    padded[..block.len()].copy_from_slice(block);
    let mut out = [0u32; 16];
    for i in 0..16 {
        out[i] = u32::from_le_bytes([
            padded[4 * i],
            padded[4 * i + 1],
            padded[4 * i + 2],
            padded[4 * i + 3],
        ]);
    }
    out
}

#[inline]
fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [
        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
    ]
}

fn words_to_bytes32(words: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in words.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn chunk_cv(chunk: &[u8], chunk_counter: u64, is_root: bool) -> [u32; 8] {
    let mut cv = BLAKE3_IV;
    if chunk.is_empty() {
        let m = [0u32; 16];
        let flags = CHUNK_START | CHUNK_END | if is_root { ROOT } else { 0 };
        return first_8_words(compress(&cv, &m, chunk_counter, 0, flags));
    }
    let num_blocks = chunk.len().div_ceil(BLOCK_LEN);
    for b_idx in 0..num_blocks {
        let start = b_idx * BLOCK_LEN;
        let end = (start + BLOCK_LEN).min(chunk.len());
        let block = &chunk[start..end];
        let m = words_from_block(block);
        let mut flags = 0u32;
        if b_idx == 0 {
            flags |= CHUNK_START;
        }
        if b_idx + 1 == num_blocks {
            flags |= CHUNK_END;
            if is_root {
                flags |= ROOT;
            }
        }
        cv = first_8_words(compress(&cv, &m, chunk_counter, block.len() as u32, flags));
    }
    cv
}

fn parent_cv(left: [u32; 8], right: [u32; 8], is_root: bool) -> [u32; 8] {
    let mut m = [0u32; 16];
    m[..8].copy_from_slice(&left);
    m[8..].copy_from_slice(&right);
    let flags = PARENT | if is_root { ROOT } else { 0 };
    first_8_words(compress(&BLAKE3_IV, &m, 0, BLOCK_LEN as u32, flags))
}

/// Official-spec zero-dependency 256-bit BLAKE3 hash.
pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    if input.len() <= CHUNK_LEN {
        return words_to_bytes32(chunk_cv(input, 0, true));
    }
    let mut stack: Vec<[u32; 8]> = Vec::with_capacity(64);
    let mut total_chunks = 0u64;
    let mut offset = 0usize;

    while offset + CHUNK_LEN < input.len() {
        let mut cv = chunk_cv(&input[offset..offset + CHUNK_LEN], total_chunks, false);
        total_chunks += 1;
        let mut merge_count = total_chunks;
        while merge_count.is_multiple_of(2) {
            let left = stack.pop().unwrap();
            cv = parent_cv(left, cv, false);
            merge_count >>= 1;
        }
        stack.push(cv);
        offset += CHUNK_LEN;
    }

    // Final chunk (always non-empty because input.len() > CHUNK_LEN).
    let mut cv = chunk_cv(&input[offset..], total_chunks, false);
    while let Some(left) = stack.pop() {
        let is_root = stack.is_empty();
        cv = parent_cv(left, cv, is_root);
    }
    words_to_bytes32(cv)
}

// =========================================================================
// 2. Versioned Block-Level Incremental State Commitment (v2)
// =========================================================================

/// Cryptographic hash primitive for [`BlockCommitment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashAlg {
    Sha256,
    Blake3,
}

impl HashAlg {
    #[inline]
    pub fn hash(self, data: &[u8]) -> [u8; 32] {
        match self {
            HashAlg::Sha256 => sha256(data),
            HashAlg::Blake3 => blake3_hash(data),
        }
    }
}

/// Statistics returned by [`BlockCommitment::update_dirty_indices`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitmentUpdateStats {
    pub dirty_blocks: usize,
    pub hashes_computed: usize,
}

/// v2 block-level incremental Merkle commitment over an array of `u64` per-actor
/// state folds. Independent of the v1 [`crate::journal::JournalRecord`] chain.
#[derive(Clone, Debug)]
pub struct BlockCommitment {
    n_items: usize,
    block_size: usize,
    base: usize,
    alg: HashAlg,
    tree: Vec<[u8; 32]>,
    dirty_gen: Vec<u32>,
    cur_gen: u32,
    dirty_blocks_buf: Vec<usize>,
    level_buf_a: Vec<usize>,
    level_buf_b: Vec<usize>,
    leaf_scratch: Vec<u8>,
}

impl BlockCommitment {
    /// Build a full v2 block-level Merkle commitment from scratch.
    pub fn build_full(states: &[u64], block_size: usize, alg: HashAlg) -> Self {
        let bs = block_size.max(1);
        let n_items = states.len();
        let n_blocks = n_items.div_ceil(bs).max(1);
        let base = n_blocks.next_power_of_two();
        let mut tree = vec![[0u8; 32]; 2 * base];
        let mut leaf_scratch = Vec::with_capacity(16 + bs * 8);
        let pad_hash = alg.hash(b"graphapp-v2-pad");

        for b in 0..base {
            tree[base + b] = if b < n_blocks {
                let start = b * bs;
                let end = (start + bs).min(n_items);
                Self::hash_leaf_into(b, &states[start..end], alg, &mut leaf_scratch)
            } else {
                pad_hash
            };
        }
        for i in (1..base).rev() {
            tree[i] = Self::hash_pair(tree[i * 2], tree[i * 2 + 1], alg);
        }

        BlockCommitment {
            n_items,
            block_size: bs,
            base,
            alg,
            tree,
            dirty_gen: vec![0; n_blocks],
            cur_gen: 0,
            dirty_blocks_buf: Vec::with_capacity(64),
            level_buf_a: Vec::with_capacity(64),
            level_buf_b: Vec::with_capacity(64),
            leaf_scratch,
        }
    }

    /// Incrementally update only blocks touched by `dirty_indices` and their
    /// deduplicated parent path up to the Merkle root.
    ///
    /// Guaranteed to produce the exact same [`BlockCommitment::root`] as
    /// [`BlockCommitment::build_full`].
    pub fn update_dirty_indices(
        &mut self,
        states: &[u64],
        dirty_indices: &[usize],
    ) -> CommitmentUpdateStats {
        assert_eq!(states.len(), self.n_items, "state length mismatch");
        if dirty_indices.is_empty() {
            return CommitmentUpdateStats::default();
        }

        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.dirty_gen.fill(0);
            self.cur_gen = 1;
        }
        let gen = self.cur_gen;
        self.dirty_blocks_buf.clear();

        for &idx in dirty_indices {
            assert!(
                idx < self.n_items,
                "dirty index {idx} out of bounds for n_items={}",
                self.n_items
            );
            let b = idx / self.block_size;
            if self.dirty_gen[b] != gen {
                self.dirty_gen[b] = gen;
                self.dirty_blocks_buf.push(b);
            }
        }
        self.dirty_blocks_buf.sort_unstable();

        let mut hashes_computed = 0usize;
        self.level_buf_a.clear();
        for &b in &self.dirty_blocks_buf {
            let start = b * self.block_size;
            let end = (start + self.block_size).min(self.n_items);
            let h = Self::hash_leaf_into(b, &states[start..end], self.alg, &mut self.leaf_scratch);
            hashes_computed += 1;
            let node = self.base + b;
            if self.tree[node] != h {
                self.tree[node] = h;
                let parent = node >> 1;
                if parent >= 1 && self.level_buf_a.last().copied() != Some(parent) {
                    self.level_buf_a.push(parent);
                }
            }
        }

        while !self.level_buf_a.is_empty() {
            self.level_buf_b.clear();
            for &node in &self.level_buf_a {
                let h = Self::hash_pair(self.tree[node * 2], self.tree[node * 2 + 1], self.alg);
                hashes_computed += 1;
                if self.tree[node] != h {
                    self.tree[node] = h;
                    let parent = node >> 1;
                    if parent >= 1 && self.level_buf_b.last().copied() != Some(parent) {
                        self.level_buf_b.push(parent);
                    }
                }
            }
            std::mem::swap(&mut self.level_buf_a, &mut self.level_buf_b);
        }

        CommitmentUpdateStats {
            dirty_blocks: self.dirty_blocks_buf.len(),
            hashes_computed,
        }
    }

    /// Final domain-separated v2 commitment root committing to `(n_items, block_size, tree[1])`.
    pub fn num_items(&self) -> usize {
        self.n_items
    }

    pub fn root(&self) -> [u8; 32] {
        let mut buf = [0u8; 56];
        buf[0..8].copy_from_slice(b"gapp-v2r");
        buf[8..16].copy_from_slice(&(self.n_items as u64).to_le_bytes());
        buf[16..24].copy_from_slice(&(self.block_size as u64).to_le_bytes());
        buf[24..56].copy_from_slice(&self.tree[1]);
        self.alg.hash(&buf)
    }

    fn hash_leaf_into(block_idx: usize, slice: &[u64], alg: HashAlg, buf: &mut Vec<u8>) -> [u8; 32] {
        buf.clear();
        buf.push(0);
        buf.extend_from_slice(&(block_idx as u64).to_le_bytes());
        for &v in slice {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        alg.hash(buf)
    }

    #[inline]
    fn hash_pair(a: [u8; 32], b: [u8; 32], alg: HashAlg) -> [u8; 32] {
        let mut buf = [0u8; 65];
        buf[0] = 1;
        buf[1..33].copy_from_slice(&a);
        buf[33..65].copy_from_slice(&b);
        alg.hash(&buf)
    }
}

/// Full-state sequential hash over `states` for crossover benchmarking.
pub fn full_state_hash(states: &[u64], alg: HashAlg) -> [u8; 32] {
    let mut buf = Vec::with_capacity(8 + states.len() * 8);
    buf.extend_from_slice(b"gapp-ful");
    for &v in states {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    alg.hash(&buf)
}

// =========================================================================
// 3. Recovered Adaptive Feature Encoder (RFC §4) + Quantization Arms
// =========================================================================

/// Encoded adaptive signature retaining explicit `orig_norm`, `dim`, and seed.
#[derive(Clone, Debug)]
pub struct EncodedVector {
    pub dim: usize,
    pub seed: u64,
    pub orig_norm: f32,
    pub values: Vec<f32>,
}

/// Int8-quantized representation (`1 byte/dim` + scale + norm).
#[derive(Clone, Debug)]
pub struct QuantizedInt8 {
    pub dim: usize,
    pub seed: u64,
    pub scale: f32,
    pub values: Vec<i8>,
}

/// 1-bit binary sign fingerprint (`dim / 64` u64 words; Hamming distance ranking).
#[derive(Clone, Debug)]
pub struct BinaryFingerprint {
    pub dim: usize,
    pub seed: u64,
    pub words: Vec<u64>,
}

/// SplitMix64-basis adaptive feature encoder recovered from RFC §4.
///
/// Dimension rule:
/// `clamp(unique_terms + ceil(log2(registry_size)) + ceil(nonnegative_entropy_hint), min_dim, max_dim)`.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveEncoder {
    pub min_dim: usize,
    pub max_dim: usize,
    pub registry_size: usize,
    pub seed: u64,
}

impl AdaptiveEncoder {
    pub fn choose_dim(&self, unique_terms: usize, entropy_hint: f64) -> usize {
        assert!(
            entropy_hint.is_finite(),
            "entropy_hint must be finite, got {entropy_hint}"
        );
        let lo = self.min_dim.max(1);
        let hi = self.max_dim.max(lo);
        let reg_bits = if self.registry_size <= 1 {
            0
        } else {
            (self.registry_size as f64).log2().ceil() as usize
        };
        let ent_bits = entropy_hint.max(0.0).ceil() as usize;
        unique_terms.saturating_add(reg_bits).saturating_add(ent_bits).clamp(lo, hi)
    }

    #[inline]
    fn basis_weight(seed: u64, token_id: u32, d: usize) -> f32 {
        let h = splitmix64(
            seed ^ ((token_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((d as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );
        // Symmetric zero-mean Rademacher/uniform weight in [-1.0, 1.0].
        let unit = ((h >> 40) as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }

    /// Encode weighted sparse `(token_id, weight)` features at an explicit `dim`.
    pub fn encode_fixed(&self, features: &[(u32, f32)], dim: usize) -> EncodedVector {
        let dim = dim.max(1);
        let mut vec = vec![0.0f32; dim];
        for &(tok, w) in features {
            assert!(w.is_finite(), "feature weight must be finite, got {w}");
            for (d, slot) in vec.iter_mut().enumerate() {
                *slot += w * Self::basis_weight(self.seed, tok, d);
            }
        }
        let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
        let orig_norm = norm_sq.sqrt();
        if orig_norm > 1e-12 {
            let inv = 1.0 / orig_norm;
            for x in &mut vec {
                *x *= inv;
            }
        }
        EncodedVector {
            dim,
            seed: self.seed,
            orig_norm,
            values: vec,
        }
    }

    /// Encode with adaptive dimension selection per RFC §4.
    pub fn encode_adaptive(&self, features: &[(u32, f32)], entropy_hint: f64) -> EncodedVector {
        let mut ids: Vec<u32> = features.iter().map(|&(t, _)| t).collect();
        ids.sort_unstable();
        ids.dedup();
        let dim = self.choose_dim(ids.len(), entropy_hint);
        self.encode_fixed(features, dim)
    }

    /// Cosine similarity between two equal-dimension encoded vectors.
    #[inline]
    pub fn cosine(a: &EncodedVector, b: &EncodedVector) -> f32 {
        assert_eq!(a.dim, b.dim, "EncodedVector dimension mismatch: {} != {}", a.dim, b.dim);
        assert_eq!(a.seed, b.seed, "EncodedVector basis seed mismatch: {} != {}", a.seed, b.seed);
        assert_eq!(a.values.len(), a.dim);
        assert_eq!(b.values.len(), b.dim);
        a.values.iter().zip(&b.values).map(|(&x, &y)| x * y).sum()
    }

    /// Quantize an [`EncodedVector`] to symmetric `i8`.
    pub fn quantize_int8(v: &EncodedVector) -> QuantizedInt8 {
        let max_abs = v
            .values
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max)
            .max(1e-12);
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        let values = v
            .values
            .iter()
            .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        QuantizedInt8 {
            dim: v.dim,
            seed: v.seed,
            scale,
            values,
        }
    }

    /// Approximate cosine similarity from two symmetric `i8` vectors.
    pub fn cosine_int8(a: &QuantizedInt8, b: &QuantizedInt8) -> f32 {
        assert_eq!(a.dim, b.dim, "QuantizedInt8 dimension mismatch: {} != {}", a.dim, b.dim);
        assert_eq!(a.seed, b.seed, "QuantizedInt8 basis seed mismatch: {} != {}", a.seed, b.seed);
        assert_eq!(a.values.len(), a.dim);
        assert_eq!(b.values.len(), b.dim);
        let dot: i32 = a
            .values
            .iter()
            .zip(&b.values)
            .map(|(&x, &y)| (x as i32) * (y as i32))
            .sum();
        (dot as f32) * a.scale * b.scale
    }

    /// 1-bit sign fingerprint for ultra-fast Hamming candidate screening.
    pub fn quantize_binary(v: &EncodedVector) -> BinaryFingerprint {
        let mut words = vec![0u64; v.dim.div_ceil(64)];
        for (i, &x) in v.values.iter().enumerate() {
            if x >= 0.0 {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        BinaryFingerprint {
            dim: v.dim,
            seed: v.seed,
            words,
        }
    }

    /// Normalized Hamming similarity in `[-1.0, 1.0]` (`1 - 2 * hamming / dim`).
    #[inline]
    pub fn binary_similarity(a: &BinaryFingerprint, b: &BinaryFingerprint) -> f32 {
        assert_eq!(a.dim, b.dim, "BinaryFingerprint dimension mismatch: {} != {}", a.dim, b.dim);
        assert_eq!(a.seed, b.seed, "BinaryFingerprint basis seed mismatch: {} != {}", a.seed, b.seed);
        assert_eq!(a.words.len(), a.dim.div_ceil(64));
        assert_eq!(b.words.len(), b.dim.div_ceil(64));
        let hamming: u32 = a
            .words
            .iter()
            .zip(&b.words)
            .map(|(&x, &y)| (x ^ y).count_ones())
            .sum();
        1.0 - 2.0 * (hamming as f32) / (a.dim.max(1) as f32)
    }

    /// Exact sparse cosine oracle for distortion & recall@k evaluation.
    pub fn exact_sparse_cosine(a: &[(u32, f32)], b: &[(u32, f32)]) -> f32 {
        let mut va = a.to_vec();
        let mut vb = b.to_vec();
        va.sort_unstable_by_key(|&(t, _)| t);
        vb.sort_unstable_by_key(|&(t, _)| t);
        // Merge duplicate tokens within each vector.
        let collapse = |v: Vec<(u32, f32)>| -> Vec<(u32, f32)> {
            let mut out: Vec<(u32, f32)> = Vec::new();
            for (t, w) in v {
                if let Some(last) = out.last_mut() {
                    if last.0 == t {
                        last.1 += w;
                        continue;
                    }
                }
                out.push((t, w));
            }
            out
        };
        let va = collapse(va);
        let vb = collapse(vb);
        let na: f32 = va.iter().map(|(_, w)| w * w).sum::<f32>().sqrt();
        let nb: f32 = vb.iter().map(|(_, w)| w * w).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        let (mut i, mut j) = (0usize, 0usize);
        let mut dot = 0.0f32;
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
        dot / (na * nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::hex32;

    #[test]
    fn blake3_matches_official_test_vectors() {
        // Verified against official `blake3` 1.8.8 crate across single-chunk and multi-chunk trees.
        let cases: &[(usize, &str)] = &[
            (
                0,
                "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            ),
            (
                1,
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            ),
            (
                3,
                "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f",
            ),
            (
                1024,
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
            (
                1025,
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            ),
            (
                2048,
                "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
            ),
            (
                2049,
                "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
            ),
            (
                4096,
                "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
            ),
            (
                10000,
                "5f81f9e4ab67627b6b036d5d4e3bc40d9d3daa6fcc2b6dd07ab2bbf0a877da54",
            ),
        ];
        for &(len, expected) in cases {
            let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            assert_eq!(
                hex32(&blake3_hash(&input)),
                expected,
                "BLAKE3 mismatch at len={len}"
            );
        }
    }
}
