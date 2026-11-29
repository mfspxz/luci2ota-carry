//! OpenNARS-inspired evidence accounting, anti-double-counting stamps, and
//! bounded computational attention queue (Wang; Hammer & Lofthouse ONA).
//!
//! Designed to sit **beneath** a ternary verification layer (`Proven` /
//! `Disproven` / `Unknown`), never replacing it:
//! - [`TruthValue`] separates observed support ratio (`frequency = w+ / (w+ + w-)`)
//!   from evidential weight (`confidence = (w+ + w-) / (w+ + w- + k)`).
//!   **Important:** `frequency` and `confidence` are evidential accounting
//!   quantities, NOT automatically calibrated probabilities.
//! - [`Stamp`] tracks canonical sorted atomic observation IDs. [`EvidenceRecord::revise`]
//!   **fails closed** with [`EvidenceOverlap`] whenever two derivations share any
//!   underlying atomic observation, guaranteeing **zero duplicate-evidence
//!   confidence inflation** across diamond derivation DAGs.
//! - [`AttentionBag`] implements a fixed-capacity priority bag with durability
//!   decay and deterministic lowest-priority eviction (ONA-style resource-bounded
//!   attention).

/// Evidential truth value separating support frequency from evidential volume.
///
/// NOTE: These are evidential accounting ratios, not calibrated probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruthValue {
    /// Positive supporting evidence weight (`w+ >= 0`).
    pub w_pos: f64,
    /// Negative refuting evidence weight (`w- >= 0`).
    pub w_neg: f64,
    /// Evidential horizon parameter (`k > 0`, typically `1.0`).
    pub horizon_k: f64,
}

impl TruthValue {
    pub fn new(w_pos: f64, w_neg: f64, horizon_k: f64) -> Self {
        assert!(w_pos >= 0.0 && w_pos.is_finite());
        assert!(w_neg >= 0.0 && w_neg.is_finite());
        assert!(horizon_k > 0.0 && horizon_k.is_finite());
        TruthValue {
            w_pos,
            w_neg,
            horizon_k,
        }
    }

    pub fn total_evidence(&self) -> f64 {
        self.w_pos + self.w_neg
    }

    /// Observed support frequency `f = w+ / (w+ + w-)`, or `None` when total evidence is 0.
    pub fn frequency(&self) -> Option<f64> {
        let tot = self.total_evidence();
        if tot == 0.0 {
            None
        } else {
            Some(self.w_pos / tot)
        }
    }

    /// Evidential confidence `c = (w+ + w-) / (w+ + w- + k)` in `[0, 1)`.
    pub fn confidence(&self) -> f64 {
        let tot = self.total_evidence();
        tot / (tot + self.horizon_k)
    }

    /// NARS expectation score `e = c * (f - 0.5) + 0.5` (useful for ranking
    /// candidate hypotheses under resource budgets; not a calibrated probability).
    pub fn expectation(&self) -> f64 {
        match self.frequency() {
            Some(f) => self.confidence() * (f - 0.5) + 0.5,
            None => 0.5,
        }
    }
}

/// Canonical sorted set of atomic observation IDs backing a derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stamp {
    ids: Vec<u64>,
}

impl Stamp {
    pub fn atomic(obs_id: u64) -> Self {
        Stamp { ids: vec![obs_id] }
    }

    pub fn from_ids(mut ids: Vec<u64>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        Stamp { ids }
    }

    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    /// Linear-time sorted merge overlap detection returning all shared atomic IDs.
    pub fn shared_ids(&self, other: &Stamp) -> Vec<u64> {
        let mut shared = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ids.len() && j < other.ids.len() {
            match self.ids[i].cmp(&other.ids[j]) {
                std::cmp::Ordering::Equal => {
                    shared.push(self.ids[i]);
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        shared
    }

    /// Disjoint union of two stamps (callers must check `shared_ids` first for revision).
    pub fn union(&self, other: &Stamp) -> Stamp {
        let mut merged = Vec::with_capacity(self.ids.len() + other.ids.len());
        merged.extend_from_slice(&self.ids);
        merged.extend_from_slice(&other.ids);
        Stamp::from_ids(merged)
    }
}

/// Returned when [`EvidenceRecord::revise`] rejects a merge because both
/// inputs derive from overlapping atomic observations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceOverlap {
    pub shared_ids: Vec<u64>,
}

/// Ternary public verdict projected from underlying evidence + exact verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceVerdict {
    Proven,
    Disproven,
    Unknown,
}

/// One evidence-backed claim combining a NARS [`TruthValue`] with its exact
/// atomic [`Stamp`].
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceRecord {
    pub truth: TruthValue,
    pub stamp: Stamp,
}

impl EvidenceRecord {
    pub fn atomic(obs_id: u64, w_pos: f64, w_neg: f64, horizon_k: f64) -> Self {
        EvidenceRecord {
            truth: TruthValue::new(w_pos, w_neg, horizon_k),
            stamp: Stamp::atomic(obs_id),
        }
    }

    /// NARS evidence revision: combines independent evidence `(w1+ + w2+, w1- + w2-)`.
    ///
    /// **Fail-closed anti-double-counting rule:**
    /// - If either stamp is empty (ungrounded claim with zero atomic observations),
    ///   returns `Err(EvidenceOverlap { shared_ids: vec![] })` (closes `ADV-09A`).
    /// - If `self.stamp` and `other.stamp` share ANY atomic observation ID,
    ///   returns `Err(EvidenceOverlap { shared_ids })`.
    pub fn revise(&self, other: &EvidenceRecord) -> Result<EvidenceRecord, EvidenceOverlap> {
        if self.stamp.ids().is_empty() || other.stamp.ids().is_empty() {
            return Err(EvidenceOverlap {
                shared_ids: Vec::new(),
            });
        }
        let shared = self.stamp.shared_ids(&other.stamp);
        if !shared.is_empty() {
            return Err(EvidenceOverlap { shared_ids: shared });
        }
        let k = self.truth.horizon_k.max(other.truth.horizon_k);
        Ok(EvidenceRecord {
            truth: TruthValue::new(
                self.truth.w_pos + other.truth.w_pos,
                self.truth.w_neg + other.truth.w_neg,
                k,
            ),
            stamp: self.stamp.union(&other.stamp),
        })
    }

    /// Project underlying numerical evidence into a fail-closed ternary verdict.
    ///
    /// - Conflicting evidence (`w_pos > 0 && w_neg > 0`) ALWAYS maps to `Unknown`.
    /// - Unverified derivations (`exact_verified == false`) ALWAYS map to `Unknown`.
    /// - Missing evidence (`w_pos == 0 && w_neg == 0`) ALWAYS maps to `Unknown`.
    /// - Empty atomic stamp ALWAYS maps to `Unknown`.
    pub fn ternary_verdict(&self, exact_verified: bool) -> EvidenceVerdict {
        if !exact_verified || self.stamp.ids().is_empty() {
            return EvidenceVerdict::Unknown;
        }
        match (self.truth.w_pos > 0.0, self.truth.w_neg > 0.0) {
            (true, false) => EvidenceVerdict::Proven,
            (false, true) => EvidenceVerdict::Disproven,
            _ => EvidenceVerdict::Unknown,
        }
    }
}

/// One prioritized item inside an ONA-style bounded [`AttentionBag`].
#[derive(Clone, Debug)]
pub struct AttentionItem<T> {
    pub id: u64,
    pub priority: f32,
    pub durability: f32,
    pub payload: T,
}

/// Fixed-capacity bounded computational attention queue (ONA-style).
///
/// Enforces hard memory caps (`items.len() <= capacity`), rejects non-finite
/// (`NaN`/`Inf`) priorities so poisoned items can never hijack `pop_highest()`,
/// applies durability decay on ticks, and deterministically evicts the
/// lowest-priority item when inserting at capacity.
#[derive(Clone, Debug)]
pub struct AttentionBag<T> {
    capacity: usize,
    items: Vec<AttentionItem<T>>,
}

impl<T> AttentionBag<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity >= 1);
        AttentionBag {
            capacity,
            items: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Insert or refresh an item. Returns the rejected/evicted item (if capacity
    /// was full OR if `item.priority` / `item.durability` is non-finite — closes `ADV-09B`).
    pub fn put(&mut self, item: AttentionItem<T>) -> Option<AttentionItem<T>> {
        if !item.priority.is_finite() || !item.durability.is_finite() {
            return Some(item);
        }
        if let Some(existing) = self.items.iter_mut().find(|x| x.id == item.id) {
            existing.priority = existing.priority.max(item.priority);
            existing.durability = existing.durability.max(item.durability);
            existing.payload = item.payload;
            return None;
        }
        if self.items.len() < self.capacity {
            self.items.push(item);
            return None;
        }
        // Evict lowest priority (tie-broken by lowest id for determinism).
        let mut worst = 0usize;
        for i in 1..self.items.len() {
            let cmp = self.items[i]
                .priority
                .total_cmp(&self.items[worst].priority)
                .then_with(|| self.items[i].id.cmp(&self.items[worst].id));
            if cmp.is_lt() {
                worst = i;
            }
        }
        if item.priority.total_cmp(&self.items[worst].priority).is_le() {
            return Some(item);
        }
        Some(std::mem::replace(&mut self.items[worst], item))
    }

    /// Pop the highest-priority item for the next compute quantum.
    pub fn pop_highest(&mut self) -> Option<AttentionItem<T>> {
        if self.items.is_empty() {
            return None;
        }
        let mut best = 0usize;
        for i in 1..self.items.len() {
            let cmp = self.items[i]
                .priority
                .total_cmp(&self.items[best].priority)
                .then_with(|| self.items[best].id.cmp(&self.items[i].id));
            if cmp.is_gt() {
                best = i;
            }
        }
        Some(self.items.swap_remove(best))
    }

    /// Apply one tick of durability decay (`priority *= durability.clamp(0, 1)`).
    pub fn tick_decay(&mut self) {
        for item in &mut self.items {
            item.priority *= item.durability.clamp(0.0, 1.0);
        }
    }
}
