//! Reference in-memory adapters for zero-dependency local testing and prototyping.
//!
//! Because `luci2ota-core` only talks through Trait Ports, every adapter here can
//! be swapped out independently for SQLite/Postgres/Redb, S3/local-FS CAS, GLiNER,
//! ONNX classifiers, or any LLM provider without touching the core engine.

use luci2ota_core::{
    CasStore, ContentDigest, DeviceId, EntityExtractor, EntityKind, EvidenceBox, EvidenceId,
    EventLog, ExtractedEntity, HotIndex, LifecycleState, MultiplexFrame, PortError, Priority,
    PriorityClassifier, StreamSink, TriageDecision,
};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};

/// In-memory immutable Content-Addressed Store (verifies digest on every read).
#[derive(Debug, Default)]
pub struct InMemoryCas {
    blobs: BTreeMap<ContentDigest, Vec<u8>>,
}

impl InMemoryCas {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test-only helper to simulate bit-rot / storage tampering for adversarial verification.
    #[cfg(test)]
    pub fn corrupt_for_test(&mut self, digest: &ContentDigest, bad_bytes: Vec<u8>) {
        self.blobs.insert(*digest, bad_bytes);
    }
}

impl CasStore for InMemoryCas {
    fn put(&mut self, bytes: &[u8]) -> Result<ContentDigest, PortError> {
        let digest = ContentDigest::hash_bytes(bytes);
        self.blobs.entry(digest).or_insert_with(|| bytes.to_vec());
        Ok(digest)
    }

    fn get(&self, digest: &ContentDigest) -> Result<Vec<u8>, PortError> {
        let bytes = self
            .blobs
            .get(digest)
            .ok_or(PortError::NotFound(*digest))?;
        let actual = ContentDigest::hash_bytes(bytes);
        if &actual != digest {
            return Err(PortError::Storage(format!(
                "CAS integrity failure: expected {digest}, computed {actual}"
            )));
        }
        Ok(bytes.clone())
    }

    fn contains(&self, digest: &ContentDigest) -> Result<bool, PortError> {
        Ok(self.blobs.contains_key(digest))
    }
}

/// In-memory append-only hash-chained Event Log enforcing strict per-device monotonicity.
#[derive(Debug, Default)]
pub struct InMemoryEventLog {
    by_id: BTreeMap<EvidenceId, EvidenceBox>,
    device_heads: BTreeMap<DeviceId, (u64, ContentDigest)>,
}

impl InMemoryEventLog {
    pub fn new() -> Self {
        Self::default()
    }
}

impl EventLog for InMemoryEventLog {
    fn append(&mut self, evidence: EvidenceBox) -> Result<(), PortError> {
        let id = evidence.header.id.clone();
        if self.by_id.contains_key(&id) {
            return Err(PortError::SequenceReplay(id));
        }

        let (expected_seq, expected_prev) = match self.device_heads.get(&id.device_id) {
            Some((last_seq, last_digest)) => (last_seq.saturating_add(1), Some(*last_digest)),
            None => (1, None),
        };

        if id.local_seq != expected_seq {
            return Err(PortError::NonMonotonicSequence {
                device: id.device_id,
                expected: expected_seq,
                got: id.local_seq,
            });
        }

        if evidence.header.prev_box_digest != expected_prev {
            return Err(PortError::BrokenHashChain {
                id,
                expected: expected_prev,
                got: evidence.header.prev_box_digest,
            });
        }

        self.device_heads
            .insert(id.device_id.clone(), (id.local_seq, evidence.box_digest));
        self.by_id.insert(id, evidence);
        Ok(())
    }

    fn head_for_device(
        &self,
        device_id: &DeviceId,
    ) -> Result<Option<(u64, ContentDigest)>, PortError> {
        Ok(self.device_heads.get(device_id).copied())
    }

    fn get(&self, id: &EvidenceId) -> Result<Option<EvidenceBox>, PortError> {
        Ok(self.by_id.get(id).cloned())
    }

    fn count(&self) -> Result<u64, PortError> {
        Ok(self.by_id.len() as u64)
    }
}

/// In-memory Hot Projection with EXACT unique entity indexing (0% Bloom false-positive loss).
#[derive(Debug, Default)]
pub struct InMemoryHotIndex {
    lifecycles: BTreeMap<EvidenceId, LifecycleState>,
    entities: BTreeMap<(EntityKind, String), BTreeSet<EvidenceId>>,
}

impl InMemoryHotIndex {
    pub fn new() -> Self {
        Self::default()
    }
}

impl HotIndex for InMemoryHotIndex {
    fn set_lifecycle(&mut self, id: &EvidenceId, state: LifecycleState) -> Result<(), PortError> {
        self.lifecycles.insert(id.clone(), state);
        Ok(())
    }

    fn get_lifecycle(&self, id: &EvidenceId) -> Result<Option<LifecycleState>, PortError> {
        Ok(self.lifecycles.get(id).cloned())
    }

    fn upsert_entity(
        &mut self,
        evidence_id: &EvidenceId,
        entity: &ExtractedEntity,
    ) -> Result<bool, PortError> {
        let key = (entity.kind.clone(), entity.normalized.clone());
        let is_new = !self.entities.contains_key(&key);
        self.entities
            .entry(key)
            .or_default()
            .insert(evidence_id.clone());
        Ok(is_new)
    }

    fn find_by_entity(
        &self,
        kind: &EntityKind,
        normalized: &str,
    ) -> Result<Vec<EvidenceId>, PortError> {
        let key = (kind.clone(), normalized.to_string());
        Ok(self
            .entities
            .get(&key)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default())
    }
}

/// Deterministic fast-lane regex extractor (phone numbers, emails, URLs, IPv4, 64-hex hashes).
pub struct RegexEntityExtractor {
    email: Regex,
    phone: Regex,
    url: Regex,
    ipv4: Regex,
    hex64: Regex,
}

impl Default for RegexEntityExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexEntityExtractor {
    pub fn new() -> Self {
        Self {
            email: Regex::new(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b").unwrap(),
            phone: Regex::new(r"(?:\+?1[-.\s]?)?\(?\b[2-9]\d{2}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
                .unwrap(),
            url: Regex::new(r"https?://[^\s<>\]\)]+").unwrap(),
            ipv4: Regex::new(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")
                .unwrap(),
            hex64: Regex::new(r"\b[0-9a-fA-F]{64}\b").unwrap(),
        }
    }
}

impl EntityExtractor for RegexEntityExtractor {
    fn extract(&self, text: &str) -> Vec<ExtractedEntity> {
        let mut out = Vec::new();
        for m in self.email.find_iter(text) {
            let raw = m.as_str();
            out.push(ExtractedEntity {
                kind: EntityKind::Email,
                normalized: raw.to_ascii_lowercase(),
                raw_span: raw.to_string(),
                extractor: "regex:email_v1".into(),
            });
        }
        for m in self.phone.find_iter(text) {
            let raw = m.as_str();
            let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
            out.push(ExtractedEntity {
                kind: EntityKind::PhoneNumber,
                normalized: digits,
                raw_span: raw.to_string(),
                extractor: "regex:phone_v1".into(),
            });
        }
        for m in self.url.find_iter(text) {
            let raw = m.as_str();
            out.push(ExtractedEntity {
                kind: EntityKind::Url,
                normalized: raw.to_string(),
                raw_span: raw.to_string(),
                extractor: "regex:url_v1".into(),
            });
        }
        for m in self.ipv4.find_iter(text) {
            let raw = m.as_str();
            out.push(ExtractedEntity {
                kind: EntityKind::Ipv4,
                normalized: raw.to_string(),
                raw_span: raw.to_string(),
                extractor: "regex:ipv4_v1".into(),
            });
        }
        for m in self.hex64.find_iter(text) {
            let raw = m.as_str();
            out.push(ExtractedEntity {
                kind: EntityKind::ShaOrHexHash,
                normalized: raw.to_ascii_lowercase(),
                raw_span: raw.to_string(),
                extractor: "regex:hex64_v1".into(),
            });
        }
        out
    }
}

/// Deterministic zero-LLM baseline priority/intent classifier.
/// Suppresses waking a big LLM on short acks ("kk", "ok", "yep") and escalates
/// urgent/explicit questions cleanly.
#[derive(Debug, Default)]
pub struct RuleBasedClassifier;

impl PriorityClassifier for RuleBasedClassifier {
    fn classify(
        &self,
        _evidence: &EvidenceBox,
        text_preview: Option<&str>,
        new_entities: &[ExtractedEntity],
    ) -> Result<TriageDecision, PortError> {
        let lower = text_preview.unwrap_or("").trim().to_ascii_lowercase();

        if matches!(
            lower.as_str(),
            "" | "k" | "kk" | "ok" | "okay" | "yep" | "yes" | "no" | "cool" | "bet" | "thanks"
        ) {
            return Ok(TriageDecision {
                priority: Priority::SmallTalk,
                intent: "acknowledgement".into(),
                escalate_to_llm: false,
                matter_hint: None,
                rationale: "short conversational ack; do not wake frontier LLM".into(),
            });
        }

        if lower.contains("urgent")
            || lower.contains("deadline")
            || lower.contains("subpoena")
            || lower.contains("emergency")
        {
            return Ok(TriageDecision {
                priority: Priority::Critical,
                intent: "urgent_escalation".into(),
                escalate_to_llm: true,
                matter_hint: Some("urgent".into()),
                rationale: "urgent keyword detected; immediate priority escalation".into(),
            });
        }

        if lower.ends_with('?') || lower.starts_with("why ") || lower.starts_with("how ") {
            return Ok(TriageDecision {
                priority: Priority::DirectReply,
                intent: "question".into(),
                escalate_to_llm: true,
                matter_hint: None,
                rationale: "explicit question; escalate to reasoning provider".into(),
            });
        }

        if !new_entities.is_empty() {
            return Ok(TriageDecision {
                priority: Priority::Normal,
                intent: "entity_capture".into(),
                escalate_to_llm: false,
                matter_hint: None,
                rationale: format!(
                    "captured {} novel entities deterministically without LLM",
                    new_entities.len()
                ),
            });
        }

        Ok(TriageDecision {
            priority: Priority::Low,
            intent: "log_note".into(),
            escalate_to_llm: false,
            matter_hint: None,
            rationale: "general note sealed and indexed".into(),
        })
    }
}

/// In-memory StreamSink collecting emitted multiplexed frames for inspection/tests.
#[derive(Debug, Default)]
pub struct VecStreamSink {
    pub frames: Vec<MultiplexFrame>,
}

impl StreamSink for VecStreamSink {
    fn emit(&mut self, frame: MultiplexFrame) -> Result<(), PortError> {
        self.frames.push(frame);
        Ok(())
    }
}
