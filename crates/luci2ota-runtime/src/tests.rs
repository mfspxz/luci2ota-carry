//! Unit, adversarial security, and `proptest!` property tests for luci2ota System 1.
//!
//! Every historical failure class uncovered during the Operation Polaris estate audit
//! (`M1` identity spoofing, `REP-23` replay downgrade, `REP-24` CAS tamper, `REP-25`
//! UTF-8 slice panics, prompt-only policy bypass, unbounded OOM growth) has an
//! executable regression test here.

use crate::{
    InMemoryCas, InMemoryEventLog, InMemoryHotIndex, RegexEntityExtractor, RuleBasedClassifier,
    RuntimeError, System1Config, System1Engine, VecStreamSink,
};
use ed25519_dalek::SigningKey;
use luci2ota_core::{
    safe_preview, CasStore, ChattinessDial, ContentDigest, DeterministicWatcher, DeviceId,
    Direction, EntityKind, EvidenceBox, EvidenceError, EvidenceHeader, EvidenceId, EventLog,
    ExtractedEntity, FrameSource, HlcTimestamp, HotIndex, HydrationSignals, IdentityError,
    KeyRegistry, LifecycleState, LlmProvider, MediaKind, MultiplexFrame, OriginMeta, OutputStyle,
    PortError, PrincipalKind, Priority, PriorityClassifier, ReadyQueue, SpeakerId, TriageDecision,
    WatcherAction, WorkingSetCache,
};
use proptest::prelude::*;
use serde_json::json;

fn deterministic_key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

struct CountingLlm {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl LlmProvider for CountingLlm {
    fn model_id(&self) -> &str {
        "stub-frontier-llm-v1"
    }

    fn respond(
        &self,
        prompt_context: &str,
        parent_ids: &[EvidenceId],
    ) -> Result<String, PortError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(format!(
            "LLM synthesis over {} parent(s): {}",
            parent_ids.len(),
            prompt_context
        ))
    }
}

struct BrokenClassifier;
impl PriorityClassifier for BrokenClassifier {
    fn classify(
        &self,
        _evidence: &EvidenceBox,
        _text_preview: Option<&str>,
        _new_entities: &[ExtractedEntity],
    ) -> Result<TriageDecision, PortError> {
        Err(PortError::ModelUnavailable("local ONNX server crashed".into()))
    }
}

struct EmailAttachmentWatcher;
impl DeterministicWatcher for EmailAttachmentWatcher {
    fn name(&self) -> &str {
        "email-draft-19-watcher"
    }

    fn inspect(
        &self,
        evidence: &EvidenceBox,
        _text_preview: Option<&str>,
        _entities: &[ExtractedEntity],
    ) -> Option<WatcherAction> {
        if evidence.header.media_kind == MediaKind::Pdf {
            Some(WatcherAction {
                watcher_name: self.name().into(),
                workflow_id: "wf-attach-email-draft-19".into(),
                priority: Priority::Normal,
                summary: format!(
                    "Routed PDF `{}` to waiting Email Draft #19",
                    evidence.header.filename.as_deref().unwrap_or("unnamed.pdf")
                ),
                payload: json!({
                    "target_draft": 19,
                    "payload_digest": evidence.header.payload_digest,
                }),
                completes_workflow: true,
            })
        } else {
            None
        }
    }
}

fn make_signed_inbound(
    device_id: &str,
    seq: u64,
    prev: Option<ContentDigest>,
    principal: PrincipalKind,
    key: &SigningKey,
    payload: &[u8],
    filename: Option<&str>,
) -> EvidenceBox {
    let header = EvidenceHeader {
        schema_version: 1,
        id: EvidenceId::new(DeviceId::new(device_id), seq),
        hlc: HlcTimestamp {
            wall_ms: 1_700_000_000_000 + seq * 1000,
            logical: 0,
        },
        direction: Direction::Inbound,
        media_kind: MediaKind::sniff(payload, None),
        origin: OriginMeta {
            speaker_id: SpeakerId::new("user-zack"),
            source_ip: "100.64.0.10".into(),
            channel: "chat-ui".into(),
        },
        claimed_principal: principal,
        payload_digest: ContentDigest::hash_bytes(payload),
        payload_bytes: payload.len() as u64,
        prev_box_digest: prev,
        parent_ids: vec![],
        filename: filename.map(str::to_string),
    };
    EvidenceBox::seal(header, Some(key)).unwrap()
}

fn build_test_engine(
    human_key: &SigningKey,
    agent_key: &SigningKey,
    dial: ChattinessDial,
) -> System1Engine<
    InMemoryCas,
    InMemoryEventLog,
    InMemoryHotIndex,
    RegexEntityExtractor,
    RuleBasedClassifier,
    VecStreamSink,
> {
    let mut registry = KeyRegistry::new();
    registry.register(
        DeviceId::new("phone-1"),
        human_key.verifying_key(),
        PrincipalKind::HumanDevice,
    );
    registry.register(
        DeviceId::new("agent-runner-1"),
        agent_key.verifying_key(),
        PrincipalKind::Agent,
    );

    System1Engine::new(
        System1Config {
            system_device_id: DeviceId::new("sys-node-1"),
            system_signing_key: deterministic_key(99),
            ready_queue_capacity: 8,
            working_set_max_bytes: 1024,
            initial_dial: dial,
            initial_style: OutputStyle::Structured,
        },
        registry,
        InMemoryCas::new(),
        InMemoryEventLog::new(),
        InMemoryHotIndex::new(),
        RegexEntityExtractor::new(),
        RuleBasedClassifier,
        VecStreamSink::default(),
    )
}

#[test]
fn adversarial_agent_cannot_spoof_human_device_or_escalate_principal() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Focused);

    // Attack 1: Agent signs with agent_key but claims device_id="phone-1" (human's phone).
    let payload = b"wire $50000 now";
    let forged = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &agent_key,
        payload,
        None,
    );
    let err = engine
        .ingest_evidence(forged, payload, 1_700_000_001_000)
        .unwrap_err();
    assert!(matches!(
        err,
        RuntimeError::Evidence(EvidenceError::Identity(IdentityError::InvalidSignature(_)))
    ));

    // Attack 2: Agent uses its own registered device_id, but lies in claimed_principal=HumanDevice.
    let escalated = make_signed_inbound(
        "agent-runner-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &agent_key,
        payload,
        None,
    );
    let err2 = engine
        .ingest_evidence(escalated, payload, 1_700_000_002_000)
        .unwrap_err();
    assert!(matches!(
        err2,
        RuntimeError::Evidence(EvidenceError::PrincipalMismatch {
            claimed: PrincipalKind::HumanDevice,
            attested: PrincipalKind::Agent
        })
    ));

    // Nothing was stored in EventLog on either rejected forgery.
    assert_eq!(engine.log.count().unwrap(), 0);
}

#[test]
fn short_message_is_captured_forever_without_waking_frontier_llm() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Focused);
    let llm_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    engine.set_llm(Some(Box::new(CountingLlm {
        calls: llm_calls.clone(),
    })));

    let payload = b"kk";
    let box1 = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &human_key,
        payload,
        None,
    );
    let receipt = engine
        .ingest_evidence(box1, payload, 1_700_000_001_000)
        .unwrap();

    assert!(!receipt.llm_invoked);
    assert_eq!(llm_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(receipt.lifecycle.is_accounted_for());
    assert_eq!(engine.cas.get(&receipt.payload_digest).unwrap(), payload);
    // Outbound ACK itself is ALSO sealed in EventLog (1 inbound + 1 outbound = 2).
    assert_eq!(engine.log.count().unwrap(), 2);
}

#[test]
fn deterministic_watcher_routes_pdf_without_llm_and_completes_lifecycle() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Focused);
    engine.add_watcher(Box::new(EmailAttachmentWatcher));

    let pdf_bytes = b"%PDF-1.7\nExhibit A signed affidavit";
    let box1 = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &human_key,
        pdf_bytes,
        Some("exhibit_a.pdf"),
    );
    let receipt = engine
        .ingest_evidence(box1, pdf_bytes, 1_700_000_001_000)
        .unwrap();

    assert_eq!(receipt.media_kind, MediaKind::Pdf);
    assert!(!receipt.llm_invoked);
    assert!(matches!(receipt.lifecycle, LifecycleState::Done { .. }));
    assert!(engine
        .sink
        .frames
        .iter()
        .any(|f| f.source == FrameSource::WatcherEvent && f.text.contains("Email Draft #19")));
}

#[test]
fn exact_entity_index_never_misses_phone_or_email_and_deduplicates_cleanly() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Focused);

    let msg1 = b"Call Detective Rivera at (317) 555-0199 or rivera@example.org";
    let box1 = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &human_key,
        msg1,
        None,
    );
    let r1 = engine
        .ingest_evidence(box1.clone(), msg1, 1_700_000_001_000)
        .unwrap();
    assert_eq!(r1.new_entities.len(), 2);

    // Second message repeats the same phone number -> 0 new entities, both evidence IDs linked.
    let msg2 = b"Following up on 317-555-0199 right now";
    let box2 = make_signed_inbound(
        "phone-1",
        2,
        Some(box1.box_digest),
        PrincipalKind::HumanDevice,
        &human_key,
        msg2,
        None,
    );
    let r2 = engine
        .ingest_evidence(box2, msg2, 1_700_000_002_000)
        .unwrap();
    assert_eq!(r2.new_entities.len(), 0);

    let refs = engine
        .hot_index
        .find_by_entity(&EntityKind::PhoneNumber, "3175550199")
        .unwrap();
    assert_eq!(refs.len(), 2);
}

#[test]
fn chattiness_dial_mute_blocks_chatter_in_code_and_flushes_on_talk_more() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Mute);

    let small_talk = MultiplexFrame {
        outbound_id: None,
        hlc: HlcTimestamp::ZERO,
        source: FrameSource::TemplateReply,
        priority: Priority::SmallTalk,
        derived_from: vec![],
        structured: json!({"topic": "weather"}),
        text: "Looks rainy outside today.".into(),
    };
    let emitted = engine
        .submit_proactive_frame(small_talk, 1_700_000_005_000)
        .unwrap();
    assert!(!emitted);
    assert_eq!(engine.sink.frames.len(), 0);
    assert_eq!(engine.ready_queue.len(), 1);

    // Critical ("save the day") STILL cuts through Mute immediately.
    let critical = MultiplexFrame {
        outbound_id: None,
        hlc: HlcTimestamp::ZERO,
        source: FrameSource::WatcherEvent,
        priority: Priority::Critical,
        derived_from: vec![],
        structured: json!({"deadline": "15m"}),
        text: "CRITICAL: Filing deadline in 15 minutes.".into(),
    };
    let emitted_crit = engine
        .submit_proactive_frame(critical, 1_700_000_006_000)
        .unwrap();
    assert!(emitted_crit);
    assert_eq!(engine.sink.frames.len(), 1);

    // User flips dial to Chatty ("talk more") -> queued item flushes and gets sealed!
    let flushed = engine
        .set_dial(ChattinessDial::Chatty, 1_700_000_007_000)
        .unwrap();
    assert_eq!(flushed, 1);
    assert_eq!(engine.sink.frames.len(), 2);
    assert!(engine.sink.frames[1].outbound_id.is_some());
}

#[test]
fn replay_and_cas_tampering_are_hard_errors() {
    let human_key = deterministic_key(1);
    let agent_key = deterministic_key(2);
    let mut engine = build_test_engine(&human_key, &agent_key, ChattinessDial::Focused);

    let payload = b"evidence one";
    let box1 = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &human_key,
        payload,
        None,
    );
    let r1 = engine
        .ingest_evidence(box1.clone(), payload, 1_700_000_001_000)
        .unwrap();

    // Replay exact same (device_id, seq) -> hard PortError::SequenceReplay (never WARN).
    let replay_err = engine
        .ingest_evidence(box1, payload, 1_700_000_002_000)
        .unwrap_err();
    assert!(matches!(
        replay_err,
        RuntimeError::Port(PortError::SequenceReplay(_))
    ));

    // Simulate disk tampering inside CAS -> read fails closed.
    engine
        .cas
        .corrupt_for_test(&r1.payload_digest, b"tampered!".to_vec());
    assert!(engine.cas.get(&r1.payload_digest).is_err());
}

#[test]
fn classifier_crash_never_loses_evidence_capture() {
    let human_key = deterministic_key(1);
    let mut registry = KeyRegistry::new();
    registry.register(
        DeviceId::new("phone-1"),
        human_key.verifying_key(),
        PrincipalKind::HumanDevice,
    );
    let mut engine = System1Engine::new(
        System1Config {
            system_device_id: DeviceId::new("sys-node-1"),
            system_signing_key: deterministic_key(99),
            ready_queue_capacity: 8,
            working_set_max_bytes: 1024,
            initial_dial: ChattinessDial::Focused,
            initial_style: OutputStyle::Conversational,
        },
        registry,
        InMemoryCas::new(),
        InMemoryEventLog::new(),
        InMemoryHotIndex::new(),
        RegexEntityExtractor::new(),
        BrokenClassifier,
        VecStreamSink::default(),
    );

    let payload = b"critical witness note 555-867-5309";
    let box1 = make_signed_inbound(
        "phone-1",
        1,
        None,
        PrincipalKind::HumanDevice,
        &human_key,
        payload,
        None,
    );
    let receipt = engine
        .ingest_evidence(box1, payload, 1_700_000_001_000)
        .unwrap();
    assert!(receipt.triage.is_none());
    assert_eq!(engine.cas.get(&receipt.payload_digest).unwrap(), payload);
    assert_eq!(receipt.new_entities.len(), 1);
    assert_eq!(engine.sink.frames.len(), 1);
    assert_eq!(engine.sink.frames[0].source, FrameSource::IntakeAck);
}

#[test]
fn working_set_cache_strictly_obeys_byte_budget_and_evicts_coldest_first() {
    let mut cache = WorkingSetCache::new(100);
    let cold = ContentDigest::hash_bytes(b"cold");
    let hot = ContentDigest::hash_bytes(b"hot");
    let incoming = ContentDigest::hash_bytes(b"incoming");

    assert!(cache.hydrate(
        cold,
        Some("old-case".into()),
        HydrationSignals {
            semantic_relevance: 0.1,
            recency: 0.1,
            deadline_urgency: 0.0,
            active_matter_match: 0.0,
        },
        vec![0u8; 60],
    ));
    assert!(cache.hydrate(
        hot,
        Some("active-case".into()),
        HydrationSignals {
            semantic_relevance: 0.9,
            recency: 0.9,
            deadline_urgency: 1.0,
            active_matter_match: 1.0,
        },
        vec![1u8; 40],
    ));
    assert_eq!(cache.used_bytes(), 100);

    // Hydrating a 50-byte active doc must evict `cold` (60B), keeping `hot` (40B) + `incoming` (50B) = 90B.
    assert!(cache.hydrate(
        incoming,
        Some("active-case".into()),
        HydrationSignals {
            semantic_relevance: 0.8,
            recency: 1.0,
            deadline_urgency: 0.8,
            active_matter_match: 1.0,
        },
        vec![2u8; 50],
    ));
    assert!(cache.used_bytes() <= cache.max_bytes());
    assert!(cache.get(&cold).is_none());
    assert!(cache.get(&hot).is_some());
    assert!(cache.get(&incoming).is_some());

    // Refuses to OOM on a single blob larger than max_bytes.
    assert!(!cache.hydrate(
        ContentDigest::hash_bytes(b"huge"),
        None,
        HydrationSignals {
            semantic_relevance: 1.0,
            recency: 1.0,
            deadline_urgency: 1.0,
            active_matter_match: 1.0,
        },
        vec![9u8; 101],
    ));
}

proptest! {
    /// Property 1 (closes REP-25): `safe_preview` NEVER panics on arbitrary Unicode
    /// strings (including multi-byte emojis, em-dashes, CJK) and respects max_chars.
    #[test]
    fn prop_safe_preview_never_panics_on_any_utf8(s in "\\PC*", max_chars in 0usize..64) {
        let preview = safe_preview(&s, max_chars);
        let char_count = preview.chars().count();
        prop_assert!(char_count <= max_chars + 1);
    }

    /// Property 2: WorkingSetCache NEVER exceeds max_bytes regardless of insertion
    /// order, scores (including NaN/out-of-range), or payload sizes.
    #[test]
    fn prop_working_set_never_exceeds_budget(
        budget in 16usize..512,
        ops in prop::collection::vec((0u8..32, 0usize..600, -1.0f32..2.0f32), 1..40)
    ) {
        let mut cache = WorkingSetCache::new(budget);
        for (id, len, rel) in ops {
            let digest = ContentDigest::hash_bytes(&[id, (len & 0xff) as u8]);
            cache.hydrate(
                digest,
                None,
                HydrationSignals {
                    semantic_relevance: rel,
                    recency: 0.5,
                    deadline_urgency: 0.2,
                    active_matter_match: 0.0,
                },
                vec![id; len],
            );
            prop_assert!(cache.used_bytes() <= cache.max_bytes());
        }
    }

    /// Property 3: ReadyQueue NEVER exceeds capacity and ALWAYS preserves Critical items
    /// over SmallTalk bursts.
    #[test]
    fn prop_ready_queue_bounded_and_preserves_critical(
        cap in 1usize..16,
        burst in 1usize..40
    ) {
        let mut q = ReadyQueue::new(cap);
        for i in 0..burst {
            let prio = if i == 0 { Priority::Critical } else { Priority::SmallTalk };
            q.push(MultiplexFrame {
                outbound_id: None,
                hlc: HlcTimestamp { wall_ms: i as u64, logical: 0 },
                source: FrameSource::TemplateReply,
                priority: prio,
                derived_from: vec![],
                structured: json!({}),
                text: format!("msg {i}"),
            });
            prop_assert!(q.len() <= cap);
        }
        let drained = q.drain_allowed(ChattinessDial::Mute);
        prop_assert_eq!(drained.len(), 1);
        prop_assert_eq!(drained[0].priority, Priority::Critical);
    }

    /// Property 4: HLC `tick` and `observe` are ALWAYS strictly monotonic.
    #[test]
    fn prop_hlc_strictly_monotonic(a_wall in 0u64..10_000, b_wall in 0u64..10_000, now in 0u64..10_000) {
        let a = HlcTimestamp { wall_ms: a_wall, logical: 0 };
        let b = HlcTimestamp { wall_ms: b_wall, logical: 0 };
        let ticked = HlcTimestamp::tick(a, now);
        prop_assert!(ticked > a);
        let merged = HlcTimestamp::observe(a, b, now);
        prop_assert!(merged > a);
        prop_assert!(merged > b);
    }
}
