//! System 1 Runtime Engine: Evidence-First Intake + Fast/Slow Routing + Ready Queue.
//!
//! Guarantees:
//! 1. Every inbound artifact/message is verified against the pinned `KeyRegistry`,
//!    written to Cold CAS, and appended to the hash-chained `EventLog` BEFORE any
//!    classifier, watcher, or LLM sees it.
//! 2. Every outbound frame emitted back to the user is ALSO sealed into Cold CAS
//!    and appended to `EventLog` with `parent_ids` provenance pointers.
//! 3. `ChattinessDial` is enforced in deterministic code, never delegated to an LLM.

use luci2ota_core::{
    safe_preview, CasStore, ChattinessDial, ContentDigest, DeterministicWatcher, DeviceId,
    Direction, EntityExtractor, EvidenceBox, EvidenceError, EvidenceHeader, EvidenceId, EventLog,
    ExtractedEntity, FrameSource, HlcTimestamp, HotIndex, KeyRegistry, LifecycleError,
    LifecycleEvent, LifecycleState, LlmProvider, MediaKind, MultiplexFrame, OriginMeta,
    OutputStyle, PortError, PrincipalKind, Priority, PriorityClassifier, ReadyQueue, SpeakerId,
    StreamSink, TriageDecision, WorkingSetCache,
};
use ed25519_dalek::SigningKey;
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("evidence error: {0}")]
    Evidence(#[from] EvidenceError),
    #[error("port error: {0}")]
    Port(#[from] PortError),
    #[error("lifecycle error: {0}")]
    Lifecycle(#[from] LifecycleError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Summary returned immediately after synchronous intake + fast-lane triage.
#[derive(Debug, Clone)]
pub struct IntakeReceipt {
    pub evidence_id: EvidenceId,
    pub box_digest: ContentDigest,
    pub payload_digest: ContentDigest,
    pub attested_principal: PrincipalKind,
    pub media_kind: MediaKind,
    pub new_entities: Vec<ExtractedEntity>,
    pub triage: Option<TriageDecision>,
    pub lifecycle: LifecycleState,
    pub llm_invoked: bool,
}

/// Configuration for the System 1 node (runs identically on a constrained laptop or cloud box).
pub struct System1Config {
    pub system_device_id: DeviceId,
    pub system_signing_key: SigningKey,
    pub ready_queue_capacity: usize,
    pub working_set_max_bytes: usize,
    pub initial_dial: ChattinessDial,
    pub initial_style: OutputStyle,
}

/// Main System 1 Engine wired purely to swappable trait ports.
pub struct System1Engine<C, L, H, E, P, S>
where
    C: CasStore,
    L: EventLog,
    H: HotIndex,
    E: EntityExtractor,
    P: PriorityClassifier,
    S: StreamSink,
{
    pub cas: C,
    pub log: L,
    pub hot_index: H,
    pub extractor: E,
    pub classifier: P,
    pub sink: S,
    pub registry: KeyRegistry,
    pub ready_queue: ReadyQueue,
    pub working_set: WorkingSetCache,
    pub dial: ChattinessDial,
    pub style: OutputStyle,
    watchers: Vec<Box<dyn DeterministicWatcher>>,
    llm: Option<Box<dyn LlmProvider>>,
    system_device_id: DeviceId,
    system_signing_key: SigningKey,
    clock: HlcTimestamp,
}

impl<C, L, H, E, P, S> System1Engine<C, L, H, E, P, S>
where
    C: CasStore,
    L: EventLog,
    H: HotIndex,
    E: EntityExtractor,
    P: PriorityClassifier,
    S: StreamSink,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: System1Config,
        mut registry: KeyRegistry,
        cas: C,
        log: L,
        hot_index: H,
        extractor: E,
        classifier: P,
        sink: S,
    ) -> Self {
        registry.register(
            config.system_device_id.clone(),
            config.system_signing_key.verifying_key(),
            PrincipalKind::DeterministicSystem,
        );
        Self {
            cas,
            log,
            hot_index,
            extractor,
            classifier,
            sink,
            registry,
            ready_queue: ReadyQueue::new(config.ready_queue_capacity),
            working_set: WorkingSetCache::new(config.working_set_max_bytes),
            dial: config.initial_dial,
            style: config.initial_style,
            watchers: Vec::new(),
            llm: None,
            system_device_id: config.system_device_id,
            system_signing_key: config.system_signing_key,
            clock: HlcTimestamp::ZERO,
        }
    }

    pub fn add_watcher(&mut self, watcher: Box<dyn DeterministicWatcher>) {
        self.watchers.push(watcher);
    }

    pub fn set_llm(&mut self, llm: Option<Box<dyn LlmProvider>>) {
        self.llm = llm;
    }

    /// Live user control: adjust chattiness on the fly ("STFU" <-> "talk more")
    /// and immediately flush any queued items now permitted by the new dial.
    pub fn set_dial(
        &mut self,
        new_dial: ChattinessDial,
        now_wall_ms: u64,
    ) -> Result<usize, RuntimeError> {
        self.dial = new_dial;
        let ready = self.ready_queue.drain_allowed(self.dial);
        let count = ready.len();
        for frame in ready {
            self.seal_and_emit(frame, now_wall_ms)?;
        }
        Ok(count)
    }

    /// Live user control: toggle between Raw Structured Cards and Smooth Conversational templates.
    pub fn set_output_style(&mut self, style: OutputStyle) {
        self.style = style;
    }

    /// Pull top `limit` staged items from the Ready Queue on explicit user request.
    pub fn pull_ready_queue(
        &mut self,
        limit: usize,
        now_wall_ms: u64,
    ) -> Result<usize, RuntimeError> {
        let pulled = self.ready_queue.pull_top(limit);
        let count = pulled.len();
        for frame in pulled {
            self.seal_and_emit(frame, now_wall_ms)?;
        }
        Ok(count)
    }

    /// Process a signed inbound `EvidenceBox` + raw payload through System 1.
    ///
    /// Notice: even if `PriorityClassifier` or `LlmProvider` is unavailable or errors,
    /// Step 1 (CAS + EventLog + Lifecycle + Regex + IntakeAck) ALREADY succeeded and
    /// NOTHING is ever lost.
    pub fn ingest_evidence(
        &mut self,
        evidence: EvidenceBox,
        raw_payload: &[u8],
        now_wall_ms: u64,
    ) -> Result<IntakeReceipt, RuntimeError> {
        // 1. Verify pinned Ed25519 signature, principal non-escalation, and payload hash.
        let attested_principal = evidence.verify(&self.registry, Some(raw_payload))?;

        // 2. Advance Hybrid Logical Clock causally.
        self.clock = HlcTimestamp::observe(self.clock, evidence.header.hlc, now_wall_ms);

        // 3. Persist immutably into Cold CAS & Append-Only Hash-Chained Event Log.
        let stored_digest = self.cas.put(raw_payload)?;
        debug_assert_eq!(stored_digest, evidence.header.payload_digest);
        self.log.append(evidence.clone())?;

        let eid = evidence.header.id.clone();
        let media_kind = evidence.header.media_kind;
        let mut lifecycle = LifecycleState::Unassigned;
        self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;

        // 4. Fast-lane deterministic entity extraction (exact UNIQUE index, 0% false positives).
        let text_opt = std::str::from_utf8(raw_payload).ok();
        let extracted = text_opt
            .map(|t| self.extractor.extract(t))
            .unwrap_or_default();
        let mut new_entities = Vec::new();
        for ent in &extracted {
            if self.hot_index.upsert_entity(&eid, ent)? {
                new_entities.push(ent.clone());
            }
        }

        // 5. Instant microsecond/millisecond Intake ACK (always DirectReply -> passes Mute).
        let ack_text = match self.style {
            OutputStyle::Structured => format!(
                "[ACK {eid}] {} ({} B) · {} new entities · {}",
                media_kind.ack_label(),
                evidence.header.payload_bytes,
                new_entities.len(),
                evidence.box_digest
            ),
            OutputStyle::Conversational => format!(
                "Captured {} ({} bytes) as {}. Found {} new entities.",
                media_kind.ack_label(),
                evidence.header.payload_bytes,
                eid,
                new_entities.len()
            ),
        };
        let ack_hlc = self.tick_clock(now_wall_ms);
        self.dispatch_frame(
            MultiplexFrame {
                outbound_id: None,
                hlc: ack_hlc,
                source: FrameSource::IntakeAck,
                priority: Priority::DirectReply,
                derived_from: vec![eid.clone()],
                structured: json!({
                    "evidence_id": eid.to_string(),
                    "media_kind": media_kind,
                    "bytes": evidence.header.payload_bytes,
                    "payload_digest": stored_digest,
                    "new_entities": new_entities.len(),
                    "principal": attested_principal,
                }),
                text: ack_text,
            },
            now_wall_ms,
        )?;

        // 6. Fast-lane Deterministic Watchers (zero LLM).
        let preview = text_opt.map(|t| safe_preview(t, 280));
        let mut watcher_handled = false;
        let mut watcher_actions = Vec::new();
        for w in &self.watchers {
            if let Some(action) = w.inspect(&evidence, preview.as_deref(), &extracted) {
                watcher_actions.push(action);
            }
        }
        for action in watcher_actions {
            watcher_handled = true;
            lifecycle = lifecycle.transition(LifecycleEvent::AssignWorkflow {
                workflow_id: action.workflow_id.clone(),
            })?;
            if action.completes_workflow {
                lifecycle = lifecycle.transition(LifecycleEvent::CompleteWorkflow {
                    workflow_id: action.workflow_id.clone(),
                    note: action.summary.clone(),
                })?;
            }
            self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;

            let watcher_text = match self.style {
                OutputStyle::Structured => {
                    format!("[WATCHER:{}] {}", action.watcher_name, action.summary)
                }
                OutputStyle::Conversational => {
                    format!("Handled automatically ({}): {}", action.watcher_name, action.summary)
                }
            };
            let watcher_hlc = self.tick_clock(now_wall_ms);
            self.dispatch_frame(
                MultiplexFrame {
                    outbound_id: None,
                    hlc: watcher_hlc,
                    source: FrameSource::WatcherEvent,
                    priority: action.priority,
                    derived_from: vec![eid.clone()],
                    structured: action.payload,
                    text: watcher_text,
                },
                now_wall_ms,
            )?;
        }

        // 7. Small Priority/Intent Classifier (fault-isolated: failure NEVER loses intake).
        let triage = self
            .classifier
            .classify(&evidence, preview.as_deref(), &new_entities)
            .ok();

        let mut llm_invoked = false;
        if let Some(ref decision) = triage {
            if !watcher_handled {
                if decision.escalate_to_llm {
                    lifecycle = lifecycle.transition(LifecycleEvent::AssignWorkflow {
                        workflow_id: format!("wf-llm-{}", decision.intent),
                    })?;
                    self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;
                } else if !new_entities.is_empty() {
                    lifecycle = lifecycle.transition(LifecycleEvent::AssignWorkflow {
                        workflow_id: "wf-entity-index".into(),
                    })?;
                    lifecycle = lifecycle.transition(LifecycleEvent::CompleteWorkflow {
                        workflow_id: "wf-entity-index".into(),
                        note: format!("indexed {} novel entities", new_entities.len()),
                    })?;
                    self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;
                } else {
                    // Universal "Done" invariant: novel unhandled pattern enters WorkflowBuilding.
                    lifecycle = lifecycle.transition(LifecycleEvent::StartWorkflowDesign {
                        draft_workflow_id: format!("draft-{}", decision.intent),
                    })?;
                    self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;
                }
            }

            if decision.escalate_to_llm {
                let llm_out = self.llm.as_ref().and_then(|llm| {
                    let model_id = llm.model_id().to_string();
                    llm.respond(
                        preview.as_deref().unwrap_or(""),
                        std::slice::from_ref(&eid),
                    )
                        .ok()
                        .map(|reply| (model_id, reply))
                });
                if let Some((model_id, reply)) = llm_out {
                    llm_invoked = true;
                    let llm_hlc = self.tick_clock(now_wall_ms);
                    self.dispatch_frame(
                        MultiplexFrame {
                            outbound_id: None,
                            hlc: llm_hlc,
                            source: FrameSource::LlmGeneration,
                            priority: decision.priority,
                            derived_from: vec![eid.clone()],
                            structured: json!({
                                "model_id": model_id,
                                "intent": decision.intent,
                                "rationale": decision.rationale,
                            }),
                            text: reply,
                        },
                        now_wall_ms,
                    )?;
                    if let LifecycleState::InFlight { ref workflow_id } = lifecycle {
                        lifecycle = lifecycle.clone().transition(
                            LifecycleEvent::CompleteWorkflow {
                                workflow_id: workflow_id.clone(),
                                note: format!("answered by {model_id}"),
                            },
                        )?;
                        self.hot_index.set_lifecycle(&eid, lifecycle.clone())?;
                    }
                }
            } else if !new_entities.is_empty() {
                let db_text = match self.style {
                    OutputStyle::Structured => format!(
                        "[DB_FACT] +{} new entities recorded for {}",
                        new_entities.len(),
                        eid
                    ),
                    OutputStyle::Conversational => format!(
                        "I logged {} new details from that message directly into your index.",
                        new_entities.len()
                    ),
                };
                let db_hlc = self.tick_clock(now_wall_ms);
                self.dispatch_frame(
                    MultiplexFrame {
                        outbound_id: None,
                        hlc: db_hlc,
                        source: FrameSource::DeterministicDb,
                        priority: decision.priority,
                        derived_from: vec![eid.clone()],
                        structured: json!({ "new_entities": new_entities }),
                        text: db_text,
                    },
                    now_wall_ms,
                )?;
            }
        }

        Ok(IntakeReceipt {
            evidence_id: eid,
            box_digest: evidence.box_digest,
            payload_digest: stored_digest,
            attested_principal,
            media_kind,
            new_entities,
            triage,
            lifecycle,
            llm_invoked,
        })
    }

    /// Push an asynchronous background insight / small-talk / alert through the
    /// deterministic `ChattinessDial` gate (either emits immediately OR parks in `ReadyQueue`).
    pub fn submit_proactive_frame(
        &mut self,
        frame: MultiplexFrame,
        now_wall_ms: u64,
    ) -> Result<bool, RuntimeError> {
        self.dispatch_frame(frame, now_wall_ms)
    }

    fn dispatch_frame(
        &mut self,
        frame: MultiplexFrame,
        now_wall_ms: u64,
    ) -> Result<bool, RuntimeError> {
        if self.dial.allows_immediate(frame.priority) {
            self.seal_and_emit(frame, now_wall_ms)?;
            Ok(true)
        } else {
            self.ready_queue.push(frame);
            Ok(false)
        }
    }

    /// Seal every outbound frame as an immutable `Direction::Outbound` EvidenceBox
    /// before emitting it to the UI sink (Rule #1: system speech is also captured).
    fn seal_and_emit(
        &mut self,
        mut frame: MultiplexFrame,
        now_wall_ms: u64,
    ) -> Result<(), RuntimeError> {
        let hlc = self.tick_clock(now_wall_ms);
        frame.hlc = hlc;

        let payload_bytes = serde_json::to_vec(&frame)?;
        let payload_digest = self.cas.put(&payload_bytes)?;
        let (next_seq, prev_digest) = match self.log.head_for_device(&self.system_device_id)? {
            Some((seq, d)) => (seq.saturating_add(1), Some(d)),
            None => (1, None),
        };
        let outbound_id = EvidenceId::new(self.system_device_id.clone(), next_seq);

        let header = EvidenceHeader {
            schema_version: 1,
            id: outbound_id.clone(),
            hlc,
            direction: Direction::Outbound,
            media_kind: MediaKind::StructuredJson,
            origin: OriginMeta {
                speaker_id: SpeakerId::new(format!("system:{}", self.system_device_id)),
                source_ip: "local".into(),
                channel: "multiplex-stream".into(),
            },
            claimed_principal: PrincipalKind::DeterministicSystem,
            payload_digest,
            payload_bytes: payload_bytes.len() as u64,
            prev_box_digest: prev_digest,
            parent_ids: frame.derived_from.clone(),
            filename: None,
        };

        let sealed = EvidenceBox::seal(header, Some(&self.system_signing_key))?;
        self.log.append(sealed)?;

        frame.outbound_id = Some(outbound_id);
        self.sink.emit(frame)?;
        Ok(())
    }

    fn tick_clock(&mut self, now_wall_ms: u64) -> HlcTimestamp {
        self.clock = HlcTimestamp::tick(self.clock, now_wall_ms);
        self.clock
    }
}
