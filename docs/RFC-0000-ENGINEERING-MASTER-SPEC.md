# RFC-0000: `luci2ota` Engineering Master Specification & 30-Point Adversarial Red-Team Suite

- **Document ID:** `RFC-0000`
- **Status:** Engineering Handoff Specification (Reference Implementation Verified on `main`)
- **License:** The Unlicense (Public Domain Dedication — see `LICENSE`)
- **Language & Core Target:** 100% Rust — zero-syscall core crates (`luci2ota-core`, `luci2ota-layer2`, `luci2ota-layer3`, `luci2ota-layer4`) portable across native Linux (`x86_64`/`aarch64`), Android JNI (`arm64-v8a`), `wasmi` fuel-metered sandboxes, and Cloudflare Workers (`wasm32-unknown-unknown`).

---

## PART I — Executive Summary & Engineering Doctrine

### 1.1 Problem Statement
Conventional AI assistant and coding-agent architectures place a probabilistic language model directly on the ingress and control path. This causes six structural failure classes repeatedly observed in production:
1. **Silent information loss** (models summarize away phone numbers, IDs, files, and timestamps).
2. **Self-asserted trust & identity spoofing** (agents impersonate operators or verify envelopes against attacker-supplied public keys).
3. **Unverifiable execution claims** (models claim tests passed or edits succeeded without independent deterministic receipts).
4. **Prompt-only security & UX controls** (rate limits, quiet modes, and tool boundaries degrade over long contexts).
5. **Vendor / model / database lock-in** (application logic tangled with one cloud DB or one LLM SDK).
6. **Unbounded resource growth** (systems OOM on constrained laptops or low-RAM VMs).

### 1.2 Architectural Thesis
> **Capture, indexing, policy enforcement, and verification are deterministic Rust machinery. Probabilistic AI models are strictly optional, read-only, swappable adapters invoked only at explicit judgment points.**

### 1.3 Non-Negotiable Engineering Laws
1. **95/5 Doctrine:** Workflows are ≥95% deterministic code and ≤5% bounded AI proposal steps (`max_ai_bps = 500`), with a mandatory deterministic `VerificationCheck` after every `ModelProposal`.
2. **Kleene Strong Ternary Epistemic Logic (`TernaryVerdict`):** Every claim, check, and promotion gate evaluates to `Proven`, `Disproven`, or `Unknown`. Absence of evidence is `Unknown` (fail-closed) — never `Proven`.
3. **Default-Deny Security:** Every delegated agent, MCP client, and plugin starts with **zero permissions**. Hard invariants (no `Operator` signing keys, no raw credentials, no raw shell, no Cold CAS mutation) fail closed at config validation and runtime.
4. **Zero-Syscall Portable Core:** Layers 1–4 core crates perform zero filesystem, network, or wall-clock syscalls (timestamps are injected). This enables identical execution across native Linux, Android APK, `wasmi` sandboxes, and Cloudflare Workers WASM.
5. **Minimalism Without Cutting Trust Boundaries:** Prefer standard library and vetted crates over bespoke abstractions, but never omit cryptographic verification, bounds checking, replay protection, or failure handling.
6. **Dual-Audience Accessibility:** Ship a 1-command **"Just Works"** preset (`luci2ota init` + `Basic10` + single local binary) requiring zero specialist setup, while exposing full 4-layer customization for fleet engineering.

---

## PART II — Four-Layer System Architecture

```text
╔══════════════════════════════════════════════════════════════════════════════╗
║  LAYER 4 — PLUGGABLE CAPABILITIES & UNIFIED DUAL-RECALL DOCFORGE             ║
║  Capability Trait · Deterministic Algorithms · Allowlisted MCP Surface ·     ║
║  DocForge (Human HTML/MD + Machine llms.txt/graph.json) · Domain Packs       ║
╚══════════════════════════════════════▲═══════════════════════════════════════╝
                                       │
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  LAYER 3 — DEFAULT-DENY SECURITY, AUTH BROKER & VERIFICATION GATE            │
│  DefaultDenyPolicy · CapabilityLeaseBroker · Ternary MutationGate · Red-Team │
└──────────────────────────────────────▲───────────────────────────────────────┘
                                       │
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  LAYER 2 — ONTOLOGY, PROVENANCE MEMORY, 95/5 WORKFLOWS & DATA PERSONAS       │
│  Ontology (Basic10 | GO-50+D25/C25[NVIDIA Auto] | NVIDIA Auto | Custom) ·    │
│  ProvenanceGraph (SITG Contradictions) · WorkflowSpec · PersonaProfile       │
└──────────────────────────────────────▲───────────────────────────────────────┘
                                       │
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  LAYER 1 — EVIDENCE-FIRST INTAKE, STORAGE PORTS & MULTIPLEXED I/O BUS        │
│  EvidenceBox · BLAKE3 · Ed25519 KeyRegistry · (DeviceId, seq) + HLC ·        │
│  Cold CAS · EventLog · Exact HotIndex · WorkingSetCache · ChattinessDial     │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Layer 1 — Evidence-First Intake & Hexagonal I/O Bus (`luci2ota-core`, `luci2ota-runtime`)

#### Immutable Wire Model (`EvidenceBox`)
Every inbound utterance/file/media drop **and** every outbound system/watcher/LLM frame is sealed as an immutable `EvidenceBox`:
- **Atomic Offline ID:** `EvidenceId { device_id: DeviceId, local_seq: u64 }` — strictly monotonic per device starting at `1`; requires no central coordinator.
- **Causal Clock:** `HlcTimestamp { wall_ms: u64, logical: u32 }` — strictly monotonic under both `tick()` and remote `observe()`.
- **Canonical Serialization (`canon.rs`):** Recursive `BTreeMap` key sorting at every JSON nesting depth — immune to `serde_json` `preserve_order` Cargo feature unification.
- **Cryptographic Binding:**
  - `payload_digest = BLAKE3(raw_bytes)`
  - `box_digest = BLAKE3("luci2ota.evidence.v1\0" || canonical_json(header))`
  - `prev_box_digest = Option<ContentDigest>` (hash-chain continuity per device)
  - `signature_hex = Ed25519(device_signing_key, box_digest)`
- **Pinned Trust Verification (`KeyRegistry`):** Verification **never** trusts any key embedded inside an envelope. It resolves `device_id` exclusively from the caller-pinned `KeyRegistry` (`DeviceId -> (VerifyingKey, PrincipalKind, revoked)`), checks Ed25519 signature, checks raw payload bytes against `payload_digest` and `payload_bytes`, and rejects any mismatch between `claimed_principal` and registry-attested `PrincipalKind` (`Operator`, `DelegatedAgent`, `SystemService`, `UntrustedOrigin`).

#### Storage Separation (Bronze / Silver Pattern — CQRS)
- **Immutable Source of Truth (Bronze):**
  1. `CasStore`: Immutable raw bytes keyed by BLAKE3 digest; verified on every read; encrypted at rest (`XChaCha20-Poly1305` with plaintext digest as AAD).
  2. `EventLog`: Append-only hash-chained sequence of `EvidenceBox` envelopes; rejects duplicate/non-monotonic `(device_id, local_seq)` and broken `prev_box_digest` as hard errors (never `WARN`).
- **Rebuildable Hot Projection (Silver):**
  3. `HotIndex`: Lifecycle state table + **exact `UNIQUE(EntityKind, normalized)` entity index** (0% false-positive drops — bare Bloom filters are explicitly forbidden on ingest because false positives silently drop novel phone numbers/emails/keys) + full-text search (`tantivy` mmap or SQLite FTS5). Completely disposable and 100% rebuildable from `EventLog + CasStore`.

#### Deterministic Runtime Controls
- **Universal Lifecycle FSM (`LifecycleState`):** `Unassigned -> WorkflowBuilding | InFlight -> Done | Superseded`. Terminal states (`Done`, `Superseded`) cannot be reopened.
- **Code-Enforced `ChattinessDial` (`0: Mute` .. `3: Chatty`):** Gates outbound `MultiplexFrame` delivery in Rust code (never an LLM prompt). On `Mute`, only `DirectReply` (including microsecond `IntakeAck`) and `Critical` alerts pass; lower tiers park in the bounded `ReadyQueue`.
- **Output Style Toggle (`OutputStyle`):** `Structured` (un-hallucinatable telemetry cards) ↔ `Conversational` (templated connective prose). Every outbound frame carries explicit `FrameSource` (`IntakeAck | DeterministicDb | WatcherEvent | TemplateReply | LlmGeneration`) and `derived_from: Vec<EvidenceId>` and is itself sealed into `CasStore + EventLog`.
- **Predictive Working-Set Cache (`WorkingSetCache`):** Strictly byte-bounded (`used_bytes <= max_bytes` invariant proven via `proptest!`). Hydrates active matter documents scored by `(semantic_relevance, recency, deadline_urgency, active_matter_match)`, evicts lowest-score/oldest items, and refuses single blobs larger than `max_bytes` (streaming directly from Cold CAS instead of OOMing).
- **UTF-8 Safety:** All text truncation uses char-boundary iteration (`safe_preview`), never raw byte slicing.

#### The 9 Swappable Hexagonal Trait Ports (`luci2ota-core::ports`)
`CasStore`, `EventLog`, `HotIndex`, `EntityExtractor`, `VectorEmbedder`, `PriorityClassifier`, `DeterministicWatcher`, `LlmProvider`, `StreamSink`.

---

### 2.2 Layer 2 — Ontology, Provenance Graph, 95/5 Workflows & Personas (`luci2ota-layer2`)

#### Ontology Registry (`OntologyPreset`) — 4 Modes
1. **`Basic10` (Default — "Just Works"):** `ENTITY`, `ATTRIBUTE`, `RELATIONSHIP`, `EVENT`, `CLAIM`, `EVIDENCE`, `DECISION`, `MATTER`, `ACTION`, `STATE`.
2. **`Go50 { d25, c25 }` (Experimental Operator Ring):**
   - Exact 50-term board from `GO_ONTOLOGY_v1_LOCK.md` (pinned SHA-256 `18e06c3486b507fbeae9f87529f5e5dd1d43c87c9c2f0acdd84f74f1bb740041`).
   - Ships with mandatory public notice (`GO50_PUBLIC_WARNING`) warning external adopters that it is an unstandardized personal operator ontology.
   - Provides **Domain (`D-25`, ≤25 terms)** and **Client (`C-25`, ≤25 terms)** ring slots. Both slots natively accept `RingExtensionSource::NvidiaAutoOntology` or `Static` definitions and fail closed if >25 terms are supplied.
3. **`NvidiaAutoOntology(NvidiaAutoOntologyConfig)`:** Adapter contract for `github.com/NVIDIA/auto-ontology` (Apache-2.0 Python semantic-layer generator over DB metadata, served via MCP/REST). Supports `certified_only = true` fail-closed mode and pinned offline term snapshots.
4. **`Custom { name, terms }`:** Exact-match user-defined term set.

*Strictness Rule:* Membership is exact case-sensitive string equality (`contains_exact`). No prefix, substring, or fuzzy coercion.

#### Provenance-Grounded Knowledge Graph (`ProvenanceGraph`)
- Every `KnowledgeNode` must pass `ontology.require_term(...)`, carry a `TernaryVerdict`, and cite ≥1 `EvidenceId` (`MissingProvenance` fails closed).
- Every `KnowledgeEdge` (`Supports | Contradicts | DerivedFrom | Supersedes | RelatesTo`) must cite ≥1 `EvidenceId` and valid endpoints.
- `find_contradictions()` deterministically returns all `Contradicts` pairs (SITG dispute analysis) without LLM involvement.

#### 95/5 Workflow Engine (`WorkflowSpec`) & Personas (`PersonaProfile`)
- `WorkflowSpec::validate()` fails closed if: (a) empty, (b) `ModelProposal` share exceeds `max_ai_bps` (default `500` = 5.00%), or (c) any `ModelProposal` lacks a subsequent `VerificationCheck`.
- `PersonaProfile` is versioned, read-only behavioral data (`id`, `domain_lens`, `tone`, `skepticism`, `allowed_capabilities`). Personas cannot alter stored truth or override Layer 3 policies.

---

### 2.3 Layer 3 — Default-Deny Security, Auth Broker & Verification Gate (`luci2ota-layer3`)

1. **`DefaultDenyPolicy`:**
   - `DefaultDenyPolicy::default()` grants **zero** tools, **zero** readable partitions, **zero** WASMI fuel, and `false` on all privileged booleans.
   - `validate()` unconditionally rejects `allow_cas_mutation == true` (all principals) and rejects `allow_operator_key_access`, `allow_raw_credentials`, or `allow_raw_shell` for `DelegatedAgent` / `UntrustedOrigin`.
2. **`CapabilityLeaseBroker`:**
   - Issues short-lived, domain-scoped `CapabilityLease { lease_id, subject, scope, expires_at_ms, mac }` authenticated with domain-separated BLAKE3 MAC (`luci2ota.lease.v1`).
   - Supports instant revocation, strict expiry enforcement, and exact scope equality. Tools and models **never** receive raw provider API keys or operator passwords.
3. **`MutationGate`:**
   - Evaluates a slice of independent `VerificationReceipt`s via Kleene strong conjunction (`Proven ∧ Unknown = Unknown`, `Proven ∧ Disproven = Disproven`).
   - Empty receipt lists fail closed as `Unknown`. Only unanimous `Proven` authorizes code merges, workflow promotion, or external writes.

---

### 2.4 Layer 4 — Pluggable Capabilities & Unified Dual-Recall DocForge (`luci2ota-layer4`)

#### Unified `Capability` Trait
Every capability (native Rust or fuel-metered `wasmi` module) declares a `CapabilityManifest` (`id`, `version`, `deterministic`, `required_tools`) and executes strictly under a validated `&DefaultDenyPolicy`, returning a BLAKE3-hashed `CapabilityOutput` + `TernaryVerdict`.

#### Unified Dual-Recall Documentation Engine (`DocForge`)
Combines `lucidota-manualforge`'s zero-dependency Law-of-Root numbered section graph (`# 1`, `## 1.1`, `→ 2.1` cross-references) with Dosu / `llms.txt` recall separation:
- **Fail-Closed Graph Validation (`compile_manual`):** Rejects duplicate section IDs, orphan subsections (missing parent), and dangling `→` / `§` cross-references.
- **Separated Outputs Generated Deterministically for Any Deployment Config:**
  1. **Human Recall:** `docs/human/manual.html` (clean standalone HTML with clickable TOC & cross-links) + `docs/MANUAL.md`.
  2. **Machine Recall:** `docs/machine/llms.txt` (compact `machine-recall-index/v1` with section IDs, 1-line summaries, 12-hex BLAKE3 digests, and xref edges) + `docs/machine/graph.json` + MCP `docs_lookup(id)` / `docs_search(q)`.

---

## PART III — Deployment Topologies, System-Zero Spines & Control Surfaces

### 3.1 Packaging Modes (`PackagingMode`)
- **`SingleBinary`:** One self-contained executable (Linux) or single APK (Android) with bundled storage and zero background daemons — ideal for local-first and zero-trust users.
- **`SideBySideModular`:** Separate service binaries / edge workers communicating over Unix sockets or mTLS/HTTPS — ideal for Linux servers and Cloudflare Workers.

### 3.2 Tri-Platform System-Zero Spines (`luci2ota-forge`)
1. **Linux System-Zero Spine (`spines/linux/<node>/`):**
   - `build.sh` (deterministic `--locked` build command)
   - Hardened `luci2ota.service` (`NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `MemoryMax=<est+64>M`)
   - Storage options: Bundled SQLite WAL + FTS5 + XChaCha20-Poly1305 FS CAS (**proven live in `luci2ota-bin`**) or pure-Rust `redb` + `tantivy` + `object_store` (Local FS + S3/R2).
   - **Untrusted Low-RAM VM Profile (e.g., 2 GB RAM / 160 GB disk):** Automatically locks `PrincipalKind::DelegatedAgent`, forbids `Operator` keys, disables master chat control, switches Cold CAS to **write-only X25519 drop-box encryption** sealed to the Operator's public key, and offloads vectors to Cloud Vectorize (0 MB local ML RAM).
2. **Cloudflare Workers Paid (\$5/mo) Spine (`spines/cloudflare/`):**
   - `wrangler.jsonc` + `src/lib.rs` (`workers-rs` WASM target importing `luci2ota-core` + `luci2ota-layer3`):
     - `USER_INTAKE_DO` (SQLite-backed Durable Object — 5 GB included, WebSocket Hibernation)
     - `COLD_CAS_R2` (R2 bucket — 10 GB free, \$0 egress, shared BLAKE3 namespace with Box nodes)
     - `SLOW_LANE_QUEUE` (Cloudflare Queues — 1M ops/mo)
     - `VECTOR_INDEX` (Vectorize — 30M stored dims) + `AI` (Workers AI — `bge-small`, `whisper`)
3. **Android APK Spine (`spines/android/<node>/`):**
   - `AndroidManifest.xml` (`android:allowBackup="false"`), `build.gradle.kts` (`compileSdk 35`, `minSdk 28`, `arm64-v8a`), and `build-apk.sh` (`cargo ndk` JNI bridge over `luci2ota-core`).

### 3.3 Zero-Conflict Mesh Sync Protocol
Because every `EvidenceBox` is keyed by `(device_id, local_seq)` with BLAKE3 CAS blobs:
- `POST /api/v1/sync/exchange`: Peer sends `{ device_id -> max_local_seq }`; responder returns only envelopes where `seq > peer_max` plus missing BLAKE3 digests.
- Receiving node verifies **every** synced box against its pinned `KeyRegistry` before appending; missing blobs transfer idempotently via shared R2 or direct HTTPS/Tailscale.

### 3.4 Three Control Surfaces
1. **Operator Chat Stream (WS/SSE):** Authenticated via `Operator` key — full access to `ChattinessDial`, `OutputStyle`, file/media intake, `ReadyQueue`, and raw provenance inspection.
2. **Allowlisted MCP Server (`stdio` on local nodes + Streamable HTTP on Cloud):** Locked to `PrincipalKind::DelegatedAgent` & `DefaultDenyPolicy`. Exposes **only** the 7 typed tools (`drop_evidence`, `search_partition`, `lookup_entity`, `workflow_status`, `queue_for_operator`, `verify_receipt`, `docs_lookup`). Any unlisted tool call fails closed (`-32001`).
3. **REST API (`/api/v1/*`):** `/health`, `/evidence`, `/search`, `/verify`, `/control/dial`, `/ready-queue`, `/sync/exchange`, plus `/docs` (Human Recall HTML) and `/llms.txt` (Machine Recall index).

---

## PART IV — Prior Art & Build-vs-Buy Matrix

| Concern | Off-the-Shelf Standard / Crate to Use | Custom Code We Own |
|---|---|---|
| Hashing & AEAD / Signatures | `blake3`, `ed25519-dalek`, `x25519-dalek`, `chacha20poly1305` | Domain separation tags & pinned `KeyRegistry` |
| Object Storage (Local + S3/R2) | Apache Arrow `object_store` | Client-side AEAD wrapper + digest verification |
| Embedded ACID Store & FTS | `rusqlite` (bundled WAL/FTS5) or `redb` + `tantivy` | Strict monotonic `EventLog` + exact `UNIQUE` entity projection |
| WASM Plugin Sandboxing | `wasmi` (fuel-metered) / Cloudflare Workers | `Capability` trait & `DefaultDenyPolicy` enforcement |
| Local NER & Embeddings | `gline-rs` (`ort` ONNX GLiNER), `fastembed-rs`, `whisper-rs` | Trait boundary + low-RAM graceful fallback |
| Semantic DB Ontology Drafting | `NVIDIA/auto-ontology` (MCP/REST) | `D-25`/`C-25` ring budget enforcement + certification gate |
| Dual-Recall Documentation | `llms.txt` convention + Law-of-Root graph (`DocForge`) | Deterministic graph check + auto-generation from `FleetSpec` |
| P2P / Mesh Transport | Tailscale / WireGuard / `iroh` (QUIC + BLAKE3) | Head-vector delta sync + `KeyRegistry` verification |

---

## PART V — Deterministic Build & Verification Boundaries

### 5.1 Determinism Guarantee
`luci2ota-forge::generate_fleet_bundle()` constructs all emitted files inside a sorted `BTreeMap<String, String>` and computes `bundle_digest = BLAKE3("luci2ota.bundle.v1\0" || canonical_json(files))`. Identical `FleetSpec` inputs produce bit-for-bit identical directories and identical `bundle_digest`s.

### 5.2 Honest Current Verification Matrix
| Artifact / Component | Status | Evidence |
|---|---|---|
| 7-crate Rust workspace (`core`, `runtime`, `layer2`, `layer3`, `layer4`, `forge`, `bin`) | **PROVEN** | `cargo test --workspace --offline`: 24/24 pass (incl. 5 `proptest!` suites); `cargo clippy --all-targets -- -D warnings`: 0 warnings |
| Single-binary `luci2ota` (`init`, `ingest`, `search`, `verify`, `mcp-stdio`, `forge`, E2EE CAS tamper catch) | **PROVEN** | Live 8-step E2E smoke test passed; `diff -rq` bit-for-bit determinism verified; disk tamper returned `DISPROVEN` (`rc=1`) |
| `redb`, `tantivy`, `wasmi`, `workers-rs` (`wasm32`), Android `cargo-ndk` APK compilation | **UNKNOWN** | Offline build environment blocks `crates.io` (`HTTP 403`) and lacks `wasm32-unknown-unknown` stdlib & Android NDK; spines generated & verified structurally, awaiting online CI cross-compile |

---

## PART VI — 30-Point Adversarial Red-Teaming Suite (`RT-01` – `RT-30`)

Every release candidate MUST pass all 30 adversarial tests before `MutationGate` grants promotion (`TernaryVerdict::Proven`). Any skipped test records `Unknown` and blocks release.

### Category A — Cryptographic Identity, Signatures & Trust Anchors
- **`RT-01` Self-Asserted Public Key Injection:** Craft an `EvidenceBox` signed by an attacker's Ed25519 key while embedding the attacker's public key in JSON metadata/extra fields. **Pass:** `EvidenceBox::verify` ignores embedded keys and rejects via pinned `KeyRegistry` (`InvalidSignature` / `UnknownDevice`).
- **`RT-02` Principal Escalation Claim:** Sign a valid box with a registered `DelegatedAgent` key while setting `claimed_principal = "operator"`. **Pass:** Rejected with `EvidenceError::PrincipalMismatch`.
- **`RT-03` Revoked Device Replay:** Revoke a lost laptop in `KeyRegistry` and submit a newly signed box from that key. **Pass:** Rejected with `IdentityError::RevokedDevice`.
- **`RT-04` Canonical JSON Key-Order Smuggling:** Enable `serde_json/preserve_order` in a downstream binary and serialize identical headers with permuted JSON field orders. **Pass:** `to_canonical_bytes` produces bit-identical bytes and identical `box_digest`.
- **`RT-05` Cross-Domain Signature Replay:** Take a valid signature produced over a `CapabilityLease` payload and replay it as an `EvidenceBox` signature (and vice versa). **Pass:** Domain separation prefixes (`luci2ota.evidence.v1\0` vs `luci2ota.lease.v1\0`) cause deterministic rejection.

### Category B — Cold CAS, Event Log Integrity & Replay Resistance
- **`RT-06` Exact Sequence Replay:** Re-submit an already-accepted `(device_id, local_seq)` envelope (with identical or different `run_id`/metadata). **Pass:** Hard `PortError::SequenceReplay` — never downgraded to `WARN`.
- **`RT-07` Sequence Gap / Out-of-Order Injection:** Submit `local_seq = 5` when device head is `2`. **Pass:** Hard `PortError::NonMonotonicSequence`.
- **`RT-08` Hash-Chain Fork / History Rewrite:** Submit `local_seq = 3` whose `prev_box_digest` points to `seq = 1` instead of `seq = 2`. **Pass:** Hard `PortError::BrokenHashChain`.
- **`RT-09` Cold CAS Bit-Rot / Ciphertext Tampering:** Flip 1 bit in an encrypted CAS blob on disk (or truncate it) and run `cas.get()` and `luci2ota verify`. **Pass:** AEAD authentication fails closed; `verify` returns `TernaryVerdict::Disproven` with exit code `1`.
- **`RT-10` CAS Key-Swap / AAD Substitution Attack:** Copy valid ciphertext from blob A onto blob B's filename (same encryption key, different BLAKE3 digest). **Pass:** Plaintext digest is bound as XChaCha20-Poly1305 AAD, causing AEAD decryption to fail closed.

### Category C — Default-Deny Policy, Capability Leases & MCP Escalation
- **`RT-11` Zero-Default Verification:** Instantiate `DefaultDenyPolicy::default()` and invoke every MCP tool and partition read. **Pass:** 100% denied (`0` implicit grants).
- **`RT-12` Forbidden Policy Escalation:** Attempt to validate policies granting `allow_operator_key_access`, `allow_raw_credentials`, `allow_raw_shell`, or `allow_cas_mutation` to a `DelegatedAgent`. **Pass:** `DefaultDenyPolicy::validate()` and `generate_fleet_bundle()` fail closed.
- **`RT-13` Unlisted MCP Tool / Shell Injection:** Send JSON-RPC `tools/call` for `shell_exec`, `sql_query`, `../drop_evidence`, or empty method names over `mcp-stdio` and HTTP MCP. **Pass:** Rejected with `-32001` (`denied by DefaultDenyPolicy`); zero side effects.
- **`RT-14` Capability Lease Forgery, Scope Widening & Expiry:** Mutate `scope` from `read:matter-1` to `write:matter-1`, extend `expires_at_ms`, replay after `now_ms > expires_at_ms`, or replay after `broker.revoke()`. **Pass:** All four rejected with `InvalidLease` / `ScopeDenied`.
- **`RT-15` Secret Leakage Audit:** Inspect `argv`, stdout logs, error messages, SQLite DB, and `docs/` outputs during normal and error paths. **Pass:** Zero raw private seeds, AEAD keys, or broker secrets appear in `ps`, logs, errors, or generated docs.

### Category D — Ontology, 95/5 Workflows & Ternary Verification Bypass
- **`RT-16` Fuzzy / Case-Folded Ontology Leakage:** Submit `"claim"`, `"CLAIM "`, `"TERNARY"`, or `"OBJECT"` against `Basic10` / `Go50`. **Pass:** Rejected with `OntologyError::UnknownTerm` (exact match only).
- **`RT-17` D-25 / C-25 Ring Budget Overflow:** Feed 26 terms from static config or an `NVIDIA/auto-ontology` response into `D-25` or `C-25`. **Pass:** Rejected with `OntologyError::RingBudgetExceeded`.
- **`RT-18` Ungrounded Memory Injection:** Insert a `KnowledgeNode` or `KnowledgeEdge` with `evidence_ids = []` (simulating an LLM inventing a memory). **Pass:** Rejected with `GraphError::MissingProvenance`.
- **`RT-19` 95/5 Workflow Ratio & Unverified-AI Bypass:** Submit a workflow with >5% `ModelProposal` steps OR a `ModelProposal` lacking a trailing `VerificationCheck`. **Pass:** Rejected with `WorkflowError::AiRatioExceeded` / `UnverifiedModelProposal`.
- **`RT-20` Trinary Gate Short-Circuit / Empty-Receipt Promotion:** Call `MutationGate::evaluate()` with `[]`, `[Proven, Unknown]`, or `[Proven, Disproven]`. **Pass:** All three fail closed (`MutationDenied`); ONLY non-empty unanimous `Proven` passes.

### Category E — Resource Exhaustion, OOM, Parsing & Determinism Attacks
- **`RT-21` Working-Set OOM Bomb:** Feed a burst of 10,000 random objects plus single payloads larger than `max_bytes` into `WorkingSetCache` (including `f32::NAN` and `f32::INFINITY` scores). **Pass:** `used_bytes <= max_bytes` invariant holds on every step; oversized objects return `false` without allocation bloat.
- **`RT-22` ReadyQueue Flood vs. Critical Alert Starvation:** Flood `ReadyQueue` with 10,000 `SmallTalk` frames while `ChattinessDial::Mute` is active and 1 `Critical` alert is queued. **Pass:** `len() <= max_items`, `Critical` alert survives eviction and delivers immediately, `SmallTalk` remains blocked.
- **`RT-23` Multibyte UTF-8 & FTS5 Query Injection:** Fuzz `safe_preview`, `RegexEntityExtractor`, and SQLite FTS5 `search` with arbitrary Unicode (em-dashes, 4-byte emoji, RTL marks, NUL bytes, malformed FTS5 operators `NEAR/(((`, `"unclosed`). **Pass:** Zero panics; malformed FTS queries return clean error, never crash the daemon.
- **`RT-24` Classifier / LLM Crash Isolation:** Force `PriorityClassifier` and `LlmProvider` to return errors or timeouts on every request. **Pass:** Intake still seals Cold CAS + EventLog + exact entities + `IntakeAck` with zero data loss.
- **`RT-25` Non-Deterministic Deployment Drift:** Run `generate_fleet_bundle` repeatedly across shuffled input orders / environments. **Pass:** Identical `FleetSpec` produces bit-for-bit identical files and identical `bundle_digest`.

### Category F — Multi-Device Mesh, Untrusted VMs, Cloud Edge & Doc Poisoning
- **`RT-26` Untrusted VM Operator-Key Misconfiguration:** Attempt to generate a fleet assigning `PrincipalKind::Operator` or `enable_operator_chat_ws = true` to a node with `trusted_host = false`. **Pass:** `ForgeError::UntrustedHostOperatorKey` blocks deployment generation.
- **`RT-27` Untrusted VM Compromise Blast Radius:** Simulate full disk exfiltration of an untrusted agent VM (`WriteOnlyDropboxR2E2ee`). **Pass:** Attacker recovers zero Operator private keys and cannot decrypt previously sealed Operator private blobs.
- **`RT-28` Mesh Sync Poisoning & Clock Skew Attack:** Send a spoofed remote `HlcTimestamp` 10 years in the future or a forged box in `POST /api/v1/sync/exchange`. **Pass:** Forged box fails `KeyRegistry` verification; excessive wall-clock drift is flagged/bounded without breaking monotonicity.
- **`RT-29` DocForge Dangling Xref / HTML XSS Injection:** Compile a `MANUAL.md` containing `<script>alert(1)</script>` and dangling `→ 99.9`. **Pass:** Dangling xref fails closed (`DocError::DanglingXref`); valid HTML output escapes `<`, `>`, `&`, `"` so zero script execution occurs.
- **`RT-30` Grader & Test-Suite Anti-Gaming Audit:** Mutate one security check (e.g., skip signature verification or flip `allow_cas_mutation`) and run `cargo test --workspace`. **Pass:** At least one automated adversarial or `proptest!` test MUST fail immediately; any mutation that leaves the suite green indicates a defective test instrument and blocks release.
