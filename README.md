# `luci2ota`

100% Rust, database-agnostic, model-agnostic, evidence-first intake and hybrid deterministic/LLM I/O system.

## Architecture Principle

> **Capture and thinking are separate machines.**
> You never talk directly to an LLM. Every inbound utterance, file, audio/video drop, and every outbound system or LLM reply is sealed into an immutable, BLAKE3 content-addressed, Ed25519 device-signed **Evidence Box** first. Databases, vector engines, NER models, classifiers, and LLMs are strictly swappable adapters behind Rust traits.

## Workspace Layout

- [`crates/luci2ota-core`](crates/luci2ota-core): Pure domain kernel (**zero** DB, HTTP, or LLM SDK dependencies).
  - `canon`: Deterministic canonical JSON serializer (`BTreeMap`-sorted; immune to `serde_json` `preserve_order` unification).
  - `hash`: Domain-separated BLAKE3 `ContentDigest`.
  - `clock`: Offline-first `(DeviceId, local_seq)` `EvidenceId` and Hybrid Logical Clock (`HlcTimestamp`).
  - `identity`: Caller-pinned `KeyRegistry` and `PrincipalKind` (`HumanDevice` vs `Agent` vs `DeterministicSystem`) — prevents agent impersonation.
  - `evidence`: Immutable `EvidenceBox`, fast magic-byte `MediaKind` sniffer, and pinned verification.
  - `lifecycle`: Universal "Done" finite state machine (`Unassigned -> WorkflowBuilding | InFlight -> Done | Superseded`).
  - `policy`: Code-enforced `ChattinessDial` (`Mute..Chatty`), `OutputStyle` toggle (`Structured | Conversational`), bounded `ReadyQueue`, UTF-8-safe `safe_preview`, and `MultiplexFrame`.
  - `working_set`: Byte-bounded Predictive Working-Set Cache ("never OOM" from a 4 GB laptop to a data center).
  - `ports`: All 9 swappable trait boundaries (`CasStore`, `EventLog`, `HotIndex`, `EntityExtractor`, `VectorEmbedder`, `PriorityClassifier`, `DeterministicWatcher`, `LlmProvider`, `StreamSink`).
- [`crates/luci2ota-runtime`](crates/luci2ota-runtime): System 1 orchestration engine (`System1Engine`), reference in-memory adapters, adversarial security regression suite, and `proptest!` property tests.
- [`docs/RFC-0001-system1-intake-and-io-bus.md`](docs/RFC-0001-system1-intake-and-io-bus.md): Full System 1 engineering RFC, estate mapping, and options matrix.
- [`docs/ADAPTER-DECISION-SHEET.md`](docs/ADAPTER-DECISION-SHEET.md): 1-page checklist to pick concrete storage, ML, and transport adapters.

## Quick Verification

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
```
