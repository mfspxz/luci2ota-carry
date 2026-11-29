# `luci2ota`

100% Rust, WASMI-ready, zero-trust 4-layer personal & multi-node evidence system, deployment generator, and unified Dual-Recall documentation engine.

## Quickstart ("Just Works" — Single Binary, Zero Cloud Required)

```bash
cargo build -p luci2ota-bin --release
./target/release/luci2ota init --data-dir ./my-vault
./target/release/luci2ota ingest --data-dir ./my-vault "Call Detective Rivera at (317) 555-0199"
./target/release/luci2ota search --data-dir ./my-vault Rivera
./target/release/luci2ota verify --data-dir ./my-vault
./target/release/luci2ota serve --data-dir ./my-vault --bind 127.0.0.1:8787
```

Generate a deterministic tri-platform deployment bundle (**Linux**, **Android APK**, **Cloudflare Workers Paid \$5/mo** + unified Human/Machine docs):

```bash
./target/release/luci2ota forge --preset tri-spine --out ./deploy-tri-spine
```

## Workspace Architecture (7 Crates — Core Layers Are Zero-Syscall / WASMI-Ready)

- **`luci2ota-core` (Layer 1 Kernel):** Canonical JSON (`BTreeMap`), BLAKE3 `ContentDigest`, offline `(DeviceId, local_seq)` + `HlcTimestamp`, pinned `KeyRegistry` (`Operator` / `DelegatedAgent` / `SystemService` / `UntrustedOrigin`), `EvidenceBox`, Kleene strong `TernaryVerdict` (`Proven | Disproven | Unknown`), universal `LifecycleState`, `ChattinessDial`, bounded `ReadyQueue`, byte-bounded `WorkingSetCache`, and all 9 swappable trait ports.
- **`luci2ota-runtime`:** System 1 intake, routing, outbound provenance sealing, adversarial security tests, and `proptest!` invariant suite.
- **`luci2ota-layer2` (Ontology, Memory, 95/5 Workflows & Personas):**
  - 4 Ontology modes: `Basic10` (default), `Go50` (authentic 50-term `GO_ONTOLOGY_v1_LOCK.md` board with explicit experimental public warning + `D-25`/`C-25` rings natively accepting `NVIDIA Auto-Ontology`), standalone `NvidiaAutoOntology`, and `Custom`.
  - Provenance-grounded `ProvenanceGraph` (mandatory `EvidenceId`s + deterministic `find_contradictions()`).
  - Deterministic 95/5 `WorkflowSpec` validator (enforces AI proposal ceiling + mandatory trailing `VerificationCheck`).
  - Pure-data `PersonaProfile`.
- **`luci2ota-layer3` (Default-Deny Security, Auth Broker & Verification Gate):**
  - `DefaultDenyPolicy` (zero grants by default; fail-closed rejection of Operator keys, raw credentials, raw shell, or Cold CAS mutation for delegated agents).
  - `CapabilityLeaseBroker` (short-lived scoped HMAC/BLAKE3 leases — never raw API keys).
  - `MutationGate` (requires `TernaryVerdict::Proven` on every independent verification & red-team receipt).
- **`luci2ota-layer4` (Capabilities & Unified Dual-Recall DocForge):**
  - Unified `Capability` trait, deterministic algorithms, and `DocForge` (Law-of-Root numbered section graph compiling cleanly into separated **Human Recall** `manual.html` and **Machine Recall** `llms.txt` + `graph.json`).
- **`luci2ota-forge`:** Deterministic hardware-aware 4-layer deployment generator (`SingleBinary` vs `SideBySideModular`) emitting Linux, Android APK, and Cloudflare System-Zero spines stamped with a reproducible BLAKE3 `bundle_digest`.
- **`luci2ota-bin` (`luci2ota`):** Single-binary Linux node shipping XChaCha20-Poly1305 encrypted local CAS, bundled SQLite WAL + FTS5 + exact `UNIQUE` entities, allowlisted JSON-RPC 2.0 `mcp-stdio`, `axum` REST/Docs gateway, and `forge` CLI.

## Verification

```bash
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
```
