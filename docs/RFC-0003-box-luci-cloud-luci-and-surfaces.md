# RFC-0003: Dual-Profile Deployment ("Box Luci" + "Cloud Luci"), Mesh Sync & 3 Control Surfaces

- **Status:** Architectural Blueprint for Sign-Off
- **Core Rule:** **ONE** pure-Rust kernel (`luci2ota-core`) compiled to **TWO** targets (`native` binary for Box Luci, `wasm32` Worker for Cloud Luci) sharing **ONE** immutable Evidence Box wire format, **ONE** pinned `KeyRegistry`, and **THREE** strictly scoped Control Surfaces.

---

## 1. Two Versions, One Core — Zero Drift

```text
                       ┌──────────────────────────────────────┐
                       │      luci2ota-core (100% Rust)       │
                       │  EvidenceBox · BLAKE3 · Ed25519 ·    │
                       │  HLC · Lifecycle · Dial · ReadyQueue │
                       └──────────┬────────────────┬──────────┘
                                  │                │
              compiles to native  │                │  compiles to wasm32
              (x86_64 / aarch64)  ▼                ▼  (workers-rs)
┌─────────────────────────────────────────┐  ┌─────────────────────────────────────────┐
│               BOX LUCI                  │  │               CLOUD LUCI                │
│   (Muse 160GB Low-RAM VM / Laptop)      │  │   ($5/mo Cloudflare Workers Paid Plan)  │
│                                         │  │                                         │
│ • Cold CAS: Local FS + R2/S3            │  │ • Cold CAS: Cloudflare R2 (10GB free,   │
│   (`object_store`) + E2EE               │◄─┼──►  $0 egress, same BLAKE3 keys!)       │
│   (`XChaCha20-Poly1305` / X25519 box)   │  │                                         │
│ • Event Log: `redb` (pure Rust, ACID)   │  │ • Event Log + Hot Index + Dial +        │
│ • Hot Index: `redb` (UNIQUE entities)   │◄─┼──►  ReadyQueue: SQLite Durable Object   │
│   + `tantivy` (mmap full-text search)   │  │   (`UserIntakeDO`, 5GB incl., WS Hib.)  │
│ • Fast Lane: Rust `regex` (µs, ~25MB)   │  │ • Slow Lane: Cloudflare Queues (1M/mo)  │
│ • Optional Vectors: `redb` quantized OR │  │ • Embeddings/STT: Workers AI            │
│   offloaded to Cloud Luci Vectorize     │  │   (`bge-small`, `whisper`) + Vectorize  │
│ • Identity: AGENT key ONLY on Muse VM!  │  │ • Identity: DeterministicSystem key     │
│   (NEVER store Human master key on VM)  │  │   verifying all devices via KeyRegistry │
└───────────────────┬─────────────────────┘  └────────────────────┬────────────────────┘
                    │                                             │
                    └──────────────────────┬──────────────────────┘
                                           ▼
                   ┌──────────────────────────────────────────────┐
                   │        THREE IDENTICAL CONTROL SURFACES      │
                   │  1. Human Chat Stream (WS/SSE, HumanDevice)  │
                   │  2. "McDonald's Menu" MCP (Agent / Consumer) │
                   │  3. REST API (/api/v1/* + Mesh Sync)         │
                   └──────────────────────────────────────────────┘
```

---

## 2. Box Luci Spec (160 GB Disk, Limited RAM, Single Rust Binary)

Built specifically to run cleanly on **Muse's 160 GB low-RAM VM**, a cheap Linux laptop, or an offline field machine:

| Port / Layer | Box Luci Implementation | Why This Fits Low RAM + 160 GB Disk |
|---|---|---|
| **Cold CAS (`CasStore`)** | `object_store` crate (Local sharded FS + S3/R2 remote tier) + **client-side E2EE** (`XChaCha20-Poly1305` + X25519 sealed box) | Encrypted before leaving disk; syncs natively to Cloudflare R2 via S3 API with zero egress cost. Local disk cache obeys a strict size ceiling (e.g., `--cas-cache-gb 40`). |
| **Event Log (`EventLog`)** | `redb` (100% pure Rust, ACID copy-on-write B-tree) | Zero C toolchain, crash-safe, tiny RSS memory (~5–15 MB). Stores `EvidenceBox` envelopes keyed by `(device_id, local_seq)`. |
| **Hot Index (`HotIndex`)** | `redb` (exact `UNIQUE(EntityKind, normalized)` + `LifecycleState`) + **`tantivy`** (pure-Rust Lucene-grade FTS) | `tantivy` uses memory-mapped disk segments (`mmap`) — searches gigabytes of text in milliseconds using only ~20–40 MB RAM! Rebuilt 100% from Event Log + CAS if deleted. |
| **Fast Entity Extractor** | Rust `regex` (sync µs) + optional `gline-rs` ONNX (`--enable-gliner` flag, off by default in `--low-ram` mode) | Keeps Muse's low-RAM VM under ~60 MB total RSS; heavy NER/embeddings can either run on a beefier box or offload to Cloud Luci. |
| **Vector Search (What Was Missing)** | 3 clean switchable modes behind `trait VectorEmbedder`: (a) **Offload to Cloud Luci** (Workers AI + Vectorize — 0 MB local RAM), (b) **Quantized `i8` vectors in `redb`** (pure Rust, ~10 MB per 10k chunks), or (c) **`instant-distance` / `usearch`** local HNSW. | Prevents OOM on Muse's VM while still supporting cursory semantic search for Working-Set Prefetching! |

### Critical E2EE Security Rule for Muse's VM
> **NEVER put your Human Master Private Key on Muse's VM.**

- Muse's VM holds ONLY:
  1. Its own **`Agent` Ed25519 signing key** (`device_id = "muse-vm-1"`, registered as `PrincipalKind::Agent` in `KeyRegistry`), and
  2. Your **Human X25519 *Public* Encryption Key** (public key only — cannot decrypt!).
- Every message/artifact Muse drops into Box Luci is:
  - Signed as `PrincipalKind::Agent` (so Muse can NEVER forge `HumanDevice`), and
  - Optionally sealed to your Human Public Key (write-only drop-box E2EE!) before syncing to R2 / Cloud Luci.
- Even if Muse's VM is later wiped, inspected, or compromised by a runaway shell command, **your private vault stays undecryptable and your human identity cannot be forged**.

---

## 3. Cloud Luci Spec (Maximizing the $5/mo Cloudflare Workers Paid Plan)

Every System 1 port maps natively onto Cloudflare's **$5/mo Paid Plan** included tiers:

| Port / Layer | Cloudflare Primitive | $5/mo Included Quota | Why It Fits |
|---|---|---|---|
| **Core Worker (`luci2ota-cloud`)** | Rust WASM Worker (`workers-rs`) | 10M requests/mo · 30M CPU-ms | Runs the **exact same `luci2ota-core` crate** at the edge. Hosts Chat WS/SSE, MCP HTTP, and REST API. |
| **Event Log + HotIndex + Dial + ReadyQueue** | **SQLite-backed Durable Object** (`UserIntakeDO`) | 1M reqs · 400k GB-s · **5 GB SQLite** | Single-threaded strongly consistent ACID SQLite per user! Supports **WebSocket Hibernation** so an always-open chat connection costs near-zero duration. |
| **Cold CAS** | **Cloudflare R2** | **10 GB/mo free · $0 egress** ($0.015/GB after) | Shared BLAKE3 CAS bucket for BOTH Cloud Luci and Box Luci. |
| **Slow Lane Workers** | **Cloudflare Queues** | 1M operations/mo | Intake DO seals box + returns ACK in ms, pushes `{evidence_id, payload_digest}` to Queue for async chunking, embeddings, transcription, and watchers. |
| **Embeddings / Whisper / Small Classifier** | **Workers AI** | 10,000 Neurons/day free | Run `bge-small-en-v1.5`, `whisper` (audio drops!), and small classification without burning VM RAM. |
| **Cursory Semantic Search** | **Cloudflare Vectorize** | 30M stored dims · 5M queried dims | Powers predictive working-set prefetching across your whole corpus. |
| **Auth / Edge Gate** | Cloudflare Access or Ed25519 signed headers + scoped Bearer tokens | Free tier (50 seats) | Locks down Human Chat vs. Agent MCP vs. REST tokens at the edge. |

---

## 4. How Box Luci & Cloud Luci Mesh (Zero Merge Conflicts)

Because System 1 already uses offline-first `(device_id, local_seq)` + `HlcTimestamp` + BLAKE3 `ContentDigest`:

1. **Head-Vector Delta Sync (`POST /api/v1/sync/exchange`):**
   - Box Luci sends its map of highest seen sequences: `{ "phone-1": 42, "muse-vm-1": 190, "cloud-1": 88 }`.
   - Cloud Luci replies with any `EvidenceBox` envelopes where `seq > peer_head[device_id]`, plus a list of missing `payload_digest`s.
   - Both sides verify every synced box through the **same pinned `KeyRegistry`** before appending to `redb` (Box) or DO SQLite (Cloud).
2. **Idempotent CAS Blob Sync:**
   - Missing blobs transfer directly to/from the shared R2 bucket by `BLAKE3` digest (`blobs/<2-hex>/<digest>`). Identical bytes deduplicate automatically; corrupted bytes fail closed on hash mismatch.
3. **Resilient Degradation:**
   - If the internet drops, Box Luci keeps running locally (`redb` + `tantivy` + local FS CAS) with zero data loss and syncs deltas automatically on reconnect.

---

## 5. The 3 Control Surfaces (Same Core, Strict Permission Tiers)

### Surface 1 — Human Chat Stream (WebSocket / SSE)
- **Auth:** `HumanDevice` Ed25519 signature (or Cloudflare Access session bound to your device).
- **Capabilities:** Full control — send text/audio/video/files, flip `ChattinessDial` (`0: STFU` .. `3: Chatty`), flip `OutputStyle` (`Structured` ↔ `Conversational`), pull `ReadyQueue`, inspect raw `EvidenceId` / `BLAKE3` provenance, approve queued actions.

### Surface 2 — "McDonald's Menu" MCP Server (For Muse & Any Consumer Subscription)
- **Transport:** `stdio` (for local Muse/Claude Code/Cursor on Box Luci) AND **Streamable HTTP MCP** (for web consumer subscriptions connecting to Cloud Luci).
- **Auth:** Scoped `Agent` token (`PrincipalKind::Agent`) — **never** elevated to `HumanDevice`.
- **The 6 Fixed "Combo-Meal" Buttons (No raw SQL, no shell, no raw keys, no mutating history):**
  1. `luci_drop_evidence(content, media_hint?, tags?)` → Seals an `Agent`-signed `EvidenceBox` into CAS + Event Log, runs regex entity capture, returns `{ evidence_id, box_digest, new_entities }`.
  2. `luci_search(query, scope?, limit?)` → Searches **only** agent-permitted partitions in `tantivy` / DO FTS5; returns provenance-stamped snippets + `evidence_id`s.
  3. `luci_lookup_entity(kind, value)` → Exact lookup of a phone/email/URL/case ref in the `UNIQUE` entity table (0% hallucination).
  4. `luci_workflow_status(evidence_id | workflow_id)` → Read-only inspection of current `LifecycleState` (`Unassigned | WorkflowBuilding | InFlight | Done`).
  5. `luci_queue_for_human(priority, title, body, parent_ids)` → Submits an insight, draft, or alert into the human's `ReadyQueue` — **strictly gated by your `ChattinessDial`** (cannot spam you when muted; `Critical` requires explicit policy allowlist!).
  6. `luci_verify_receipt(evidence_id)` → Independently verifies signature, hash chain continuity, and CAS payload hash, returning `{ verdict: "PROVEN" | "DISPROVEN", attested_principal }`.

### Surface 3 — REST API (`/api/v1/...`)
- Clean JSON/binary HTTP endpoints for scripts, phone shortcuts (iOS Shortcuts / Android Tasker), webhooks, and Box ↔ Cloud mesh sync:
  - `POST /api/v1/evidence` — submit signed `EvidenceBox` + raw payload
  - `GET /api/v1/evidence/{device_id}/{seq}` — fetch verified envelope
  - `GET /api/v1/blobs/{digest}` — stream verified Cold CAS blob
  - `GET /api/v1/search?q=...` — full-text + entity search
  - `GET /api/v1/entities/{kind}/{normalized}` — exact entity reverse index
  - `POST /api/v1/control/dial` & `POST /api/v1/control/style` — live human dial/toggle
  - `GET /api/v1/ready-queue` — inspect/pull staged items
  - `POST /api/v1/sync/exchange` — head-vector delta sync between Box Luci & Cloud Luci

---

## 6. Workspace Crate Layout for Both Builds

```text
luci2ota/
├── crates/
│   ├── luci2ota-core/            # Shared 100% Rust kernel (native + wasm32) [DONE]
│   ├── luci2ota-runtime/         # Shared System1Engine + tests + proptest   [DONE]
│   ├── luci2ota-protocol/        # Wire DTOs: REST, MCP "McDonald's Menu", Sync delta
│   ├── luci2ota-box-store/       # Box Luci adapters: redb + tantivy + object_store + E2EE
│   ├── luci2ota-box/             # Single native Rust binary: CLI + MCP (stdio/HTTP) + REST + WS
│   └── luci2ota-cloud/           # Cloudflare Worker (workers-rs) + UserIntakeDO + R2 + Queues
└── docs/
    ├── RFC-0001-system1-intake-and-io-bus.md
    ├── RFC-0002-estate-capability-map.md
    ├── RFC-0003-box-luci-cloud-luci-and-surfaces.md
    └── ADAPTER-DECISION-SHEET.md
```
