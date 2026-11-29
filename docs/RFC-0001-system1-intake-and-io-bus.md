# RFC-0001: `luci2ota` System 1 — Evidence-First Intake & Hybrid Deterministic/LLM I/O Bus

- **Status:** Draft for Architectural Sign-Off (Core Kernel + Reference Runtime Implemented & Verified)
- **Language:** 100% Rust (`luci2ota-core`, `luci2ota-runtime`, plus swappable adapter crates)
- **Scope:** System 1 only — capturing *everything* losslessly, never placing an LLM in the write/control path, routing fast/slow lanes deterministically, prefetching active case context under strict memory bounds, and multiplexing provenance-chained output back to the user.

---

## 1. Core Thesis

A normal AI chatbot puts a probabilistic language model directly on your words. It forgets, hallucinates, summarizes away details (phone numbers, timestamps, files), obeys "be quiet" inconsistently, and forces every one-word reply through an expensive thinking model.

**System 1 flips the ownership boundary:**

> **Capture and thinking are separate machines.**
> You NEVER talk directly to an LLM. Your chat window talks to a deterministic Rust intake boundary that seals every inbound artifact and every outbound reply into an immutable, hash-chained, device-signed **Evidence Box** first. Deterministic indexing, watchers, and a bounded working-set cache run independently; any small classifier or frontier LLM is an optional, swappable, read-only guest behind a trait boundary.

---

## 2. Hard Invariants (Enforced in Rust, Not Prompts)

| ID | Invariant | How `luci2ota-core` Enforces It |
|---|---|---|
| **I1** | **Zero-Loss Capture First** | Every inbound utterance/file/audio/video is written to Cold CAS + appended to the Event Log *before* any watcher, classifier, or LLM sees it. If a classifier or LLM crashes, capture + regex extraction + intake ACK still succeed. |
| **I2** | **No Self-Asserted Trust (Closes `M1` / `REP-20`, `REP-22`)** | `EvidenceBox::verify` NEVER trusts a public key embedded in an envelope. It verifies Ed25519 signatures exclusively against a caller-pinned `KeyRegistry` mapping `DeviceId -> (VerifyingKey, PrincipalKind)` and rejects principal escalation (an agent cannot forge `HumanDevice`). |
| **I3** | **Offline-First Multi-Device Causality** | Every device (phone, laptop, VM, server) mints monotonic `(device_id, local_seq)` pairs with a Hybrid Logical Clock (`HlcTimestamp`). No central sequence server required; offline sync merges cleanly. |
| **I4** | **Strict Anti-Replay & Anti-Tamper (Closes `REP-23`, `REP-24`)** | `EventLog::append` rejects duplicate or non-monotonic `(device_id, local_seq)` and broken `prev_box_digest` links as hard errors — never `WARN`. `CasStore::get` re-hashes bytes on read. |
| **I5** | **Exact Entity Capture (0% False-Positive Drops)** | Novel entity tracking (phones, emails, keys, URLs, names) uses an **exact `UNIQUE` index** on `(EntityKind, normalized)` — NEVER a bare Bloom filter on the ingest gate, because Bloom filters have false positives that would silently miss brand-new phone numbers. |
| **I6** | **Universal "Done" Lifecycle** | Every `EvidenceBox` carries an explicit state machine: `Unassigned -> WorkflowBuilding | InFlight -> Done | Superseded`. Terminal states cannot be silently reopened; nothing falls on the floor. |
| **I7** | **Never OOM ("Shitty Laptop → Data Center")** | `WorkingSetCache` enforces a strict `max_bytes` ceiling (evicting lowest-score cold items first and refusing single blobs larger than budget). `ReadyQueue` enforces a strict `max_items` cap while preserving `Critical` items over `SmallTalk` bursts. |
| **I8** | **Code-Enforced Chattiness & Provenance Multiplexing** | `ChattinessDial` (`0: Mute/STFU` .. `3: Chatty`) gates outbound delivery in Rust code, never via an LLM prompt. Every outbound frame (ACK, DB fact, watcher notice, template, or LLM generation) is explicitly tagged by `FrameSource` AND itself sealed as an outbound `EvidenceBox` with `parent_ids`. |

---

## 3. Hexagonal Architecture (Zero DB / Zero Model Lock-In)

`luci2ota-core` contains **zero** database drivers, **zero** HTTP clients, and **zero** AI SDKs. All external tech sits behind 9 narrow Rust traits in `crates/luci2ota-core/src/ports.rs`:

```text
                      ┌──────────────────────────────────────────┐
                      │         USER / PHONE / LAPTOP UI         │
                      │   (Chat Window · File Drop · Voice/Vid)  │
                      └──────────────┬───────────────▲───────────┘
                                     │ signed box    │ MultiplexFrame stream
                                     ▼               │ (Raw / Conversational toggle)
┌────────────────────────────────────┴───────────────┴────────────────────────────────────┐
│                         luci2ota-core + luci2ota-runtime (100% Rust)                    │
│                                                                                         │
│  [1. Intake Boundary] ──► [KeyRegistry verify] ──► [Canon JSON + BLAKE3] ──► [ACK µs]   │
│           │                                                                             │
│           ├──► Port 1: CasStore          (Immutable Cold Truth — Bronze)                │
│           ├──► Port 2: EventLog          (Append-Only Hash-Chained Log — Truth)         │
│           ├──► Port 3: HotIndex          (Rebuildable Metadata + EXACT UNIQUE Entities) │
│           ├──► Port 4: EntityExtractor   (Fast Regex + Optional Local GLiNER NER)       │
│           ├──► Port 7: DeterministicWatcher (Zero-LLM CEP rules, e.g. Email Draft #19)  │
│           ├──► Port 6: PriorityClassifier (Small local model / rules -> gate Big LLM)   │
│           ├──► Port 5: VectorEmbedder    (Slow-lane chunking + vectors)                 │
│           ├──► WorkingSetCache           (Predictive active-case prefetcher, byte-cap)  │
│           ├──► ReadyQueue + ChattinessDial (0=STFU .. 3=Chatty, enforced in Rust)       │
│           ├──► Port 8: LlmProvider       (Optional, swappable, read-only over IDs)      │
│           └──► Port 9: StreamSink        (SSE / WebSocket / TUI / CLI / Tauri IPC)      │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Exact Mapping to Your Existing 74-Repo Estate

You already explored almost every piece of System 1 across your previous repos. Here is the honest surgical map of **what to reuse as reference**, **what concepts matured**, and **which exact verified bugs (`REP-*`) we leave behind forever**:

| System 1 Component | Closest Existing Repo(s) | What Was Good (Keep the Idea / Pattern) | Defects We MUST NOT Carry Over |
|---|---|---|---|
| **Evidence Box + Canonical Hash Chain** | `lucidota-proof-ledger-rs`, `receipt-standard` | `canon.rs` recursive `BTreeMap` sorting (real fix for `serde_json` `preserve_order` unification bug); hash-chained envelopes. | `REP-23` (`audit::freshness` downgrading replay to `WARN` on different `run_id`); `REP-21` (missing `rv` passing RV3 + HMAC key in CLI `argv`); `REP-20`/`REP-22` (trusting untrusted `verifying_key` inside the envelope). **All fixed in `luci2ota-core`.** |
| **ETL Enrichment (Normalize, Chunk, Embed, Regex Entities, Coverage Proof)** | `lucidota-ingest-etl` | `walk -> normalize -> chunk -> embed -> graph -> validate (coverage proof!) -> load`. Cleanest single ETL pipeline in your estate. | Hardcoded external NVIDIA NIM shell-out (`bin/nv_embed.py`) and local workstation assumptions. In `luci2ota`, embedding sits behind `trait VectorEmbedder`. |
| **Local-First Device Crypto & Offline Sync** | `lucidota-noter` (`noter-crypto`, `noter-sync`, `noter-auditlog`) | Clean standard crypto choices (`Ed25519`, `XChaCha20-Poly1305`, `BLAKE3`, `Argon2id`) and SQLCipher local-first store. | Broken workspace path dep (`noter-redteam` pointing outside repo) and overly sprawling 13-crate split before core stabilization. |
| **Fast Lane / Slow Lane & Triage Gate** | `clarify-gate`, `lucidota-dispatch-fabric` | Separating cheap fast-lane actions from slow/clarification paths. | `REP-25` (`>30 min` parsed as `30.0 <= 30.0` bypass); `REP-04`/`REP-05` phase-order mismatches in `dispatch-fabric`. |
| **Deterministic Watchers** | `lucidota-flows` | Declarative event-driven triggers emitting provenance receipts without waking an LLM. | Unauthenticated HTTP endpoint + 2 failing tests in `lucidota-flows`. Start with compiled Rust `DeterministicWatcher` traits first; add declarative YAML rules only after the trait stabilizes. |
| **Multibyte Text Handling** | `council` | Concise Rust formatting utilities. | `REP-25` (`&t[..8]` panicking on UTF-8 em-dashes). Replaced by char-boundary-safe `safe_preview` + `proptest!` Unicode fuzzing. |
| **Historical Conversation Capture** | `diogenes`, `mneme` | Original motivation: never losing transcripts or insights. | Keep strictly as read-only historical archive; do not import code. |

---

## 5. Complete Options Matrix (Every Swappable Port)

Because every layer sits behind a Rust `trait`, **you do not have to marry any database, cloud, or AI model**. Here are your concrete real-world options for each of the 10 swappable layers, graded for **Shitty Laptop (4 GB RAM, offline)** vs. **Cloud / Data Center**:

### Port 1 — Cold CAS (Immutable Raw Blobs: Text, Audio, Video, PDFs)
| Option | Rust Crate / Tech | Laptop (4 GB) | Cloud / DC | Pros | Cons |
|---|---|---|---|---|---|
| **A. Local Filesystem Sharded CAS** (`blobs/ab/cd/<blake3>`) + atomic rename | `std::fs` + `blake3` + optional `zstd` | **Best** | Great (NVMe/ZFS) | Zero daemon, zero lock-in, rsync/restic/rclone friendly, inspectable with standard tools | Needs replication layer for multi-host HA |
| **B. S3-Compatible Object Store** (Cloudflare R2, MinIO, AWS S3, Backblaze B2) | `object_store` (Apache Arrow Rust crate) | Works (needs net) | **Best** | Literally 1 Rust crate (`object_store`) speaks Local FS, S3, R2, GCS, Azure, and In-Memory! | Offline laptop needs local write-behind cache |
| **C. Content-Addressed ZFS / Btrfs + Local FS** | `std::fs` on ZFS dataset | Good (Linux) | Excellent | Hardware checksumming + snapshots + compression free at OS layer | OS/filesystem specific |
| **D. Encrypted Blob Store** (XChaCha20-Poly1305 per-chunk over Option A or B) | `chacha20poly1305` + `object_store` | **Best if stolen-device threat** | **Best if untrusted cloud** | Zero-trust cloud cold storage; raw bytes encrypted before leaving device | Slight CPU overhead; key recovery discipline required |

> **Recommendation:** Implement **`object_store`** (gives Local FS + S3/R2/MinIO in one adapter) with an optional **client-side `XChaCha20-Poly1305` encryption wrapper**!

---

### Port 2 — Append-Only Event Log (Immutable Truth Ledger)
| Option | Rust Crate / Tech | Laptop | Cloud / DC | Pros | Cons |
|---|---|---|---|---|---|
| **A. SQLite WAL (`rusqlite` / `sqlx`)** | `rusqlite` (bundled SQLite 3) | **Best** | Great (single writer up to ~50k writes/s) | Single file, ACID, crash-safe, tiny RAM, works everywhere, easy backups (Litestream) | Single-writer concurrency ceiling |
| **B. Segmented Append-Only WAL Files (JSONL/CBOR + fsync + BLAKE3 checkpoints)** | `std::fs` + `serde_json` / `ciborium` | **Best** | Great | Simplest forensic format on earth; readable decades from now without any DB binary | Needs index sidecar for fast random lookup by ID |
| **C. `redb` (Pure-Rust embedded ACID B-tree)** | `redb` | **Best (100% pure Rust)** | Good | Zero C dependencies (no C compiler needed), ACID copy-on-write, blazing fast | Younger ecosystem than SQLite; no SQL CLI |
| **D. PostgreSQL** | `sqlx` / `tokio-postgres` | Heavy | **Best (multi-node)** | Full SQL, multi-writer, logical replication, `pgvector` option | Too heavy for a phone or tiny offline laptop |
| **E. NATS JetStream** | `async-nats` | Medium | **Best (distributed bus)** | Native pub/sub + durable replayable streams + leaf-node offline sync! | Extra binary/daemon to operate |

> **Recommendation:** Start with **SQLite WAL** (or **Segmented WAL + SQLite HotIndex**) for Milestone 1 — runs identically on a laptop, VM, or server with zero extra daemons. Add **PostgreSQL** or **NATS JetStream** later purely as a second adapter implementing `trait EventLog`.

---

### Port 3 — Hot Working Index & Exact Entity DB (Silver Projection — Rebuildable!)
| Option | Rust Crate / Tech | Laptop | Cloud / DC | Pros | Cons |
|---|---|---|---|---|---|
| **A. SQLite + FTS5** | `rusqlite` (bundled with `fts5`) | **Best** | Great | Exact `UNIQUE(kind, normalized)` entities, full-text BM25 search, SQL queries, ~10 MB RAM | Single-node |
| **B. DuckDB** | `duckdb-rs` | Medium | **Best (analytics)** | Blazing analytical scans over millions of historical logs/Parquet | Heavy compile time; not ideal for high-frequency tiny OLTP writes |
| **C. PostgreSQL** | `sqlx` | Heavy | **Best (multi-user/cloud)** | Combines HotIndex + FTS + `pgvector` in one server | Requires Postgres daemon |
| **D. Tantivy + `redb`** | `tantivy` + `redb` | Great (100% Rust) | Great | Pure Rust Lucene-class full-text search + embedded KV | Two stores to keep in sync; no ad-hoc SQL |

> **Recommendation:** **SQLite + FTS5** (100% rebuildable from Event Log + Cold CAS at any time!).

---

### Port 4 — Vector Store & Cursory Semantic Search (For Working-Set Prefetching)
| Option | Rust Crate / Tech | Laptop | Cloud / DC | Pros | Cons |
|---|---|---|---|---|---|
| **A. `sqlite-vec` (extension inside SQLite)** | `sqlite-vec` + `rusqlite` | **Best** | Good (<500k chunks) | Zero separate DB! Metadata + FTS5 + exact entities + vectors in ONE rebuildable file | Linear/quantized scan slows above ~500k–1M vectors |
| **B. `usearch` (embedded HNSW in-process)** | `usearch` | **Best (fast ANN)** | Great | Tiny embedded HNSW index on disk, SIMD-accelerated, millions of vectors on a laptop | C++ FFI build dependency |
| **C. Qdrant (written in Rust)** | `qdrant-client` | Medium (Docker/bin) | **Best** | Rust-native, filtered HNSW, quantization, snapshots | Separate server process |
| **D. LanceDB (written in Rust)** | `lancedb` | Good | **Best (multimodal)** | Built on Arrow/Lance columnar format, disk-based ANN, great for audio/video/docs | Heavier Rust dependency tree |
| **E. `pgvector` (inside Postgres)** | `sqlx` + `pgvector` | Heavy | **Best if already on Postgres** | Transactional consistency with HotIndex | Requires Postgres |

> **Recommendation:** **`sqlite-vec`** for Milestone 1 (single-file simplicity on any laptop), swappable to **Qdrant** or **LanceDB** when corpus passes ~500k chunks.

---

### Port 5 — Fast-Lane Entity Extraction (Regex + Local GLiNER NER)
| Option | Rust Crate / Tech | Laptop | Cloud / DC | Pros | Cons |
|---|---|---|---|---|---|
| **A. Deterministic Rust `regex` + `aho-corasick`** | `regex`, `aho-corasick` | **Best (µs)** | **Best (µs)** | Zero ML failure modes; catches phones, emails, URLs, IPs, keys, case IDs in microseconds | Doesn't catch arbitrary novel proper nouns / org names |
| **B. GLiNER in 100% Rust via ONNX Runtime (`gline-rs` / `ort`)** | `gline-rs` (built on `ort`) | **Best (CPU, ~150–400 MB)** | **Best (GPU/CPU)** | Real zero-shot NER (`person`, `organization`, `case`, `location`, `court`, any custom label!) running natively inside Rust | Needs ONNX Runtime shared lib (~50 MB) + model weights |
| **C. GLiNER / NER via local Candle (100% pure Rust ML)** | `candle-core`, `candle-transformers` | Great | Great | Pure Rust, zero C++ ONNX dependency, Metal/CUDA/CPU | Smaller pre-packaged GLiNER ecosystem than `ort` |
| **D. Sidecar HTTP microservice (Python GLiNER / spaCy)** | `reqwest` -> localhost | Heavy (Python RAM) | Fine | Easiest to swap experimental HF models | Violates 100% Rust / lightweight laptop goal |

> **Recommendation:** **Two-stage extractor**: Stage 4a synchronous **Rust `regex`** (µs, always runs) + Stage 4b async/fast-lane **`gline-rs` (`ort` ONNX)** running `gliner_small-v2.1` quantized (INT8, ~160 MB RAM) natively in Rust!

---

### Port 6 — Embeddings + Audio/Video Transcription (Slow Lane)
| Task | Pure-Rust / Embedded Option | Remote / Cloud Swappable Option |
|---|---|---|
| **Text Embeddings** | `fastembed-rs` (ONNX: `bge-small-en-v1.5`, `nomic-embed`, `all-MiniLM`) or `candle` | OpenAI-compatible `/v1/embeddings` (NVIDIA NIM, Voyage, OpenAI, Ollama, vLLM) |
| **Audio / Video Transcription** | `whisper-rs` (`whisper.cpp` bindings, runs `tiny`/`base`/`small` on laptop CPU) + `ffmpeg` audio demux | Deepgram / Groq Whisper / OpenAI Whisper API |
| **Chunking** | Deterministic Rust paragraph/token chunker with **exact coverage proof** (ported from `lucidota-ingest-etl`!) | Same (always deterministic in Rust!) |

---

### Port 7 — Small Priority / Intent / Relevance Classifier (Gating the Big LLM)
| Option | Latency | RAM | Pros | Cons |
|---|---|---|---|---|
| **A. Deterministic Rules + Keyword/Signal Scorer** (`RuleBasedClassifier`, already built!) | **<0.1 ms** | ~0 MB | Predictable, debuggable, zero hallucination, works offline | Rigid on phrasing |
| **B. Embedding Cosine Prototype Router (Semantic Router)** | **~5–15 ms** | Reuses embedder! | Uses your *existing* `fastembed-rs` model! Compare incoming message vector against 20–50 labeled intent/priority prototypes ("urgent", "chatter", "db_lookup", "needs_reasoning") | Needs curated seed examples |
| **C. Small ONNX / Candle Classifier (ModernBERT / DeBERTa-v3-xsmall / SetFit)** | **~15–40 ms** | ~100–300 MB | High accuracy, trainable on *your own* Event Log labels over time! | Needs fine-tuning data once you collect real logs |
| **D. Tiny Local SLM (Qwen2.5-0.5B/1.5B, Llama-3.2-1B via `llama-cpp-2` / Ollama)** | **~100–400 ms** | ~0.8–1.5 GB | Can also handle "smooth connective grammar" toggle offline! | Heavier on a 4 GB laptop |

> **Recommendation:** **Layered Cascade**: Layer 1 **Deterministic Rules** (<0.1 ms, handles `"kk"`, explicit commands, `"STFU"`/`"talk more"`) → Layer 2 **Semantic Prototype Router** (reuses your local embedder, ~10 ms, zero extra RAM!) → optional Layer 3 fine-tuned **SetFit/ModernBERT** once you have 500+ labeled real messages.

---

### Port 8 — Frontier / Reasoning LLM Provider (Strictly Optional & Swappable)
Because `trait LlmProvider` is tiny, **one single OpenAI-compatible HTTP adapter + one Anthropic adapter + one local Ollama/`llama.cpp` adapter** covers essentially every model on earth:
- Cloud: Anthropic Claude, Google Gemini, OpenAI, DeepSeek, Groq, OpenRouter, NVIDIA NIM, Cloudflare AI Gateway.
- Local/Offline: Ollama, vLLM, `llama.cpp` server, MLX.
- Air-gapped: `None` (System 1 still captures, extracts, watches, prefetches, and answers DB facts at 100% reliability!).

---

### Port 9 — Device Key Storage & Multi-Device Transport / UI Stream
| Concern | Option A (Simplest / Fastest to Ship) | Option B (Polished Cross-Device) |
|---|---|---|
| **Per-Device Ed25519 Key** | OS Keychain via `keyring` crate (macOS Keychain, Linux Secret Service, Windows Credential Manager) + encrypted keyfile fallback | Hardware-backed (YubiKey / TPM / Android StrongBox / Secure Enclave) |
| **Chat UI & Multiplexed Stream** | Local Rust HTTP server (`axum`) serving **WebSocket + SSE** typed JSON frames → works with ANY frontend (web browser, phone PWA, terminal TUI via `ratatui`, or Tauri desktop app) | Native Tauri v2 desktop + mobile app over local Unix socket / Tailscale |
| **Multi-Device Sync** | Tailscale / WireGuard mesh syncing signed `EvidenceBox` ranges + missing Cold CAS digests by `(device_id, local_seq)` | `iroh` (pure-Rust P2P QUIC + BLAKE3 verified blob sync — literally designed for content-addressed offline-first sync!) |

> **Hidden gem worth knowing:** Look at **`iroh`** (`n0-computer/iroh`, 100% Rust). It is a production-grade P2P QUIC + BLAKE3 content-addressed sync library built specifically for offline-first laptops/phones/servers syncing immutable blobs and append-only logs!

---

## 6. How We Build This Bear — 4 Concrete Milestones

### Milestone 0 — Pure Hexagonal Kernel + Reference Runtime (**COMPLETE TODAY**)
- `luci2ota-core`: `canon`, `hash` (BLAKE3), `clock` (`EvidenceId` + HLC), `identity` (pinned `KeyRegistry` + `PrincipalKind`), `evidence` (`EvidenceBox` + `MediaKind` sniffer), `lifecycle` (universal "Done" FSM), `policy` (`ChattinessDial`, `OutputStyle`, bounded `ReadyQueue`, UTF-8-safe `safe_preview`), `working_set` (byte-bounded predictive cache), `ports` (all 9 traits).
- `luci2ota-runtime`: `System1Engine` + reference in-memory adapters + adversarial security tests + `proptest!` property tests.

### Milestone 1 — Persistent Local-First Node (`luci2ota-store-local` + `luci2ota-cli`)
- Wire your chosen **Cold CAS** (e.g., local sharded FS / `object_store` + optional encryption) + **Event Log & HotIndex** (e.g., SQLite WAL + FTS5 + `UNIQUE` entities).
- Add per-device Ed25519 key enrollment CLI (`luci2ota device init`, `luci2ota device list`, `luci2ota device revoke`).
- Add `verify-log` auditor command that walks the entire Event Log + Cold CAS from seq 1 to HEAD and proves 0 tampering, 0 gaps, 0 signature failures.
- **Exit gate:** Kill the process mid-write (`SIGKILL`), restart, wipe HotIndex completely, rebuild HotIndex from Event Log + Cold CAS, verify 100% byte-identical state.

### Milestone 2 — Enrichment, Watchers & Predictive Working-Set Prefetcher (`luci2ota-enrich`)
- Wire **Slow Lane** bounded worker pool (`tokio` bounded channels — strict backpressure, never OOM).
- Plug in your chosen **NER** (`gline-rs` ONNX), **Embeddings + Vectors** (`fastembed-rs` + `sqlite-vec`), **Deterministic Chunker with Coverage Proof** (ported from `lucidota-ingest-etl`), and optional **Whisper** audio/video transcriber.
- Activate **Predictive Working-Set Prefetcher** scoring `(semantic_relevance, recency, deadline_urgency, active_matter_match)` under configured RAM budget (e.g., `--working-set-mb 256` on a laptop, `--working-set-mb 16384` on a cloud host).

### Milestone 3 — Multiplexed Chat Gateway, Chattiness Dial & Swappable LLMs (`luci2ota-gateway`)
- `axum` WebSocket/SSE gateway serving typed `MultiplexFrame`s (`IntakeAck`, `DeterministicDb`, `WatcherEvent`, `TemplateReply`, `LlmGeneration`) with live `/dial <0..3>` and `/style <structured|conversational>` controls.
- Minimal thin chat UI (web/PWA + optional `ratatui` TUI) that renders deterministic DB cards distinctly from LLM prose and lets you click any frame to inspect its `EvidenceId`, `BLAKE3` hash, `device_id`, and `parent_ids`.
- Plug in your chosen **Small Classifier** (Semantic Router) + **Optional Big LLM** adapter (OpenAI-compatible / Anthropic / local Ollama).

---

## 7. Next Step

Review `docs/ADAPTER-DECISION-SHEET.md` and mark your preferred option for each swappable port (or tell me your overrides). Once confirmed, we either:
1. Build **Milestone 1** on this clean `luci2ota` foundation, **or**
2. Lock in **System 2** first so System 1's ports cleanly accommodate it before we write adapters.
