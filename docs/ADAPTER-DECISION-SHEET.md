# `luci2ota` System 1 — Adapter Decision Sheet

Pick one option per row (or write your own). Every row sits behind a Rust `trait` in
`crates/luci2ota-core/src/ports.rs`, so you can change any pick later without rewriting the core.

| # | Port / Layer | Recommended Default (Laptop -> Cloud) | Alternatives (Pick if Preferred) | Your Pick |
|---|---|---|---|---|
| 1 | **Cold CAS (`CasStore`)** | Local sharded FS via `object_store` (same crate upgrades to S3/R2/MinIO) | `[ ]` Plain `std::fs` sharded dir · `[ ]` S3/R2 directly · `[ ]` Add client-side `XChaCha20-Poly1305` encryption | `_____` |
| 2 | **Event Log (`EventLog`)** | SQLite WAL (`rusqlite`, single file, crash-safe) | `[ ]` Segmented WAL JSONL/CBOR · `[ ]` `redb` (pure Rust) · `[ ]` Postgres · `[ ]` NATS JetStream | `_____` |
| 3 | **Hot Index (`HotIndex`)** | SQLite + FTS5 + `UNIQUE(kind, normalized)` (100% rebuildable) | `[ ]` Postgres · `[ ]` DuckDB · `[ ]` `tantivy` + `redb` | `_____` |
| 4 | **Vector Index** | `sqlite-vec` (lives inside the same rebuildable HotIndex file) | `[ ]` `usearch` (embedded HNSW) · `[ ]` Qdrant · `[ ]` LanceDB · `[ ]` `pgvector` | `_____` |
| 5 | **Entity Extraction (`EntityExtractor`)** | Rust `regex` (µs sync) + `gline-rs` ONNX GLiNER (local async) | `[ ]` Regex only for v1 · `[ ]` Pure-Rust `candle` NER · `[ ]` Local HTTP sidecar | `_____` |
| 6 | **Embeddings (`VectorEmbedder`)** | `fastembed-rs` (local ONNX CPU, offline-capable) | `[ ]` OpenAI-compat API (NVIDIA NIM / OpenAI / Ollama) · `[ ]` `candle` local | `_____` |
| 7 | **Audio / Video Transcriber** | `whisper-rs` (`whisper.cpp` local) + `ffmpeg` demux | `[ ]` Defer to Milestone 2b · `[ ]` Remote Whisper / Deepgram API | `_____` |
| 8 | **Small Priority/Intent Classifier** | Deterministic rules (<0.1 ms) + Semantic Prototype Router (reuses local embedder) | `[ ]` Rules only for v1 · `[ ]` Fine-tuned ONNX ModernBERT · `[ ]` Tiny local SLM (0.5B–1.5B) | `_____` |
| 9 | **Big LLM (`LlmProvider`)** | Swappable OpenAI-compat + Anthropic + Local Ollama (plus `None` offline mode) | `[ ]` Local Ollama only · `[ ]` Specific provider first | `_____` |
| 10 | **UI & Multi-Device Sync** | `axum` WS/SSE gateway + thin web PWA (and optional `ratatui` TUI) + Tailscale sync | `[ ]` TUI-first · `[ ]` Tauri desktop · `[ ]` `iroh` P2P QUIC BLAKE3 sync | `_____` |
| 11 | **Device Key Storage** | OS Keychain (`keyring`) + passphrase-encrypted Ed25519 keyfile fallback | `[ ]` Hardware key / YubiKey / TPM | `_____` |
| 12 | **Default Laptop Memory Budgets** | `--working-set-mb 256` · `--ready-queue-cap 128` | Custom MB / item cap | `_____` |
