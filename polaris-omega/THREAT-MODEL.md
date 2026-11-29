# Operation Polaris Ω — Threat Model & Security Architecture

## 1. Assets Protected
1. **Cryptographic Authority Keys (`node.keys.json`):** Operator Ed25519 signing seed, DelegatedAgent Ed25519 signing seed, 256-bit XChaCha20-Poly1305 master storage key, and 256-bit REST bearer secret.
2. **Plaintext Confidentiality Across Storage Boundaries:** Raw evidence payloads, extracted entities (emails, URLs, identifiers), lifecycle states, and envelope metadata at rest on the filesystem.
3. **Append-Only Ledger Completeness & Causal Provenance:** Per-device hash chains, Ed25519 signatures, receipt log (`receipts.jsonl`), and head commitment (`anchor.pin.json`).
4. **Principal Separation (`Operator` vs `DelegatedAgent`):** Remote HTTP and MCP callers must never mint `PrincipalKind::Operator` signatures or bypass `DefaultDenyPolicy`.
5. **Process Availability & Memory Safety:** Bounded heap/frame allocations on untrusted HTTP and MCP inputs.

---

## 2. Adversary Capabilities Assumed
- **Network / Local Loopback Attacker (`A-NET`):** Can send arbitrary unauthenticated, malformed, or oversized HTTP requests to `luci2ota serve` or JSON-RPC lines to `luci2ota mcp-stdio`.
- **Token-Forgery / Delimiter-Injection Attacker (`A-FORGE`):** Can request capability leases with attacker-chosen `subject` and `scope` strings containing embedded NUL bytes (`\0`) or length-shifting payloads (`ADV-L3-01`).
- **Offline Storage / Snapshot Inspector (`A-DISK-READ`):** Can read `luci2ota.db`, `luci2ota.db-wal`, `luci2ota.db-shm`, and `cas/**` without possessing `node.keys.json` (`SEC-FTS-PLAINTEXT`).
- **Database Truncator / Crash Fault Injector (`A-TRUNC`):** Can delete trailing or interior SQLite rows from `event_log`, wipe tables to zero rows, or inject torn writes / mid-file corruption into `receipts.jsonl` (`LEDGER-TRUNCATION`), without possessing `anchor_key` from `node.keys.json`.
- **Local Multi-User Race Observer (`A-PERM`):** Attempts to read `node.keys.json` during creation before permissions are restricted (`SEC-KEY-PERM-WINDOW`).

*Out of Scope (Explicit Trust Boundary):* A root/same-UID attacker who reads `node.keys.json` directly possesses `cas_aead_key_hex`, `anchor_key`, and `operator_seed_hex`, and can decrypt local data or re-sign anchors unless `anchor.pin.json` is replicated to an external witness.

---

## 3. Threat-to-Control Traceability Matrix

| Threat ID | Audit Finding | Attack Vector | Enforced Control | Verification Test |
| :--- | :--- | :--- | :--- | :--- |
| `T-01` | `SEC-HTTP-UNAUTH` | Unauthenticated `POST /api/v1/evidence` mints `Operator`-signed evidence | `require_bearer` middleware (`ContentDigest::ct_eq` over domain-hashed bearer token); HTTP route signs strictly as `PrincipalKind::DelegatedAgent` | [`http_auth.rs`](../crates/luci2ota-bin/tests/http_auth.rs) (`401` on missing/bad token; `delegated_agent` on valid token) |
| `T-02` | `SEC-KEY-PERM-WINDOW` | World-readable window between `fs::write` and `chmod 0600` | `OpenOptions::new().create_new(true).mode(0o600)` on temp file + `sync_all` + atomic `fs::rename`; secrets decoded via `lowland::decode_key` | [`http_auth.rs`](../crates/luci2ota-bin/tests/http_auth.rs) (`mode & 0o777 == 0o600`, corrupt hex rejected) |
| `T-03` | `ADV-L3-01` | Embedded `\0` in `(subject, scope)` collides NUL-delimited BLAKE3 hash | `ContentDigest::keyed_mac` (`blake3::derive_key` + `new_keyed` + explicit `u64` field count and per-field byte lengths) + `ct_eq` | [`luci2ota-layer3/src/lib.rs`](../crates/luci2ota-layer3/src/lib.rs) NUL-collision forgery test |
| `T-04` | `SEC-FTS-PLAINTEXT` | Plaintext documents & entities leaked into `luci2ota.db` / `-wal` alongside encrypted CAS | `SqliteStore` encrypts `event_log.envelope_ct`, `lifecycles.state_ct`, `doc_blobs.doc_ct`, and `entities.entity_ct` with XChaCha20-Poly1305 (`blake3::derive_key("luci2ota.sqlite-aead.v1", master_key)`); search & entity lookup use keyed BLAKE3 blind-index MACs | [`store.rs`](../crates/luci2ota-bin/src/store.rs) `zero_plaintext_leaks_into_sqlite_or_wal_files` + [`http_auth.rs`](../crates/luci2ota-bin/tests/http_auth.rs) full recursive disk scan |
| `T-05` | `SEC-TX-PARTIAL` | Crash mid-ingest leaves envelope in `event_log` without lifecycle/index rows | Single `BEGIN IMMEDIATE ... COMMIT / ROLLBACK` transaction in `SqliteStore::ingest_atomic` | [`store.rs`](../crates/luci2ota-bin/src/store.rs) `ingest_atomic_rolls_back_every_row_on_late_failure` (mutation-tested) |
| `T-06` | `LEDGER-TRUNCATION` | Deleting tail SQLite rows or wiping DB still passes `verify` | Dual-anchored `receipts.jsonl` (`lowland::validate_tail`) + keyed-MAC `anchor.pin.json` (`total_boxes` + per-device `(seq, digest)`) + `lowland::validate_claim` (`EmptyEvidence -> Unknown`) | [`http_auth.rs`](../crates/luci2ota-bin/tests/http_auth.rs) `end_to_end_graph_seal_and_truncation_torn_tail_key_defenses` |
| `T-07` | `ALLOC-UNBOUNDED` | Multi-GB HTTP body, MCP stdio line, or unbounded graph allocation exhausts RAM | `MAX_INGEST_BYTES` (`64 KiB`), `DefaultBodyLimit::max(68 KiB)`, `read_bounded_line` (`128 KiB`), `MAX_SEARCH_QUERY_BYTES` (`512 B`), and `AdaptiveGraphRuntime` `ResourcePolicy` | [`http_auth.rs`](../crates/luci2ota-bin/tests/http_auth.rs) (`70 KB` rejected) + [`omega_r1_regressions.rs`](../crates/graphapp/tests/omega_r1_regressions.rs) (`NodeBudgetExceeded`) |
