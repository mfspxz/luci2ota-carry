# Operation Polaris Ω — Unified Architecture & Standalone Organelle Topology

## 1. Design Principle: Composable Zero-Dependency Organelles

The ecosystem enforces **independent organelle sovereignty** (§6 & §7): every core computational, enforcement, and verification organelle compiles with **zero external crates (`std`-only)** and passes its own test suite when extracted from `luci2ota`.

```mermaid
flowchart TD
    subgraph Organelles["Standalone Zero-Dependency Organelles (std-only)"]
        GA["graphapp\nWeightedCsr · FocalLens · ACL PPR · VeilSolver\nChangeAwareDeltaPageRank · DensePullPageRank\nBlockCommitment · EvidenceRecord · AdaptiveGraphRuntime"]
        LW["lowland\ndecode_key · validate_tail · validate_claim\nstrict_parse_record · score_recovery_priority"]
        BB["babel\n12 Metamorphic Transforms · Canonical Checker\nBatch Runner · Textbook Reference Oracles"]
    end

    subgraph Core["Luci2ota Evidence & Policy Spine"]
        LC["luci2ota-core\nEvidenceBox · Ed25519 · BLAKE3 keyed_mac + ct_eq"]
        L2["luci2ota-layer2\nExact Ontology · ProvenanceGraph · 95/5 Workflow"]
        L3["luci2ota-layer3\nDefaultDenyPolicy · CapabilityLeaseBroker · TernaryGate"]
        L4["luci2ota-layer4 + luci2ota-forge\nDual-Recall Docs · Deterministic Fleet Bundles"]
        RT["luci2ota-runtime\nRegexEntityExtractor · Router · MemoryAdapters"]
    end

    BIN["luci2ota-bin (Single Executable)\nEncryptedFsCas + Blind-Indexed AEAD SqliteStore\nCLI · Bearer-Auth REST · Allowlisted MCP"]

    GA --> BIN
    LW --> BIN
    BB --> BIN
    LC --> L2 --> BIN
    LC --> L3 --> BIN
    LC --> L4 --> BIN
    LC --> RT --> BIN
```

---

## 2. Live End-to-End Call Paths (No Decorative Wrappers)

| Capability | Organelle Entrypoint | Live Call Path in `luci2ota-bin` | Independent Verification |
| :--- | :--- | :--- | :--- |
| **Strict Key Installation** | `lowland::decode_key` | `LocalNode::open` validates `operator_seed_hex`, `agent_seed_hex`, `cas_aead_key_hex`, and `api_token_hex` before key material is installed | `http_auth.rs`: corrupt non-hex seed fails closed at startup |
| **Crash vs Corruption Log Gate** | `lowland::validate_tail` | `LocalNode::verify_all` scans `receipts.jsonl` prior to trusting receipt counts | `http_auth.rs`: appended torn JSON fragment triggers `Disproven` |
| **Anti-Vacuous Claim Gate** | `lowland::validate_claim` | `LocalNode::verify_all` validates ledger integrity claim against `anchor.pin.json` (`EmptyEvidence -> Unknown`) | `http_auth.rs`: freshly initialized 0-box node returns `unknown`, not `proven` |
| **Portfolio Graph Analytics** | `graphapp::AdaptiveGraphRuntime` | `LocalNode::analyze_entity_graph` (`luci2ota graph [--seal]`, `GET /api/v1/graph`, MCP `luci_graph_analyze`) extracts entity co-occurrences from AEAD SQLite, runs global + local PPR + BLAKE3 state commitment, and seals `EvidenceBox` | `http_auth.rs` + `dogfood_and_gate.py` |
| **Metamorphic & Mutant Self-Audit** | `babel::transforms::TRANSFORMS` + `babel::subjects::pagerank_full` | `babel_bridge::run_babel_graphapp_audit` (`luci2ota babel-audit`) tests `DensePullPageRank`, interrupted `ChangeAwareDeltaPageRank`, and `bfs_adaptive`, shrinks counterexamples, and calibrates `4/4` mutant kill rate | `http_auth.rs` (`588` checks `@seeds=4`) + `dogfood_and_gate.py` (`882` checks `@seeds=6`) |

---

## 3. Architectural Reductions Executed (§6)

1. **Retired `crates/graphapp/src/turtle_ant.rs` (`-466` LOC):** Stochastic 80-ant 250-step biological trail simulation (`~3,950 µs` on 34-node Karate Club) superseded for single-host link-break routing by deterministic `exact_shortest_path_avoiding` (`< 1 µs`, `O(V + E)`). Historical implementation preserved in `baseline/polaris-omega-2026-11-29`.
2. **Retired `sc_spike.rs` (`-43` LOC) and `focal_bench.rs` (`-207` LOC):** One-off spike and uncalibrated pre-SPEC-0005 benchmark superseded by `selfcorrect_tests.rs`, `spec0005-bench`, and `research-bench`.
3. **Eliminated Duplicate `DanglingMode` Enum:** Unified `classes::DanglingMode` and `csr::DanglingMode` onto a single canonical `graphapp::DanglingMode` (`Leaky`, `SelfLoop`, `UniformRedistribute`).
4. **Removed Fictional `endpoint_url` Wrapper (`luci2ota-layer2`):** Removed unread network URL field from `NvidiaAutoOntologyConfig` and enforced `certified_only == true` fail-closed (`UncertifiedImportRejected`).
5. **Connected Actor Engine to Incremental Merkle Tree (`engine.rs`):** `Engine` now maintains an incremental BLAKE3 `BlockCommitment` over dirty per-actor `state_fold` words on every tick (`Engine::state_merkle_root()`).
