//! `luci2ota` — Single-Binary Local Node, Allowlisted MCP Server, REST Gateway,
//! Dual-Recall DocForge, Deterministic Fleet Generator, and Unified Organelle Host
//! composing `lowland` (boundary/tail/claim/key enforcement), `graphapp`
//! (`AdaptiveGraphRuntime` entity analytics), and `babel` (metamorphic self-audit).

mod babel_bridge;
mod store;

use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, Query, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{Html, Response},
    routing::{get, post},
    Json, Router,
};
use clap::{Parser, Subcommand};
use ed25519_dalek::SigningKey;
use graphapp::{AdaptiveGraphRuntime, ResourcePolicy};
use lowland::{
    decode_key, validate_claim, validate_tail, ClaimArtifact, Evidence as LowlandEvidence,
    KeyInput, TailVerdict,
};
use luci2ota_core::{
    CasStore, ContentDigest, DeviceId, Direction, EntityExtractor, EvidenceBox, EvidenceHeader,
    EvidenceId, EventLog, HlcTimestamp, KeyRegistry, MediaKind, OriginMeta, PrincipalKind,
    SpeakerId, TernaryVerdict,
};
use luci2ota_forge::{
    generate_fleet_bundle, preset_just_works, recommend_node_profile, FleetSpec, NodeHardware,
    NodeKind,
};
use luci2ota_layer2::{NvidiaAutoOntologyConfig, OntologyPreset, RingExtensionSource};
use luci2ota_layer3::{AllowlistedMcpTool, DefaultDenyPolicy};
use luci2ota_runtime::RegexEntityExtractor;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use store::{compute_anchor_mac, EncryptedFsCas, SqliteStore};

/// Hard resource cap per ingested payload (`ALLOC-UNBOUNDED` defense).
pub const MAX_INGEST_BYTES: usize = 64 * 1024;
/// Hard per-frame line cap on MCP stdio JSON-RPC (`ALLOC-UNBOUNDED` defense).
pub const MAX_MCP_LINE_BYTES: u64 = 128 * 1024;

#[derive(Parser)]
#[command(
    name = "luci2ota",
    version,
    about = "Evidence-first local node composing Lowland enforcement, GraphApp analytics, and BABEL metamorphic verification"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Initialize a local node (0600 keys, E2EE CAS, blind-indexed AEAD SQLite WAL, atomic ledger anchor).
    Init {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        #[arg(long, default_value = "operator-local")]
        device_id: String,
    },
    /// Seal a text message immutably into E2EE CAS + blind-indexed AEAD SQLite + receipt log.
    Ingest {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        text: String,
    },
    /// Deterministic blind-indexed token search over encrypted SQLite store (zero plaintext on disk).
    Search {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        query: String,
    },
    /// Audit signatures, hash chains, E2EE CAS, receipt-log bijection (`lowland::validate_tail`), and pinned head anchor.
    Verify {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
    },
    /// Build the provenance-backed entity co-occurrence graph and analyze it via `graphapp::AdaptiveGraphRuntime`.
    Graph {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        /// Seal the analytical report back into the node as a DelegatedAgent `EvidenceBox`.
        #[arg(long)]
        seal: bool,
    },
    /// Execute BABEL's metamorphic representation transforms + mutant kill-rate calibration on `graphapp`.
    BabelAudit {
        #[arg(long, default_value_t = 4)]
        seeds: u64,
    },
    /// Deterministically generate a System-Zero deployment bundle + Dual-Recall docs.
    Forge {
        #[arg(long, default_value = "just-works")]
        preset: String,
        #[arg(long, default_value = "./luci2ota-deploy-out")]
        out: PathBuf,
    },
    /// Run the allowlisted JSON-RPC 2.0 MCP server over stdin/stdout (`DefaultDenyPolicy` enforced).
    McpStdio {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
    },
    /// Serve bearer-authenticated REST API (`/api/v1/*`), Human Recall docs (`/docs`), and `/llms.txt`.
    Serve {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
    },
}

#[derive(Serialize, Deserialize)]
struct NodeKeys {
    device_id: String,
    operator_seed_hex: String,
    agent_seed_hex: String,
    cas_aead_key_hex: String,
    api_token_hex: String,
}

#[derive(Serialize, Deserialize, PartialEq, Eq, Debug)]
struct ReceiptLine {
    evidence_id: String,
    device_id: String,
    local_seq: u64,
    box_digest: String,
}

const API_TOKEN_DOMAIN: &[u8] = b"luci2ota.api-token.v1";

fn write_private_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut r_tag = [0u8; 8];
    rand::rngs::OsRng.fill_bytes(&mut r_tag);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        u64::from_le_bytes(r_tag)
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp).map_err(|e| e.to_string())?;
    f.write_all(bytes).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn write_keys_atomic(path: &Path, keys: &NodeKeys) -> Result<(), String> {
    let json = serde_json::to_string_pretty(keys).map_err(|e| e.to_string())?;
    write_private_atomic(path, json.as_bytes())
}

/// Strictly decode a 32-byte hex secret via `lowland::decode_key` (fails closed on non-hex/empty/wrong length).
fn decode_key_32(label: &str, text: &str) -> Result<[u8; 32], String> {
    let raw = decode_key(KeyInput::Text(text))
        .map_err(|e| format!("lowland::decode_key rejected `{label}`: {e:?}"))?;
    raw.try_into()
        .map_err(|_| format!("invalid `{label}` key length (expected 32 bytes)"))
}

struct LocalNode {
    data_dir: PathBuf,
    device_id: DeviceId,
    operator_key: SigningKey,
    agent_key: SigningKey,
    registry: KeyRegistry,
    cas: EncryptedFsCas,
    db: SqliteStore,
    extractor: RegexEntityExtractor,
    api_token_digest: ContentDigest,
}

impl LocalNode {
    fn init(data_dir: &Path, device_id: &str) -> Result<Self, String> {
        fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
        let key_path = data_dir.join("node.keys.json");
        if !key_path.exists() {
            let mut api_token = [0u8; 32];
            let mut op_seed = [0u8; 32];
            let mut ag_seed = [0u8; 32];
            let mut cas_key = [0u8; 32];
            rand::rngs::OsRng.fill_bytes(&mut api_token);
            rand::rngs::OsRng.fill_bytes(&mut op_seed);
            rand::rngs::OsRng.fill_bytes(&mut ag_seed);
            rand::rngs::OsRng.fill_bytes(&mut cas_key);
            let keys = NodeKeys {
                device_id: device_id.to_string(),
                operator_seed_hex: hex::encode(op_seed),
                agent_seed_hex: hex::encode(ag_seed),
                cas_aead_key_hex: hex::encode(cas_key),
                api_token_hex: hex::encode(api_token),
            };
            write_keys_atomic(&key_path, &keys)?;
        }
        let bundle = generate_fleet_bundle(&preset_just_works()).map_err(|e| e.to_string())?;
        for (rel, content) in &bundle.files {
            if rel.starts_with("docs/") {
                let target = data_dir.join(rel);
                if let Some(p) = target.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                fs::write(target, content).map_err(|e| e.to_string())?;
            }
        }
        let receipt_path = data_dir.join("receipts.jsonl");
        if !receipt_path.exists() {
            write_private_atomic(&receipt_path, b"")?;
        }
        Self::open(data_dir)
    }

    fn open(data_dir: &Path) -> Result<Self, String> {
        let key_raw = fs::read_to_string(data_dir.join("node.keys.json")).map_err(|_| {
            format!(
                "node not initialized at {}; run `luci2ota init` first",
                data_dir.display()
            )
        })?;
        let keys: NodeKeys = serde_json::from_str(&key_raw).map_err(|e| e.to_string())?;

        // Enforce Lowland strict hex key decoding on every secret before installing (`DS-10` fail-closed)!
        let op_seed = decode_key_32("operator_seed_hex", &keys.operator_seed_hex)?;
        let ag_seed = decode_key_32("agent_seed_hex", &keys.agent_seed_hex)?;
        let cas_key = decode_key_32("cas_aead_key_hex", &keys.cas_aead_key_hex)?;
        let _ = decode_key_32("api_token_hex", &keys.api_token_hex)?;

        let api_token_digest =
            ContentDigest::hash_domain(API_TOKEN_DOMAIN, keys.api_token_hex.as_bytes());

        let operator_key = SigningKey::from_bytes(&op_seed);
        let agent_key = SigningKey::from_bytes(&ag_seed);
        let device_id = DeviceId::new(&keys.device_id);
        let agent_device_id = DeviceId::new(format!("{}-mcp-agent", keys.device_id));

        let mut registry = KeyRegistry::new();
        registry.register(
            device_id.clone(),
            operator_key.verifying_key(),
            PrincipalKind::Operator,
        );
        registry.register(
            agent_device_id,
            agent_key.verifying_key(),
            PrincipalKind::DelegatedAgent,
        );

        let cas = EncryptedFsCas::open(data_dir.join("cas"), cas_key).map_err(|e| e.to_string())?;
        let db =
            SqliteStore::open(data_dir.join("luci2ota.db"), cas_key).map_err(|e| e.to_string())?;
        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            device_id,
            operator_key,
            agent_key,
            registry,
            cas,
            db,
            extractor: RegexEntityExtractor::new(),
            api_token_digest,
        })
    }

    fn ingest_text(
        &mut self,
        text: &str,
        as_agent: bool,
        channel: &str,
        source_ip: &str,
    ) -> Result<Value, String> {
        let bytes = text.as_bytes();
        if bytes.len() > MAX_INGEST_BYTES {
            return Err(format!(
                "payload size {} exceeds MAX_INGEST_BYTES ({MAX_INGEST_BYTES})",
                bytes.len()
            ));
        }
        // Fail closed before mutating if existing receipt log lacks trailing newline (`DS-03`).
        let receipt_path = self.data_dir.join("receipts.jsonl");
        if let Ok(existing) = fs::read(&receipt_path) {
            if !existing.is_empty() && !existing.ends_with(b"\n") {
                return Err("receipts.jsonl has an unterminated tail; run `luci2ota verify` before ingesting".into());
            }
        }

        let payload_digest = self.cas.put(bytes).map_err(|e| e.to_string())?;
        let (dev_id, principal, signing_key) = if as_agent {
            (
                DeviceId::new(format!("{}-mcp-agent", self.device_id)),
                PrincipalKind::DelegatedAgent,
                &self.agent_key,
            )
        } else {
            (
                self.device_id.clone(),
                PrincipalKind::Operator,
                &self.operator_key,
            )
        };

        let (next_seq, prev_digest) = match self.db.head_for_device(&dev_id).map_err(|e| e.to_string())? {
            Some((s, d)) => (s + 1, Some(d)),
            None => (1, None),
        };
        let id = EvidenceId::new(dev_id.clone(), next_seq);
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let header = EvidenceHeader {
            schema_version: 1,
            id: id.clone(),
            hlc: HlcTimestamp {
                wall_ms: now_ms,
                logical: 0,
            },
            direction: Direction::Inbound,
            media_kind: MediaKind::sniff(bytes, None),
            origin: OriginMeta {
                speaker_id: SpeakerId::new(if as_agent { "mcp-agent" } else { "operator" }),
                source_ip: source_ip.into(),
                channel: channel.into(),
            },
            claimed_principal: principal,
            payload_digest,
            payload_bytes: bytes.len() as u64,
            prev_box_digest: prev_digest,
            parent_ids: vec![],
            filename: None,
        };
        let sealed = EvidenceBox::seal(header, Some(signing_key)).map_err(|e| e.to_string())?;
        sealed
            .verify(&self.registry, Some(bytes))
            .map_err(|e| e.to_string())?;
        let extracted = self.extractor.extract(text);

        // DS-02: envelope, lifecycle, blind index, entities AND MAC-pinned `ledger_anchor`
        // commit atomically inside ONE `BEGIN IMMEDIATE` SQLite transaction!
        let new_entities = self
            .db
            .ingest_atomic(sealed.clone(), text, &extracted)
            .map_err(|e| e.to_string())?;

        let rec_line = ReceiptLine {
            evidence_id: id.to_string(),
            device_id: dev_id.as_str().to_string(),
            local_seq: next_seq,
            box_digest: sealed.box_digest.to_hex(),
        };
        let mut line_bytes = serde_json::to_vec(&rec_line).map_err(|e| e.to_string())?;
        line_bytes.push(b'\n');
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut rf = opts.open(&receipt_path).map_err(|e| e.to_string())?;
        rf.write_all(&line_bytes).map_err(|e| e.to_string())?;
        rf.sync_all().map_err(|e| e.to_string())?;

        Ok(json!({
            "verdict": TernaryVerdict::Proven,
            "evidence_id": id.to_string(),
            "principal": principal,
            "media_kind": sealed.header.media_kind,
            "box_digest": sealed.box_digest,
            "payload_digest": payload_digest,
            "new_entities": new_entities,
        }))
    }

    fn verify_all(&self) -> Value {
        // 1. Read & verify MAC-authenticated SQLite `ledger_anchor` (`LEDGER-TRUNCATION` gate).
        let pin = match self.db.read_verified_anchor() {
            Ok(p) => p,
            Err(e) => {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "truncation_detected": true,
                    "reason": e.to_string()
                });
            }
        };

        // 2. Enforce `lowland::validate_tail` + newline termination + full `ReceiptLine` parse (`DS-03`)!
        let receipt_bytes = match fs::read(self.data_dir.join("receipts.jsonl")) {
            Ok(b) => b,
            Err(e) => {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "reason": format!("missing receipts.jsonl: {e}")
                });
            }
        };
        let tail_verdict = validate_tail(&receipt_bytes, &|line| {
            serde_json::from_slice::<ReceiptLine>(line).is_ok()
        });
        let receipt_count = match tail_verdict {
            TailVerdict::Clean { lines } => lines,
            TailVerdict::TornTail {
                valid_lines,
                dropped_tail_bytes,
                ..
            } => {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "reason": "torn receipt tail detected by lowland::validate_tail",
                    "valid_lines": valid_lines,
                    "dropped_tail_bytes": dropped_tail_bytes,
                });
            }
            TailVerdict::Corrupt { line, byte_offset } => {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "reason": "corrupt receipt line detected by lowland::validate_tail",
                    "line": line,
                    "byte_offset": byte_offset,
                });
            }
        };
        if !receipt_bytes.is_empty() && !receipt_bytes.ends_with(b"\n") {
            return json!({
                "verdict": TernaryVerdict::Disproven,
                "reason": "unterminated final line in receipts.jsonl"
            });
        }
        if receipt_count as u64 != pin.total_boxes {
            return json!({
                "verdict": TernaryVerdict::Disproven,
                "truncation_detected": true,
                "reason": format!(
                    "receipts.jsonl count ({receipt_count}) != pinned anchor ({})",
                    pin.total_boxes
                )
            });
        }

        let mut receipt_map: BTreeMap<String, ReceiptLine> = BTreeMap::new();
        let mut receipt_heads: BTreeMap<String, (u64, String)> = BTreeMap::new();
        for raw_line in receipt_bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let rl: ReceiptLine = match serde_json::from_slice(raw_line) {
                Ok(v) => v,
                Err(e) => {
                    return json!({ "verdict": TernaryVerdict::Disproven, "reason": e.to_string() });
                }
            };
            let entry = receipt_heads
                .entry(rl.device_id.clone())
                .or_insert((0, String::new()));
            if rl.local_seq > entry.0 {
                *entry = (rl.local_seq, rl.box_digest.clone());
            }
            if receipt_map.insert(rl.evidence_id.clone(), rl).is_some() {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "reason": "duplicate evidence_id in receipts.jsonl"
                });
            }
        }

        // 3. Verify all SQLite envelopes, E2EE CAS payloads, Ed25519 signatures, hash chains, AND receipt bijection (`DS-03`).
        let envelopes = match self.db.list_all_envelopes() {
            Ok(v) => v,
            Err(e) => {
                return json!({ "verdict": TernaryVerdict::Disproven, "error": e.to_string() });
            }
        };
        if envelopes.len() as u64 != pin.total_boxes {
            return json!({
                "verdict": TernaryVerdict::Disproven,
                "truncation_detected": true,
                "reason": format!(
                    "SQLite event_log count ({}) != pinned anchor ({})",
                    envelopes.len(),
                    pin.total_boxes
                )
            });
        }

        let mut prev_by_dev: BTreeMap<String, (u64, String)> = BTreeMap::new();
        for b in &envelopes {
            let ev_id_str = b.header.id.to_string();
            let dev = b.header.id.device_id.as_str().to_string();
            let hex_dig = b.box_digest.to_hex();
            // Bijection check against `receipts.jsonl` (`DS-03`!):
            let expected_rl = ReceiptLine {
                evidence_id: ev_id_str.clone(),
                device_id: dev.clone(),
                local_seq: b.header.id.local_seq,
                box_digest: hex_dig.clone(),
            };
            if receipt_map.get(&ev_id_str) != Some(&expected_rl) {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "failed_id": ev_id_str,
                    "reason": "receipts.jsonl content mismatch against verified envelope"
                });
            }

            let (exp_seq, exp_prev) = match prev_by_dev.get(&dev) {
                Some((s, d)) => (
                    s + 1,
                    Some(ContentDigest::from_hex(d).expect("valid hex digest")),
                ),
                None => (1, None),
            };
            if b.header.id.local_seq != exp_seq || b.header.prev_box_digest != exp_prev {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "failed_id": ev_id_str,
                    "reason": "chain discontinuity"
                });
            }
            let raw = match self.cas.get(&b.header.payload_digest) {
                Ok(r) => r,
                Err(e) => {
                    return json!({
                        "verdict": TernaryVerdict::Disproven,
                        "failed_id": ev_id_str,
                        "reason": e.to_string()
                    });
                }
            };
            if let Err(e) = b.verify(&self.registry, Some(&raw)) {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "failed_id": ev_id_str,
                    "reason": e.to_string()
                });
            }
            prev_by_dev.insert(dev, (b.header.id.local_seq, hex_dig));
        }

        if prev_by_dev != pin.heads {
            return json!({
                "verdict": TernaryVerdict::Disproven,
                "truncation_detected": true,
                "reason": "per-device head digest mismatch against ledger_anchor"
            });
        }

        // 4. Non-tautological `lowland::validate_claim` (`DS-10`!): compare the receipt-derived
        //    anchor MAC (`embedded_anchor`) against SQLite's pinned `ledger_anchor` (`pinned_anchor`)!
        let receipt_anchor_hex =
            compute_anchor_mac(self.db.anchor_key(), receipt_count as u64, &receipt_heads).to_hex();
        let embedded_bytes = receipt_anchor_hex.as_bytes();
        let pinned_bytes = pin.anchor_mac_hex.as_bytes();
        let ev_items: Vec<LowlandEvidence<'_>> = envelopes
            .iter()
            .map(|b| LowlandEvidence {
                payload: b.box_digest.as_bytes(),
                signature: b.signature_hex.as_deref().unwrap_or("").as_bytes(),
            })
            .collect();
        let claim_report = validate_claim(
            &ClaimArtifact {
                claim: Some("node_ledger_integrity"),
                embedded_anchor: Some(embedded_bytes),
                evidence: &ev_items,
            },
            pinned_bytes,
            &|ev, anchor| !ev.signature.is_empty() && anchor == pinned_bytes,
        );
        if !claim_report.anchor_matches_pin {
            return json!({
                "verdict": TernaryVerdict::Disproven,
                "reason": "receipt-log anchor diverged from SQLite ledger_anchor",
                "lowland_reasons": format!("{:?}", claim_report.reasons),
            });
        }
        if !claim_report.proven {
            return json!({
                "verdict": TernaryVerdict::Unknown,
                "verified_boxes": 0,
                "lowland_reasons": format!("{:?}", claim_report.reasons),
            });
        }

        json!({
            "verdict": TernaryVerdict::Proven,
            "verified_boxes": envelopes.len(),
            "pinned_anchor_mac": pin.anchor_mac_hex,
        })
    }

    /// Build the provenance-backed entity co-occurrence graph from encrypted `SqliteStore`
    /// and analyze it through `graphapp::AdaptiveGraphRuntime` (optionally sealing the result).
    fn analyze_entity_graph(&mut self, seal_report: bool) -> Result<Value, String> {
        let (labels, edges) = self
            .db
            .build_entity_cooccurrence_graph()
            .map_err(|e| e.to_string())?;
        let n = labels.len() as u32;
        if n == 0 {
            return Ok(json!({
                "verdict": TernaryVerdict::Unknown,
                "nodes": 0,
                "edges": 0,
                "reason": "no extracted entities in store yet"
            }));
        }
        let mut rt = AdaptiveGraphRuntime::new(n, &edges, 0.85, ResourcePolicy::default())
            .map_err(|e| format!("AdaptiveGraphRuntime error: {e:?}"))?;
        let global = rt
            .apply_mutations_and_rank(&[], 0.85, 1e-10, 80, 10)
            .map_err(|e| format!("global rank error: {e:?}"))?;
        let top_seed = global.top_ranked.first().map(|&(u, _)| u).unwrap_or(0);
        let local = rt
            .query_local_ppr(&[top_seed], 0.15, 0.05, 50_000, true)
            .map_err(|e| format!("local PPR error: {e:?}"))?;
        let state_words: Vec<u64> = global
            .top_ranked
            .iter()
            .map(|&(u, r)| (u as u64) ^ r.to_bits())
            .collect();
        let (state_root, commit_mode) = rt
            .commit_state_words(&state_words, &[0])
            .map_err(|e| format!("commit error: {e:?}"))?;

        let top_entities: Vec<Value> = global
            .top_ranked
            .iter()
            .map(|&(u, score)| json!({"entity": labels[u as usize], "pagerank": score}))
            .collect();
        let cluster_entities: Vec<&str> = local
            .sweep_cluster
            .iter()
            .filter_map(|&u| labels.get(u as usize).map(String::as_str))
            .collect();

        let mut out = json!({
            "verdict": TernaryVerdict::Proven,
            "nodes": n,
            "edges": edges.len(),
            "global_solver": format!("{:?}", global.solver),
            "local_solver": format!("{:?}", local.solver),
            "top_entities": top_entities,
            "focal_cluster": cluster_entities,
            "certified_l1_bound": local.certificate.map(|c| c.guaranteed_l1_bound),
            "state_commitment_hex": hex::encode(state_root),
            "commitment_mode": commit_mode,
        });

        if seal_report {
            let summary = serde_json::to_string(&out).map_err(|e| e.to_string())?;
            let receipt = self.ingest_text(&summary, true, "graphapp-runtime", "127.0.0.1")?;
            out["sealed_evidence_id"] = receipt["evidence_id"].clone();
        }
        Ok(out)
    }
}

fn build_fleet_preset(name: &str) -> Result<FleetSpec, String> {
    match name {
        "just-works" => Ok(preset_just_works()),
        "tri-spine" => {
            let cf = recommend_node_profile(
                &NodeHardware {
                    name: "cf-edge".into(),
                    kind: NodeKind::CloudflareWorkersPaid,
                    ram_mb: 128,
                    disk_gb: 10,
                    has_gpu: false,
                    always_online: true,
                    trusted_host: true,
                },
                true,
            );
            let mut vm = recommend_node_profile(
                &NodeHardware {
                    name: "agent-vm".into(),
                    kind: NodeKind::ConstrainedVm,
                    ram_mb: 2048,
                    disk_gb: 160,
                    has_gpu: false,
                    always_online: true,
                    trusted_host: false,
                },
                true,
            );
            vm.ontology = OntologyPreset::Go50 {
                d25: RingExtensionSource::NvidiaAutoOntology(NvidiaAutoOntologyConfig {
                    catalog_name: "domain-ops".into(),
                    certified_only: true,
                    imported_terms: vec!["DISPATCH".into(), "INCIDENT".into()],
                }),
                c25: RingExtensionSource::None,
            };
            let android = recommend_node_profile(
                &NodeHardware {
                    name: "android-field".into(),
                    kind: NodeKind::AndroidDevice,
                    ram_mb: 8192,
                    disk_gb: 128,
                    has_gpu: false,
                    always_online: false,
                    trusted_host: true,
                },
                true,
            );
            Ok(FleetSpec {
                fleet_name: "tri-spine".into(),
                nodes: vec![cf, vm, android],
            })
        }
        other => Err(format!(
            "unknown preset `{other}`; supported: `just-works`, `tri-spine`"
        )),
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: u64) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader.take(max_bytes + 1).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() as u64 > max_bytes && *buf.last().unwrap_or(&0) != b'\n' {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "MCP JSON-RPC line exceeded MAX_MCP_LINE_BYTES",
        ));
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn run_mcp_stdio(data_dir: &Path) -> Result<(), String> {
    let mut node = LocalNode::open(data_dir)?;
    let mut policy = DefaultDenyPolicy::deny_all("mcp-stdio-client", PrincipalKind::DelegatedAgent);
    policy.allowlisted_tools = BTreeSet::from([
        AllowlistedMcpTool::DropEvidence,
        AllowlistedMcpTool::SearchPartition,
        AllowlistedMcpTool::VerifyReceipt,
        AllowlistedMcpTool::DocsLookup,
        AllowlistedMcpTool::GraphAnalyze,
    ]);
    policy.validate().map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut locked = stdin.lock();
    let mut stdout = io::stdout();
    while let Some(line) = read_bounded_line(&mut locked, MAX_MCP_LINE_BYTES).map_err(|e| e.to_string())? {
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                writeln!(
                    stdout,
                    "{}",
                    json!({"jsonrpc":"2.0","error":{"code":-32700,"message":e.to_string()}})
                )
                .ok();
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let resp = match method {
            "tools/list" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "tools": [
                    {"name": "luci_drop_evidence", "description": "Seal text as DelegatedAgent"},
                    {"name": "luci_search", "description": "Blind-indexed encrypted search"},
                    {"name": "luci_verify_receipt", "description": "Audit hash chain, CAS, Lowland tail & anchor"},
                    {"name": "luci_graph_analyze", "description": "Analyze entity graph via GraphApp runtime"},
                    {"name": "docs_lookup", "description": "Machine-recall llms.txt index"}
                ]}
            }),
            "tools/call" => {
                let name = req.pointer("/params/name").and_then(Value::as_str).unwrap_or("");
                let args = req.pointer("/params/arguments").cloned().unwrap_or(json!({}));
                let result = match name {
                    "luci_drop_evidence" if policy.permits_tool(AllowlistedMcpTool::DropEvidence) => {
                        let text = args.get("content").and_then(Value::as_str).unwrap_or("");
                        node.ingest_text(text, true, "mcp-stdio", "127.0.0.1")
                    }
                    "luci_search" if policy.permits_tool(AllowlistedMcpTool::SearchPartition) => {
                        let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                        node.db
                            .search_fts(q, 10)
                            .map(|r| json!({"hits": r}))
                            .map_err(|e| e.to_string())
                    }
                    "luci_verify_receipt" if policy.permits_tool(AllowlistedMcpTool::VerifyReceipt) => {
                        Ok(node.verify_all())
                    }
                    "luci_graph_analyze" if policy.permits_tool(AllowlistedMcpTool::GraphAnalyze) => {
                        let seal = args.get("seal").and_then(Value::as_bool).unwrap_or(false);
                        node.analyze_entity_graph(seal)
                    }
                    "docs_lookup" if policy.permits_tool(AllowlistedMcpTool::DocsLookup) => {
                        let topic = args
                            .get("topic")
                            .and_then(Value::as_str)
                            .unwrap_or("llms.txt");
                        let safe_rel = match topic {
                            "ingest-and-verify" => "docs/machine/ingest-and-verify.md",
                            "ontology-modes" => "docs/machine/ontology-modes.md",
                            "security-policy" => "docs/machine/security-policy.md",
                            _ => "docs/machine/llms.txt",
                        };
                        fs::read_to_string(node.data_dir.join(safe_rel))
                            .map(|text| json!({"topic": safe_rel, "markdown": text}))
                            .map_err(|e| e.to_string())
                    }
                    other => Err(format!("denied by DefaultDenyPolicy: tool `{other}` not allowlisted")),
                };
                match result {
                    Ok(val) => json!({"jsonrpc":"2.0","id":id,"result":val}),
                    Err(e) => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32001,"message":e}}),
                }
            }
            _ => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"method not found"}}),
        };
        writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Clone)]
struct HttpState {
    data_dir: PathBuf,
    api_token_digest: ContentDigest,
    node: Arc<Mutex<LocalNode>>,
}

#[derive(Deserialize)]
struct IngestReq {
    text: String,
}

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
}

async fn require_bearer(
    State(st): State<HttpState>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    let presented = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    let digest = ContentDigest::hash_domain(API_TOKEN_DOMAIN, presented.as_bytes());
    if !digest.ct_eq(&st.api_token_digest) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(next.run(req).await)
}

async fn run_http_server(data_dir: PathBuf, bind: String) -> Result<(), String> {
    let opened = LocalNode::open(&data_dir)?;
    let state = HttpState {
        data_dir: opened.data_dir.clone(),
        api_token_digest: opened.api_token_digest,
        node: Arc::new(Mutex::new(opened)),
    };

    let protected = Router::new()
        .route(
            "/api/v1/evidence",
            post(
                |State(st): State<HttpState>,
                 ConnectInfo(peer): ConnectInfo<SocketAddr>,
                 Json(req): Json<IngestReq>| async move {
                    let ip = peer.ip().to_string();
                    tokio::task::spawn_blocking(move || {
                        let mut guard = st.node.lock().unwrap_or_else(|e| e.into_inner());
                        match guard.ingest_text(&req.text, true, "http", &ip) {
                            Ok(v) => (StatusCode::OK, Json(v)),
                            Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
                        }
                    })
                    .await
                    .unwrap_or_else(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({"error": e.to_string()})),
                        )
                    })
                },
            ),
        )
        .route(
            "/api/v1/search",
            get(
                |State(st): State<HttpState>, Query(q): Query<SearchQuery>| async move {
                    tokio::task::spawn_blocking(move || {
                        let guard = st.node.lock().unwrap_or_else(|e| e.into_inner());
                        match guard.db.search_fts(&q.q, 20) {
                            Ok(hits) => (StatusCode::OK, Json(json!({"hits": hits}))),
                            Err(e) => (
                                StatusCode::BAD_REQUEST,
                                Json(json!({"error": e.to_string()})),
                            ),
                        }
                    })
                    .await
                    .unwrap_or_else(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({"error": e.to_string()})),
                        )
                    })
                },
            ),
        )
        .route(
            "/api/v1/verify",
            get(|State(st): State<HttpState>| async move {
                tokio::task::spawn_blocking(move || {
                    let guard = st.node.lock().unwrap_or_else(|e| e.into_inner());
                    Json(guard.verify_all())
                })
                .await
                .unwrap_or_else(|e| Json(json!({"verdict":"disproven","error":e.to_string()})))
            }),
        )
        .route(
            "/api/v1/graph",
            get(|State(st): State<HttpState>| async move {
                tokio::task::spawn_blocking(move || {
                    let mut guard = st.node.lock().unwrap_or_else(|e| e.into_inner());
                    match guard.analyze_entity_graph(false) {
                        Ok(v) => (StatusCode::OK, Json(v)),
                        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
                    }
                })
                .await
                .unwrap_or_else(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": e.to_string()})),
                    )
                })
            }),
        )
        .route_layer(middleware::from_fn_with_state(state.clone(), require_bearer));

    let app = Router::new()
        .route(
            "/api/v1/health",
            get(|| async { Json(json!({"status":"ok"})) }),
        )
        .merge(protected)
        .route(
            "/docs",
            get(|State(st): State<HttpState>| async move {
                let html = fs::read_to_string(st.data_dir.join("docs/human/manual.html"))
                    .unwrap_or_else(|_| "<h1>Run luci2ota init first</h1>".into());
                Html(html)
            }),
        )
        .route(
            "/llms.txt",
            get(|State(st): State<HttpState>| async move {
                fs::read_to_string(st.data_dir.join("docs/machine/llms.txt"))
                    .unwrap_or_else(|_| "# run luci2ota init first\n".into())
            }),
        )
        .layer(DefaultBodyLimit::max(MAX_INGEST_BYTES + 4096))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .map_err(|e| e.to_string())?;
    println!("luci2ota listening on http://{bind} (REST /api/v1/* · Human /docs · Machine /llms.txt)");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let res: Result<(), String> = match cli.cmd {
        Command::Init {
            data_dir,
            device_id,
        } => LocalNode::init(&data_dir, &device_id).map(|_| {
            println!(
                "{}",
                json!({"status": "initialized", "data_dir": data_dir, "device_id": device_id})
            );
        }),
        Command::Ingest { data_dir, text } => LocalNode::open(&data_dir)
            .and_then(|mut n| n.ingest_text(&text, false, "cli", "127.0.0.1"))
            .map(|v| println!("{v}")),
        Command::Search { data_dir, query } => LocalNode::open(&data_dir)
            .and_then(|n| n.db.search_fts(&query, 20).map_err(|e| e.to_string()))
            .map(|hits| println!("{}", json!({"hits": hits}))),
        Command::Verify { data_dir } => LocalNode::open(&data_dir).map(|n| {
            let report = n.verify_all();
            println!("{report}");
            if report.get("verdict").and_then(Value::as_str) != Some("proven") {
                std::process::exit(1);
            }
        }),
        Command::Graph { data_dir, seal } => LocalNode::open(&data_dir)
            .and_then(|mut n| n.analyze_entity_graph(seal))
            .map(|v| println!("{v}")),
        Command::BabelAudit { seeds } => babel_bridge::run_babel_graphapp_audit(seeds)
            .map(|v| println!("{v}")),
        Command::Forge { preset, out } => build_fleet_preset(&preset)
            .and_then(|fleet| generate_fleet_bundle(&fleet).map_err(|e| e.to_string()))
            .and_then(|bundle| {
                for (rel, content) in &bundle.files {
                    let target = out.join(rel);
                    if let Some(p) = target.parent() {
                        fs::create_dir_all(p).map_err(|e| e.to_string())?;
                    }
                    fs::write(target, content).map_err(|e| e.to_string())?;
                }
                println!(
                    "{}",
                    json!({
                        "fleet": bundle.fleet_name,
                        "bundle_digest": bundle.bundle_digest,
                        "files_written": bundle.files.len(),
                        "out_dir": out,
                    })
                );
                Ok(())
            }),
        Command::McpStdio { data_dir } => run_mcp_stdio(&data_dir),
        Command::Serve { data_dir, bind } => run_http_server(data_dir, bind).await,
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
