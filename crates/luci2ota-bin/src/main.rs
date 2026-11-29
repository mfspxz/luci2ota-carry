//! `luci2ota` — Single-Binary Local Node, Allowlisted MCP Server, REST Gateway,
//! Dual-Recall DocForge, and Deterministic Fleet Deployment Generator.

mod store;

use axum::{
    extract::{Query, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{Html, Response},
    routing::{get, post},
    Json, Router,
};
use clap::{Parser, Subcommand};
use ed25519_dalek::SigningKey;
use luci2ota_core::{
    CasStore, ContentDigest, DeviceId, Direction, EntityExtractor, EvidenceBox, EvidenceHeader,
    EvidenceId, EventLog, HlcTimestamp, KeyRegistry, MediaKind,
    OriginMeta, PrincipalKind, SpeakerId, TernaryVerdict,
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
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use store::{EncryptedFsCas, SqliteStore};

#[derive(Parser)]
#[command(name = "luci2ota", version, about = "Deterministic evidence-first core, 4-layer deployment generator, Dual-Recall docs, and allowlisted MCP server")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Initialize a ready-to-use local node (keys mode 0600, E2EE CAS, SQLite WAL/FTS5, Dual-Recall docs).
    Init {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        #[arg(long, default_value = "operator-local")]
        device_id: String,
    },
    /// Seal a text message immutably into E2EE CAS + SQLite WAL + exact entity index.
    Ingest {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        text: String,
    },
    /// Deterministic full-text search over local FTS5 index (zero LLM).
    Search {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
        query: String,
    },
    /// Independently audit every EvidenceBox signature, hash chain, and encrypted CAS blob -> PROVEN / DISPROVEN.
    Verify {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
    },
    /// Deterministically generate a System-Zero deployment bundle (Linux, Android APK, Cloudflare) + Dual-Recall docs.
    Forge {
        #[arg(long, default_value = "just-works")]
        preset: String,
        #[arg(long, default_value = "./luci2ota-deploy-out")]
        out: PathBuf,
    },
    /// Run the allowlisted JSON-RPC 2.0 MCP server over stdin/stdout (DefaultDenyPolicy enforced).
    McpStdio {
        #[arg(long, default_value = "./luci2ota-data")]
        data_dir: PathBuf,
    },
    /// Serve REST API (/api/v1/*), Human Recall docs (/docs), and Machine Recall index (/llms.txt).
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
    /// Bearer secret for the REST API. Absent in key files created before it existed;
    /// `open` then generates one and rewrites the file atomically.
    #[serde(default)]
    api_token_hex: String,
}

const API_TOKEN_DOMAIN: &[u8] = b"luci2ota.api-token.v1";

/// Write the key file atomically with owner-only permissions from creation: the
/// secret is never visible under a permissive mode, even briefly, and a crash
/// leaves either the old file or the complete new one.
fn write_keys_atomic(path: &Path, keys: &NodeKeys) -> Result<(), String> {
    use std::fs::OpenOptions;
    let json = serde_json::to_string_pretty(keys).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    let _ = fs::remove_file(&tmp);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp).map_err(|e| e.to_string())?;
    f.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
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
            rand::rngs::OsRng.fill_bytes(&mut api_token);
            let mut op_seed = [0u8; 32];
            let mut ag_seed = [0u8; 32];
            let mut cas_key = [0u8; 32];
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
        // Generate default "Just Works" Dual-Recall docs into data_dir/docs/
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
        Self::open(data_dir)
    }

    fn open(data_dir: &Path) -> Result<Self, String> {
        let key_raw = fs::read_to_string(data_dir.join("node.keys.json"))
            .map_err(|_| format!("node not initialized at {}; run `luci2ota init` first", data_dir.display()))?;
        let mut keys: NodeKeys = serde_json::from_str(&key_raw).map_err(|e| e.to_string())?;
        if keys.api_token_hex.is_empty() {
            let mut t = [0u8; 32];
            rand::rngs::OsRng.fill_bytes(&mut t);
            keys.api_token_hex = hex::encode(t);
            write_keys_atomic(&data_dir.join("node.keys.json"), &keys)?;
        }
        let api_token_digest = ContentDigest::hash_domain(API_TOKEN_DOMAIN, keys.api_token_hex.as_bytes());
        let op_seed: [u8; 32] = hex::decode(&keys.operator_seed_hex)
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "invalid operator seed len")?;
        let ag_seed: [u8; 32] = hex::decode(&keys.agent_seed_hex)
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "invalid agent seed len")?;
        let cas_key: [u8; 32] = hex::decode(&keys.cas_aead_key_hex)
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "invalid cas key len")?;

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
        let db = SqliteStore::open(data_dir.join("luci2ota.db")).map_err(|e| e.to_string())?;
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

    fn ingest_text(&mut self, text: &str, as_agent: bool, channel: &str) -> Result<Value, String> {
        let bytes = text.as_bytes();
        let payload_digest = self.cas.put(bytes).map_err(|e| e.to_string())?;
        let (dev_id, principal, signing_key) = if as_agent {
            (
                DeviceId::new(format!("{}-mcp-agent", self.device_id)),
                PrincipalKind::DelegatedAgent,
                &self.agent_key,
            )
        } else {
            (self.device_id.clone(), PrincipalKind::Operator, &self.operator_key)
        };

        let (next_seq, prev_digest) = match self.db.head_for_device(&dev_id).map_err(|e| e.to_string())? {
            Some((s, d)) => (s + 1, Some(d)),
            None => (1, None),
        };
        let id = EvidenceId::new(dev_id, next_seq);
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
                source_ip: "127.0.0.1".into(),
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
        let new_entities = self
            .db
            .ingest_atomic(sealed.clone(), text, &extracted)
            .map_err(|e| e.to_string())?;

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
        let envelopes = match self.db.list_all_envelopes() {
            Ok(v) => v,
            Err(e) => {
                return json!({ "verdict": TernaryVerdict::Disproven, "error": e.to_string() });
            }
        };
        if envelopes.is_empty() {
            return json!({ "verdict": TernaryVerdict::Proven, "verified_boxes": 0 });
        }
        let mut prev_by_dev: BTreeMap<DeviceId, (u64, ContentDigest)> = BTreeMap::new();
        for b in &envelopes {
            let dev = &b.header.id.device_id;
            let (exp_seq, exp_prev) = match prev_by_dev.get(dev) {
                Some((s, d)) => (s + 1, Some(*d)),
                None => (1, None),
            };
            if b.header.id.local_seq != exp_seq || b.header.prev_box_digest != exp_prev {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "failed_id": b.header.id.to_string(),
                    "reason": "chain discontinuity"
                });
            }
            let raw = match self.cas.get(&b.header.payload_digest) {
                Ok(r) => r,
                Err(e) => {
                    return json!({
                        "verdict": TernaryVerdict::Disproven,
                        "failed_id": b.header.id.to_string(),
                        "reason": e.to_string()
                    });
                }
            };
            if let Err(e) = b.verify(&self.registry, Some(&raw)) {
                return json!({
                    "verdict": TernaryVerdict::Disproven,
                    "failed_id": b.header.id.to_string(),
                    "reason": e.to_string()
                });
            }
            prev_by_dev.insert(dev.clone(), (b.header.id.local_seq, b.box_digest));
        }
        json!({ "verdict": TernaryVerdict::Proven, "verified_boxes": envelopes.len() })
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
                    endpoint_url: "http://127.0.0.1:8080/mcp".into(),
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

fn run_mcp_stdio(data_dir: &Path) -> Result<(), String> {
    let mut node = LocalNode::open(data_dir)?;
    let mut policy = DefaultDenyPolicy::deny_all("mcp-stdio-client", PrincipalKind::DelegatedAgent);
    policy.allowlisted_tools = BTreeSet::from([
        AllowlistedMcpTool::DropEvidence,
        AllowlistedMcpTool::SearchPartition,
        AllowlistedMcpTool::VerifyReceipt,
        AllowlistedMcpTool::DocsLookup,
    ]);
    policy.validate().map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                writeln!(stdout, "{}", json!({"jsonrpc":"2.0","error":{"code":-32700,"message":e.to_string()}})).ok();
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
                    {"name": "luci_search", "description": "Deterministic FTS search"},
                    {"name": "luci_verify_receipt", "description": "Audit hash chain & CAS"},
                    {"name": "docs_lookup", "description": "Machine-recall llms.txt index"}
                ]}
            }),
            "tools/call" => {
                let name = req.pointer("/params/name").and_then(Value::as_str).unwrap_or("");
                let args = req.pointer("/params/arguments").cloned().unwrap_or(json!({}));
                let result = match name {
                    "luci_drop_evidence" if policy.permits_tool(AllowlistedMcpTool::DropEvidence) => {
                        let text = args.get("content").and_then(Value::as_str).unwrap_or("");
                        node.ingest_text(text, true, "mcp-stdio")
                    }
                    "luci_search" if policy.permits_tool(AllowlistedMcpTool::SearchPartition) => {
                        let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                        node.db.search_fts(q, 10).map(|r| json!({"hits": r})).map_err(|e| e.to_string())
                    }
                    "luci_verify_receipt" if policy.permits_tool(AllowlistedMcpTool::VerifyReceipt) => {
                        Ok(node.verify_all())
                    }
                    "docs_lookup" if policy.permits_tool(AllowlistedMcpTool::DocsLookup) => {
                        let llms = fs::read_to_string(node.data_dir.join("docs/machine/llms.txt"))
                            .unwrap_or_else(|_| "docs not generated".into());
                        Ok(json!({"llms_txt": llms}))
                    }
                    _ => Err(format!("tool `{name}` denied by DefaultDenyPolicy")),
                };
                match result {
                    Ok(v) => json!({"jsonrpc":"2.0","id":id,"result":v}),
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

#[derive(Deserialize)]
struct IngestReq {
    text: String,
}

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
}

/// Reject any request that does not carry `Authorization: Bearer <api token>`.
/// The presented token is hashed and compared in constant time.
async fn require_bearer(
    State(n): State<Arc<Mutex<LocalNode>>>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    let expected = n.lock().unwrap().api_token_digest;
    let presented = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    let digest = ContentDigest::hash_domain(API_TOKEN_DOMAIN, presented.as_bytes());
    if !digest.ct_eq(&expected) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(next.run(req).await)
}

async fn run_http_server(data_dir: PathBuf, bind: String) -> Result<(), String> {
    let node = Arc::new(Mutex::new(LocalNode::open(&data_dir)?));
    // Data routes require the node's bearer token. HTTP callers are never the
    // operator: ingestion is signed by the delegated-agent key.
    let protected = Router::new()
        .route(
            "/api/v1/evidence",
            post(|State(n): State<Arc<Mutex<LocalNode>>>, Json(req): Json<IngestReq>| async move {
                let mut guard = n.lock().unwrap();
                match guard.ingest_text(&req.text, true, "http") {
                    Ok(v) => (StatusCode::OK, Json(v)),
                    Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
                }
            }),
        )
        .route(
            "/api/v1/search",
            get(|State(n): State<Arc<Mutex<LocalNode>>>, Query(q): Query<SearchQuery>| async move {
                let guard = n.lock().unwrap();
                match guard.db.search_fts(&q.q, 20) {
                    Ok(hits) => (StatusCode::OK, Json(json!({"hits": hits}))),
                    Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))),
                }
            }),
        )
        .route(
            "/api/v1/verify",
            get(|State(n): State<Arc<Mutex<LocalNode>>>| async move {
                let guard = n.lock().unwrap();
                Json(guard.verify_all())
            }),
        )
        .route_layer(middleware::from_fn_with_state(node.clone(), require_bearer));
    let app = Router::new()
        .route("/api/v1/health", get(|| async { Json(json!({"status":"ok"})) }))
        .merge(protected)
        .route(
            "/docs",
            get(|State(n): State<Arc<Mutex<LocalNode>>>| async move {
                let dir = n.lock().unwrap().data_dir.clone();
                let html = fs::read_to_string(dir.join("docs/human/manual.html"))
                    .unwrap_or_else(|_| "<h1>Run luci2ota init first</h1>".into());
                Html(html)
            }),
        )
        .route(
            "/llms.txt",
            get(|State(n): State<Arc<Mutex<LocalNode>>>| async move {
                let dir = n.lock().unwrap().data_dir.clone();
                fs::read_to_string(dir.join("docs/machine/llms.txt"))
                    .unwrap_or_else(|_| "# run luci2ota init first\n".into())
            }),
        )
        .with_state(node);

    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .map_err(|e| e.to_string())?;
    println!("luci2ota listening on http://{bind} (REST /api/v1/* · Human /docs · Machine /llms.txt)");
    axum::serve(listener, app).await.map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let res: Result<(), String> = match cli.cmd {
        Command::Init { data_dir, device_id } => LocalNode::init(&data_dir, &device_id).map(|_| {
            println!(
                "{}",
                json!({"status": "initialized", "data_dir": data_dir, "device_id": device_id})
            );
        }),
        Command::Ingest { data_dir, text } => LocalNode::open(&data_dir)
            .and_then(|mut n| n.ingest_text(&text, false, "cli"))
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
