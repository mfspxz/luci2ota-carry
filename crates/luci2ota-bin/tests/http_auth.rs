//! End-to-end binary verification suite driving the compiled `luci2ota` executable:
//! 1. `SEC-HTTP-UNAUTH` & `SEC-KEY-PERM-WINDOW` & `SEC-FTS-PLAINTEXT`: bearer auth, 0600 key
//!    permissions, delegated-agent HTTP signing, and zero plaintext leakage anywhere on disk.
//! 2. Operational integration (`INTEG-DISCONNECTED`): `luci2ota graph --seal` builds entity
//!    co-occurrence graph from encrypted SQLite, analyzes via `graphapp::AdaptiveGraphRuntime`,
//!    and seals provenance-backed report into CAS + WAL.
//! 3. `LEDGER-TRUNCATION` & `Lowland` enforcement: SQLite tail-row deletion, torn `receipts.jsonl`
//!    append, empty-ledger `Unknown` verdict, and corrupt hex key rejection all fail closed.
//! 4. `BABEL` adversarial self-audit (`luci2ota babel-audit`) & `ALLOC-UNBOUNDED` payload cap.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_luci2ota")
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn http(addr: &str, method: &str, path: &str, token: Option<&str>, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let auth = token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status = out.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, out)
}

fn fresh_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("l2o-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn http_data_routes_require_bearer_never_sign_as_operator_and_leak_zero_plaintext() {
    let dir = fresh_dir("http");
    assert!(Command::new(bin())
        .args(["init", "--data-dir", dir.to_str().unwrap(), "--device-id", "t1"])
        .stdout(Stdio::null())
        .status()
        .unwrap()
        .success());

    let keys: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("node.keys.json")).unwrap()).unwrap();
    let token = keys["api_token_hex"]
        .as_str()
        .expect("init must mint an API token")
        .to_string();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.join("node.keys.json"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "key file mode {mode:o}");
    }
    assert!(!dir.join("node.keys.json.tmp").exists());

    // Empty freshly-initialized node must NOT claim `proven` (`lowland::validate_claim` EmptyEvidence -> `unknown`).
    let empty_ver = Command::new(bin())
        .args(["verify", "--data-dir", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!empty_ver.status.success(), "empty ledger must not verify as proven");
    assert!(String::from_utf8_lossy(&empty_ver.stdout).contains("unknown"));

    let port = 22000 + (std::process::id() % 20000) as u16;
    let addr = format!("127.0.0.1:{port}");
    let _srv = Server(
        Command::new(bin())
            .args(["serve", "--data-dir", dir.to_str().unwrap(), "--bind", &addr])
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    for _ in 0..100 {
        if TcpStream::connect(&addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let canary = "POLARIS_ZERO_PLAINTEXT_CANARY_7731";
    let body = format!(r#"{{"text":"{canary} alice@example.com bob@example.com"}}"#);
    assert_eq!(http(&addr, "GET", "/api/v1/health", None, "").0, 200);
    assert_eq!(http(&addr, "POST", "/api/v1/evidence", None, &body).0, 401);
    assert_eq!(http(&addr, "POST", "/api/v1/evidence", Some("wrong"), &body).0, 401);
    assert_eq!(http(&addr, "GET", "/api/v1/search?q=alice", None, "").0, 401);
    assert_eq!(http(&addr, "GET", "/api/v1/verify", None, "").0, 401);
    assert_eq!(http(&addr, "GET", "/api/v1/graph", None, "").0, 401);

    let (st, resp) = http(&addr, "POST", "/api/v1/evidence", Some(&token), &body);
    assert_eq!(st, 200, "{resp}");
    assert!(
        resp.to_lowercase().contains("delegated"),
        "HTTP ingestion must not be signed as Operator: {resp}"
    );
    let (st_s, s_resp) = http(&addr, "GET", "/api/v1/search?q=alice", Some(&token), "");
    assert_eq!(st_s, 200);
    assert!(s_resp.contains(canary));

    let (st_g, g_resp) = http(&addr, "GET", "/api/v1/graph", Some(&token), "");
    assert_eq!(st_g, 200, "{g_resp}");
    assert!(g_resp.contains("alice@example.com") && g_resp.contains("DensePullCsr"));

    assert!(http(&addr, "GET", "/api/v1/verify", Some(&token), "").1.contains("proven"));
    drop(_srv);

    // Scan every file in `dir` on disk: ZERO occurrences of `canary` or `alice@example.com`!
    fn check_no_plaintext(p: &std::path::Path, secrets: &[&str]) {
        for entry in std::fs::read_dir(p).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                check_no_plaintext(&path, secrets);
            } else {
                let raw = std::fs::read(&path).unwrap();
                for sec in secrets {
                    assert!(
                        !raw.windows(sec.len()).any(|w| w == sec.as_bytes()),
                        "SEC-FTS-PLAINTEXT leaked `{sec}` in {}",
                        path.display()
                    );
                }
            }
        }
    }
    check_no_plaintext(&dir, &[canary, "alice@example.com", "bob@example.com"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_graph_seal_and_truncation_torn_tail_key_defenses() {
    let dir = fresh_dir("trunc");
    let ds = dir.to_str().unwrap();
    assert!(Command::new(bin()).args(["init", "--data-dir", ds, "--device-id", "op1"]).output().unwrap().status.success());

    for msg in [
        "incident #101 reported by alice@polaris.org and bob@polaris.org",
        "escalation #102 bob@polaris.org synced with carol@polaris.org",
        "closure #103 carol@polaris.org confirmed with alice@polaris.org",
    ] {
        assert!(Command::new(bin()).args(["ingest", "--data-dir", ds, msg]).output().unwrap().status.success());
    }

    // Operational integration: run GraphApp analytics over encrypted store and seal report!
    let gr = Command::new(bin()).args(["graph", "--data-dir", ds, "--seal"]).output().unwrap();
    assert!(gr.status.success(), "{}", String::from_utf8_lossy(&gr.stderr));
    let gr_json: serde_json::Value = serde_json::from_slice(&gr.stdout).unwrap();
    assert_eq!(gr_json["verdict"], "proven");
    assert_eq!(gr_json["nodes"], 3);
    assert!(gr_json["sealed_evidence_id"].as_str().unwrap().contains("op1-mcp-agent:1"));

    // Verify full 4-box ledger passes.
    let v_ok = Command::new(bin()).args(["verify", "--data-dir", ds]).output().unwrap();
    assert!(v_ok.status.success(), "{}", String::from_utf8_lossy(&v_ok.stdout));
    let v_json: serde_json::Value = serde_json::from_slice(&v_ok.stdout).unwrap();
    assert_eq!(v_json["verified_boxes"], 4);

    // Oversized payload (> 64 KiB) rejected by MAX_INGEST_BYTES cap!
    let huge = "x".repeat(70_000);
    let over = Command::new(bin()).args(["ingest", "--data-dir", ds, &huge]).output().unwrap();
    assert!(!over.status.success());

    // Attack 1 (LEDGER-TRUNCATION): delete tail row from SQLite `event_log`.
    let db_bak = std::fs::read(dir.join("luci2ota.db")).unwrap();
    rusqlite::Connection::open(dir.join("luci2ota.db"))
        .unwrap()
        .execute("DELETE FROM event_log WHERE local_seq = 3", [])
        .unwrap();
    let v_trunc = Command::new(bin()).args(["verify", "--data-dir", ds]).output().unwrap();
    assert!(!v_trunc.status.success(), "tail truncation went undetected!");
    assert!(String::from_utf8_lossy(&v_trunc.stdout).contains("truncation_detected"));
    let _ = std::fs::remove_file(dir.join("luci2ota.db-wal"));
    let _ = std::fs::remove_file(dir.join("luci2ota.db-shm"));
    std::fs::write(dir.join("luci2ota.db"), &db_bak).unwrap();

    // Attack 2 (Torn receipt tail): append unterminated fragment -> caught by `lowland::validate_tail`!
    let rec_bak = std::fs::read(dir.join("receipts.jsonl")).unwrap();
    let mut torn = rec_bak.clone();
    torn.extend_from_slice(br#"{"evidence_id":"torn"#);
    std::fs::write(dir.join("receipts.jsonl"), &torn).unwrap();
    let v_torn = Command::new(bin()).args(["verify", "--data-dir", ds]).output().unwrap();
    assert!(!v_torn.status.success());
    assert!(String::from_utf8_lossy(&v_torn.stdout).contains("validate_tail"));
    std::fs::write(dir.join("receipts.jsonl"), &rec_bak).unwrap();

    // Attack 2b (DS-03 forged receipt content with valid JSON & exact line count): rejected by bijection check!
    let forged_rec = String::from_utf8(rec_bak.clone())
        .unwrap()
        .replacen("\"local_seq\":1", "\"local_seq\":99", 1);
    std::fs::write(dir.join("receipts.jsonl"), forged_rec).unwrap();
    let v_forged = Command::new(bin()).args(["verify", "--data-dir", ds]).output().unwrap();
    assert!(!v_forged.status.success(), "DS-03 forged receipt content went undetected!");
    assert!(String::from_utf8_lossy(&v_forged.stdout).contains("mismatch"));
    std::fs::write(dir.join("receipts.jsonl"), &rec_bak).unwrap();

    // Attack 3 (Corrupt non-hex secret): caught at startup by `lowland::decode_key`!
    let keys_raw = std::fs::read_to_string(dir.join("node.keys.json")).unwrap();
    let mut kv: serde_json::Value = serde_json::from_str(&keys_raw).unwrap();
    kv["operator_seed_hex"] = serde_json::Value::String("zz".repeat(32));
    std::fs::write(dir.join("node.keys.json"), serde_json::to_string(&kv).unwrap()).unwrap();
    let v_badkey = Command::new(bin()).args(["verify", "--data-dir", ds]).output().unwrap();
    assert!(!v_badkey.status.success());
    assert!(String::from_utf8_lossy(&v_badkey.stderr).contains("decode_key"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn babel_audit_cli_verifies_graphapp_and_kills_all_mutants() {
    let out = Command::new(bin())
        .args(["babel-audit", "--seeds", "4"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["status"], "proven");
    assert_eq!(v["mutants_killed"], 4);
    assert_eq!(v["shrunk_counterexample_edges"], 2);
    assert!(v["total_metamorphic_checks"].as_u64().unwrap() >= 588);
}
