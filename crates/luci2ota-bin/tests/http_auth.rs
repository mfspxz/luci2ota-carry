//! End-to-end: drives the real `luci2ota` binary. Reproduces SEC-HTTP-UNAUTH
//! (baseline 59d2dcb accepted unauthenticated Operator-signed ingestion) and the
//! key-file permission window.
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
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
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
fn http_data_routes_require_bearer_and_never_sign_as_operator() {
    let dir = fresh_dir("http");
    assert!(Command::new(bin())
        .args(["init", "--data-dir", dir.to_str().unwrap(), "--device-id", "t1"])
        .stdout(Stdio::null())
        .status()
        .unwrap()
        .success());

    let keys: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("node.keys.json")).unwrap()).unwrap();
    let token = keys["api_token_hex"].as_str().expect("init must mint an API token").to_string();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.join("node.keys.json")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "key file mode {mode:o}");
    }
    assert!(!dir.join("node.keys.json.tmp").exists());

    let port = 20000 + (std::process::id() % 20000) as u16;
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

    let body = r#"{"text":"contact alice@example.com"}"#;
    assert_eq!(http(&addr, "GET", "/api/v1/health", None, "").0, 200);
    assert_eq!(http(&addr, "POST", "/api/v1/evidence", None, body).0, 401);
    assert_eq!(http(&addr, "POST", "/api/v1/evidence", Some("wrong"), body).0, 401);
    assert_eq!(http(&addr, "GET", "/api/v1/search?q=alice", None, "").0, 401);
    assert_eq!(http(&addr, "GET", "/api/v1/verify", None, "").0, 401);

    let (st, resp) = http(&addr, "POST", "/api/v1/evidence", Some(&token), body);
    assert_eq!(st, 200, "{resp}");
    assert!(
        resp.to_lowercase().contains("delegated"),
        "HTTP ingestion must not be signed as Operator: {resp}"
    );
    assert_eq!(http(&addr, "GET", "/api/v1/search?q=alice", Some(&token), "").0, 200);
    assert!(http(&addr, "GET", "/api/v1/verify", Some(&token), "").1.contains("proven"));
    let _ = std::fs::remove_dir_all(&dir);
}
