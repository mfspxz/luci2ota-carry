//! Persistent Local Storage Adapters for `luci2ota-bin`:
//! - `EncryptedFsCas`: sharded local filesystem Cold CAS with XChaCha20-Poly1305 AEAD
//!   (domain-bound AAD = BLAKE3 plaintext digest; verifies integrity on every read).
//! - `SqliteStore`: crash-safe SQLite WAL EventLog + Zero-Plaintext Blind-Indexed
//!   Token/Entity Store (`SEC-FTS-PLAINTEXT` remediation: every envelope, lifecycle,
//!   document body, and entity span stored in SQLite is encrypted with XChaCha20-Poly1305
//!   under a domain-separated subkey, while search & entity lookups use keyed BLAKE3
//!   blind-index MACs so zero plaintext leaks into `.db` or `-wal` files on disk).

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use luci2ota_core::{
    CasStore, ContentDigest, DeviceId, EntityKind, EvidenceBox, EvidenceId, EventLog,
    ExtractedEntity, HotIndex, LifecycleState, PortError,
};
use rand::RngCore;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_SEARCH_QUERY_BYTES: usize = 512;
pub const MAX_SEARCH_TERMS: usize = 16;

fn seal_aead(key: &[u8; 32], aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, PortError> {
    let cipher = XChaCha20Poly1305::new_from_slice(key)
        .map_err(|e| PortError::Storage(e.to_string()))?;
    let mut nonce_bytes = [0u8; 24];
    rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);
    let ct = cipher
        .encrypt(
            XNonce::from_slice(&nonce_bytes),
            Payload { msg: plaintext, aad },
        )
        .map_err(|e| PortError::Storage(format!("AEAD encrypt failed: {e}")))?;
    let mut out = Vec::with_capacity(24 + ct.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ct);
    Ok(out)
}

fn open_aead(key: &[u8; 32], aad: &[u8], blob: &[u8]) -> Result<Vec<u8>, PortError> {
    if blob.len() < 24 {
        return Err(PortError::Storage("truncated AEAD blob".into()));
    }
    let (nonce_bytes, ct) = blob.split_at(24);
    let cipher = XChaCha20Poly1305::new_from_slice(key)
        .map_err(|e| PortError::Storage(e.to_string()))?;
    cipher
        .decrypt(XNonce::from_slice(nonce_bytes), Payload { msg: ct, aad })
        .map_err(|_| PortError::Storage("AEAD tamper/authentication failure".into()))
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            set.insert(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        set.insert(cur);
    }
    set.into_iter().collect()
}

/// Sharded local-FS Content-Addressed Store encrypted at rest with XChaCha20-Poly1305.
pub struct EncryptedFsCas {
    root: PathBuf,
    key: [u8; 32],
}

impl EncryptedFsCas {
    pub fn open(root: impl AsRef<Path>, key: [u8; 32]) -> Result<Self, PortError> {
        fs::create_dir_all(root.as_ref()).map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(Self {
            root: root.as_ref().to_path_buf(),
            key,
        })
    }

    fn blob_path(&self, digest: &ContentDigest) -> PathBuf {
        let h = digest.to_hex();
        self.root.join(&h[..2]).join(&h[2..4]).join(h)
    }
}

impl CasStore for EncryptedFsCas {
    fn put(&mut self, bytes: &[u8]) -> Result<ContentDigest, PortError> {
        let digest = ContentDigest::hash_bytes(bytes);
        let path = self.blob_path(&digest);
        if let Ok(meta) = fs::metadata(&path) {
            if meta.len() >= 40 {
                return Ok(digest);
            }
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| PortError::Storage(e.to_string()))?;
        }
        let blob = seal_aead(&self.key, digest.as_bytes(), bytes)?;
        let mut r_tag = [0u8; 8];
        rand::rngs::OsRng.fill_bytes(&mut r_tag);
        let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), u64::from_le_bytes(r_tag)));
        {
            use std::io::Write;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp).map_err(|e| PortError::Storage(e.to_string()))?;
            f.write_all(&blob).map_err(|e| PortError::Storage(e.to_string()))?;
            f.sync_all().map_err(|e| PortError::Storage(e.to_string()))?;
        }
        fs::rename(&tmp, &path).map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(digest)
    }

    fn get(&self, digest: &ContentDigest) -> Result<Vec<u8>, PortError> {
        let path = self.blob_path(digest);
        if !path.exists() {
            return Err(PortError::NotFound(*digest));
        }
        let blob = fs::read(&path).map_err(|e| PortError::Storage(e.to_string()))?;
        let plaintext = open_aead(&self.key, digest.as_bytes(), &blob)?;
        let actual = ContentDigest::hash_bytes(&plaintext);
        if &actual != digest {
            return Err(PortError::Storage(format!(
                "CAS digest mismatch: expected {digest}, computed {actual}"
            )));
        }
        Ok(plaintext)
    }

    fn contains(&self, digest: &ContentDigest) -> Result<bool, PortError> {
        Ok(self.blob_path(digest).exists())
    }
}

#[derive(Serialize, Deserialize)]
struct SealedEntityRecord {
    kind: EntityKind,
    normalized: String,
    raw_span: String,
    extractor: String,
}

/// Crash-safe SQLite WAL EventLog + Zero-Plaintext Blind-Indexed HotIndex.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredAnchor {
    pub total_boxes: u64,
    pub heads: BTreeMap<String, (u64, String)>,
    pub anchor_mac_hex: String,
}

pub fn compute_anchor_mac(
    anchor_key: &[u8; 32],
    total_boxes: u64,
    heads: &BTreeMap<String, (u64, String)>,
) -> ContentDigest {
    let mut canonical = Vec::new();
    canonical.extend_from_slice(&total_boxes.to_le_bytes());
    for (dev, (seq, dig)) in heads {
        canonical.extend_from_slice(&(dev.len() as u32).to_le_bytes());
        canonical.extend_from_slice(dev.as_bytes());
        canonical.extend_from_slice(&seq.to_le_bytes());
        canonical.extend_from_slice(dig.as_bytes());
    }
    ContentDigest::keyed_mac(anchor_key, "luci2ota.ledger-anchor.v1", &[&canonical])
}

pub struct SqliteStore {
    conn: Connection,
    aead_key: [u8; 32],
    blind_key: [u8; 32],
    anchor_key: [u8; 32],
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>, master_key: [u8; 32]) -> Result<Self, PortError> {
        let conn = Connection::open(path).map_err(|e| PortError::Storage(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS event_log (
                 device_id TEXT NOT NULL,
                 local_seq INTEGER NOT NULL,
                 box_digest TEXT NOT NULL,
                 envelope_ct BLOB NOT NULL,
                 PRIMARY KEY (device_id, local_seq)
             );
             CREATE TABLE IF NOT EXISTS lifecycles (
                 evidence_id TEXT PRIMARY KEY,
                 state_ct BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS doc_blobs (
                 evidence_id TEXT PRIMARY KEY,
                 doc_ct BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS token_index (
                 token_mac TEXT NOT NULL,
                 evidence_id TEXT NOT NULL,
                 PRIMARY KEY (token_mac, evidence_id)
             );
             CREATE TABLE IF NOT EXISTS entities (
                 entity_mac TEXT NOT NULL,
                 evidence_id TEXT NOT NULL,
                 entity_ct BLOB NOT NULL,
                 PRIMARY KEY (entity_mac, evidence_id)
             );
             CREATE TABLE IF NOT EXISTS ledger_anchor (
                 id INTEGER PRIMARY KEY CHECK (id = 1),
                 total_boxes INTEGER NOT NULL,
                 heads_json TEXT NOT NULL,
                 anchor_mac TEXT NOT NULL
             );",
        )
        .map_err(|e| PortError::Storage(e.to_string()))?;
        let aead_key = blake3::derive_key("luci2ota.sqlite-aead.v1", &master_key);
        let blind_key = blake3::derive_key("luci2ota.blind-token.v1", &master_key);
        let anchor_key = blake3::derive_key("luci2ota.anchor-mac-key.v1", &master_key);
        let empty_heads: BTreeMap<String, (u64, String)> = BTreeMap::new();
        let genesis_mac = compute_anchor_mac(&anchor_key, 0, &empty_heads).to_hex();
        conn.execute(
            "INSERT OR IGNORE INTO ledger_anchor (id, total_boxes, heads_json, anchor_mac) VALUES (1, 0, '{}', ?1)",
            params![genesis_mac],
        )
        .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(Self {
            conn,
            aead_key,
            blind_key,
            anchor_key,
        })
    }

    fn token_mac(&self, term: &str) -> String {
        ContentDigest::keyed_mac(&self.blind_key, "luci2ota.fts-token.v1", &[term.as_bytes()])
            .to_hex()
    }

    fn entity_mac(&self, kind_json: &str, normalized: &str) -> String {
        ContentDigest::keyed_mac(
            &self.blind_key,
            "luci2ota.entity-key.v1",
            &[kind_json.as_bytes(), normalized.as_bytes()],
        )
        .to_hex()
    }

    /// Encrypt document body and index its keyed blind token MACs (zero plaintext stored).
    pub fn anchor_key(&self) -> &[u8; 32] {
        &self.anchor_key
    }

    pub fn read_verified_anchor(&self) -> Result<StoredAnchor, PortError> {
        let row: Option<(i64, String, String)> = self
            .conn
            .query_row(
                "SELECT total_boxes, heads_json, anchor_mac FROM ledger_anchor WHERE id = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let (tb, hj, mac_hex) = row.ok_or_else(|| PortError::Storage("missing ledger_anchor row (anchor wiped)".into()))?;
        if tb < 0 {
            return Err(PortError::Storage("negative total_boxes in ledger_anchor".into()));
        }
        let heads: BTreeMap<String, (u64, String)> =
            serde_json::from_str(&hj).map_err(|e| PortError::Storage(e.to_string()))?;
        let claimed = ContentDigest::from_hex(&mac_hex).map_err(|_| PortError::Storage("corrupt anchor_mac".into()))?;
        let expected = compute_anchor_mac(&self.anchor_key, tb as u64, &heads);
        if !claimed.ct_eq(&expected) {
            return Err(PortError::Storage("ledger_anchor MAC verification failed (tampered anchor)".into()));
        }
        Ok(StoredAnchor {
            total_boxes: tb as u64,
            heads,
            anchor_mac_hex: mac_hex,
        })
    }

    pub fn index_fts(&self, evidence_id: &EvidenceId, text: &str) -> Result<(), PortError> {
        let ev_str = evidence_id.to_string();
        let doc_ct = seal_aead(&self.aead_key, ev_str.as_bytes(), text.as_bytes())?;
        self.conn
            .execute("DELETE FROM token_index WHERE evidence_id = ?1", params![ev_str])
            .map_err(|e| PortError::Storage(e.to_string()))?;
        self.conn
            .execute(
                "INSERT OR REPLACE INTO doc_blobs (evidence_id, doc_ct) VALUES (?1, ?2)",
                params![ev_str, doc_ct],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        for term in tokenize_terms(text) {
            let tmac = self.token_mac(&term);
            self.conn
                .execute(
                    "INSERT OR IGNORE INTO token_index (token_mac, evidence_id) VALUES (?1, ?2)",
                    params![tmac, ev_str],
                )
                .map_err(|e| PortError::Storage(e.to_string()))?;
        }
        Ok(())
    }

    /// Append sealed envelope, lifecycle, encrypted doc body, blind tokens, and encrypted
    /// entities in ONE `BEGIN IMMEDIATE` SQLite transaction.
    pub fn ingest_atomic(
        &mut self,
        evidence: EvidenceBox,
        text: &str,
        entities: &[ExtractedEntity],
    ) -> Result<usize, PortError> {
        self.conn
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let result = self.ingest_rows(evidence, text, entities);
        let finish = if result.is_ok() { "COMMIT" } else { "ROLLBACK" };
        let finished = self
            .conn
            .execute_batch(finish)
            .map_err(|e| PortError::Storage(e.to_string()));
        let new_entities = result?;
        finished?;
        Ok(new_entities)
    }

    fn ingest_rows(
        &mut self,
        evidence: EvidenceBox,
        text: &str,
        entities: &[ExtractedEntity],
    ) -> Result<usize, PortError> {
        let mut pin = self.read_verified_anchor()?;
        let id = evidence.header.id.clone();
        let dev_str = id.device_id.as_str().to_string();
        let seq = id.local_seq;
        let dig_hex = evidence.box_digest.to_hex();
        self.append(evidence)?;
        self.set_lifecycle(&id, LifecycleState::Unassigned)?;
        self.index_fts(&id, text)?;
        let mut new_entities = 0usize;
        for ent in entities {
            if self.upsert_entity(&id, ent)? {
                new_entities += 1;
            }
        }
        pin.total_boxes = pin.total_boxes.saturating_add(1);
        pin.heads.insert(dev_str, (seq, dig_hex));
        let new_mac = compute_anchor_mac(&self.anchor_key, pin.total_boxes, &pin.heads).to_hex();
        let hj = serde_json::to_string(&pin.heads).map_err(|e| PortError::Storage(e.to_string()))?;
        self.conn
            .execute(
                "UPDATE ledger_anchor SET total_boxes = ?1, heads_json = ?2, anchor_mac = ?3 WHERE id = 1",
                params![pin.total_boxes as i64, hj, new_mac],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(new_entities)
    }

    /// Search over the keyed blind token index and decrypt matching snippets in memory.
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(String, String)>, PortError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if query.len() > MAX_SEARCH_QUERY_BYTES {
            return Err(PortError::Storage("search query exceeds 512-byte limit".into()));
        }
        let terms = tokenize_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        if terms.len() > MAX_SEARCH_TERMS {
            return Err(PortError::Storage("search query exceeds 16-term limit".into()));
        }
        let cap = limit.clamp(1, 100);
        let first_mac = self.token_mac(&terms[0]);
        let mut stmt = self
            .conn
            .prepare("SELECT evidence_id FROM token_index WHERE token_mac = ?1 ORDER BY evidence_id ASC")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut candidates: Vec<String> = stmt
            .query_map(params![first_mac], |r| r.get::<_, String>(0))
            .map_err(|e| PortError::Storage(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PortError::Storage(e.to_string()))?;

        for term in &terms[1..] {
            let tmac = self.token_mac(term);
            let mut next_stmt = self
                .conn
                .prepare("SELECT evidence_id FROM token_index WHERE token_mac = ?1")
                .map_err(|e| PortError::Storage(e.to_string()))?;
            let set: BTreeSet<String> = next_stmt
                .query_map(params![tmac], |r| r.get::<_, String>(0))
                .map_err(|e| PortError::Storage(e.to_string()))?
                .collect::<Result<BTreeSet<_>, _>>()
                .map_err(|e| PortError::Storage(e.to_string()))?;
            candidates.retain(|id| set.contains(id));
        }

        let mut out = Vec::new();
        for ev_id in candidates {
            if out.len() >= cap {
                break;
            }
            let ct: Option<Vec<u8>> = self
                .conn
                .query_row(
                    "SELECT doc_ct FROM doc_blobs WHERE evidence_id = ?1",
                    params![ev_id],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|e| PortError::Storage(e.to_string()))?;
            if let Some(blob) = ct {
                let pt = open_aead(&self.aead_key, ev_id.as_bytes(), &blob)?;
                let doc = String::from_utf8(pt).map_err(|e| PortError::Storage(e.to_string()))?;
                // DS-09 post-decryption cryptographic verification: reject unauthenticated token_index row-swaps!
                let doc_terms = tokenize_terms(&doc);
                if terms.iter().all(|t| doc_terms.binary_search(t).is_ok()) {
                    let snippet = render_snippet(&doc, &terms[0]);
                    out.push((ev_id, snippet));
                }
            }
        }
        Ok(out)
    }

    pub fn list_all_envelopes(&self) -> Result<Vec<EvidenceBox>, PortError> {
        let mut stmt = self
            .conn
            .prepare("SELECT device_id, local_seq, envelope_ct FROM event_log ORDER BY device_id, local_seq ASC")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            let (dev, seq, ct) = row.map_err(|e| PortError::Storage(e.to_string()))?;
            let aad = format!("{dev}:{seq}");
            let pt = open_aead(&self.aead_key, aad.as_bytes(), &ct)?;
            let b: EvidenceBox =
                serde_json::from_slice(&pt).map_err(|e| PortError::Storage(e.to_string()))?;
            out.push(b);
        }
        Ok(out)
    }

    /// Build a deterministic entity co-occurrence graph from decrypted entity rows:
    /// two distinct entities receive bidirectional edges whenever they co-occur in the
    /// same `EvidenceBox`, grounding `AdaptiveGraphRuntime` analytics in real node data.
    pub fn build_entity_cooccurrence_graph(&self) -> Result<(Vec<String>, Vec<(u32, u32)>), PortError> {
        let mut stmt = self
            .conn
            .prepare("SELECT entity_mac, evidence_id, entity_ct FROM entities ORDER BY evidence_id, entity_mac ASC")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })
            .map_err(|e| PortError::Storage(e.to_string()))?;

        let mut label_to_id: BTreeMap<String, u32> = BTreeMap::new();
        let mut labels: Vec<String> = Vec::new();
        let mut by_ev: BTreeMap<String, Vec<u32>> = BTreeMap::new();

        for row in rows {
            let (emac, ev_id, ct) = row.map_err(|e| PortError::Storage(e.to_string()))?;
            let aad = format!("{emac}:{ev_id}");
            let pt = open_aead(&self.aead_key, aad.as_bytes(), &ct)?;
            let rec: SealedEntityRecord =
                serde_json::from_slice(&pt).map_err(|e| PortError::Storage(e.to_string()))?;
            let id = match label_to_id.get(&rec.normalized) {
                Some(&existing) => existing,
                None => {
                    let nid = labels.len() as u32;
                    labels.push(rec.normalized.clone());
                    label_to_id.insert(rec.normalized, nid);
                    nid
                }
            };
            by_ev.entry(ev_id).or_default().push(id);
        }

        let mut edges = Vec::new();
        for mut group in by_ev.into_values() {
            group.sort_unstable();
            group.dedup();
            for i in 0..group.len() {
                for j in (i + 1)..group.len() {
                    edges.push((group[i], group[j]));
                    edges.push((group[j], group[i]));
                }
            }
        }
        Ok((labels, edges))
    }
}

/// UTF-8 case-folding safe snippet extractor (`DS-09`): tracks original byte offsets in `doc`
/// per character so multi-byte case-folding expansions (`'İ'` -> `"i\u{307}"`) never mis-slice `doc`.
fn render_snippet(doc: &str, needle: &str) -> String {
    let mut tok_start: Option<usize> = None;
    let mut cur = String::new();
    let mut found_span: Option<(usize, usize)> = None;
    for (byte_idx, ch) in doc.char_indices() {
        if ch.is_alphanumeric() {
            if tok_start.is_none() {
                tok_start = Some(byte_idx);
            }
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if let Some(st) = tok_start.take() {
            if cur == needle || cur.contains(needle) {
                found_span = Some((st, byte_idx));
                break;
            }
            cur.clear();
        }
    }
    if found_span.is_none() {
        if let Some(st) = tok_start {
            if cur == needle || cur.contains(needle) {
                found_span = Some((st, doc.len()));
            }
        }
    }
    if let Some((st, en)) = found_span {
        let start = doc.floor_char_boundary(st.saturating_sub(48));
        let end = doc.ceil_char_boundary((en + 48).min(doc.len()));
        format!("…{}…", &doc[start..end])
    } else {
        doc.chars().take(96).collect()
    }
}

impl EventLog for SqliteStore {
    fn append(&mut self, evidence: EvidenceBox) -> Result<(), PortError> {
        let id = evidence.header.id.clone();
        if self.get(&id)?.is_some() {
            return Err(PortError::SequenceReplay(id));
        }
        let (expected_seq, expected_prev) = match self.head_for_device(&id.device_id)? {
            Some((last_seq, last_digest)) => (last_seq.saturating_add(1), Some(last_digest)),
            None => (1, None),
        };
        if id.local_seq != expected_seq {
            return Err(PortError::NonMonotonicSequence {
                device: id.device_id,
                expected: expected_seq,
                got: id.local_seq,
            });
        }
        if evidence.header.prev_box_digest != expected_prev {
            return Err(PortError::BrokenHashChain {
                id,
                expected: expected_prev,
                got: evidence.header.prev_box_digest,
            });
        }
        let json =
            serde_json::to_vec(&evidence).map_err(|e| PortError::Storage(e.to_string()))?;
        let aad = format!("{}:{}", id.device_id.as_str(), id.local_seq);
        let ct = seal_aead(&self.aead_key, aad.as_bytes(), &json)?;
        self.conn
            .execute(
                "INSERT INTO event_log (device_id, local_seq, box_digest, envelope_ct) VALUES (?1, ?2, ?3, ?4)",
                params![id.device_id.as_str(), id.local_seq as i64, evidence.box_digest.to_hex(), ct],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(())
    }

    fn head_for_device(
        &self,
        device_id: &DeviceId,
    ) -> Result<Option<(u64, ContentDigest)>, PortError> {
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT local_seq, box_digest FROM event_log WHERE device_id = ?1 ORDER BY local_seq DESC LIMIT 1",
                params![device_id.as_str()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        match row {
            Some((seq, hex_str)) => {
                let d = ContentDigest::from_hex(&hex_str)
                    .map_err(|e| PortError::Storage(e.to_string()))?;
                Ok(Some((seq as u64, d)))
            }
            None => Ok(None),
        }
    }

    fn get(&self, id: &EvidenceId) -> Result<Option<EvidenceBox>, PortError> {
        let ct: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT envelope_ct FROM event_log WHERE device_id = ?1 AND local_seq = ?2",
                params![id.device_id.as_str(), id.local_seq as i64],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        match ct {
            Some(blob) => {
                let aad = format!("{}:{}", id.device_id.as_str(), id.local_seq);
                let pt = open_aead(&self.aead_key, aad.as_bytes(), &blob)?;
                Ok(Some(
                    serde_json::from_slice(&pt).map_err(|e| PortError::Storage(e.to_string()))?,
                ))
            }
            None => Ok(None),
        }
    }

    fn count(&self) -> Result<u64, PortError> {
        let c: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM event_log", [], |r| r.get(0))
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(c as u64)
    }
}

impl HotIndex for SqliteStore {
    fn set_lifecycle(&mut self, id: &EvidenceId, state: LifecycleState) -> Result<(), PortError> {
        let ev_str = id.to_string();
        let json = serde_json::to_vec(&state).map_err(|e| PortError::Storage(e.to_string()))?;
        let ct = seal_aead(&self.aead_key, ev_str.as_bytes(), &json)?;
        self.conn
            .execute(
                "INSERT INTO lifecycles (evidence_id, state_ct) VALUES (?1, ?2)
                 ON CONFLICT(evidence_id) DO UPDATE SET state_ct = excluded.state_ct",
                params![ev_str, ct],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(())
    }

    fn get_lifecycle(&self, id: &EvidenceId) -> Result<Option<LifecycleState>, PortError> {
        let ev_str = id.to_string();
        let ct: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT state_ct FROM lifecycles WHERE evidence_id = ?1",
                params![ev_str],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        match ct {
            Some(blob) => {
                let pt = open_aead(&self.aead_key, ev_str.as_bytes(), &blob)?;
                Ok(Some(
                    serde_json::from_slice(&pt).map_err(|e| PortError::Storage(e.to_string()))?,
                ))
            }
            None => Ok(None),
        }
    }

    fn upsert_entity(
        &mut self,
        evidence_id: &EvidenceId,
        entity: &ExtractedEntity,
    ) -> Result<bool, PortError> {
        let kind_str =
            serde_json::to_string(&entity.kind).map_err(|e| PortError::Storage(e.to_string()))?;
        let emac = self.entity_mac(&kind_str, &entity.normalized);
        let existing: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM entities WHERE entity_mac = ?1",
                params![emac],
                |r| r.get(0),
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let ev_str = evidence_id.to_string();
        let rec = SealedEntityRecord {
            kind: entity.kind.clone(),
            normalized: entity.normalized.clone(),
            raw_span: entity.raw_span.clone(),
            extractor: entity.extractor.clone(),
        };
        let pt = serde_json::to_vec(&rec).map_err(|e| PortError::Storage(e.to_string()))?;
        let aad = format!("{emac}:{ev_str}");
        let ct = seal_aead(&self.aead_key, aad.as_bytes(), &pt)?;
        self.conn
            .execute(
                "INSERT OR IGNORE INTO entities (entity_mac, evidence_id, entity_ct) VALUES (?1, ?2, ?3)",
                params![emac, ev_str, ct],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(existing == 0)
    }

    fn find_by_entity(
        &self,
        kind: &EntityKind,
        normalized: &str,
    ) -> Result<Vec<EvidenceId>, PortError> {
        let kind_str =
            serde_json::to_string(kind).map_err(|e| PortError::Storage(e.to_string()))?;
        let emac = self.entity_mac(&kind_str, normalized);
        let mut stmt = self
            .conn
            .prepare("SELECT evidence_id FROM entities WHERE entity_mac = ?1")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![emac], |r| r.get::<_, String>(0))
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            let s = r.map_err(|e| PortError::Storage(e.to_string()))?;
            if let Some((dev, seq)) = s.rsplit_once(':') {
                if let Ok(n) = seq.parse::<u64>() {
                    out.push(EvidenceId::new(DeviceId::new(dev), n));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use luci2ota_core::{
        Direction, EntityKind, EvidenceHeader, HlcTimestamp, MediaKind, OriginMeta, PrincipalKind,
        SpeakerId,
    };

    fn sealed(seq: u64) -> EvidenceBox {
        let key = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let header = EvidenceHeader {
            schema_version: 1,
            id: EvidenceId::new(DeviceId::new("dev"), seq),
            hlc: HlcTimestamp { wall_ms: 1, logical: 0 },
            direction: Direction::Inbound,
            media_kind: MediaKind::sniff(b"hello", None),
            origin: OriginMeta {
                speaker_id: SpeakerId::new("t"),
                source_ip: "127.0.0.1".into(),
                channel: "test".into(),
            },
            claimed_principal: PrincipalKind::Operator,
            payload_digest: ContentDigest::hash_bytes(b"hello"),
            payload_bytes: 5,
            prev_box_digest: None,
            parent_ids: vec![],
            filename: None,
        };
        EvidenceBox::seal(header, Some(&key)).unwrap()
    }

    #[test]
    fn ingest_atomic_rolls_back_every_row_on_late_failure() {
        let dir = std::env::temp_dir().join(format!("l2o-atomic-{}-1", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let mut store = SqliteStore::open(&db_path, [9u8; 32]).unwrap();
        Connection::open(&db_path).unwrap().execute("DROP TABLE entities", []).unwrap();
        let ent = ExtractedEntity {
            kind: EntityKind::Email,
            normalized: "a@b.c".into(),
            raw_span: "a@b.c".into(),
            extractor: "t".into(),
        };
        assert!(store.ingest_atomic(sealed(1), "hello a@b.c", &[ent]).is_err());
        assert_eq!(store.count().unwrap(), 0, "envelope survived a failed ingest");
        assert!(store.search_fts("hello", 5).unwrap().is_empty(), "FTS row survived");
        assert!(store.get_lifecycle(&sealed(1).header.id).unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    /// SEC-FTS-PLAINTEXT: zero bytes of plaintext document or entity spans may appear
    /// anywhere in `.db` or `-wal` files on disk, while search & entity lookup succeed.
    #[test]
    fn zero_plaintext_leaks_into_sqlite_or_wal_files() {
        let dir = std::env::temp_dir().join(format!("l2o-encdb-{}-2", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("luci2ota.db");
        let mut store = SqliteStore::open(&db_path, [42u8; 32]).unwrap();
        let secret_phrase = "ULTRAVIOLET_CANARY_SECRET_88421";
        let secret_email = "canary.secret@polaris.deepmind.internal";
        let doc = format!("confidential note {secret_phrase} contact {secret_email}");
        let ent = ExtractedEntity {
            kind: EntityKind::Email,
            normalized: secret_email.into(),
            raw_span: secret_email.into(),
            extractor: "regex".into(),
        };
        store.ingest_atomic(sealed(1), &doc, &[ent]).unwrap();
        assert_eq!(store.search_fts("ultraviolet canary", 5).unwrap().len(), 1);
        assert_eq!(store.find_by_entity(&EntityKind::Email, secret_email).unwrap().len(), 1);
        drop(store);

        for entry in fs::read_dir(&dir).unwrap() {
            let p = entry.unwrap().path();
            let raw = fs::read(&p).unwrap();
            assert!(
                !raw.windows(secret_phrase.len()).any(|w| w == secret_phrase.as_bytes()),
                "plaintext phrase leaked in {}",
                p.display()
            );
            assert!(
                !raw.windows(secret_email.len()).any(|w| w == secret_email.as_bytes()),
                "plaintext email leaked in {}",
                p.display()
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// DS-09: UTF-8 case-folding expansion (`'İ'`), `limit == 0`, and `token_index` row-swap tamper defense.
    #[test]
    fn ds09_utf8_casefold_snippet_limit_zero_and_token_index_tamper_defense() {
        let dir = std::env::temp_dir().join(format!("l2o-ds09-{}-3", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("luci2ota.db");
        let mut store = SqliteStore::open(&db_path, [55u8; 32]).unwrap();
        let doc = format!("{} targetword", "İ".repeat(80));
        store.ingest_atomic(sealed(1), &doc, &[]).unwrap();

        assert!(store.search_fts("targetword", 0).unwrap().is_empty());
        let hits = store.search_fts("targetword", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].1.contains("targetword"));

        // Tamper `token_index`: insert a forged mapping for "forgedtoken" -> dev:1.
        let forged_mac = store.token_mac("forgedtoken");
        Connection::open(&db_path)
            .unwrap()
            .execute(
                "INSERT INTO token_index (token_mac, evidence_id) VALUES (?1, ?2)",
                params![forged_mac, "dev:1"],
            )
            .unwrap();
        assert!(
            store.search_fts("forgedtoken", 5).unwrap().is_empty(),
            "DS-09 post-decryption verification must reject tampered token_index row"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
