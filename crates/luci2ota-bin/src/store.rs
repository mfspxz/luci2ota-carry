//! Persistent Local Storage Adapters for `luci2ota-bin`:
//! - `EncryptedFsCas`: sharded local filesystem Cold CAS with XChaCha20-Poly1305 AEAD
//!   (domain-bound AAD = BLAKE3 plaintext digest; verifies integrity on every read).
//! - `SqliteStore`: crash-safe SQLite WAL EventLog + exact UNIQUE entity table + FTS5 search.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use luci2ota_core::{
    CasStore, ContentDigest, DeviceId, EntityKind, EvidenceBox, EvidenceId, EventLog,
    ExtractedEntity, HotIndex, LifecycleState, PortError,
};
use rand::RngCore;
use rusqlite::{params, Connection, OptionalExtension};
use std::fs;
use std::path::{Path, PathBuf};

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
        if path.exists() {
            return Ok(digest);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| PortError::Storage(e.to_string()))?;
        }
        let cipher = XChaCha20Poly1305::new_from_slice(&self.key)
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut nonce_bytes = [0u8; 24];
        rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = XNonce::from_slice(&nonce_bytes);
        let ciphertext = cipher
            .encrypt(
                nonce,
                Payload {
                    msg: bytes,
                    aad: digest.as_bytes(),
                },
            )
            .map_err(|e| PortError::Storage(format!("AEAD encrypt failed: {e}")))?;

        let mut blob = Vec::with_capacity(24 + ciphertext.len());
        blob.extend_from_slice(&nonce_bytes);
        blob.extend_from_slice(&ciphertext);

        let tmp = path.with_extension("tmp");
        fs::write(&tmp, &blob).map_err(|e| PortError::Storage(e.to_string()))?;
        fs::rename(&tmp, &path).map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(digest)
    }

    fn get(&self, digest: &ContentDigest) -> Result<Vec<u8>, PortError> {
        let path = self.blob_path(digest);
        if !path.exists() {
            return Err(PortError::NotFound(*digest));
        }
        let blob = fs::read(&path).map_err(|e| PortError::Storage(e.to_string()))?;
        if blob.len() < 24 {
            return Err(PortError::Storage("truncated encrypted CAS blob".into()));
        }
        let (nonce_bytes, ct) = blob.split_at(24);
        let cipher = XChaCha20Poly1305::new_from_slice(&self.key)
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let plaintext = cipher
            .decrypt(
                XNonce::from_slice(nonce_bytes),
                Payload {
                    msg: ct,
                    aad: digest.as_bytes(),
                },
            )
            .map_err(|_| PortError::Storage(format!("AEAD tamper/auth failure for {digest}")))?;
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

/// Crash-safe SQLite WAL EventLog + Rebuildable HotIndex (exact UNIQUE entities + FTS5).
pub struct SqliteStore {
    conn: Connection,
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PortError> {
        let conn = Connection::open(path).map_err(|e| PortError::Storage(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS event_log (
                 device_id TEXT NOT NULL,
                 local_seq INTEGER NOT NULL,
                 box_digest TEXT NOT NULL,
                 envelope_json TEXT NOT NULL,
                 PRIMARY KEY (device_id, local_seq)
             );
             CREATE TABLE IF NOT EXISTS lifecycles (
                 evidence_id TEXT PRIMARY KEY,
                 state_json TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS entities (
                 kind TEXT NOT NULL,
                 normalized TEXT NOT NULL,
                 evidence_id TEXT NOT NULL,
                 raw_span TEXT NOT NULL,
                 extractor TEXT NOT NULL,
                 PRIMARY KEY (kind, normalized, evidence_id)
             );
             CREATE VIRTUAL TABLE IF NOT EXISTS fts_docs USING fts5(
                 evidence_id UNINDEXED,
                 content
             );",
        )
        .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(Self { conn })
    }

    pub fn index_fts(&self, evidence_id: &EvidenceId, text: &str) -> Result<(), PortError> {
        self.conn
            .execute(
                "INSERT INTO fts_docs (evidence_id, content) VALUES (?1, ?2)",
                params![evidence_id.to_string(), text],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(())
    }

    /// Append the sealed envelope, its lifecycle, FTS row and entities in ONE
    /// `BEGIN IMMEDIATE` transaction: a crash or error leaves either every row or
    /// none, and the head read inside `append` cannot race another writer.
    /// Returns how many entities were new.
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
        let finished = self.conn.execute_batch(finish).map_err(|e| PortError::Storage(e.to_string()));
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
        let id = evidence.header.id.clone();
        self.append(evidence)?;
        self.set_lifecycle(&id, LifecycleState::Unassigned)?;
        self.index_fts(&id, text)?;
        let mut new_entities = 0usize;
        for ent in entities {
            if self.upsert_entity(&id, ent)? {
                new_entities += 1;
            }
        }
        Ok(new_entities)
    }

    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(String, String)>, PortError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT evidence_id, snippet(fts_docs, 1, '[', ']', '…', 16) \
                 FROM fts_docs WHERE fts_docs MATCH ?1 LIMIT ?2",
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![query, limit as i64], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| PortError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn list_all_envelopes(&self) -> Result<Vec<EvidenceBox>, PortError> {
        let mut stmt = self
            .conn
            .prepare("SELECT envelope_json FROM event_log ORDER BY device_id, local_seq ASC")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            let s = row.map_err(|e| PortError::Storage(e.to_string()))?;
            let b: EvidenceBox =
                serde_json::from_str(&s).map_err(|e| PortError::Storage(e.to_string()))?;
            out.push(b);
        }
        Ok(out)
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
            serde_json::to_string(&evidence).map_err(|e| PortError::Storage(e.to_string()))?;
        self.conn
            .execute(
                "INSERT INTO event_log (device_id, local_seq, box_digest, envelope_json) VALUES (?1, ?2, ?3, ?4)",
                params![id.device_id.as_str(), id.local_seq as i64, evidence.box_digest.to_hex(), json],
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
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT envelope_json FROM event_log WHERE device_id = ?1 AND local_seq = ?2",
                params![id.device_id.as_str(), id.local_seq as i64],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        match json {
            Some(s) => Ok(Some(
                serde_json::from_str(&s).map_err(|e| PortError::Storage(e.to_string()))?,
            )),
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
        let json = serde_json::to_string(&state).map_err(|e| PortError::Storage(e.to_string()))?;
        self.conn
            .execute(
                "INSERT INTO lifecycles (evidence_id, state_json) VALUES (?1, ?2)
                 ON CONFLICT(evidence_id) DO UPDATE SET state_json = excluded.state_json",
                params![id.to_string(), json],
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        Ok(())
    }

    fn get_lifecycle(&self, id: &EvidenceId) -> Result<Option<LifecycleState>, PortError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT state_json FROM lifecycles WHERE evidence_id = ?1",
                params![id.to_string()],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| PortError::Storage(e.to_string()))?;
        match json {
            Some(s) => Ok(Some(
                serde_json::from_str(&s).map_err(|e| PortError::Storage(e.to_string()))?,
            )),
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
        let existing: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM entities WHERE kind = ?1 AND normalized = ?2",
                params![kind_str, entity.normalized],
                |r| r.get(0),
            )
            .map_err(|e| PortError::Storage(e.to_string()))?;
        self.conn
            .execute(
                "INSERT OR IGNORE INTO entities (kind, normalized, evidence_id, raw_span, extractor)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    kind_str,
                    entity.normalized,
                    evidence_id.to_string(),
                    entity.raw_span,
                    entity.extractor
                ],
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
        let mut stmt = self
            .conn
            .prepare("SELECT evidence_id FROM entities WHERE kind = ?1 AND normalized = ?2")
            .map_err(|e| PortError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![kind_str, normalized], |r| r.get::<_, String>(0))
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

    /// SEC crash-consistency: a failure after the event-log insert (entities table
    /// missing) must roll back the envelope, lifecycle and FTS rows together.
    #[test]
    fn ingest_atomic_rolls_back_every_row_on_late_failure() {
        let dir = std::env::temp_dir().join(format!("l2o-atomic-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let mut store = SqliteStore::open(&db_path).unwrap();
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
}
