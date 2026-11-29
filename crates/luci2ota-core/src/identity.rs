//! Principal identity & pinned cryptographic trust anchor.
//!
//! SECURITY INVARIANT (closes M1 self-asserted trust):
//! Verification NEVER trusts a public key embedded inside an untrusted envelope.
//! Every `DeviceId` maps to a pinned `VerifyingKey` and `PrincipalKind` inside
//! `KeyRegistry`. An agent running on the same host cannot spoof `HumanDevice`
//! unless it possesses the human device's private signing key.

use crate::clock::DeviceId;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Cryptographically attested actor category for a registered key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrincipalKind {
    /// Physical operator-held key (OS keychain / hardware-backed).
    Operator,
    /// Autonomous or tool-calling delegated agent key (strictly separated from operator keys).
    DelegatedAgent,
    /// Deterministic system service (intake daemon, watcher, scheduler, ETL).
    SystemService,
    /// External webhook, peer, or unauthenticated import (lowest trust tier).
    UntrustedOrigin,
}

/// Speaker identifier (UUID string or opaque principal handle).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpeakerId(pub String);

impl SpeakerId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

/// Origin metadata recorded on every sealed evidence box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OriginMeta {
    pub speaker_id: SpeakerId,
    /// Network address or local transport tag (e.g., `"127.0.0.1"`, `"tailscale:100.64.0.4"`, `"offline"`).
    pub source_ip: String,
    /// Free-form capture channel (e.g., `"chat-ui"`, `"voice-drop"`, `"watcher-email"`).
    pub channel: String,
}

/// Errors produced during trust-anchor lookup or signature verification.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum IdentityError {
    #[error("device `{0}` is not registered in the pinned KeyRegistry")]
    UnknownDevice(DeviceId),
    #[error("device `{0}` key has been revoked")]
    RevokedDevice(DeviceId),
    #[error("missing signature for registered device `{0}`")]
    MissingSignature(DeviceId),
    #[error("malformed signature bytes: {0}")]
    MalformedSignature(String),
    #[error("Ed25519 signature verification failed for device `{0}`")]
    InvalidSignature(DeviceId),
}

#[derive(Debug, Clone)]
struct RegisteredDevice {
    verifying_key: VerifyingKey,
    principal: PrincipalKind,
    revoked: bool,
}

/// Caller-pinned trust store mapping `DeviceId -> (VerifyingKey, PrincipalKind)`.
#[derive(Debug, Default, Clone)]
pub struct KeyRegistry {
    devices: BTreeMap<DeviceId, RegisteredDevice>,
}

impl KeyRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin a device's public key and principal category in the trust store.
    pub fn register(
        &mut self,
        device_id: DeviceId,
        verifying_key: VerifyingKey,
        principal: PrincipalKind,
    ) {
        self.devices.insert(
            device_id,
            RegisteredDevice {
                verifying_key,
                principal,
                revoked: false,
            },
        );
    }

    /// Revoke a previously registered device (e.g., lost or compromised laptop/phone).
    pub fn revoke(&mut self, device_id: &DeviceId) -> bool {
        if let Some(entry) = self.devices.get_mut(device_id) {
            entry.revoked = true;
            true
        } else {
            false
        }
    }

    /// Verify a signature against the pinned key for `device_id` and return its
    /// registry-attested `PrincipalKind`.
    pub fn verify_device(
        &self,
        device_id: &DeviceId,
        message: &[u8],
        signature_hex: Option<&str>,
    ) -> Result<PrincipalKind, IdentityError> {
        let entry = self
            .devices
            .get(device_id)
            .ok_or_else(|| IdentityError::UnknownDevice(device_id.clone()))?;

        if entry.revoked {
            return Err(IdentityError::RevokedDevice(device_id.clone()));
        }

        let sig_hex =
            signature_hex.ok_or_else(|| IdentityError::MissingSignature(device_id.clone()))?;
        let sig_bytes =
            hex::decode(sig_hex).map_err(|e| IdentityError::MalformedSignature(e.to_string()))?;
        let sig = Signature::from_slice(&sig_bytes)
            .map_err(|e| IdentityError::MalformedSignature(e.to_string()))?;

        entry
            .verifying_key
            .verify(message, &sig)
            .map_err(|_| IdentityError::InvalidSignature(device_id.clone()))?;

        Ok(entry.principal)
    }
}
