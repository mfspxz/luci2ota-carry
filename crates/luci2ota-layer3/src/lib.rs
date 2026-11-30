//! Layer 3: Default-Deny Capability Policy, Scoped Auth Lease Broker,
//! Ternary Verification Gate, and Adversarial Red-Team Gate.
//!
//! Zero OS syscalls — compiles identically to native Linux/Android and WASM/WASMI.

use luci2ota_core::{ContentDigest, EvidenceId, PrincipalKind, TernaryVerdict};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use thiserror::Error;

/// Fixed allowlisted MCP tool operations exposed to delegated agents and external clients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllowlistedMcpTool {
    DropEvidence,
    SearchPartition,
    LookupEntity,
    WorkflowStatus,
    QueueForOperator,
    VerifyReceipt,
    DocsLookup,
    GraphAnalyze,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PolicyError {
    #[error("forbidden privilege on `{subject}`: {reason}")]
    ForbiddenPrivilege { subject: String, reason: String },
    #[error("lease `{0}` expired or revoked")]
    InvalidLease(String),
    #[error("lease `{lease_id}` does not authorize scope `{scope}`")]
    ScopeDenied { lease_id: String, scope: String },
    #[error("mutation gate denied `{target}`: verdict is {verdict} (PROVEN required)")]
    MutationDenied {
        target: String,
        verdict: TernaryVerdict,
    },
}

/// Zero-trust, deny-by-default capability policy for any principal or runtime module.
///
/// `DefaultDenyPolicy::default()` grants ZERO permissions. Hard security invariants
/// (no operator private key access, no raw credentials, no raw shell, no Cold CAS
/// mutation) fail closed in `validate()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefaultDenyPolicy {
    pub subject: String,
    pub principal: PrincipalKind,
    pub allow_raw_shell: bool,
    pub allow_raw_credentials: bool,
    pub allow_operator_key_access: bool,
    pub allow_cas_mutation: bool,
    pub allow_network_egress: bool,
    pub readable_partitions: BTreeSet<String>,
    pub allowlisted_tools: BTreeSet<AllowlistedMcpTool>,
    /// Deterministic WASMI instruction fuel budget per invocation (0 = execution denied).
    pub wasmi_fuel_limit: u64,
}

impl Default for DefaultDenyPolicy {
    fn default() -> Self {
        Self::deny_all("unassigned-agent", PrincipalKind::DelegatedAgent)
    }
}

impl DefaultDenyPolicy {
    pub fn deny_all(subject: impl Into<String>, principal: PrincipalKind) -> Self {
        Self {
            subject: subject.into(),
            principal,
            allow_raw_shell: false,
            allow_raw_credentials: false,
            allow_operator_key_access: false,
            allow_cas_mutation: false,
            allow_network_egress: false,
            readable_partitions: BTreeSet::new(),
            allowlisted_tools: BTreeSet::new(),
            wasmi_fuel_limit: 0,
        }
    }

    /// Fail-closed policy invariant verification.
    pub fn validate(&self) -> Result<(), PolicyError> {
        if self.allow_cas_mutation {
            return Err(PolicyError::ForbiddenPrivilege {
                subject: self.subject.clone(),
                reason: "Cold CAS is strictly immutable".into(),
            });
        }
        if self.allow_raw_credentials {
            return Err(PolicyError::ForbiddenPrivilege {
                subject: self.subject.clone(),
                reason: "Principals must use scoped CapabilityLease tokens, never raw credentials".into(),
            });
        }
        if self.allow_raw_shell {
            return Err(PolicyError::ForbiddenPrivilege {
                subject: self.subject.clone(),
                reason: "Direct shell access is denied; expose allowlisted MCP tools or fuel-metered WASMI plugins".into(),
            });
        }
        if matches!(
            self.principal,
            PrincipalKind::DelegatedAgent | PrincipalKind::UntrustedOrigin
        ) && self.allow_operator_key_access
        {
            return Err(PolicyError::ForbiddenPrivilege {
                subject: self.subject.clone(),
                reason: "Delegated agents cannot hold Operator signing keys".into(),
            });
        }
        Ok(())
    }

    pub fn permits_tool(&self, tool: AllowlistedMcpTool) -> bool {
        self.allowlisted_tools.contains(&tool)
    }

    pub fn permits_partition(&self, partition: &str) -> bool {
        self.readable_partitions.contains(partition)
    }
}

/// Short-lived, domain-scoped capability lease issued by the Auth Broker.
/// Callers present this lease instead of raw API keys or passwords.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityLease {
    pub lease_id: String,
    pub subject: String,
    pub scope: String,
    pub expires_at_ms: u64,
    pub mac: ContentDigest,
}

/// Deterministic surrogate Auth Broker minting & verifying short-lived capability leases.
#[derive(Debug, Clone)]
pub struct CapabilityLeaseBroker {
    broker_secret: [u8; 32],
    revoked: BTreeSet<String>,
    counter: u64,
}

impl CapabilityLeaseBroker {
    pub fn new(broker_secret: [u8; 32]) -> Self {
        Self {
            broker_secret,
            revoked: BTreeSet::new(),
            counter: 0,
        }
    }

    pub fn issue(
        &mut self,
        subject: impl Into<String>,
        scope: impl Into<String>,
        now_ms: u64,
        ttl_ms: u64,
    ) -> CapabilityLease {
        self.counter = self.counter.saturating_add(1);
        let lease_id = format!("lease-{:08}", self.counter);
        let subject = subject.into();
        let scope = scope.into();
        let expires_at_ms = now_ms.saturating_add(ttl_ms);
        let mac = self.compute_mac(&lease_id, &subject, &scope, expires_at_ms);
        CapabilityLease {
            lease_id,
            subject,
            scope,
            expires_at_ms,
            mac,
        }
    }

    pub fn revoke(&mut self, lease_id: &str) {
        self.revoked.insert(lease_id.to_string());
    }

    pub fn verify(
        &self,
        lease: &CapabilityLease,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<(), PolicyError> {
        if lease.subject.trim().is_empty() || lease.scope.trim().is_empty() || self.revoked.contains(&lease.lease_id) || now_ms >= lease.expires_at_ms {
            return Err(PolicyError::InvalidLease(lease.lease_id.clone()));
        }
        let expected = self.compute_mac(
            &lease.lease_id,
            &lease.subject,
            &lease.scope,
            lease.expires_at_ms,
        );
        if !expected.ct_eq(&lease.mac) {
            return Err(PolicyError::InvalidLease(lease.lease_id.clone()));
        }
        if lease.scope != required_scope {
            return Err(PolicyError::ScopeDenied {
                lease_id: lease.lease_id.clone(),
                scope: required_scope.into(),
            });
        }
        Ok(())
    }

    fn compute_mac(
        &self,
        lease_id: &str,
        subject: &str,
        scope: &str,
        expires_at_ms: u64,
    ) -> ContentDigest {
        let exp = expires_at_ms.to_le_bytes();
        ContentDigest::keyed_mac(
            &self.broker_secret,
            "luci2ota.lease.v2",
            &[lease_id.as_bytes(), subject.as_bytes(), scope.as_bytes(), &exp],
        )
    }
}

/// Independent verification receipt produced by a deterministic check or red-team probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReceipt {
    pub check_name: String,
    pub target: String,
    pub verdict: TernaryVerdict,
    pub evidence_ids: Vec<EvidenceId>,
    pub detail: String,
}

/// Fail-closed Change-Governance / Mutation Gate ("Never merge unverified state transitions").
pub struct MutationGate;

impl MutationGate {
    /// Approve a mutation ONLY when every independent verification & red-team receipt
    /// is `TernaryVerdict::Proven` (and at least one receipt exists).
    pub fn evaluate(target: &str, receipts: &[VerificationReceipt]) -> Result<TernaryVerdict, PolicyError> {
        if target.trim().is_empty() || receipts.is_empty() {
            return Err(PolicyError::MutationDenied {
                target: target.into(),
                verdict: TernaryVerdict::Unknown,
            });
        }
        for r in receipts {
            if r.target != target || r.evidence_ids.is_empty() {
                return Err(PolicyError::MutationDenied {
                    target: target.into(),
                    verdict: TernaryVerdict::Unknown,
                });
            }
        }
        let combined = receipts
            .iter()
            .map(|r| r.verdict)
            .fold(TernaryVerdict::Proven, TernaryVerdict::and);

        if combined.is_proven() {
            Ok(TernaryVerdict::Proven)
        } else {
            Err(PolicyError::MutationDenied {
                target: target.into(),
                verdict: combined,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use luci2ota_core::{DeviceId, EvidenceId};

    #[test]
    fn default_deny_policy_rejects_all_forbidden_privileges() {
        let p = DefaultDenyPolicy::default();
        assert!(p.validate().is_ok());
        assert!(!p.permits_tool(AllowlistedMcpTool::DropEvidence));

        let bad = DefaultDenyPolicy {
            allow_operator_key_access: true,
            ..Default::default()
        };
        assert!(matches!(bad.validate(), Err(PolicyError::ForbiddenPrivilege { .. })));

        let bad2 = DefaultDenyPolicy {
            allow_raw_credentials: true,
            ..Default::default()
        };
        assert!(matches!(bad2.validate(), Err(PolicyError::ForbiddenPrivilege { .. })));

        let bad3 = DefaultDenyPolicy {
            allow_raw_shell: true,
            ..Default::default()
        };
        assert!(matches!(bad3.validate(), Err(PolicyError::ForbiddenPrivilege { .. })));

        let mut bad4 = DefaultDenyPolicy::deny_all("op", PrincipalKind::Operator);
        bad4.allow_cas_mutation = true;
        assert!(matches!(bad4.validate(), Err(PolicyError::ForbiddenPrivilege { .. })));
    }

    #[test]
    fn capability_lease_enforces_scope_expiry_tamper_and_revocation() {
        let mut broker = CapabilityLeaseBroker::new([42u8; 32]);
        let lease = broker.issue("agent-1", "read:matter-19", 1000, 500);
        assert!(broker.verify(&lease, "read:matter-19", 1200).is_ok());
        assert!(matches!(
            broker.verify(&lease, "write:matter-19", 1200),
            Err(PolicyError::ScopeDenied { .. })
        ));
        assert!(matches!(
            broker.verify(&lease, "read:matter-19", 1600),
            Err(PolicyError::InvalidLease(_))
        ));

        let mut forged = lease.clone();
        forged.scope = "write:all".into();
        assert!(matches!(
            broker.verify(&forged, "write:all", 1200),
            Err(PolicyError::InvalidLease(_))
        ));

        broker.revoke(&lease.lease_id);
        assert!(matches!(
            broker.verify(&lease, "read:matter-19", 1200),
            Err(PolicyError::InvalidLease(_))
        ));

        // Regression test (ADV-L3-01): embedded NUL bytes must never allow
        // moving bytes between subject and scope across length-prefixed MAC.
        let nul_legit = broker.issue("agent\0write:all", "x", 1000, 5000);
        let mut nul_forged = nul_legit.clone();
        nul_forged.subject = "agent".into();
        nul_forged.scope = "write:all\0x".into();
        assert!(matches!(
            broker.verify(&nul_forged, "write:all\0x", 1200),
            Err(PolicyError::InvalidLease(_))
        ));
    }

    #[test]
    fn mutation_gate_fails_closed_on_empty_unknown_or_disproven() {
        assert!(matches!(
            MutationGate::evaluate("pr-1", &[]),
            Err(PolicyError::MutationDenied {
                verdict: TernaryVerdict::Unknown,
                ..
            })
        ));
        let ev = EvidenceId::new(DeviceId::new("op"), 1);
        let proven = VerificationReceipt {
            check_name: "unit-tests".into(),
            target: "pr-1".into(),
            verdict: TernaryVerdict::Proven,
            evidence_ids: vec![ev.clone()],
            detail: "17/17 pass".into(),
        };
        let unknown = VerificationReceipt {
            check_name: "redteam".into(),
            target: "pr-1".into(),
            verdict: TernaryVerdict::Unknown,
            evidence_ids: vec![ev],
            detail: "skipped".into(),
        };
        assert_eq!(MutationGate::evaluate("pr-1", std::slice::from_ref(&proven)).unwrap(), TernaryVerdict::Proven);
        // DS-06: cross-target receipt and empty-evidence receipt must fail closed.
        let wrong_target = VerificationReceipt { target: "pr-other".into(), ..proven.clone() };
        assert!(MutationGate::evaluate("pr-1", &[wrong_target]).is_err());
        let empty_ev = VerificationReceipt { evidence_ids: vec![], ..proven.clone() };
        assert!(MutationGate::evaluate("pr-1", &[empty_ev]).is_err());
        // DS-06: even Operator policy forbids allow_raw_shell and allow_raw_credentials.
        let mut op_shell = DefaultDenyPolicy::deny_all("op", PrincipalKind::Operator);
        op_shell.allow_raw_shell = true;
        assert!(op_shell.validate().is_err());
        assert!(matches!(
            MutationGate::evaluate("pr-1", &[proven, unknown]),
            Err(PolicyError::MutationDenied {
                verdict: TernaryVerdict::Unknown,
                ..
            })
        ));
    }
}
