//! Deterministic 95/5 Workflow Engine & Pure-Data Persona Profiles.
//!
//! Doctrine: 95% deterministic machinery / <=5% AI proposal points (configurable
//! cap, default 5% or at most 1 proposal step in small workflows with mandatory
//! deterministic verification). Models NEVER execute side-effects directly.

use luci2ota_core::TernaryVerdict;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Step category inside a workflow DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    /// Pure deterministic code / algorithm / DB query.
    DeterministicOp,
    /// Mandatory verification or invariant check emitting `TernaryVerdict`.
    VerificationCheck,
    /// Bounded AI model proposal (read-only suggestion, NEVER direct mutation).
    ModelProposal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowStep {
    pub id: String,
    pub kind: StepKind,
    pub description: String,
}

/// Declarative workflow specification validated against the 95/5 doctrine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowSpec {
    pub id: String,
    pub steps: Vec<WorkflowStep>,
    /// Maximum allowed share of `ModelProposal` steps in basis points (default: 500 = 5.00%).
    pub max_ai_bps: u16,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum WorkflowError {
    #[error("workflow `{0}` has zero steps")]
    EmptyWorkflow(String),
    #[error("workflow `{workflow}` violates 95/5 doctrine: {ai_steps}/{total_steps} ({actual_bps} bps) exceeds cap {max_bps} bps")]
    AiRatioExceeded {
        workflow: String,
        ai_steps: usize,
        total_steps: usize,
        actual_bps: u32,
        max_bps: u16,
    },
    #[error("workflow `{0}` contains a ModelProposal step with no subsequent VerificationCheck")]
    UnverifiedModelProposal(String),
}

impl WorkflowSpec {
    /// Fail-closed validation: enforces 95/5 ratio AND guarantees every
    /// `ModelProposal` step is followed by at least one `VerificationCheck`.
    pub fn validate(&self) -> Result<(), WorkflowError> {
        if self.steps.is_empty() {
            return Err(WorkflowError::EmptyWorkflow(self.id.clone()));
        }

        let total = self.steps.len();
        let ai_steps = self
            .steps
            .iter()
            .filter(|s| s.kind == StepKind::ModelProposal)
            .count();

        let actual_bps = ((ai_steps as u64 * 10_000) / total as u64) as u32;
        if actual_bps > u32::from(self.max_ai_bps) {
            return Err(WorkflowError::AiRatioExceeded {
                workflow: self.id.clone(),
                ai_steps,
                total_steps: total,
                actual_bps,
                max_bps: self.max_ai_bps,
            });
        }

        // Every ModelProposal must be gated by a subsequent VerificationCheck.
        let mut pending_proposal = false;
        for step in &self.steps {
            match step.kind {
                StepKind::ModelProposal => pending_proposal = true,
                StepKind::VerificationCheck => pending_proposal = false,
                StepKind::DeterministicOp => {}
            }
        }
        if pending_proposal {
            return Err(WorkflowError::UnverifiedModelProposal(self.id.clone()));
        }

        Ok(())
    }

    /// Combine step verdicts with Kleene strong ternary conjunction (fail-fast).
    pub fn aggregate_verdicts(verdicts: &[TernaryVerdict]) -> TernaryVerdict {
        if verdicts.is_empty() {
            return TernaryVerdict::Unknown;
        }
        verdicts
            .iter()
            .copied()
            .fold(TernaryVerdict::Proven, TernaryVerdict::and)
    }
}

/// Pure-data Persona Profile (read-only behavioral lens; NEVER bypasses Layer 3 policy).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonaProfile {
    pub id: String,
    pub display_name: String,
    pub domain_lens: String,
    pub tone: String,
    /// Higher values require stricter citation density (0..=100).
    pub skepticism: u8,
    pub allowed_capabilities: Vec<String>,
}
