//! Universal Evidence Lifecycle State Machine ("Never Define Done Again").
//!
//! Every sealed `EvidenceBox` has an explicit lifecycle state:
//! - `Unassigned`: freshly captured into CAS + Event Log, awaiting routing.
//! - `WorkflowBuilding`: novel pattern detected; a new workflow is being created.
//! - `InFlight`: assigned to one or more concrete workflows/watchers.
//! - `Done`: all assigned workflows completed cleanly (terminal).
//! - `Superseded`: explicitly replaced by a newer evidence/workflow decision (terminal).
//!
//! Invalid transitions (e.g., jumping straight from `Done` back to `Unassigned`
//! or claiming `Done` with zero completed workflow receipts) are rejected in code.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Strict lifecycle state of an `EvidenceBox`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum LifecycleState {
    Unassigned,
    WorkflowBuilding {
        draft_workflow_id: String,
    },
    InFlight {
        workflow_id: String,
    },
    Done {
        workflow_id: String,
        completion_note: String,
    },
    Superseded {
        by_workflow_id: String,
    },
}

/// Events that advance an `EvidenceBox` through its lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LifecycleEvent {
    StartWorkflowDesign { draft_workflow_id: String },
    AssignWorkflow { workflow_id: String },
    CompleteWorkflow { workflow_id: String, note: String },
    Supersede { by_workflow_id: String },
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum LifecycleError {
    #[error("cannot transition from terminal state `{0:?}`")]
    TerminalState(LifecycleState),
    #[error("cannot complete workflow `{attempted}` while in state `{current:?}`")]
    WorkflowMismatch {
        current: LifecycleState,
        attempted: String,
    },
    #[error("empty workflow identifier is forbidden")]
    EmptyWorkflowId,
}

impl LifecycleState {
    /// Returns true once the item satisfies the universal "done" rule:
    /// either its workflow completed OR a new workflow is actively being built for it.
    pub fn is_accounted_for(&self) -> bool {
        matches!(
            self,
            Self::WorkflowBuilding { .. }
                | Self::InFlight { .. }
                | Self::Done { .. }
                | Self::Superseded { .. }
        )
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Done { .. } | Self::Superseded { .. })
    }

    /// Apply a deterministic state transition.
    pub fn transition(self, event: LifecycleEvent) -> Result<Self, LifecycleError> {
        match (self, event) {
            (s @ (Self::Done { .. } | Self::Superseded { .. }), _) => {
                Err(LifecycleError::TerminalState(s))
            }
            (Self::Unassigned, LifecycleEvent::StartWorkflowDesign { draft_workflow_id }) => {
                if draft_workflow_id.trim().is_empty() {
                    return Err(LifecycleError::EmptyWorkflowId);
                }
                Ok(Self::WorkflowBuilding { draft_workflow_id })
            }
            (
                Self::Unassigned | Self::WorkflowBuilding { .. },
                LifecycleEvent::AssignWorkflow { workflow_id },
            ) => {
                if workflow_id.trim().is_empty() {
                    return Err(LifecycleError::EmptyWorkflowId);
                }
                Ok(Self::InFlight { workflow_id })
            }
            (
                Self::InFlight { workflow_id: active },
                LifecycleEvent::CompleteWorkflow { workflow_id, note },
            ) => {
                if workflow_id != active {
                    return Err(LifecycleError::WorkflowMismatch {
                        current: Self::InFlight {
                            workflow_id: active,
                        },
                        attempted: workflow_id,
                    });
                }
                Ok(Self::Done {
                    workflow_id,
                    completion_note: note,
                })
            }
            (current, LifecycleEvent::CompleteWorkflow { workflow_id, .. }) => {
                Err(LifecycleError::WorkflowMismatch {
                    current,
                    attempted: workflow_id,
                })
            }
            (_, LifecycleEvent::Supersede { by_workflow_id }) => {
                if by_workflow_id.trim().is_empty() {
                    return Err(LifecycleError::EmptyWorkflowId);
                }
                Ok(Self::Superseded { by_workflow_id })
            }
            (current @ Self::WorkflowBuilding { .. }, LifecycleEvent::StartWorkflowDesign { .. })
            | (current @ Self::InFlight { .. }, LifecycleEvent::StartWorkflowDesign { .. })
            | (current @ Self::InFlight { .. }, LifecycleEvent::AssignWorkflow { .. }) => {
                Err(LifecycleError::WorkflowMismatch {
                    current,
                    attempted: "re-entry".into(),
                })
            }
        }
    }
}
