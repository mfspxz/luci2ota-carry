//! Provenance-Grounded Knowledge Graph & Contradiction Detector.
//!
//! Invariant: No node or edge may exist in memory without at least one backing
//! `EvidenceId` from Layer 1 and an explicit `TernaryVerdict` (`Proven`,
//! `Disproven`, or `Unknown`).

use crate::ontology::{CompiledOntology, OntologyError};
use luci2ota_core::{EvidenceId, TernaryVerdict};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Directed semantic edge kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Supports,
    Contradicts,
    DerivedFrom,
    Supersedes,
    RelatesTo,
}

/// A single ontology-typed, provenance-backed memory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeNode {
    pub id: String,
    /// Exact term from the compiled active ontology.
    pub ontology_term: String,
    pub label: String,
    pub verdict: TernaryVerdict,
    pub evidence_ids: Vec<EvidenceId>,
}

/// A directed edge between two verified nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
    pub evidence_ids: Vec<EvidenceId>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphError {
    #[error("ontology violation: {0}")]
    Ontology(#[from] OntologyError),
    #[error("ungrounded memory rejected: node/edge `{0}` must cite at least one EvidenceId")]
    MissingProvenance(String),
    #[error("dangling edge endpoint `{0}` does not exist in graph")]
    UnknownNode(String),
}

/// Deterministic, zero-syscall provenance memory graph.
#[derive(Debug, Default, Clone)]
pub struct ProvenanceGraph {
    nodes: BTreeMap<String, KnowledgeNode>,
    edges: Vec<KnowledgeEdge>,
}

impl ProvenanceGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_node(
        &mut self,
        ontology: &CompiledOntology,
        node: KnowledgeNode,
    ) -> Result<(), GraphError> {
        ontology.require_term(&node.ontology_term)?;
        if node.evidence_ids.is_empty() {
            return Err(GraphError::MissingProvenance(node.id));
        }
        self.nodes.insert(node.id.clone(), node);
        Ok(())
    }

    pub fn insert_edge(&mut self, edge: KnowledgeEdge) -> Result<(), GraphError> {
        if edge.evidence_ids.is_empty() {
            return Err(GraphError::MissingProvenance(format!(
                "{}->{}",
                edge.from, edge.to
            )));
        }
        if !self.nodes.contains_key(&edge.from) {
            return Err(GraphError::UnknownNode(edge.from));
        }
        if !self.nodes.contains_key(&edge.to) {
            return Err(GraphError::UnknownNode(edge.to));
        }
        self.edges.push(edge);
        Ok(())
    }

    pub fn get_node(&self, id: &str) -> Option<&KnowledgeNode> {
        self.nodes.get(id)
    }

    /// Deterministically return all recorded contradictions (SITG pattern analysis).
    pub fn find_contradictions(&self) -> Vec<(&KnowledgeNode, &KnowledgeNode)> {
        self.edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Contradicts)
            .filter_map(|e| Some((self.nodes.get(&e.from)?, self.nodes.get(&e.to)?)))
            .collect()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
}
