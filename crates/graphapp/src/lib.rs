//! graphapp — a CPU-first, std-only implementation of the RustGraph
//! "graph as app" dataflow substrate, built from the reconstruction
//! spec in `~/workspace/kernel-bench/RUSTGRAPH-RE.md`.
//!
//! The application *is* a graph of actors. One fixed substrate runs
//! every domain: an actor class is a typed state struct, a fixed-size
//! message type, and three hooks (`on_init` / `on_message` /
//! `on_commit`); the tick loop is Drain → Process → Emit → Commit with
//! snapshot isolation (a message emitted in tick t is processed in
//! tick t+1, never t), per-actor ring mailboxes with byte-budget
//! accounting, an HLC whose physical component is the tick index
//! under the barrier (spec §8; full per-message stamps are an API
//! variant, not the shipped path), and a hash-chained per-tick
//! journal; re-executing a run must reproduce its journal
//! digest-for-digest, and a caller-pinned anchor detects truncation
//! or recomputed rewrites.
//!
//! # Reference-implementation doctrine
//!
//! This CPU build is the reference implementation. Observable
//! semantics live in exactly one place — [`backend::process_range`]
//! plus the engine's delivery and journal code — and every backend
//! (today: sequential and parallel-CPU; tomorrow: CUDA) executes
//! through the [`backend::Backend`] seam, which controls only
//! partitioning and scheduling. Future backends are verified
//! differentially against this one: identical inputs must produce
//! identical journal hash sequences.
//!
//! Determinism is the correctness property: identical inputs produce
//! identical journals at any worker-thread count. Delivery order is
//! canonical (sender-index, then emission order); there is no atomics
//! contention, no work stealing, and no float-order nondeterminism on
//! the semantic path.
//!
//! Epistemic note: the original system's published performance
//! numbers are UNVERIFIED (they come from proprietary code and
//! single-pass PoC kernels; see spec §11/§14). This crate claims
//! semantic equivalence to the spec, measured honestly on CPU —
//! nothing about the original's rates.

pub mod anytime;
pub mod backend;
pub mod classes;
pub mod commitment;
pub mod csr;
pub mod dzig;
pub mod engine;
pub mod evidence;
pub mod focal;
pub mod hlc;
pub mod journal;
pub mod kernels;
pub mod merge;
pub mod runtime;
pub mod selfcorrect;
pub mod sha256;
pub mod util;
pub mod veil;

pub use anytime::{
    anytime_landmark_astar, anytime_landmark_astar_with_scratch, anytime_tsp_2opt,
    anytime_tsp_multistart, beam_search_paths, exact_ppr_power_iter, exact_shortest_path_avoiding, local_push_ppr,
    local_push_ppr_active_set, local_push_ppr_with_scratch, tour_cost, ucb1_rollout_rank,
    verify_ppr_residual_bound, AnytimeResult, ArmEstimate, AstarScratch, BeamConfig, Budget,
    LandmarkIndex, LocalPprResult, PathSolution, PprErrorCertificate, PprScratch, PprSession,
    RankedPath, TspSession, TspSolution, WorkAccounting,
};
pub use backend::{
    Backend, DeliverWork, DeliveryScratch, ParallelBackend, SequentialBackend,
};
pub use commitment::{
    blake3_hash, full_state_hash, AdaptiveEncoder, BinaryFingerprint, BlockCommitment,
    CommitmentUpdateStats, EncodedVector, HashAlg, QuantizedInt8,
};
pub use csr::{DanglingMode, WeightedCsr};
pub use dzig::{ChangeAwareDeltaPageRank, DzigBatchStats, DzigPageRank, EdgeMutation};
pub use engine::{ActorClass, Engine, Env, Mailbox, MailboxHeader, Outbox};
pub use evidence::{
    AttentionBag, AttentionItem, EvidenceOverlap, EvidenceRecord, EvidenceVerdict, Stamp,
    TruthValue,
};
pub use focal::{
    dot32_scalar, dot32_simd, FastOverlap, FocalLens, FocalLensConfig, FocalScratch,
    FocalSubgraph, LaneHandle, LaneOverlap, QuotientSketch, SeamEdge, SparseBitset, SuperEdge,
    SuperNode, SKETCH_DIM,
};
pub use kernels::{bfs_adaptive, bfs_pull_only, bfs_push_only, BfsReport, DensePullPageRank};
pub use merge::{
    application_message, Conflict, DecisionRecord, EvidenceClass, EvidenceRef, Governor,
    GovernorPolicy, GraphSnapshot, LoserDisposition, MergeEvent, MergeJournal, MergeKind,
    MergeProposal, NodeSnapshot, PreferenceKey, ProposalPayload, PropositionContext, Verdict,
    CyclePolicy, HOST_PROPOSER,
};
pub use selfcorrect::{CorrectionReport, ScGraph, ScMsg, ScState, SelfCorrect};
pub use veil::{VeilReport, VeilSolver};
pub use hlc::Hlc;
pub use journal::{
    verify_against_anchor, verify_chain, AnchorError, JournalAnchor, JournalRecord,
};
pub use runtime::{
    AdaptiveGraphRuntime, GlobalRankReport, GlobalSolverUsed, LocalQueryReport, LocalSolverUsed,
    ResourcePolicy, RuntimeCapabilities, RuntimeError,
};
