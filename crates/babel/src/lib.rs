//! BABEL — deterministic metamorphic representation testing engine (std-only).
//! Usable both as the standalone `babel` CLI and as an embedded library crate.

pub mod checker;
pub mod graph;
pub mod rng;
pub mod runner;
pub mod sha256;
pub mod subjects;
pub mod transforms;
