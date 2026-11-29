//! `luci2ota-runtime` — System 1 intake, routing, ready queue, and reference adapters.

pub mod memory_adapters;
pub mod router;

#[cfg(test)]
mod tests;

pub use memory_adapters::{
    InMemoryCas, InMemoryEventLog, InMemoryHotIndex, RegexEntityExtractor, RuleBasedClassifier,
    VecStreamSink,
};
pub use router::{IntakeReceipt, RuntimeError, System1Config, System1Engine};
