//! `luci2ota-core` — Database-agnostic, model-agnostic, evidence-first kernel for System 1.

pub mod canon;
pub mod clock;
pub mod evidence;
pub mod hash;
pub mod identity;
pub mod lifecycle;
pub mod policy;
pub mod ports;
pub mod ternary;
pub mod working_set;

pub use canon::{to_canonical_bytes, CanonError};
pub use clock::{DeviceId, EvidenceId, HlcTimestamp};
pub use evidence::{Direction, EvidenceBox, EvidenceError, EvidenceHeader, MediaKind};
pub use hash::{ContentDigest, DigestError};
pub use identity::{IdentityError, KeyRegistry, OriginMeta, PrincipalKind, SpeakerId};
pub use lifecycle::{LifecycleError, LifecycleEvent, LifecycleState};
pub use policy::{
    safe_preview, ChattinessDial, FrameSource, MultiplexFrame, OutputStyle, Priority, ReadyQueue,
};
pub use ports::{
    CasStore, DeterministicWatcher, EntityExtractor, EntityKind, EventLog, ExtractedEntity,
    HotIndex, LlmProvider, PortError, PriorityClassifier, StreamSink, TriageDecision,
    VectorEmbedder, WatcherAction,
};
pub use ternary::TernaryVerdict;
pub use working_set::{HydrationSignals, WorkingSetCache};
