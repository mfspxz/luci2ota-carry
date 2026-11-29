//! `luci2ota-forge` — Hardware-aware 4-layer fleet configurator & zero-default LLM jail generator.

pub mod model;
pub mod recommend;

#[cfg(test)]
mod tests;

pub use model::{
    CapabilityPack, CasBackend, DeploymentBundle, EventLogBackend, FleetSpec, ForgeError,
    HotIndexBackend, JailPolicy, McpButton, NerBackend, NodeDeploymentSpec, NodeHardware, NodeKind,
    VectorBackend, WasmPluginRuntime,
};
pub use recommend::{generate_fleet_bundle, recommend_node_profile};
