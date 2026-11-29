//! Data model for `luci2ota-forge`: hardware specs, 4-layer adapter choices,
//! and strict Default-Zero Permission Policies ("LLMs Always In Jail").

use luci2ota_core::PrincipalKind;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Hardware class of a node in a user's fleet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Laptop,
    LowRamVm,
    Phone,
    DesktopGpu,
    Server,
    CloudflarePaid5,
}

/// Physical or cloud resource budget for one node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeHardware {
    pub name: String,
    pub kind: NodeKind,
    /// Available RAM in MiB (ignored for serverless Cloudflare Workers).
    pub ram_mb: u32,
    /// Available local storage in GiB.
    pub disk_gb: u32,
    pub has_gpu: bool,
    pub always_online: bool,
    /// False for shared/agent VMs (e.g., Muse's VM) — forbids storing Human private keys!
    pub trusted_host: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasBackend {
    LocalFsE2ee,
    LocalFsPlusR2S3E2ee,
    CloudflareR2Native,
    WriteOnlyDropboxR2E2ee,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventLogBackend {
    Redb,
    SqliteWal,
    CloudflareDurableObjectSqlite,
    Postgres,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotIndexBackend {
    RedbPlusTantivy,
    SqliteFts5,
    CloudflareDoSqliteFts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorBackend {
    Disabled,
    OffloadToCloudLuciVectorize,
    RedbQuantizedI8,
    SqliteVec,
    CloudflareVectorizeNative,
    Qdrant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NerBackend {
    RegexOnly,
    RegexPlusLocalGlinerOnnx,
    RegexPlusCloudWorkersAi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmPluginRuntime {
    /// Pure-Rust `wasmi` interpreter (~2 MB RAM, deterministic fuel metering, zero OS syscalls).
    WasmiFuelMetered,
    /// Native Cloudflare Workers V8/WASM isolate.
    CloudflareWorkerIsolate,
}

/// Fixed "McDonald's Menu" MCP buttons available to explicitly grant to an Agent/LLM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpButton {
    LuciDropEvidence,
    LuciSearch,
    LuciLookupEntity,
    LuciWorkflowStatus,
    LuciQueueForHuman,
    LuciVerifyReceipt,
}

/// Layer 4 swappable capability / domain packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityPack {
    CodingWreckGate,
    PatternSitgContradictions,
    DeterministicAlgorithms,
    DocManualForge,
    BriefingAudio,
    MultiModelCouncil,
    LegalAuthorityPack,
    FestivalGisPack,
    SandboxedToolBuilder,
    PersonaProfiles,
}

/// Strict Default-Zero Permission Policy ("LLMs Always In Jail").
///
/// `JailPolicy::default()` grants ZERO permissions across the board. Every
/// capability or LLM must have specific scopes explicitly opted in, and hard
/// security invariants (no human keys, no raw creds, no Cold CAS mutation) can
/// NEVER be granted to an `Agent` or `ExternalUntrusted` actor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JailPolicy {
    pub subject_name: String,
    pub principal: PrincipalKind,
    pub allow_raw_shell: bool,
    pub allow_raw_credentials: bool,
    pub allow_human_key_access: bool,
    pub allow_cas_mutation: bool,
    pub allow_network_egress: bool,
    pub readable_partitions: Vec<String>,
    pub mcp_buttons: Vec<McpButton>,
    /// Deterministic `wasmi` instruction fuel limit per invocation (0 = cannot execute plugins).
    pub wasm_fuel_limit: u64,
}

impl Default for JailPolicy {
    fn default() -> Self {
        Self::zero_default("unnamed-agent", PrincipalKind::Agent)
    }
}

impl JailPolicy {
    /// Construct a locked-down zero-permission policy.
    pub fn zero_default(subject_name: impl Into<String>, principal: PrincipalKind) -> Self {
        Self {
            subject_name: subject_name.into(),
            principal,
            allow_raw_shell: false,
            allow_raw_credentials: false,
            allow_human_key_access: false,
            allow_cas_mutation: false,
            allow_network_egress: false,
            readable_partitions: Vec::new(),
            mcp_buttons: Vec::new(),
            wasm_fuel_limit: 0,
        }
    }

    /// Fail-closed validation: enforces hard invariants that NO wizard or user
    /// misclick can accidentally hand an Agent/LLM human keys, raw creds, or CAS mutation.
    pub fn validate(&self) -> Result<(), ForgeError> {
        if self.allow_cas_mutation {
            return Err(ForgeError::ForbiddenPrivilege {
                subject: self.subject_name.clone(),
                reason: "Cold CAS is strictly immutable; allow_cas_mutation can NEVER be true"
                    .into(),
            });
        }

        if matches!(
            self.principal,
            PrincipalKind::Agent | PrincipalKind::ExternalUntrusted
        ) {
            if self.allow_human_key_access {
                return Err(ForgeError::ForbiddenPrivilege {
                    subject: self.subject_name.clone(),
                    reason: "Agents/LLMs are jailed and can NEVER hold HumanDevice private keys"
                        .into(),
                });
            }
            if self.allow_raw_credentials {
                return Err(ForgeError::ForbiddenPrivilege {
                    subject: self.subject_name.clone(),
                    reason: "Agents/LLMs can NEVER receive raw credentials; use scoped capability leases".into(),
                });
            }
            if self.allow_raw_shell {
                return Err(ForgeError::ForbiddenPrivilege {
                    subject: self.subject_name.clone(),
                    reason: "Agents/LLMs cannot have raw shell access inside luci2ota; expose fixed MCP buttons or fuel-metered WASM tools".into(),
                });
            }
        }

        Ok(())
    }
}

/// Complete resolved 4-layer configuration for a single fleet node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeDeploymentSpec {
    pub hardware: NodeHardware,
    pub profile_kind: String, // "box-luci" | "cloud-luci"
    pub node_principal: PrincipalKind,
    // Layer 1: Intake & Storage
    pub cas: CasBackend,
    pub event_log: EventLogBackend,
    pub hot_index: HotIndexBackend,
    pub vectors: VectorBackend,
    pub ner: NerBackend,
    pub wasm_runtime: WasmPluginRuntime,
    pub working_set_mb: u32,
    pub cas_cache_gb: u32,
    pub ready_queue_cap: usize,
    // Control surfaces enabled on this node
    pub enable_human_chat_ws: bool,
    pub enable_mcp_menu: bool,
    pub enable_rest_api: bool,
    // Layer 2 & 4
    pub enable_ontology_graph: bool,
    pub enable_workflow_engine: bool,
    pub capabilities: Vec<CapabilityPack>,
    // Layer 3: Strict Zero-Default Jail Policies for every attached LLM/module
    pub jail_policies: Vec<JailPolicy>,
    /// Estimated steady-state RAM footprint in MiB (for native OOM safety check).
    pub estimated_ram_mb: u32,
}

/// Full multi-node fleet specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetSpec {
    pub fleet_name: String,
    pub nodes: Vec<NodeDeploymentSpec>,
}

/// Generated, reproducible deployment output bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeploymentBundle {
    pub fleet_name: String,
    pub fleet_manifest_toml: String,
    pub cargo_build_commands: Vec<(String, String)>,
    pub wrangler_jsonc: Option<String>,
    pub mesh_sync_peers: Vec<(String, String)>,
    pub jail_policy_json: String,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ForgeError {
    #[error("forbidden privilege for `{subject}`: {reason}")]
    ForbiddenPrivilege { subject: String, reason: String },
    #[error("untrusted host `{node}` cannot be provisioned with HumanDevice keys or chat master control")]
    UntrustedHostHumanKey { node: String },
    #[error("memory budget exceeded on `{node}`: working_set ({working_set_mb} MiB) + overhead ({estimated_ram_mb} MiB) exceeds hardware RAM ({ram_mb} MiB)")]
    MemoryBudgetExceeded {
        node: String,
        working_set_mb: u32,
        estimated_ram_mb: u32,
        ram_mb: u32,
    },
    #[error("fleet must contain at least one node")]
    EmptyFleet,
}
