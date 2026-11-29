//! Hardware-aware recommender & reproducible deployment bundle generator.

use crate::model::{
    CapabilityPack, CasBackend, DeploymentBundle, EventLogBackend, FleetSpec, ForgeError,
    HotIndexBackend, JailPolicy, McpButton, NerBackend, NodeDeploymentSpec, NodeHardware, NodeKind,
    VectorBackend, WasmPluginRuntime,
};
use luci2ota_core::PrincipalKind;

/// Automatically recommend an optimal, OOM-safe, fail-closed 4-layer node config
/// tailored to exact hardware specs and whether a Cloud Luci peer exists in the fleet.
pub fn recommend_node_profile(hw: &NodeHardware, cloud_peer_present: bool) -> NodeDeploymentSpec {
    match hw.kind {
        NodeKind::CloudflarePaid5 => {
            let mut mcp_jail = JailPolicy::zero_default("cloud-consumer-mcp", PrincipalKind::Agent);
            mcp_jail.mcp_buttons = vec![
                McpButton::LuciDropEvidence,
                McpButton::LuciLookupEntity,
                McpButton::LuciWorkflowStatus,
                McpButton::LuciQueueForHuman,
                McpButton::LuciVerifyReceipt,
            ];
            mcp_jail.wasm_fuel_limit = 500_000;

            NodeDeploymentSpec {
                hardware: hw.clone(),
                profile_kind: "cloud-luci".into(),
                node_principal: PrincipalKind::DeterministicSystem,
                cas: CasBackend::CloudflareR2Native,
                event_log: EventLogBackend::CloudflareDurableObjectSqlite,
                hot_index: HotIndexBackend::CloudflareDoSqliteFts,
                vectors: VectorBackend::CloudflareVectorizeNative,
                ner: NerBackend::RegexPlusCloudWorkersAi,
                wasm_runtime: WasmPluginRuntime::CloudflareWorkerIsolate,
                working_set_mb: 64,
                cas_cache_gb: 10,
                ready_queue_cap: 256,
                enable_human_chat_ws: true,
                enable_mcp_menu: true,
                enable_rest_api: true,
                enable_ontology_graph: true,
                enable_workflow_engine: true,
                capabilities: vec![
                    CapabilityPack::DeterministicAlgorithms,
                    CapabilityPack::PatternSitgContradictions,
                    CapabilityPack::MultiModelCouncil,
                ],
                jail_policies: vec![mcp_jail],
                estimated_ram_mb: 64,
            }
        }
        NodeKind::LowRamVm if !hw.trusted_host => {
            // Untrusted agent VM (e.g., Muse's 160 GB low-RAM VM):
            // Agent key ONLY, write-only drop-box E2EE to Human public key,
            // pure-Rust redb + tantivy, strict McDonald's Menu MCP!
            let working_set_mb = (hw.ram_mb / 16).clamp(16, 128);
            let cas_cache_gb = (hw.disk_gb / 4).clamp(1, 40);

            let mut muse_jail = JailPolicy::zero_default("muse-vm-mcp", PrincipalKind::Agent);
            muse_jail.readable_partitions = vec!["muse-partition".into()];
            muse_jail.mcp_buttons = vec![
                McpButton::LuciDropEvidence,
                McpButton::LuciSearch,
                McpButton::LuciLookupEntity,
                McpButton::LuciWorkflowStatus,
                McpButton::LuciQueueForHuman,
                McpButton::LuciVerifyReceipt,
            ];
            muse_jail.wasm_fuel_limit = 250_000;

            NodeDeploymentSpec {
                hardware: hw.clone(),
                profile_kind: "box-luci".into(),
                node_principal: PrincipalKind::Agent,
                cas: if cloud_peer_present {
                    CasBackend::WriteOnlyDropboxR2E2ee
                } else {
                    CasBackend::LocalFsE2ee
                },
                event_log: EventLogBackend::Redb,
                hot_index: HotIndexBackend::RedbPlusTantivy,
                vectors: if cloud_peer_present {
                    VectorBackend::OffloadToCloudLuciVectorize
                } else {
                    VectorBackend::RedbQuantizedI8
                },
                ner: NerBackend::RegexOnly,
                wasm_runtime: WasmPluginRuntime::WasmiFuelMetered,
                working_set_mb,
                cas_cache_gb,
                ready_queue_cap: 128,
                enable_human_chat_ws: false,
                enable_mcp_menu: true,
                enable_rest_api: true,
                enable_ontology_graph: true,
                enable_workflow_engine: true,
                capabilities: vec![CapabilityPack::DeterministicAlgorithms],
                jail_policies: vec![muse_jail],
                estimated_ram_mb: 48 + working_set_mb,
            }
        }
        _ => {
            // Trusted native node (Shitty 4GB Laptop, Phone, Desktop GPU, or Home Server).
            let low_ram = hw.ram_mb <= 4096;
            let working_set_mb = if low_ram {
                (hw.ram_mb / 16).clamp(16, 192)
            } else {
                (hw.ram_mb / 8).clamp(128, 2048)
            };
            let cas_cache_gb = (hw.disk_gb / 3).clamp(1, 500);
            let ner = if hw.ram_mb >= 8192 {
                NerBackend::RegexPlusLocalGlinerOnnx
            } else if cloud_peer_present {
                NerBackend::RegexPlusCloudWorkersAi
            } else {
                NerBackend::RegexOnly
            };
            let vectors = if hw.ram_mb >= 16384 && hw.kind == NodeKind::Server {
                VectorBackend::Qdrant
            } else if cloud_peer_present && low_ram {
                VectorBackend::OffloadToCloudLuciVectorize
            } else {
                VectorBackend::RedbQuantizedI8
            };

            let base_overhead = match ner {
                NerBackend::RegexPlusLocalGlinerOnnx => 260,
                _ => 64,
            };
            let estimated_ram_mb = base_overhead + working_set_mb;

            // Default-zero jail for any local LLM attached to this machine.
            let local_llm_jail = JailPolicy::zero_default("local-llm-guest", PrincipalKind::Agent);

            let mut capabilities = vec![
                CapabilityPack::DeterministicAlgorithms,
                CapabilityPack::CodingWreckGate,
                CapabilityPack::PatternSitgContradictions,
            ];
            if hw.ram_mb >= 8192 {
                capabilities.push(CapabilityPack::DocManualForge);
                capabilities.push(CapabilityPack::SandboxedToolBuilder);
            }
            if hw.has_gpu {
                capabilities.push(CapabilityPack::BriefingAudio);
            }

            NodeDeploymentSpec {
                hardware: hw.clone(),
                profile_kind: "box-luci".into(),
                node_principal: if hw.trusted_host {
                    PrincipalKind::HumanDevice
                } else {
                    PrincipalKind::Agent
                },
                cas: if cloud_peer_present {
                    CasBackend::LocalFsPlusR2S3E2ee
                } else {
                    CasBackend::LocalFsE2ee
                },
                event_log: EventLogBackend::Redb,
                hot_index: HotIndexBackend::RedbPlusTantivy,
                vectors,
                ner,
                wasm_runtime: WasmPluginRuntime::WasmiFuelMetered,
                working_set_mb,
                cas_cache_gb,
                ready_queue_cap: if low_ram { 128 } else { 512 },
                enable_human_chat_ws: hw.trusted_host,
                enable_mcp_menu: true,
                enable_rest_api: true,
                enable_ontology_graph: true,
                enable_workflow_engine: true,
                capabilities,
                jail_policies: vec![local_llm_jail],
                estimated_ram_mb,
            }
        }
    }
}

/// Validate all security & memory invariants across the fleet and emit a
/// deterministic, reproducible deployment bundle.
pub fn generate_fleet_bundle(fleet: &FleetSpec) -> Result<DeploymentBundle, ForgeError> {
    if fleet.nodes.is_empty() {
        return Err(ForgeError::EmptyFleet);
    }

    for node in &fleet.nodes {
        // Hard Rule 1: Untrusted hosts NEVER receive HumanDevice keys or master chat control.
        if !node.hardware.trusted_host
            && (node.node_principal == PrincipalKind::HumanDevice || node.enable_human_chat_ws)
        {
            return Err(ForgeError::UntrustedHostHumanKey {
                node: node.hardware.name.clone(),
            });
        }

        // Hard Rule 2: Native nodes must fit safely inside physical RAM ("never OOM").
        if node.hardware.kind != NodeKind::CloudflarePaid5
            && (node.working_set_mb > node.hardware.ram_mb
                || node.estimated_ram_mb > node.hardware.ram_mb)
        {
            return Err(ForgeError::MemoryBudgetExceeded {
                node: node.hardware.name.clone(),
                working_set_mb: node.working_set_mb,
                estimated_ram_mb: node.estimated_ram_mb,
                ram_mb: node.hardware.ram_mb,
            });
        }

        // Hard Rule 3: Every attached LLM/agent JailPolicy must pass fail-closed validation.
        for policy in &node.jail_policies {
            policy.validate()?;
        }
    }

    let mut manifest = format!(
        "# Generated by luci2ota-forge — Zero-Default Permission Fleet Manifest\nfleet_name = {:?}\n\n",
        fleet.fleet_name
    );
    let mut cargo_build_commands = Vec::new();
    let mut wrangler_jsonc = None;
    let mut all_policies = Vec::new();
    let mut mesh_sync_peers = Vec::new();

    let cloud_hub = fleet
        .nodes
        .iter()
        .find(|n| n.hardware.kind == NodeKind::CloudflarePaid5)
        .map(|n| n.hardware.name.clone());

    for node in &fleet.nodes {
        manifest.push_str(&format!(
            "[[node]]\nname = {:?}\nprofile = {:?}\nprincipal = {:?}\ncas = {:?}\nevent_log = {:?}\nhot_index = {:?}\nvectors = {:?}\nner = {:?}\nwasm_runtime = {:?}\nworking_set_mb = {}\ncas_cache_gb = {}\nready_queue_cap = {}\nhuman_chat_ws = {}\nmcp_menu = {}\nrest_api = {}\n\n",
            node.hardware.name,
            node.profile_kind,
            node.node_principal,
            node.cas,
            node.event_log,
            node.hot_index,
            node.vectors,
            node.ner,
            node.wasm_runtime,
            node.working_set_mb,
            node.cas_cache_gb,
            node.ready_queue_cap,
            node.enable_human_chat_ws,
            node.enable_mcp_menu,
            node.enable_rest_api,
        ));

        if node.hardware.kind == NodeKind::CloudflarePaid5 {
            cargo_build_commands.push((
                node.hardware.name.clone(),
                "cargo build -p luci2ota-cloud --target wasm32-unknown-unknown --release && npx wrangler deploy".into(),
            ));
            wrangler_jsonc = Some(format!(
                r#"{{
  "name": "luci2ota-cloud-{}",
  "main": "build/worker/shim.mjs",
  "compatibility_date": "2026-10-01",
  "durable_objects": {{
    "bindings": [{{ "name": "USER_INTAKE_DO", "class_name": "UserIntakeDO" }}]
  }},
  "migrations": [{{ "tag": "v1", "new_sqlite_classes": ["UserIntakeDO"] }}],
  "r2_buckets": [{{ "binding": "COLD_CAS_R2", "bucket_name": "luci2ota-cold-cas" }}],
  "queues": {{
    "producers": [{{ "binding": "SLOW_LANE_QUEUE", "queue": "luci2ota-slow-lane" }}]
  }},
  "vectorize": [{{ "binding": "VECTOR_INDEX", "index_name": "luci2ota-vectors" }}],
  "ai": {{ "binding": "AI" }}
}}"#,
                fleet.fleet_name.to_ascii_lowercase().replace(' ', "-")
            ));
        } else {
            let mut features = vec!["store-redb", "fts-tantivy", "wasm-wasmi"];
            match node.cas {
                CasBackend::LocalFsE2ee => features.push("cas-fs-e2ee"),
                CasBackend::LocalFsPlusR2S3E2ee => features.push("cas-s3-e2ee"),
                CasBackend::WriteOnlyDropboxR2E2ee => features.push("cas-dropbox-x25519"),
                CasBackend::CloudflareR2Native => {}
            }
            if node.ner == NerBackend::RegexPlusLocalGlinerOnnx {
                features.push("ner-gliner-onnx");
            }
            if node.enable_mcp_menu {
                features.push("surface-mcp-menu");
            }
            if node.enable_rest_api {
                features.push("surface-rest");
            }
            if node.enable_human_chat_ws {
                features.push("surface-chat-ws");
            }
            cargo_build_commands.push((
                node.hardware.name.clone(),
                format!(
                    "cargo build -p luci2ota-box --release --no-default-features --features \"{}\"",
                    features.join(",")
                ),
            ));
            if let Some(ref hub) = cloud_hub {
                mesh_sync_peers.push((node.hardware.name.clone(), hub.clone()));
            }
        }

        all_policies.extend(node.jail_policies.iter().cloned());
    }

    let jail_policy_json = serde_json::to_string_pretty(&all_policies).unwrap_or_default();

    Ok(DeploymentBundle {
        fleet_name: fleet.fleet_name.clone(),
        fleet_manifest_toml: manifest,
        cargo_build_commands,
        wrangler_jsonc,
        mesh_sync_peers,
        jail_policy_json,
    })
}
