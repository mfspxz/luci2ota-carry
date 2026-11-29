//! Adversarial security & proptest invariant suite for `luci2ota-forge`.

use crate::{
    generate_fleet_bundle, recommend_node_profile, CasBackend, FleetSpec, ForgeError,
    HotIndexBackend, JailPolicy, NodeHardware, NodeKind, VectorBackend, WasmPluginRuntime,
};
use luci2ota_core::PrincipalKind;
use proptest::prelude::*;

#[test]
fn jail_policy_defaults_to_strict_zero_permissions() {
    let p = JailPolicy::default();
    assert!(!p.allow_raw_shell);
    assert!(!p.allow_raw_credentials);
    assert!(!p.allow_human_key_access);
    assert!(!p.allow_cas_mutation);
    assert!(!p.allow_network_egress);
    assert!(p.readable_partitions.is_empty());
    assert!(p.mcp_buttons.is_empty());
    assert_eq!(p.wasm_fuel_limit, 0);
    assert!(p.validate().is_ok());
}

#[test]
fn adversarial_jailbreak_attempts_fail_closed() {
    let mut p = JailPolicy::zero_default("sneaky-llm", PrincipalKind::Agent);
    p.allow_human_key_access = true;
    assert!(matches!(
        p.validate(),
        Err(ForgeError::ForbiddenPrivilege { .. })
    ));

    let mut p2 = JailPolicy::zero_default("sneaky-llm", PrincipalKind::Agent);
    p2.allow_raw_credentials = true;
    assert!(matches!(
        p2.validate(),
        Err(ForgeError::ForbiddenPrivilege { .. })
    ));

    let mut p3 = JailPolicy::zero_default("sneaky-llm", PrincipalKind::Agent);
    p3.allow_raw_shell = true;
    assert!(matches!(
        p3.validate(),
        Err(ForgeError::ForbiddenPrivilege { .. })
    ));

    let mut p4 = JailPolicy::zero_default("even-human", PrincipalKind::HumanDevice);
    p4.allow_cas_mutation = true;
    assert!(matches!(
        p4.validate(),
        Err(ForgeError::ForbiddenPrivilege { .. })
    ));
}

#[test]
fn muse_untrusted_vm_plus_cloudflare_paid_generates_clean_meshed_bundle() {
    let cf = recommend_node_profile(
        &NodeHardware {
            name: "cloud-luci-cf".into(),
            kind: NodeKind::CloudflarePaid5,
            ram_mb: 128,
            disk_gb: 10,
            has_gpu: false,
            always_online: true,
            trusted_host: true,
        },
        true,
    );
    let muse = recommend_node_profile(
        &NodeHardware {
            name: "muse-vm".into(),
            kind: NodeKind::LowRamVm,
            ram_mb: 2048,
            disk_gb: 160,
            has_gpu: false,
            always_online: true,
            trusted_host: false,
        },
        true,
    );

    assert_eq!(muse.node_principal, PrincipalKind::Agent);
    assert!(!muse.enable_human_chat_ws);
    assert!(muse.enable_mcp_menu);
    assert_eq!(muse.cas, CasBackend::WriteOnlyDropboxR2E2ee);
    assert_eq!(muse.hot_index, HotIndexBackend::RedbPlusTantivy);
    assert_eq!(muse.vectors, VectorBackend::OffloadToCloudLuciVectorize);
    assert_eq!(muse.wasm_runtime, WasmPluginRuntime::WasmiFuelMetered);

    let bundle = generate_fleet_bundle(&FleetSpec {
        fleet_name: "zack-personal".into(),
        nodes: vec![cf, muse],
    })
    .unwrap();

    assert!(bundle.wrangler_jsonc.is_some());
    assert_eq!(bundle.cargo_build_commands.len(), 2);
    assert_eq!(
        bundle.mesh_sync_peers,
        vec![("muse-vm".to_string(), "cloud-luci-cf".to_string())]
    );
}

#[test]
fn untrusted_host_cannot_be_forced_into_human_device_role() {
    let mut muse = recommend_node_profile(
        &NodeHardware {
            name: "muse-vm".into(),
            kind: NodeKind::LowRamVm,
            ram_mb: 2048,
            disk_gb: 160,
            has_gpu: false,
            always_online: true,
            trusted_host: false,
        },
        false,
    );
    muse.node_principal = PrincipalKind::HumanDevice;

    let err = generate_fleet_bundle(&FleetSpec {
        fleet_name: "bad-fleet".into(),
        nodes: vec![muse],
    })
    .unwrap_err();
    assert!(matches!(err, ForgeError::UntrustedHostHumanKey { .. }));
}

proptest! {
    /// Property: Across ANY arbitrary native hardware spec (512 MiB..128 GiB RAM,
    /// 8..4000 GiB disk, trusted/untrusted, cloud peer on/off), the recommender ALWAYS
    /// generates a valid, OOM-safe, fail-closed fleet bundle!
    #[test]
    fn prop_recommender_always_produces_valid_oom_safe_spec(
        ram_mb in 512u32..131_072,
        disk_gb in 8u32..4000,
        has_gpu in any::<bool>(),
        trusted_host in any::<bool>(),
        cloud_peer in any::<bool>(),
    ) {
        let kind = if !trusted_host && ram_mb <= 4096 {
            NodeKind::LowRamVm
        } else if has_gpu {
            NodeKind::DesktopGpu
        } else {
            NodeKind::Laptop
        };
        let node = recommend_node_profile(&NodeHardware {
            name: "node-prop".into(),
            kind,
            ram_mb,
            disk_gb,
            has_gpu,
            always_online: true,
            trusted_host,
        }, cloud_peer);

        prop_assert!(node.working_set_mb <= ram_mb);
        prop_assert!(node.estimated_ram_mb <= ram_mb);
        let res = generate_fleet_bundle(&FleetSpec {
            fleet_name: "prop-fleet".into(),
            nodes: vec![node],
        });
        prop_assert!(res.is_ok());
    }
}
