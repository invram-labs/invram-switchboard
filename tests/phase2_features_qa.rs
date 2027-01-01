//! Independent Phase 2A functional & adversarial security QA integration tests
//! (`REQ-17`..`REQ-29`, `ORD-001`..`ORD-011`).
//!
//! Verifies:
//! 1. Smart-Switch deterministic rules across all 10 slot aliases (`ManualPin`,
//!    `MultimodalVision`, `ToolCallingCapability`, `>32K -> 1M` `ContextLengthEscalation`,
//!    `CodingVsPlanningHeuristic`, `QueueDepthSpillover`, `NodeFailover` + `FailoverAlert` +
//!    recovery, and `idle_sleep` / auto-wake) + last-50 Request Routing Feed.
//! 2. Diff-based Workstation Presets (`POST`, minimal `diff`, `activate` preserving
//!    matching warm workers untouched while unloading displaced workers and deploying new
//!    specs, `DELETE`).
//! 3. Cross-platform allow-listed native Terminal Launcher (`POST /api/launch-terminal`
//!    exact exported env vars & `400` rejection of non-allow-listed/injected terminals).
//! 4. Multi-node transport control plane + negative security (`POST /api/nodes` rejecting
//!    SSH option injection `-oProxyCommand=id`, reserved SSH local ports `8088`/`8089`/
//!    `18100..=18199`, invalid LAN URLs/credentials; authenticated single-port remote worker
//!    proxy `401` missing/wrong Bearer, `403` traversal/admin/query smuggling, `404` unknown
//!    worker, `200` valid registered worker; Tailscale JSON discovery parser).
//! 5. Strictly manual Update Check & local binary SHA-256 / zero-Python audit
//!    (`POST /api/check-updates` online mock via `SWITCHBOARD_UPDATE_URL` + offline fallback).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

fn env_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

// Both the download path and direct registration must pass the real --version
// probe. Build the same tiny native program on every OS, once per test binary.
fn versioned_runtime() -> &'static [u8] {
    static BINARY: OnceLock<Vec<u8>> = OnceLock::new();
    BINARY.get_or_init(|| {
        let dir = tempfile::tempdir().expect("runtime fixture directory");
        let output = dir
            .path()
            .join(format!("invram-run{}", std::env::consts::EXE_SUFFIX));
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/versioned_runtime.rs");
        let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let status = std::process::Command::new(compiler)
            .arg(source)
            .arg("-o")
            .arg(&output)
            .status()
            .expect("invoke rustc for the native runtime fixture");
        assert!(status.success(), "could not compile runtime fixture");
        std::fs::read(output).expect("read native runtime fixture")
    })
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use http_body_util::BodyExt;
use invram_switchboard::agent::transports::tailscale::parse_tailscale_status_json;
use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
use invram_switchboard::core::agent_api::{
    AgentStatusResponse, DeployRequest, DeployResponse, HostTelemetry, UnloadRequest,
    UnloadResponse, WorkerInfo, WorkerState,
};
use invram_switchboard::core::invram_flags::EngramSelection;
use invram_switchboard::core::provider::{ProviderCapabilities, ProviderKind};
use invram_switchboard::core::routing::{
    PresetDiff, PresetSlotSpec, RoutingMode, SlotAlias, SlotBinding, SmartRoutingConfig,
    SmartRuleId, WorkstationPreset,
};
use invram_switchboard::core::security::generate_bearer_token_hex;
use invram_switchboard::core::transport::{SshTunnelSpec, TransportKind};
use invram_switchboard::core::ui_api::{
    AddNodeRequest, FleetSnapshotResponse, LaunchTerminalResponse, NodeFleetEntry,
    RoutingStateResponse, TailscaleDiscoveryResponse, UpdateCheckResponse,
};
use invram_switchboard::core::ApiErrorResponse;
use invram_switchboard::gateway::presets::PresetActivateResponse;
use invram_switchboard::gateway::state::GatewayState;
use invram_switchboard::gateway::terminal::{build_exported_env, validate_preferred_terminal};
use invram_switchboard::gateway::{
    build_gateway_router, build_gateway_router_with_state, GatewayServerConfig,
};
use invram_switchboard::EMBEDDED_UI_HTML;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tower::ServiceExt;

async fn spawn_router(router: Router) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .expect("bind ephemeral loopback listener");
    let port = listener.local_addr().expect("local_addr").port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (port, handle)
}

fn gw_config(local_agent_url: String, port: u16) -> GatewayServerConfig {
    GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port,
        local_agent_url,
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    }
}

fn make_worker(
    worker_id: &str,
    model_name: &str,
    port: u16,
    slot: Option<SlotAlias>,
    max_seq_len: u32,
    supports_vision: bool,
    supports_tools: bool,
) -> WorkerInfo {
    WorkerInfo {
        worker_id: worker_id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: model_name.to_string(),
        model_path: format!("/models/{model_name}.g8d"),
        slot,
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(4242),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len,
        mtp_enabled: true,
        thinking_enabled: true,
        capabilities: ProviderCapabilities {
            supports_vision,
            supports_tools,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len,
        },
        vram_weights_mib: 4096.0,
        vram_kv_mib: 256.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(110.0),
        ttft_ms: Some(30.0),
        started_at_ms: 1,
        last_error: None,
    }
}

fn make_tagged_chat_worker(tag: &'static str) -> Router {
    Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| async move {
            let model = body["model"].as_str().unwrap_or(tag).to_string();
            Json(json!({
                "id": format!("chatcmpl-{tag}"),
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": format!("handled-by:{tag}")
                    },
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
            }))
        }),
    )
}

async fn send_chat(
    client: &reqwest::Client,
    gw_port: u16,
    payload: Value,
) -> (StatusCode, Value) {
    let resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send chat request");
    let status = resp.status();
    let json_body: Value = resp.json().await.expect("parse chat JSON response");
    (status, json_body)
}

#[tokio::test]
async fn qa_phase2_smart_switch_rules_spillover_failover_and_idle_sleep_autowake() {
    // Spawn distinct tagged mock inference workers so every routing decision is verified end-to-end.
    let (port_default, _h_def) = spawn_router(make_tagged_chat_worker("default-no-tools")).await;
    let (port_vision, _h_vis) = spawn_router(make_tagged_chat_worker("vision-8b")).await;
    let (port_1m, _h_1m) = spawn_router(make_tagged_chat_worker("longctx-1m")).await;
    let (port_coder, _h_cod) = spawn_router(make_tagged_chat_worker("coder-35b")).await;
    let (port_planner, _h_pln) = spawn_router(make_tagged_chat_worker("planner-70b")).await;
    let (port_spill, _h_spl) = spawn_router(make_tagged_chat_worker("spillover-fast")).await;

    // Slow worker that holds an active request in-flight until notified, exercising QueueDepthSpillover.
    let slow_started = Arc::new(Notify::new());
    let slow_release = Arc::new(Notify::new());
    let slow_started_c = Arc::clone(&slow_started);
    let slow_release_c = Arc::clone(&slow_release);
    let slow_worker_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let started = Arc::clone(&slow_started_c);
            let release = Arc::clone(&slow_release_c);
            async move {
                started.notify_one();
                release.notified().await;
                Json(json!({
                    "id": "chatcmpl-busy",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "busy-worker",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "busy-completed"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
                }))
            }
        }),
    );
    let (port_busy, _h_busy) = spawn_router(slow_worker_router).await;

    // Mock local agent faithfully implementing /agent/status, /agent/unload, and /agent/deploy
    // for heartbeat sync, idle-sleep, and auto-wake.
    let local_workers_store = Arc::new(Mutex::new(Vec::<WorkerInfo>::new()));
    let unload_calls = Arc::new(AtomicUsize::new(0));
    let wake_deploy_calls = Arc::new(AtomicUsize::new(0));
    let lw_status = Arc::clone(&local_workers_store);
    let lw_unload = Arc::clone(&local_workers_store);
    let lw_deploy = Arc::clone(&local_workers_store);
    let unload_calls_c = Arc::clone(&unload_calls);
    let wake_deploy_calls_c = Arc::clone(&wake_deploy_calls);
    let local_agent_router = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = lw_status.lock().expect("lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: "linux".into(),
                            arch: "x86_64".into(),
                            hostname: "local-test".into(),
                            cpu_cores: 8,
                            ram_total_mib: 65536,
                            ram_free_mib: 32768,
                        },
                        gpus: vec![],
                        workers,
                        uptime_secs: 42,
                    })
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let counter = Arc::clone(&unload_calls_c);
                let store = Arc::clone(&lw_unload);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    store
                        .lock()
                        .expect("lock")
                        .retain(|w| w.worker_id != req.worker_id);
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4096),
                    })
                }
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let counter = Arc::clone(&wake_deploy_calls_c);
                let store = Arc::clone(&lw_deploy);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let worker = make_worker(
                        "w-planner-woken",
                        &req.model_name,
                        port_planner,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    store.lock().expect("lock").push(worker.clone());
                    Json(DeployResponse { worker })
                }
            }),
        );
    let (local_agent_port, _h_local_agent) = spawn_router(local_agent_router).await;

    // Mock remote LAN agent with toggleable online/offline flag for NodeFailover + recovery.
    let remote_online = Arc::new(AtomicBool::new(true));
    let remote_online_c = Arc::clone(&remote_online);
    let remote_worker_info = make_worker(
        "w-remote-primary",
        "remote-primary",
        port_coder,
        Some(SlotAlias::Ocr),
        32_768,
        false,
        true,
    );
    let remote_worker_c = remote_worker_info.clone();
    let remote_agent_router = Router::new().route(
        "/agent/status",
        get(move || {
            let online = Arc::clone(&remote_online_c);
            let w = remote_worker_c.clone();
            async move {
                if !online.load(Ordering::SeqCst) {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"error": "simulated offline"})),
                    )
                        .into_response();
                }
                Json(AgentStatusResponse {
                    node_id: "remote-gpu".into(),
                    version: "0.1.0".into(),
                    host: HostTelemetry {
                        os: "linux".into(),
                        arch: "x86_64".into(),
                        hostname: "remote-gpu".into(),
                        cpu_cores: 8,
                        ram_total_mib: 65536,
                        ram_free_mib: 32768,
                    },
                    gpus: vec![],
                    workers: vec![w],
                    uptime_secs: 42,
                })
                .into_response()
            }
        }),
    );
    let (remote_agent_port, _h_remote_agent) = spawn_router(remote_agent_router).await;

    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config(
            format!("http://127.0.0.1:{local_agent_port}"),
            8088,
        ))
    };

    // Register local fleet workers covering every Smart-Switch capability.
    let w_default = make_worker(
        "w-default",
        "default-no-tools",
        port_default,
        Some(SlotAlias::Default),
        32_768,
        false,
        false, // intentionally lacks tools so ToolCallingCapability escalates
    );
    let w_vision = make_worker(
        "w-vision",
        "vision-8b",
        port_vision,
        Some(SlotAlias::Vision),
        32_768,
        true,
        true,
    );
    let w_1m = make_worker(
        "w-1m",
        "longctx-1m",
        port_1m,
        Some(SlotAlias::Fast),
        1_048_576,
        false,
        true,
    );
    let w_coder = make_worker(
        "w-coder",
        "coder-35b",
        port_coder,
        Some(SlotAlias::Coder),
        65_536,
        false,
        true,
    );
    let w_planner = make_worker(
        "w-planner",
        "planner-70b",
        port_planner,
        Some(SlotAlias::Planner),
        65_536,
        false,
        true,
    );
    let w_busy = make_worker(
        "w-busy",
        "busy-worker",
        port_busy,
        None,
        32_768,
        false,
        true,
    );
    let w_spill = make_worker(
        "w-spill",
        "spillover-fast",
        port_spill,
        None,
        32_768,
        false,
        true,
    );

    for w in [
        &w_default,
        &w_vision,
        &w_1m,
        &w_coder,
        &w_planner,
        &w_busy,
        &w_spill,
    ] {
        local_workers_store.lock().expect("lock").push(w.clone());
        state.register_worker("local", w, true);
    }

    // Configure Smart mode with threshold = 1 and idle sleep enabled.
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_vision_rule: true,
                enable_tool_calling_rule: true,
                enable_context_escalation_rule: true,
                enable_coding_planning_heuristic: true,
                enable_queue_spillover: true,
                queue_spillover_threshold: 1,
                enable_failover: true,
                idle_sleep_minutes: Some(1),
                grace_queue_timeout_secs: 5,
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("enable smart routing");

    let gw = build_gateway_router_with_state(state.clone());
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 1. MultimodalVision: OpenAI image_url -> routes to w-vision.
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "default",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this screenshot"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "handled-by:vision-8b");

    // 2. ContextLengthEscalation: >32K estimated tokens (~130,000 chars -> ~37K tokens) -> w-1m (1M KV).
    let long_prompt = "a".repeat(130_000);
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "default",
            "messages": [{"role": "user", "content": long_prompt}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "handled-by:longctx-1m");

    // 3. ToolCallingCapability: non-empty tools[] on default (supports_tools=false) -> tool-capable worker.
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "default",
            "messages": [{"role": "user", "content": "Check GPU health"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_status",
                    "parameters": {"type": "object"}
                }
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_ne!(
        body["choices"][0]["message"]["content"],
        "handled-by:default-no-tools",
        "ToolCallingCapability must route away from non-tool worker"
    );

    // 4. CodingVsPlanningHeuristic on `smart`: diff/code fence -> coder; prose -> planner.
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Fix this diff:\n```rust\ndiff --git a/src/lib.rs b/src/lib.rs\n```"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "handled-by:coder-35b");

    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Draft a concise quarterly architecture roadmap and key milestones."}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "handled-by:planner-70b"
    );

    // 5. ManualPin override on `default` prevents image/tool rerouting when pinned.
    state
        .update_routing(
            None,
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-default".into(),
                model_name: "default-no-tools".into(),
                fallback_chain: vec![],
                mode_override: Some(RoutingMode::ManualPin),
            }),
        )
        .expect("pin default slot");
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "default",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Stay pinned"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "handled-by:default-no-tools"
    );

    // 6. QueueDepthSpillover: bind `w-busy` to `fast` and hold an active SSE stream (in_flight=1 >= threshold 1).
    state
        .update_routing(
            None,
            Some(SlotBinding {
                slot: SlotAlias::Fast,
                node_id: "local".into(),
                worker_id: "w-busy".into(),
                model_name: "busy-worker".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("bind fast to busy worker");

    let busy_client = client.clone();
    let busy_task = tokio::spawn(async move {
        busy_client
            .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
            .json(&json!({
                "model": "fast",
                "messages": [{"role": "user", "content": "hold busy"}]
            }))
            .send()
            .await
            .expect("busy request")
            .json::<Value>()
            .await
            .expect("busy json")
    });
    slow_started.notified().await;

    // Concurrent request to `fast` must spill over to an idle worker (`w-busy` is saturated).
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "spillover me"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let spill_content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        spill_content.starts_with("handled-by:"),
        "expected spillover worker response, got `{spill_content}`"
    );

    slow_release.notify_one();
    let busy_json = busy_task.await.expect("join busy task");
    assert_eq!(busy_json["choices"][0]["message"]["content"], "busy-completed");

    // 7. NodeFailover + FailoverAlert + recovery:
    //    Register remote LAN node, sync online, bind `ocr` -> remote worker with fallback -> w-coder,
    //    then take remote node offline and verify failover + alert + alert clear on recovery.
    let add_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/nodes"))
        .json(&AddNodeRequest {
            name: "Remote GPU Box".into(),
            transport: TransportKind::Lan,
            endpoint_url: Some(format!("http://127.0.0.1:{remote_agent_port}")),
            tailscale_host: None,
            ssh_tunnel: None,
            bearer_token: None,
        })
        .send()
        .await
        .expect("add remote LAN node");
    assert_eq!(add_resp.status(), StatusCode::OK);
    let remote_entry: NodeFleetEntry = add_resp.json().await.expect("parse added node");
    let remote_node_id = remote_entry.descriptor.node_id.clone();
    assert!(remote_entry.online);

    state
        .update_routing(
            None,
            Some(SlotBinding {
                slot: SlotAlias::Ocr,
                node_id: remote_node_id.clone(),
                worker_id: "w-remote-primary".into(),
                model_name: "remote-primary".into(),
                fallback_chain: vec!["w-coder".into()],
                mode_override: None,
            }),
        )
        .expect("bind ocr with fallback chain");

    // Flip remote node offline and sync so heartbeat detects failure & emits FailoverAlert.
    remote_online.store(false, Ordering::SeqCst);
    assert!(state.sync_node(&remote_node_id).await.is_err());

    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "ocr",
            "messages": [{"role": "user", "content": "Extract table"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "handled-by:coder-35b");

    let fleet_offline: FleetSnapshotResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/fleet"))
        .send()
        .await
        .expect("get fleet")
        .json()
        .await
        .expect("parse fleet");
    assert!(
        fleet_offline
            .failover_alerts
            .iter()
            .any(|a| a.node_id == remote_node_id),
        "expected FailoverAlert for offline remote node `{remote_node_id}`"
    );

    // Recover remote node -> FailoverAlert clears automatically.
    remote_online.store(true, Ordering::SeqCst);
    state
        .sync_node(&remote_node_id)
        .await
        .expect("remote node recovery sync");
    let fleet_recovered: FleetSnapshotResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/fleet"))
        .send()
        .await
        .expect("get recovered fleet")
        .json()
        .await
        .expect("parse recovered fleet");
    assert!(
        !fleet_recovered
            .failover_alerts
            .iter()
            .any(|a| a.node_id == remote_node_id),
        "FailoverAlert must clear after remote node recovery"
    );

    // 8. Verify transparent Routing Feed logged all distinct SmartRuleIds.
    let routing_state: RoutingStateResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .send()
        .await
        .expect("get routing state")
        .json()
        .await
        .expect("parse routing state");
    assert!(routing_state.feed.len() <= 50);
    for expected_rule in [
        SmartRuleId::MultimodalVision,
        SmartRuleId::ContextLengthEscalation,
        SmartRuleId::ToolCallingCapability,
        SmartRuleId::CodingVsPlanningHeuristic,
        SmartRuleId::ManualPin,
        SmartRuleId::QueueDepthSpillover,
        SmartRuleId::NodeFailover,
    ] {
        assert!(
            routing_state
                .feed
                .iter()
                .any(|e| e.decision.rule_id == expected_rule),
            "routing feed missing rule `{expected_rule:?}`"
        );
    }

    // 9. Idle sleep & auto-wake (`REQ-19`):
    //    Backdate `w-planner` last_used_ms so idle sleep unloads it while keeping `default` awake.
    state.set_worker_last_used_ms("w-planner", 1);
    let slept = state.check_idle_sleep_with_threshold_ms(1_000).await;
    assert!(
        slept.iter().any(|id| id == "w-planner"),
        "expected `w-planner` to idle sleep, got {slept:?}"
    );
    assert!(
        !slept.iter().any(|id| id == "w-default"),
        "`default` slot worker must never be idle-slept"
    );
    assert!(unload_calls.load(Ordering::SeqCst) >= 1);

    // Sending a request to `planner` must auto-wake via `/agent/deploy` and return 200 OK!
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "planner",
            "messages": [{"role": "user", "content": "Wake up and plan"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "auto-wake response body: {body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "handled-by:planner-70b"
    );
    assert_eq!(wake_deploy_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn qa_phase2_workstation_presets_minimal_diff_activate_and_delete() {
    let _env_guard = env_lock().lock().await;
    let unloaded_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let deployed_models = Arc::new(Mutex::new(Vec::<String>::new()));

    let u_c = Arc::clone(&unloaded_ids);
    let d_c = Arc::clone(&deployed_models);
    let mock_agent = Router::new()
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let u = Arc::clone(&u_c);
                async move {
                    u.lock().expect("lock").push(req.worker_id.clone());
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4096),
                    })
                }
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let d = Arc::clone(&d_c);
                async move {
                    d.lock().expect("lock").push(req.model_name.clone());
                    let worker = make_worker(
                        &format!("w-new-{}", req.model_name),
                        &req.model_name,
                        18115,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    Json(DeployResponse { worker })
                }
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088));
    // Live workers: w-keep (matches preset) + w-old (displaced by preset).
    state.register_worker(
        "local",
        &make_worker(
            "w-keep",
            "coder-warm",
            18100,
            Some(SlotAlias::Coder),
            32_768,
            false,
            true,
        ),
        true,
    );
    state.register_worker(
        "local",
        &make_worker(
            "w-old",
            "legacy-model",
            18101,
            Some(SlotAlias::Fast),
            32_768,
            false,
            true,
        ),
        true,
    );

    let gw = build_gateway_router_with_state(state);
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 1. POST /api/presets with explicit target stack (keeps w-keep, displaces w-old, adds vision-new).
    let create_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/presets"))
        .json(&json!({
            "id": "qa-dev-stack",
            "name": "QA Dev Stack",
            "description": "Keep warm coder, replace fast with vision",
            "slots": [
                PresetSlotSpec {
                    slot: SlotAlias::Coder,
                    node_id: "local".into(),
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    provider: ProviderKind::InvramNative,
                    model_path: "/models/coder-warm.g8d".into(),
                    model_name: "coder-warm".into(),
                    engram: EngramSelection::None,
                    max_seq_len: 32_768,
                    mtp: true,
                    no_think: false,
                },
                PresetSlotSpec {
                    slot: SlotAlias::Vision,
                    node_id: "local".into(),
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    provider: ProviderKind::InvramNative,
                    model_path: "/models/vision-new.g8d".into(),
                    model_name: "vision-new".into(),
                    engram: EngramSelection::None,
                    max_seq_len: 32_768,
                    mtp: false,
                    no_think: true,
                }
            ]
        }))
        .send()
        .await
        .expect("create preset");
    assert_eq!(create_resp.status(), StatusCode::OK);
    let saved: WorkstationPreset = create_resp.json().await.expect("parse saved preset");
    assert_eq!(saved.id, "qa-dev-stack");
    assert_eq!(saved.slots.len(), 2);

    // 2. POST /api/presets/:id/diff verifies minimal diff calculation.
    let diff: PresetDiff = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/presets/qa-dev-stack/diff"
        ))
        .send()
        .await
        .expect("diff preset")
        .json()
        .await
        .expect("parse preset diff");
    assert_eq!(diff.keep_warm, vec!["w-keep"]);
    assert_eq!(diff.unload_workers, vec!["w-old"]);
    assert_eq!(diff.deploy_specs.len(), 1);
    assert_eq!(diff.deploy_specs[0].model_name, "vision-new");

    // 3. POST /api/presets/:id/activate keeps warm worker untouched, unloads ONLY w-old, deploys vision-new.
    let act: PresetActivateResponse = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/presets/qa-dev-stack/activate"
        ))
        .send()
        .await
        .expect("activate preset")
        .json()
        .await
        .expect("parse activate response");
    assert!(act.errors.is_empty(), "unexpected errors: {:?}", act.errors);
    assert_eq!(act.kept_warm, vec!["w-keep"]);
    assert_eq!(act.unloaded, vec!["w-old"]);
    assert_eq!(act.deployed.len(), 1);
    assert_eq!(act.deployed[0].model_name, "vision-new");

    assert_eq!(*unloaded_ids.lock().expect("lock"), vec!["w-old".to_string()]);
    assert_eq!(
        *deployed_models.lock().expect("lock"),
        vec!["vision-new".to_string()]
    );

    // 4. DELETE /api/presets/:id removes preset; second delete returns 404.
    let del_ok = client
        .delete(format!(
            "http://127.0.0.1:{gw_port}/api/presets/qa-dev-stack"
        ))
        .send()
        .await
        .expect("delete preset");
    assert_eq!(del_ok.status(), StatusCode::OK);

    let del_404 = client
        .delete(format!(
            "http://127.0.0.1:{gw_port}/api/presets/qa-dev-stack"
        ))
        .send()
        .await
        .expect("delete missing preset");
    assert_eq!(del_404.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn qa_phase2_terminal_launcher_env_export_and_negative_security() {
    let gw = {
        let _env_guard = env_lock().lock().await;
        build_gateway_router(gw_config("http://127.0.0.1:1".into(), 8088))
    };

    // 1. Direct env helper & 3-OS allow-list checks.
    let env_map = build_exported_env(8088, Some(SlotAlias::Coder));
    assert_eq!(
        env_map.get("OPENAI_BASE_URL").map(String::as_str),
        Some("http://127.0.0.1:8088/v1")
    );
    assert_eq!(
        env_map.get("ANTHROPIC_BASE_URL").map(String::as_str),
        Some("http://127.0.0.1:8088")
    );
    assert_eq!(
        env_map.get("OPENAI_API_KEY").map(String::as_str),
        Some("invram-local")
    );
    assert_eq!(
        env_map.get("ANTHROPIC_API_KEY").map(String::as_str),
        Some("invram-local")
    );
    assert_eq!(
        env_map.get("SWITCHBOARD_SLOT").map(String::as_str),
        Some("coder")
    );
    assert!(validate_preferred_terminal("windows", Some("wt.exe")).is_ok());
    assert!(validate_preferred_terminal("macos", Some("Terminal.app")).is_ok());
    assert!(validate_preferred_terminal("linux", Some("kitty")).is_ok());

    // 2. HTTP POST /api/launch-terminal rejects invalid/injected preferred_terminal with 400.
    for malicious in [
        "sh -c id",
        "gnome-terminal; touch /tmp/pwn",
        "bash",
        "cmd.exe /c whoami",
        "xterm && id",
    ] {
        let resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/launch-terminal")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "preferred_terminal": malicious,
                            "slot": "coder"
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("launch-terminal bad resp");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "malicious terminal `{malicious}` must return 400"
        );
        let err: ApiErrorResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("parse ApiErrorResponse");
        assert_eq!(err.error.code, "invalid_flag");
    }

    // 3. Valid allow-listed terminal returns 200 OK with exact exported_env.
    //    Use `alacritty` on Linux (typically absent in CI/desktop so it safely tests env export
    //    without popping an unwanted GUI window if DISPLAY is set).
    #[cfg(target_os = "linux")]
    let safe_term = Some("alacritty");
    #[cfg(not(target_os = "linux"))]
    let safe_term: Option<&str> = None;

    let ok_resp = gw
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/launch-terminal")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "preferred_terminal": safe_term,
                        "slot": "planner"
                    })
                    .to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("launch-terminal ok resp");
    assert_eq!(ok_resp.status(), StatusCode::OK);
    let parsed: LaunchTerminalResponse = serde_json::from_slice(
        &ok_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse LaunchTerminalResponse");
    assert_eq!(
        parsed.exported_env.get("OPENAI_BASE_URL").map(String::as_str),
        Some("http://127.0.0.1:8088/v1")
    );
    assert_eq!(
        parsed
            .exported_env
            .get("ANTHROPIC_BASE_URL")
            .map(String::as_str),
        Some("http://127.0.0.1:8088")
    );
    assert_eq!(
        parsed.exported_env.get("OPENAI_API_KEY").map(String::as_str),
        Some("invram-local")
    );
    assert_eq!(
        parsed
            .exported_env
            .get("ANTHROPIC_API_KEY")
            .map(String::as_str),
        Some("invram-local")
    );
    assert_eq!(
        parsed
            .exported_env
            .get("SWITCHBOARD_SLOT")
            .map(String::as_str),
        Some("planner")
    );
}

#[tokio::test]
async fn qa_phase2_nodes_transports_remote_proxy_and_negative_security() {
    // 1. Tailscale JSON parser verification (`REQ-23`).
    let ts_sample = r#"{
        "Peer": {
            "nodekey:gpu1": {
                "HostName": "rig-4090",
                "DNSName": "rig-4090.tailnet.ts.net.",
                "TailscaleIPs": ["100.64.10.20", "fd7a:115c::20"],
                "OS": "linux",
                "Online": true
            },
            "nodekey:mac1": {
                "HostName": "studio-m4",
                "DNSName": "studio-m4.tailnet.ts.net.",
                "TailscaleIPs": ["100.64.10.21"],
                "OS": "macOS",
                "Online": false
            },
            "nodekey:skip": {
                "HostName": "incomplete",
                "DNSName": "",
                "TailscaleIPs": [],
                "OS": "linux",
                "Online": true
            }
        }
    }"#;
    let peers = parse_tailscale_status_json(ts_sample).expect("parse tailscale JSON");
    assert_eq!(peers.len(), 2);
    assert_eq!(peers[0].host_name, "rig-4090");
    assert_eq!(peers[0].dns_name, "rig-4090.tailnet.ts.net");
    assert!(peers[0].online);
    assert!(!peers[0].agent_reachable);
    assert_eq!(peers[1].host_name, "studio-m4");
    assert!(!peers[1].online);

    // 2. Gateway negative security on POST /api/nodes (SSH injection, reserved ports, bad LAN URLs).
    let gw = {
        let _env_guard = env_lock().lock().await;
        build_gateway_router(gw_config("http://127.0.0.1:1".into(), 8088))
    };

    // Reject SSH option injection (`-oProxyCommand=id`) -> 400.
    let ssh_inject_req = AddNodeRequest {
        name: "Evil SSH".into(),
        transport: TransportKind::SshTunnel,
        endpoint_url: None,
        tailscale_host: None,
        ssh_tunnel: Some(SshTunnelSpec {
            user: None,
            host: "-oProxyCommand=id".into(),
            ssh_port: 22,
            local_port: 19222,
            remote_port: 8089,
        }),
        bearer_token: None,
    };
    let resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/nodes")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&ssh_inject_req).expect("ser"),
                ))
                .expect("req"),
        )
        .await
        .expect("ssh inject resp");
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Reject reserved SSH local_port (`8088`, `8089`, `18100`, `18199`) -> 400.
    for reserved_port in [8088u16, 8089, 18100, 18199] {
        let bad_port_req = AddNodeRequest {
            name: format!("Bad Port {reserved_port}"),
            transport: TransportKind::SshTunnel,
            endpoint_url: None,
            tailscale_host: None,
            ssh_tunnel: Some(SshTunnelSpec {
                user: Some("ops".into()),
                host: "gpu-rig.internal".into(),
                ssh_port: 22,
                local_port: reserved_port,
                remote_port: 8089,
            }),
            bearer_token: None,
        };
        let resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nodes")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_string(&bad_port_req).expect("ser"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("bad port resp");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "reserved SSH local_port {reserved_port} must be rejected with 400"
        );
    }

    // Reject invalid LAN URLs (bad scheme, embedded credentials, whitespace/control chars) -> 400.
    for bad_url in [
        "ftp://10.0.0.5:8089",
        "http://admin:secret@10.0.0.5:8089",
        "http://10.0.0.5:8089/agent?x=1",
        "http://10.0.0.5:8089 bad",
        "http://",
    ] {
        let bad_lan = AddNodeRequest {
            name: "Bad LAN".into(),
            transport: TransportKind::Lan,
            endpoint_url: Some(bad_url.into()),
            tailscale_host: None,
            ssh_tunnel: None,
            bearer_token: None,
        };
        let resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nodes")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_string(&bad_lan).expect("ser")))
                    .expect("req"),
            )
            .await
            .expect("bad lan resp");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "invalid LAN URL `{bad_url}` must return 400"
        );
    }

    // Reject DELETE /api/nodes/local -> 400.
    let del_local = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/api/nodes/local")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("del local");
    assert_eq!(del_local.status(), StatusCode::BAD_REQUEST);

    // GET /api/tailscale/discover always returns valid 200 OK JSON even when Tailscale is absent.
    let ts_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/tailscale/discover")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("ts discover");
    assert_eq!(ts_resp.status(), StatusCode::OK);
    let _parsed_ts: TailscaleDiscoveryResponse = serde_json::from_slice(
        &ts_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse TailscaleDiscoveryResponse");

    // 3. Authenticated Single-Port Remote Worker Proxy (`ORD-011`) on real `switchboard-agent`
    //    with 32-byte Bearer token + real vLLM-attach mock worker + Gateway E2E remote inference!
    let mock_vllm = Router::new()
        .route(
            "/v1/models",
            get(|| async move {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "remote-vllm-70b", "object": "model"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async move {
                Json(json!({
                    "id": "chatcmpl-remote-proxy",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "remote-vllm-70b",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "proxied-over-single-port-8089"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
                }))
            }),
        );
    let (vllm_port, _h_vllm) = spawn_router(mock_vllm).await;

    let bearer = generate_bearer_token_hex().expect("generate 32-byte token");
    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: Some(bearer.clone()),
        token_file: None,
        model_dirs: vec![],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build authenticated agent router");

    // 3a. Missing/wrong Bearer token -> 401 Unauthorized on proxy route.
    let unauth_resp = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/agent/workers/w-any/proxy/v1/models")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("unauth resp");
    assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

    let wrong_tok_resp = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/agent/workers/w-any/proxy/v1/models")
                .header(header::AUTHORIZATION, "Bearer wrong-token")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("wrong tok resp");
    assert_eq!(wrong_tok_resp.status(), StatusCode::UNAUTHORIZED);

    // 3b. Unknown worker_id with valid allow-listed path & Bearer -> 404 Not Found (zero SSRF).
    let unknown_w_resp = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/agent/workers/nonexistent-worker/proxy/v1/models")
                .header(header::AUTHORIZATION, format!("Bearer {bearer}"))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("unknown worker resp");
    assert_eq!(unknown_w_resp.status(), StatusCode::NOT_FOUND);

    // 3c. Disallowed paths, traversal, encoded traversal, query smuggling, wrong HTTP method -> 403.
    for (method, uri) in [
        (Method::GET, "/agent/workers/w-1/proxy/v1/admin/engram"),
        (Method::POST, "/agent/workers/w-1/proxy/v1/admin/engram"),
        (Method::GET, "/agent/workers/w-1/proxy/health"),
        (Method::GET, "/agent/workers/w-1/proxy/../agent/status"),
        (Method::GET, "/agent/workers/w-1/proxy/%2e%2e/agent/status"),
        (Method::GET, "/agent/workers/w-1/proxy/v1/models?smuggle=1"),
        (Method::POST, "/agent/workers/w-1/proxy/v1/models"),
        (Method::GET, "/agent/workers/w-1/proxy/v1/chat/completions"),
    ] {
        let resp = agent_router
            .clone()
            .oneshot(
                Request::builder()
                    .method(method.clone())
                    .uri(uri)
                    .header(header::AUTHORIZATION, format!("Bearer {bearer}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("forbidden proxy resp");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "expected 403 Forbidden for {method} {uri}"
        );
    }

    // 3d. Attach mock vLLM worker on the authenticated remote Node Agent, register it as a LAN
    //     node in Gateway, and prove Gateway routes inference over `/agent/workers/:id/proxy/v1/chat/completions`!
    let (remote_agent_port, _h_remote_agent) = spawn_router(agent_router).await;
    let client = reqwest::Client::new();

    let deploy_vllm_resp = client
        .post(format!("http://127.0.0.1:{remote_agent_port}/agent/deploy"))
        .bearer_auth(&bearer)
        .json(&DeployRequest {
            provider: ProviderKind::Vllm,
            model_path: format!("http://127.0.0.1:{vllm_port}"),
            model_name: "remote-vllm-70b".into(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Coder),
            engram: EngramSelection::None,
            max_seq_len: 32_768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .send()
        .await
        .expect("deploy vllm attach on remote agent");
    assert_eq!(deploy_vllm_resp.status(), StatusCode::OK);
    let deployed_vllm: DeployResponse = deploy_vllm_resp.json().await.expect("parse deploy resp");

    // Verify direct authenticated GET v1/models through the single-port proxy returns 200 OK.
    let proxy_models_resp = client
        .get(format!(
            "http://127.0.0.1:{remote_agent_port}/agent/workers/{}/proxy/v1/models",
            deployed_vllm.worker.worker_id
        ))
        .bearer_auth(&bearer)
        .send()
        .await
        .expect("proxy v1/models");
    assert_eq!(proxy_models_resp.status(), StatusCode::OK);

    // Wire up Gateway and add this remote LAN node with Bearer token.
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let add_lan = client
        .post(format!("http://127.0.0.1:{gw_port}/api/nodes"))
        .json(&AddNodeRequest {
            name: "LAN Rig".into(),
            transport: TransportKind::Lan,
            endpoint_url: Some(format!("http://127.0.0.1:{remote_agent_port}")),
            tailscale_host: None,
            ssh_tunnel: None,
            bearer_token: Some(bearer.clone()),
        })
        .send()
        .await
        .expect("register LAN node");
    assert_eq!(add_lan.status(), StatusCode::OK);
    let added_lan: NodeFleetEntry = add_lan.json().await.expect("parse LAN node");
    assert!(added_lan.online);

    // Call Gateway `/v1/chat/completions` targeting `coder` -> must proxy through `:8089` with Bearer!
    let (st, chat_json) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "Hello remote GPU"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        chat_json["choices"][0]["message"]["content"],
        "proxied-over-single-port-8089"
    );

    // Cleanly delete remote node.
    let del_remote = client
        .delete(format!(
            "http://127.0.0.1:{gw_port}/api/nodes/{}",
            added_lan.descriptor.node_id
        ))
        .send()
        .await
        .expect("delete remote LAN node");
    assert_eq!(del_remote.status(), StatusCode::OK);
}

#[tokio::test]
async fn qa_phase2_manual_update_check_mock_online_and_offline_fallback() {
    let _env_guard = env_lock().lock().await;
    // Spawn local mock GitHub Releases JSON server to test `POST /api/check-updates` deterministically.
    let mock_releases = Router::new().route(
        "/releases/latest",
        get(|| async move {
            Json(json!({
                "tag_name": "v9.9.9",
                "html_url": "https://invram.ai/releases/v9.9.9",
                "assets": [
                    {
                        "name": "switchboard-linux-x86_64",
                        "browser_download_url": "https://github.com/invram-labs/invram-switchboard/releases/download/v9.9.9/switchboard-linux-x86_64",
                        "digest": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
                    }
                ],
                "body": "2222222222222222222222222222222222222222222222222222222222222222  switchboard-win64.exe\n"
            }))
        }),
    );
    let (mock_port, _h_mock) = spawn_router(mock_releases).await;

    let gw = build_gateway_router(gw_config("http://127.0.0.1:1".into(), 8088));

    // 1. Online check via `SWITCHBOARD_UPDATE_URL` override.
    let _g_online_url = EnvVarGuard::set(
        "SWITCHBOARD_UPDATE_URL",
        format!("http://127.0.0.1:{mock_port}/releases/latest"),
    );

    let online_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/check-updates")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("online check-updates");
    drop(_g_online_url);
    assert_eq!(online_resp.status(), StatusCode::OK);
    let online: UpdateCheckResponse = serde_json::from_slice(
        &online_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse online UpdateCheckResponse");

    assert!(online.checked_online);
    assert_eq!(online.latest_version.as_deref(), Some("9.9.9"));
    assert_eq!(online.update_available, cfg!(all(target_os = "linux", target_arch = "x86_64")));
    assert_eq!(online.release_url, "https://invram.ai/releases/v9.9.9");
    assert_eq!(online.local_binary_sha256.len(), 64);
    assert!(online
        .local_binary_sha256
        .chars()
        .all(|c| c.is_ascii_hexdigit()));
    assert_eq!(online.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
    assert_eq!(
        online
            .sha256_sums
            .get("switchboard-linux-x86_64")
            .map(String::as_str),
        Some("1111111111111111111111111111111111111111111111111111111111111111")
    );
    assert_eq!(
        online
            .sha256_sums
            .get("switchboard-win64.exe")
            .map(String::as_str),
        Some("2222222222222222222222222222222222222222222222222222222222222222")
    );
    assert!(online.agent_verify_prompt.contains(&online.local_binary_sha256));
    assert!(online.agent_verify_prompt.contains("https://invram.ai/releases/v9.9.9"));

    // 2. Offline / unreachable endpoint gracefully returns 200 OK with local binary audit intact.
    let _g_offline_url =
        EnvVarGuard::set("SWITCHBOARD_UPDATE_URL", "http://127.0.0.1:1/unreachable");
    let offline_resp = gw
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/check-updates")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("offline check-updates");
    drop(_g_offline_url);

    assert_eq!(offline_resp.status(), StatusCode::OK);
    let offline: UpdateCheckResponse = serde_json::from_slice(
        &offline_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse offline UpdateCheckResponse");
    assert!(!offline.checked_online);
    assert!(!offline.update_available);
    assert_eq!(offline.local_binary_sha256, online.local_binary_sha256);
    assert_eq!(offline.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
    assert!(!offline.note.is_empty());
    assert!(offline
        .agent_verify_prompt
        .contains(&offline.local_binary_sha256));

    // Brief yield to let ephemeral sockets tear down cleanly.
    tokio::time::sleep(Duration::from_millis(10)).await;
}

#[tokio::test]
async fn qa_phase2c_universal_preflight_http_ollama_and_path_guard_403() {
    use invram_switchboard::core::agent_api::{
        PreflightLevel, VramPreflightRequest, VramPreflightResponse,
    };
    use tempfile::TempDir;

    let allowed_dir = TempDir::new().expect("create allowed model dir");

    // Mock Ollama daemon serving `/api/tags` with a 2048 MiB tag.
    let mock_ollama = Router::new().route(
        "/api/tags",
        get(|| async move {
            Json(json!({
                "models": [
                    {
                        "name": "qwen-coder:7b",
                        "size": 2_147_483_648u64,
                        "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"}
                    }
                ]
            }))
        }),
    );
    let (ollama_port, _h_ollama) = spawn_router(mock_ollama).await;

    let agent_router = {
        let _env_guard = env_lock().lock().await;
        let _g_ollama = EnvVarGuard::set(
            "SWITCHBOARD_OLLAMA_URL",
            format!("http://127.0.0.1:{ollama_port}"),
        );
        build_agent_router(AgentServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![allowed_dir.path().to_path_buf()],
            engram_dirs: vec![],
            invram_bin: None,
        })
        .expect("build agent router")
    };

    let (agent_port, _h_agent) = spawn_router(agent_router).await;
    let gw = {
        let _env_guard = env_lock().lock().await;
        build_gateway_router(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };

    // 1. Running HTTP server attach (`http://127.0.0.1:1234`, e.g. LM Studio / vLLM) -> 200 OK Green (0 extra VRAM).
    let http_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/deploy/preflight")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&VramPreflightRequest {
                        gpu_index: 0,
                        gpu_indices: Vec::new(),
                        model_path: "http://127.0.0.1:1234".into(),
                        max_seq_len: 32_768,
                        engram: EngramSelection::None,
                    })
                    .expect("ser"),
                ))
                .expect("req"),
        )
        .await
        .expect("http preflight resp");
    assert_eq!(http_resp.status(), StatusCode::OK);
    let http_pf: VramPreflightResponse = serde_json::from_slice(
        &http_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse http preflight");
    assert_eq!(http_pf.level, PreflightLevel::Green);
    assert_eq!(http_pf.estimated_weights_mib, 0);
    assert_eq!(http_pf.estimated_kv_mib, 0);
    assert_eq!(http_pf.engram_gpu_vram_mib, 0);

    // 2. Invalid HTTP URL with embedded credentials -> 400 Bad Request (0 SSRF).
    let bad_http_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/deploy/preflight")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&VramPreflightRequest {
                        gpu_index: 0,
                        gpu_indices: Vec::new(),
                        model_path: "http://user:pass@127.0.0.1:1234".into(),
                        max_seq_len: 32_768,
                        engram: EngramSelection::None,
                    })
                    .expect("ser"),
                ))
                .expect("req"),
        )
        .await
        .expect("bad http preflight resp");
    assert_eq!(bad_http_resp.status(), StatusCode::BAD_REQUEST);

    // 3. Clean mock Ollama tag (`qwen-coder:7b`) -> 200 OK with 2048 MiB estimate & 0 MiB Engram VRAM.
    let ollama_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/deploy/preflight")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&VramPreflightRequest {
                        gpu_index: 0,
                        gpu_indices: Vec::new(),
                        model_path: "qwen-coder:7b".into(),
                        max_seq_len: 32_768,
                        engram: EngramSelection::None,
                    })
                    .expect("ser"),
                ))
                .expect("req"),
        )
        .await
        .expect("ollama preflight resp");
    assert_eq!(ollama_resp.status(), StatusCode::OK);
    let ollama_pf: VramPreflightResponse = serde_json::from_slice(
        &ollama_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse ollama preflight");
    assert_eq!(ollama_pf.estimated_weights_mib, 2048);
    assert_eq!(ollama_pf.engram_gpu_vram_mib, 0);

    // 4. Escaped / outside filesystem paths MUST still return 403 Forbidden (`PathGuard`).
    for escaped in ["../secret.g8d", "/tmp/outside/secret.gguf"] {
        let esc_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/deploy/preflight")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_string(&VramPreflightRequest {
                            gpu_index: 0,
                            gpu_indices: Vec::new(),
                            model_path: escaped.into(),
                            max_seq_len: 32_768,
                            engram: EngramSelection::None,
                        })
                        .expect("ser"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("escaped preflight resp");
        assert_eq!(
            esc_resp.status(),
            StatusCode::FORBIDDEN,
            "escaped path `{escaped}` must return 403 Forbidden"
        );
    }
}

#[tokio::test]
async fn qa_phase2c_g8d1_header_embed_exclusion_and_pack_deduplication() {
    use invram_switchboard::agent::inventory::{
        compute_g8d_gpu_weight_bytes, estimate_kv_cache_mib,
    };
    use invram_switchboard::core::agent_api::AgentInventoryResponse;
    use tempfile::TempDir;

    // 1. Build a synthetic G8D1 pack directory (depth 0: tokenizer.json + 1 `.g8d` file).
    let pack_dir = TempDir::new().expect("create pack dir");
    std::fs::write(pack_dir.path().join("tokenizer.json"), b"{}").expect("write tokenizer");

    let hdr_json = serde_json::to_vec(&json!({
        "format_version": 1,
        "tensors": {
            "embed.weight": { "nbytes": 2_147_483_648u64 },
            "model.embed_tokens.weight": { "nbytes": 1_073_741_824u64 },
            "layers.0.attn.q_proj": { "nbytes": 536_870_912u64 },
            "layers.0.mlp.gate_proj": { "nbytes": 536_870_912u64 }
        }
    }))
    .expect("serialize G8D1 header");

    let mut g8d_bytes = Vec::with_capacity(16 + hdr_json.len());
    g8d_bytes.extend_from_slice(b"G8D1");
    g8d_bytes.extend_from_slice(&0u32.to_le_bytes());
    g8d_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    g8d_bytes.extend_from_slice(&hdr_json);

    let g8d_file = pack_dir.path().join("Demo-27B-12GB.g8d");
    std::fs::write(&g8d_file, &g8d_bytes).expect("write G8D1 file");

    // 2. Verify CPU-mmap'd embeddings are excluded (`512 + 512 = 1024 MiB`, excluding 3072 MiB embeddings).
    let gpu_bytes = compute_g8d_gpu_weight_bytes(&g8d_file);
    assert_eq!(gpu_bytes, 1_073_741_824);
    assert_eq!(compute_g8d_gpu_weight_bytes(pack_dir.path()), 1_073_741_824);

    // 3. Verify piecewise tiered KV cache estimates (`ORD-013`).
    assert_eq!(estimate_kv_cache_mib(4_096, None), 32);
    assert_eq!(estimate_kv_cache_mib(16_384, None), 64);
    assert_eq!(estimate_kv_cache_mib(32_768, None), 96);
    assert_eq!(estimate_kv_cache_mib(65_536, None), 128);
    assert_eq!(estimate_kv_cache_mib(262_144, None), 160);
    assert_eq!(estimate_kv_cache_mib(1_048_576, None), 192);

    // 4. Verify GET /api/nodes/local/inventory deduplicates the `.g8d` pack (1 entry, NOT 2!)
    //    and uses the `.g8d` file stem at depth 0 with exact GPU-resident `estimated_vram_mib`.
    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![pack_dir.path().to_path_buf()],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build agent router");
    let (agent_port, _h_agent) = spawn_router(agent_router).await;
    let gw = {
        let _env_guard = env_lock().lock().await;
        build_gateway_router(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };

    let inv_resp = gw
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/nodes/local/inventory")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("inventory resp");
    assert_eq!(inv_resp.status(), StatusCode::OK);
    let inv: AgentInventoryResponse = serde_json::from_slice(
        &inv_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse AgentInventoryResponse");

    let g8d_models: Vec<_> = inv
        .models
        .iter()
        .filter(|m| m.provider == ProviderKind::InvramNative)
        .collect();
    assert_eq!(
        g8d_models.len(),
        1,
        "pack dir + inner .g8d must be deduplicated into 1 entry, got: {g8d_models:?}"
    );
    assert_eq!(g8d_models[0].name, "Demo-27B-12GB");
    assert_eq!(g8d_models[0].estimated_vram_mib, 1024);
}

#[tokio::test]
async fn qa_phase2d_profiles_pause_resume_kv_prewarm_and_zero_retention_wipe() {
    let _env_guard = env_lock().lock().await;
    use invram_switchboard::gateway::presets::{
        ProfileActivateResponse, ProfilePauseResponse, ProfilesStateResponse, UiChatMessage,
    };
    use tempfile::TempDir;

    // 1. Recording mock inference worker capturing every `/v1/chat/completions` body
    //    so we can verify exact silent `max_tokens: 1, stream: false` KV prefix pre-warm payloads.
    let recorded_requests = Arc::new(Mutex::new(Vec::<Value>::new()));
    let rec_c = Arc::clone(&recorded_requests);
    let recording_worker = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = Arc::clone(&rec_c);
            async move {
                rec.lock().expect("lock").push(body.clone());
                let model = body["model"].as_str().unwrap_or("coder-35b").to_string();
                Json(json!({
                    "id": "chatcmpl-p2d",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "acknowledged"
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 1, "total_tokens": 17}
                }))
            }
        }),
    );
    let (worker_port, _h_worker) = spawn_router(recording_worker).await;

    // 2. Mock local agent supporting `/agent/unload` and `/agent/deploy` across pause/resume.
    let deploy_seq = Arc::new(AtomicUsize::new(0));
    let unload_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let ds_c = Arc::clone(&deploy_seq);
    let ul_c = Arc::clone(&unload_ids);
    let mock_agent = Router::new()
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let ul = Arc::clone(&ul_c);
                async move {
                    ul.lock().expect("lock").push(req.worker_id.clone());
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4096),
                    })
                }
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let seq = ds_c.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    let worker = make_worker(
                        &format!("w-coder-resumed-{seq}"),
                        &req.model_name,
                        worker_port,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    Json(DeployResponse { worker })
                }
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    // 3. Isolated TempDir persistence file via `SWITCHBOARD_PROFILES_PATH`.
    let persist_dir = TempDir::new().expect("create persist dir");
    let nested_dir = persist_dir.path().join("cfg");
    let profiles_path = nested_dir.join("profiles_state.json");

    let state = {
        let _g_profiles = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_path);
        GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };

    state.register_worker(
        "local",
        &make_worker(
            "w-coder-initial",
            "coder-35b",
            worker_port,
            Some(SlotAlias::Coder),
            32_768,
            false,
            true,
        ),
        true,
    );

    let gw = build_gateway_router_with_state(state.clone());
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // Calling resume when not paused must return 409 Conflict.
    let resume_409 = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/resume"))
        .send()
        .await
        .expect("resume while not paused");
    assert_eq!(resume_409.status(), StatusCode::CONFLICT);

    // 4. Save "Coding Setup" capturing live worker + playground chat transcript.
    let saved_chat = vec![
        UiChatMessage {
            role: "user".into(),
            content: "Keep my Rust async lock-free checklist ready.".into(),
            thinking: None,
            model: Some("coder".into()),
            timestamp_ms: Some(1_735_000_001),
        },
        UiChatMessage {
            role: "assistant".into(),
            content: "Checklist saved for Coding Setup.".into(),
            thinking: Some("Verified slot bindings.".into()),
            model: Some("coder-35b".into()),
            timestamp_ms: Some(1_735_000_002),
        },
    ];
    let save_coding: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .json(&json!({
            "id": "coding-setup",
            "name": "Coding Setup",
            "description": "Primary Rust coding rig",
            "capture_live": true,
            "include_routing": true,
            "chat_messages": saved_chat
        }))
        .send()
        .await
        .expect("save Coding Setup")
        .json()
        .await
        .expect("parse save Coding Setup");
    assert!(save_coding.checkpoint_context_enabled);
    assert_eq!(save_coding.active_profile_id.as_deref(), Some("coding-setup"));

    // 5. Send real OpenAI `/v1/chat/completions` AND Anthropic `/v1/messages` traffic so
    //    Switchboard captures live conversation prefixes for `coder`.
    let (st_oai, _) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "coder",
            "messages": [
                {"role": "system", "content": "You are a systems Rust engineer."},
                {"role": "user", "content": "Refactor switchboard lock-free ring buffer prefix."}
            ]
        }),
    )
    .await;
    assert_eq!(st_oai, StatusCode::OK);

    let anth_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/messages"))
        .json(&json!({
            "model": "coder",
            "max_tokens": 64,
            "system": "Anthropic coding harness",
            "messages": [
                {"role": "user", "content": "Verify anthropic 6-event sse context checkpoint."}
            ]
        }))
        .send()
        .await
        .expect("send anthropic /v1/messages");
    assert_eq!(anth_resp.status(), StatusCode::OK);

    // 6. Pause & Free GPUs (`POST /api/profiles/pause`).
    let pause_resp: ProfilePauseResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/pause"))
        .json(&json!({
            "chat_messages": saved_chat
        }))
        .send()
        .await
        .expect("pause GPUs")
        .json()
        .await
        .expect("parse pause response");
    assert!(pause_resp.errors.is_empty());
    assert!(pause_resp.checkpoint_saved);
    assert!(
        pause_resp
            .checkpointed_slots
            .iter()
            .any(|s| s == "coder" || s == "default"),
        "expected checkpointed slot, got {:?}",
        pause_resp.checkpointed_slots
    );
    assert_eq!(pause_resp.unloaded_workers, vec!["w-coder-initial"]);
    assert!(pause_resp.state.is_paused);
    assert!(pause_resp.state.paused_has_checkpoint);
    assert_eq!(state.health_snapshot().active_workers, 0);

    // Verify private atomic disk persistence & Unix 0600 / 0700 permissions!
    assert!(profiles_path.exists(), "profiles_state.json must exist on disk");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let file_mode = std::fs::metadata(&profiles_path)
            .expect("stat profiles file")
            .permissions()
            .mode()
            & 0o777;
        let dir_mode = std::fs::metadata(&nested_dir)
            .expect("stat profiles dir")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600, "profiles file must have 0600 permissions");
        assert_eq!(dir_mode, 0o700, "profiles dir must have 0700 permissions");
    }

    // 7. Create & activate 0-worker "Video Gen — Free GPU" profile.
    let free_state: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .json(&json!({
            "id": "video-gen-free-gpu",
            "name": "Video Gen — Free GPU",
            "description": "Zero models loaded for ComfyUI / DaVinci",
            "empty_free_gpu": true
        }))
        .send()
        .await
        .expect("create Free GPU profile")
        .json()
        .await
        .expect("parse Free GPU profile");
    assert!(free_state
        .profiles
        .iter()
        .any(|p| p.preset.id == "video-gen-free-gpu" && p.is_free_gpu_profile));

    let act_free: ProfileActivateResponse = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/profiles/video-gen-free-gpu/activate"
        ))
        .json(&json!({}))
        .send()
        .await
        .expect("activate Free GPU profile")
        .json()
        .await
        .expect("parse Free GPU activate");
    assert!(act_free.errors.is_empty());
    assert!(act_free.deployed.is_empty());
    assert_eq!(state.health_snapshot().active_workers, 0);

    // 8. Re-activate "Coding Setup" -> must re-deploy worker, fire silent KV pre-warm
    //    (`max_tokens: 1, stream: false`) with captured conversation prefix, and restore chat!
    recorded_requests.lock().expect("lock").clear();
    let act_coding: ProfileActivateResponse = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/profiles/coding-setup/activate"
        ))
        .json(&json!({}))
        .send()
        .await
        .expect("re-activate Coding Setup")
        .json()
        .await
        .expect("parse re-activate Coding Setup");
    assert!(act_coding.errors.is_empty(), "errors: {:?}", act_coding.errors);
    assert_eq!(act_coding.deployed.len(), 1);
    assert!(act_coding.checkpoint_restored);
    assert!(
        !act_coding.prewarmed_slots.is_empty(),
        "expected prewarmed_slots to be populated"
    );
    assert_eq!(act_coding.restored_chat_messages, saved_chat);

    {
        let prewarms = recorded_requests.lock().expect("lock");
        let matching_prewarm = prewarms.iter().find(|req| {
            req["max_tokens"] == 1
                && req["stream"] == false
                && req.to_string().contains("Verify anthropic 6-event sse context checkpoint.")
        });
        assert!(
            matching_prewarm.is_some(),
            "expected silent max_tokens=1 stream=false KV pre-warm with captured prefix, got: {prewarms:?}"
        );
    }

    // 9. Pause again and test 1-click `POST /api/profiles/resume` restoring worker + KV pre-warm!
    let pause2: ProfilePauseResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/pause"))
        .json(&json!({ "chat_messages": saved_chat }))
        .send()
        .await
        .expect("pause 2")
        .json()
        .await
        .expect("parse pause 2");
    assert!(pause2.state.is_paused);

    recorded_requests.lock().expect("lock").clear();
    let resumed: ProfileActivateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/resume"))
        .send()
        .await
        .expect("resume session")
        .json()
        .await
        .expect("parse resume response");
    assert!(resumed.errors.is_empty());
    assert_eq!(resumed.deployed.len(), 1);
    assert!(resumed.checkpoint_restored);
    assert!(!resumed.state.is_paused);
    assert_eq!(resumed.restored_chat_messages, saved_chat);
    assert!(
        recorded_requests
            .lock()
            .expect("lock")
            .iter()
            .any(|r| r["max_tokens"] == 1 && r["stream"] == false),
        "resume must trigger silent KV prefix pre-warm"
    );

    // 10. Zero-retention wipe: toggle `checkpoint_context_enabled = false` -> immediate wipe in
    //     API response AND persisted disk JSON, and sticky preference survives state reload!
    let wiped_state: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "checkpoint_context_enabled": false }))
        .send()
        .await
        .expect("disable checkpointing")
        .json()
        .await
        .expect("parse wiped state");
    assert!(!wiped_state.checkpoint_context_enabled);
    assert!(!wiped_state.paused_has_checkpoint);
    for prof in &wiped_state.profiles {
        assert!(!prof.has_checkpoint, "profile `{}` must be wiped", prof.preset.id);
        assert!(prof.checkpoint_slots.is_empty());
        assert!(prof.chat_messages.is_empty());
    }

    let disk_json_text = std::fs::read_to_string(&profiles_path).expect("read disk JSON");
    assert!(
        !disk_json_text.contains("Verify anthropic 6-event sse context checkpoint.")
            && !disk_json_text.contains("Keep my Rust async lock-free checklist ready."),
        "zero-retention wipe must purge all conversation prefixes & chat transcripts from disk"
    );
    let disk_val: Value = serde_json::from_str(&disk_json_text).expect("parse disk JSON");
    assert_eq!(disk_val["checkpoint_context_enabled"], false);
    for p in disk_val["profiles"].as_array().expect("profiles array") {
        assert!(p["slot_prefixes"].as_object().expect("map").is_empty());
        assert!(p["chat_messages"].as_array().expect("arr").is_empty());
    }

    // Verify sticky preference survives a fresh GatewayState reload from disk!
    let reloaded = {
        let _g_profiles = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_path);
        GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };
    let reloaded_state = reloaded.profiles_state();
    assert!(!reloaded_state.checkpoint_context_enabled);
    assert!(reloaded_state
        .profiles
        .iter()
        .any(|p| p.preset.id == "coding-setup" && !p.has_checkpoint));
}

#[tokio::test]
async fn qa_phase2e_multi_replica_least_busy_rr_and_ocr_vision_fallback() {
    // 1. Spawn 3 replicas sharing the same model_name & slot (`coder`).
    //    Replica 1 has a toggleable hold barrier to test least-busy routing under load.
    let hold_r1 = Arc::new(AtomicBool::new(false));
    let r1_entered = Arc::new(Notify::new());
    let r1_release = Arc::new(Notify::new());
    let hold_r1_c = Arc::clone(&hold_r1);
    let r1_entered_c = Arc::clone(&r1_entered);
    let r1_release_c = Arc::clone(&r1_release);

    let r1_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let hold = Arc::clone(&hold_r1_c);
            let entered = Arc::clone(&r1_entered_c);
            let release = Arc::clone(&r1_release_c);
            async move {
                if hold.load(Ordering::SeqCst) {
                    entered.notify_one();
                    release.notified().await;
                }
                let model = body["model"].as_str().unwrap_or("packed-35b").to_string();
                Json(json!({
                    "id": "chatcmpl-rep-1",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "handled-by:rep-1"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                }))
            }
        }),
    );
    let (p_r1, _h1) = spawn_router(r1_router).await;
    let (p_r2, _h2) = spawn_router(make_tagged_chat_worker("rep-2")).await;
    let (p_r3, _h3) = spawn_router(make_tagged_chat_worker("rep-3")).await;

    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    let w1 = make_worker(
        "w-rep-1",
        "packed-35b",
        p_r1,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    let w2 = make_worker(
        "w-rep-2",
        "packed-35b",
        p_r2,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    let w3 = make_worker(
        "w-rep-3",
        "packed-35b",
        p_r3,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    state.register_worker("local", &w1, true);
    state.register_worker("local", &w2, false);
    state.register_worker("local", &w3, false);

    let gw = build_gateway_router_with_state(state.clone());
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 6 sequential requests must round-robin evenly (2 each across all 3 replicas).
    let mut hits = std::collections::BTreeMap::<String, usize>::new();
    for i in 0..6 {
        let (st, body) = send_chat(
            &client,
            gw_port,
            json!({
                "model": "coder",
                "messages": [{"role": "user", "content": format!("rr turn {i}")}]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let tag = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        *hits.entry(tag).or_insert(0) += 1;
    }
    assert_eq!(hits.get("handled-by:rep-1").copied(), Some(2));
    assert_eq!(hits.get("handled-by:rep-2").copied(), Some(2));
    assert_eq!(hits.get("handled-by:rep-3").copied(), Some(2));

    // Hold replica 1 in-flight, then verify concurrent requests skip saturated replica 1.
    hold_r1.store(true, Ordering::SeqCst);
    let client_hold = client.clone();
    let held_task = tokio::spawn(async move {
        let mut selected_r1 = false;
        // Direct worker_id or loop until rep-1 picks up (direct model or next RR turn).
        for _ in 0..4 {
            let resp = client_hold
                .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
                .json(&json!({
                    "model": "w-rep-1",
                    "messages": [{"role": "user", "content": "hold rep-1"}]
                }))
                .send()
                .await
                .expect("held request");
            let val: Value = resp.json().await.expect("held json");
            if val["choices"][0]["message"]["content"] == "handled-by:rep-1" {
                selected_r1 = true;
                break;
            }
        }
        selected_r1
    });
    r1_entered.notified().await;

    let mut busy_hits = Vec::new();
    for i in 0..4 {
        let (st, body) = send_chat(
            &client,
            gw_port,
            json!({
                "model": "coder",
                "messages": [{"role": "user", "content": format!("concurrent {i}")}]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let tag = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        busy_hits.push(tag);
    }
    assert!(
        busy_hits.iter().all(|t| t != "handled-by:rep-1"),
        "least-busy load balancer must skip saturated rep-1, got: {busy_hits:?}"
    );
    assert!(busy_hits.iter().any(|t| t == "handled-by:rep-2"));
    assert!(busy_hits.iter().any(|t| t == "handled-by:rep-3"));

    r1_release.notify_one();
    assert!(held_task.await.expect("join held task"));

    // Confirm transparent routing feed recorded `[replica load-balance` decisions.
    let routing_state: RoutingStateResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .send()
        .await
        .expect("get routing")
        .json()
        .await
        .expect("parse routing");
    assert!(
        routing_state
            .feed
            .iter()
            .any(|e| e.decision.reason.contains("[replica load-balance")),
        "routing feed must record replica load-balance reason"
    );

    // 2. Companion `ocr` <-> `vision` seamless fallback:
    //    Case A: `vision` bound, `ocr` unbound -> requesting `ocr` routes to `vision`.
    let (p_vis, _hv) = spawn_router(make_tagged_chat_worker("vision-companion")).await;
    let state_a = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    state_a.register_worker(
        "local",
        &make_worker(
            "w-vis-only",
            "vision-8b",
            p_vis,
            Some(SlotAlias::Vision),
            32_768,
            true,
            true,
        ),
        true,
    );
    let (gw_a_port, _h_gwa) = spawn_router(build_gateway_router_with_state(state_a)).await;
    let (st, body) = send_chat(
        &client,
        gw_a_port,
        json!({
            "model": "ocr",
            "messages": [{"role": "user", "content": "Extract invoice text"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "handled-by:vision-companion"
    );

    //    Case B: `ocr` bound (supports_vision=true), `vision` unbound -> requesting `vision`
    //    AND sending multimodal `image_url` to `default` both route seamlessly to `ocr`.
    let (p_ocr, _ho) = spawn_router(make_tagged_chat_worker("ocr-companion")).await;
    let (p_def, _hd) = spawn_router(make_tagged_chat_worker("text-default")).await;
    let state_b = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    state_b.register_worker(
        "local",
        &make_worker(
            "w-def-text",
            "text-default",
            p_def,
            Some(SlotAlias::Default),
            32_768,
            false,
            true,
        ),
        true,
    );
    state_b.register_worker(
        "local",
        &make_worker(
            "w-ocr-only",
            "ocr-vl",
            p_ocr,
            Some(SlotAlias::Ocr),
            32_768,
            true,
            true,
        ),
        true,
    );
    let (gw_b_port, _h_gwb) = spawn_router(build_gateway_router_with_state(state_b)).await;
    let (st_v, body_v) = send_chat(
        &client,
        gw_b_port,
        json!({
            "model": "vision",
            "messages": [{"role": "user", "content": "Inspect diagram"}]
        }),
    )
    .await;
    assert_eq!(st_v, StatusCode::OK);
    assert_eq!(
        body_v["choices"][0]["message"]["content"],
        "handled-by:ocr-companion"
    );

    let (st_img, body_img) = send_chat(
        &client,
        gw_b_port,
        json!({
            "model": "default",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read screenshot"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st_img, StatusCode::OK);
    assert_eq!(
        body_img["choices"][0]["message"]["content"],
        "handled-by:ocr-companion"
    );
}

#[tokio::test]
async fn qa_phase2e_node_agent_models_load_reconfigure_and_red_delta_guard() {
    use invram_switchboard::core::agent_api::AgentInventoryResponse;
    use tempfile::TempDir;

    let tmp_models = TempDir::new().expect("tmp models");
    let tmp_engrams = TempDir::new().expect("tmp engrams");

    // Synthetic G8D1 pack with 512 MiB GPU weights + 1024 MiB excluded CPU embed.weight.
    let hdr_json = serde_json::to_vec(&json!({
        "format_version": 1,
        "tensors": {
            "embed.weight": { "nbytes": 1_073_741_824u64 },
            "layers.0.attn.q_proj": { "nbytes": 536_870_912u64 }
        }
    }))
    .expect("g8d header");
    let mut g8d_bytes = Vec::with_capacity(16 + hdr_json.len());
    g8d_bytes.extend_from_slice(b"G8D1");
    g8d_bytes.extend_from_slice(&0u32.to_le_bytes());
    g8d_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    g8d_bytes.extend_from_slice(&hdr_json);
    let model_file = tmp_models.path().join("QA-Phase2E-Pack.g8d");
    std::fs::write(&model_file, &g8d_bytes).expect("write synthetic g8d");

    let coding_engram = tmp_engrams.path().join("coding_qa.bin");
    std::fs::write(&coding_engram, b"mock-engram-bytes").expect("write coding engram");

    // 1. Authenticated Node Agent HTTP routes: `/agent/models`, `/agent/load` (403 traversal),
    //    and `/agent/reconfigure` (404 missing / 403 escaped engram).
    let token = generate_bearer_token_hex().expect("generate bearer token");
    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        bearer_token: Some(token.clone()),
        token_file: None,
        model_dirs: vec![tmp_models.path().to_path_buf()],
        engram_dirs: vec![tmp_engrams.path().to_path_buf()],
        invram_bin: None,
    })
    .expect("build authenticated agent router");

    // Missing Bearer on GET /agent/models -> 401 Unauthorized.
    let unauth = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/agent/models")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("unauth");
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Valid Bearer on GET /agent/models -> 200 OK matching inventory.
    let auth_models = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/agent/models")
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("auth models");
    assert_eq!(auth_models.status(), StatusCode::OK);
    let inv: AgentInventoryResponse = serde_json::from_slice(
        &auth_models.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("parse AgentInventoryResponse");
    assert!(inv
        .models
        .iter()
        .any(|m| m.name == "QA-Phase2E-Pack" && m.estimated_vram_mib == 512));

    // POST /agent/load with traversal path -> 403 Forbidden.
    let load_403 = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/agent/load")
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "../../etc/passwd",
                        "gpu": 0,
                        "kv_len": 8192,
                        "mtp": "on",
                        "engram": "none"
                    }))
                    .expect("json"),
                ))
                .expect("req"),
        )
        .await
        .expect("load 403");
    assert_eq!(load_403.status(), StatusCode::FORBIDDEN);

    // POST /agent/reconfigure on missing worker -> 404 Not Found.
    let reconf_404 = agent_router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/agent/reconfigure")
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "worker_id": "w-does-not-exist",
                        "max_seq_len": 65536
                    }))
                    .expect("json"),
                ))
                .expect("req"),
        )
        .await
        .expect("reconf 404");
    assert_eq!(reconf_404.status(), StatusCode::NOT_FOUND);

    // 2. Live Unix mock-binary E2E: deterministic `POST /agent/load` shorthand + live
    //    `reconfigure_worker` (422 Red delta VRAM guard preserving running worker -> relaxed
    //    200 OK respawn updating MTP/max_seq_len preserving exact worker_id & slot, ZERO `--park`).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        use invram_switchboard::agent::providers::invram_native::{
            DeployError, InvramNativeProvider, ReconfigureWorkerRequest,
        };
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::core::agent_api::{GpuTelemetry, PreflightLevel};
        use invram_switchboard::core::provider::ModelProvider;

        let mock_dir = TempDir::new().expect("mock bin dir");
        let argv_dir = mock_dir.path().join("argvs");
        std::fs::create_dir_all(&argv_dir).expect("mkdir argvs");
        let mock_bin = mock_dir.path().join("mock-invram-run");
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo \"invram-run 0.3.0-qa-mock\"\n  exit 0\nfi\nprintf '%s\\n' \"$@\" > \"{0}/.argv_$$.tmp\"\nmv \"{0}/.argv_$$.tmp\" \"{0}/argv_$$.txt\"\nexec sleep 60\n",
            argv_dir.display()
        );
        std::fs::write(&mock_bin, script).expect("write mock invram-run");
        std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod mock invram-run");

        // Pure-Rust background watcher: whenever mock-invram-run records `--port <P>`,
        // immediately bind an Axum `/health` responder on `127.0.0.1:<P>`.
        let recorded_argvs = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let spawned_handles = Arc::new(Mutex::new(Vec::<tokio::task::JoinHandle<()>>::new()));
        let watcher_stop = Arc::new(AtomicBool::new(false));
        let argv_dir_w = argv_dir.clone();
        let rec_w = Arc::clone(&recorded_argvs);
        let handles_w = Arc::clone(&spawned_handles);
        let stop_w = Arc::clone(&watcher_stop);
        let watcher_task = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = std::fs::read_dir(&argv_dir_w) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if !name.starts_with("argv_") || !seen.insert(name) {
                            continue;
                        }
                        if let Ok(content) = std::fs::read_to_string(entry.path()) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            let has_mtp = args.iter().any(|a| a == "--mtp");
                            rec_w.lock().expect("lock").push(args);
                            if let Some(p) = port {
                                if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new().route(
                                            "/health",
                                            get(move || async move {
                                                Json(json!({
                                                    "status": "ok",
                                                    "vram_weights_mib": 512.0,
                                                    "vram_kv_mib": 32.0,
                                                    "uva_host_mib": 0.0,
                                                    "has_mtp": has_mtp,
                                                    "has_engram": false,
                                                    "queue_depth": 0
                                                }))
                                            }),
                                        );
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });

        let gpu_used_mib = Arc::new(Mutex::new(600u64));
        let gpu_used_c = Arc::clone(&gpu_used_mib);
        let guards = AgentPathGuards::new(
            vec![tmp_models.path().to_path_buf()],
            vec![tmp_engrams.path().to_path_buf()],
            Some(&mock_bin),
        );
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin.clone()),
            Arc::new(move || {
                let used = *gpu_used_c.lock().expect("lock");
                let total = 2048u64;
                vec![GpuTelemetry {
                    index: 0,
                    name: "Mock QA GPU 2GB".into(),
                    total_vram_mib: total,
                    used_vram_mib: used,
                    free_vram_mib: total.saturating_sub(used),
                    temperature_c: Some(45),
                    power_watts: Some(42.5),
                    util_pct: Some(12),
                    is_unified_memory: false,
                }]
            }),
        )
        .expect("create provider");

        let deployed = provider
            .deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_file.display().to_string(),
                model_name: "qa-reconf-model".into(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: Some(SlotAlias::Coder),
                engram: EngramSelection::None,
                max_seq_len: 4_096,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("deploy mock worker");
        let orig_wid = deployed.worker_id.clone();
        let orig_pid = deployed.pid;
        assert_eq!(deployed.slot, Some(SlotAlias::Coder));
        assert!(deployed.mtp_enabled);
        assert_eq!(deployed.max_seq_len, 4_096);

        // Push GPU pressure high -> delta preflight must return PreflightRed (HTTP 422)
        // WITHOUT stopping or mutating the live worker!
        *gpu_used_mib.lock().expect("lock") = 2_400;
        let red_err = provider
            .reconfigure_worker(ReconfigureWorkerRequest {
                worker_id: orig_wid.clone(),
                engram: None,
                max_seq_len: Some(1_048_576),
                mtp: Some(false),
                no_think: None,
                drain_timeout_secs: Some(1),
            })
            .await
            .expect_err("expected PreflightRed on tight delta VRAM");
        match red_err {
            DeployError::PreflightRed(pf) => assert_eq!(pf.level, PreflightLevel::Red),
            DeployError::Other(e) => panic!("expected PreflightRed, got {e}"),
        }
        let still_live = provider.list_workers_with_live_health().await;
        assert_eq!(still_live.len(), 1);
        assert_eq!(still_live[0].worker_id, orig_wid);
        assert_eq!(still_live[0].pid, orig_pid);
        assert_eq!(still_live[0].max_seq_len, 4_096);
        assert!(still_live[0].mtp_enabled);

        // Relax GPU headroom -> live reconfigure updates MTP & max_seq_len preserving worker_id & slot!
        *gpu_used_mib.lock().expect("lock") = 600;
        let updated = provider
            .reconfigure_worker(ReconfigureWorkerRequest {
                worker_id: orig_wid.clone(),
                engram: None,
                max_seq_len: Some(65_536),
                mtp: Some(false),
                no_think: Some(true),
                drain_timeout_secs: Some(1),
            })
            .await
            .expect("live reconfigure 200 OK");
        assert_eq!(updated.worker_id, orig_wid);
        assert_eq!(updated.slot, Some(SlotAlias::Coder));
        assert_eq!(updated.max_seq_len, 65_536);
        assert!(!updated.mtp_enabled);
        assert!(!updated.thinking_enabled);
        assert_eq!(updated.engram_gpu_vram_mib, 0);

        // Verify spawned CLI flags: --no-mtp, --max-seq-len 65536, --no-think, and ZERO `--park`!
        let argvs = recorded_argvs.lock().expect("lock").clone();
        assert!(argvs.len() >= 2);
        let second = &argvs[1];
        assert!(second.iter().any(|a| a == "--no-mtp"));
        assert!(second.iter().any(|a| a == "--no-think"));
        assert!(second.windows(2).any(|w| w == ["--max-seq-len", "65536"]));
        assert!(
            argvs.iter().all(|argv| !argv.iter().any(|a| a == "--park")),
            "invram-run v0.3.0 must NEVER receive unverified --park flag"
        );

        let _ = provider.unload_worker(&orig_wid).await;

        // Also exercise HTTP `POST /agent/load` shorthand against `build_agent_router` when a
        // host GPU is detected (e.g. local RTX 4060 workstation).
        if !invram_switchboard::agent::platform::collect_gpu_telemetry().is_empty() {
            let live_agent = build_agent_router(AgentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                bearer_token: None,
                token_file: None,
                model_dirs: vec![tmp_models.path().to_path_buf()],
                engram_dirs: vec![tmp_engrams.path().to_path_buf()],
                invram_bin: Some(mock_bin.clone()),
            })
            .expect("live agent router");
            let load_ok = live_agent
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/agent/load")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&json!({
                                "model": model_file.display().to_string(),
                                "gpu": 0,
                                "slot": "fast",
                                "kv_len": 16384,
                                "mtp": "on",
                                "engram": "none"
                            }))
                            .expect("json"),
                        ))
                        .expect("req"),
                )
                .await
                .expect("load shorthand");
            assert_eq!(load_ok.status(), StatusCode::OK);
            let loaded: DeployResponse = serde_json::from_slice(
                &load_ok.into_body().collect().await.expect("b").to_bytes(),
            )
            .expect("parse DeployResponse");
            assert_eq!(loaded.worker.model_name, "QA-Phase2E-Pack");
            assert_eq!(loaded.worker.slot, Some(SlotAlias::Fast));
            assert_eq!(loaded.worker.max_seq_len, 16_384);
            assert!(loaded.worker.mtp_enabled);

            // Clean unload of the shorthand-loaded worker.
            let _ = live_agent
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/agent/unload")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&UnloadRequest {
                                worker_id: loaded.worker.worker_id,
                            })
                            .expect("json"),
                        ))
                        .expect("req"),
                )
                .await;
        }

        watcher_stop.store(true, Ordering::SeqCst);
        let _ = watcher_task.await;
        for h in spawned_handles.lock().expect("lock").drain(..) {
            h.abort();
        }
    }
}

#[tokio::test]
async fn qa_phase2e_park_auto_wake_manual_wake_and_pack_replica() {
    use invram_switchboard::core::agent_api::{
        PreflightLevel, VramPreflightRequest, VramPreflightResponse,
    };
    use invram_switchboard::gateway::api_handlers::{
        ParkWorkerResponse, ParkedWorkersResponse, RemoveParkedWorkerResponse,
    };

    let recorded_chats = Arc::new(Mutex::new(Vec::<Value>::new()));
    let chats_c = Arc::clone(&recorded_chats);
    let chat_worker = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = Arc::clone(&chats_c);
            async move {
                rec.lock().expect("lock").push(body.clone());
                let model = body["model"].as_str().unwrap_or("g8d-park-35b").to_string();
                Json(json!({
                    "id": "chatcmpl-park",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "awake-and-ready"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
                }))
            }
        }),
    );
    let (worker_port, _h_chat) = spawn_router(chat_worker).await;

    let agent_workers = Arc::new(Mutex::new(Vec::<WorkerInfo>::new()));
    let deploy_reqs = Arc::new(Mutex::new(Vec::<DeployRequest>::new()));
    let unload_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let seq_counter = Arc::new(AtomicUsize::new(1));

    let aw_status = Arc::clone(&agent_workers);
    let aw_deploy = Arc::clone(&agent_workers);
    let aw_unload = Arc::clone(&agent_workers);
    let dr_c = Arc::clone(&deploy_reqs);
    let ul_c = Arc::clone(&unload_ids);
    let sc_c = Arc::clone(&seq_counter);

    let mock_agent = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = aw_status.lock().expect("lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: "linux".into(),
                            arch: "x86_64".into(),
                            hostname: "local".into(),
                            cpu_cores: 8,
                            ram_total_mib: 65536,
                            ram_free_mib: 32768,
                        },
                        gpus: vec![],
                        workers,
                        uptime_secs: 99,
                    })
                }
            }),
        )
        .route(
            "/agent/preflight",
            post(|Json(req): Json<VramPreflightRequest>| async move {
                Json(VramPreflightResponse {
                    level: PreflightLevel::Green,
                    gpu_index: req.gpu_index,
                    gpu_indices: Vec::new(),
                    gpu_total_mib: 24_576,
                    currently_used_mib: 4_096,
                    estimated_weights_mib: 4_096,
                    estimated_kv_mib: 128,
                    engram_gpu_vram_mib: 0,
                    projected_total_mib: 8_320,
                    projected_free_mib: 16_256,
                    conflicting_worker_ids: vec![],
                    message: "Green: replica fits comfortably".into(),
                })
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let aw = Arc::clone(&aw_deploy);
                let dr = Arc::clone(&dr_c);
                let seq = sc_c.fetch_add(1, Ordering::SeqCst);
                async move {
                    dr.lock().expect("lock").push(req.clone());
                    let worker = make_worker(
                        &format!("w-g8d-{seq}"),
                        &req.model_name,
                        worker_port,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    aw.lock().expect("lock").push(worker.clone());
                    Json(DeployResponse { worker })
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let aw = Arc::clone(&aw_unload);
                let ul = Arc::clone(&ul_c);
                async move {
                    ul.lock().expect("lock").push(req.worker_id.clone());
                    aw.lock()
                        .expect("lock")
                        .retain(|w| w.worker_id != req.worker_id);
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4352),
                    })
                }
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };
    let initial = make_worker(
        "w-g8d-initial",
        "g8d-park-35b",
        worker_port,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    let mut external_ollama = make_worker(
        "w-ollama-ext",
        "qwen2.5:7b",
        worker_port,
        None,
        8_192,
        false,
        true,
    );
    external_ollama.provider = ProviderKind::Ollama;

    agent_workers.lock().expect("lock").push(initial.clone());
    state.register_worker("local", &initial, true);
    state.register_worker("local", &external_ollama, false);

    let gw = build_gateway_router_with_state(state.clone());
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 1. Pack-replica on external Ollama worker -> 400 InvalidFlag (exclusive to .g8d).
    let ext_pack = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/w-ollama-ext/pack-replica"
        ))
        .send()
        .await
        .expect("pack replica external");
    assert_eq!(ext_pack.status(), StatusCode::BAD_REQUEST);

    // 2. Pack-replica on native `.g8d` worker with empty body -> 200 OK, allow_multi_model=true,
    //    registered without overwriting healthy `coder` slot binding.
    let pack_resp = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/w-g8d-initial/pack-replica"
        ))
        .send()
        .await
        .expect("pack replica g8d");
    assert_eq!(pack_resp.status(), StatusCode::OK);
    let packed: DeployResponse = pack_resp.json().await.expect("parse packed replica");
    assert_eq!(packed.worker.model_name, "g8d-park-35b");
    assert_eq!(packed.worker.slot, Some(SlotAlias::Coder));
    assert!(deploy_reqs.lock().expect("lock").last().unwrap().allow_multi_model);

    // Remove auxiliary workers so parking `w-g8d-initial` leaves 0 live agent workers.
    state.remove_worker("w-ollama-ext");
    let _ = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/{}/unload",
            packed.worker.worker_id
        ))
        .send()
        .await
        .expect("unload replica");
    assert_eq!(agent_workers.lock().expect("lock").len(), 1);

    // Send a chat turn first so Switchboard captures a prefix for silent KV pre-warm on wake.
    let (st_pre, _) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "Remember this KV prefix before parking."}]
        }),
    )
    .await;
    assert_eq!(st_pre, StatusCode::OK);

    // 3. Park `w-g8d-initial` -> 200 OK, 0 live agent workers, appears in GET /api/workers/parked.
    let park_resp = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/w-g8d-initial/park"
        ))
        .send()
        .await
        .expect("park worker");
    assert_eq!(park_resp.status(), StatusCode::OK);
    let parked_body: ParkWorkerResponse = park_resp.json().await.expect("parse park resp");
    assert_eq!(parked_body.parked.worker_id, "w-g8d-initial");
    assert_eq!(parked_body.released_vram_mib, Some(4352));
    assert_eq!(
        agent_workers.lock().expect("lock").len(),
        0,
        "parking must release 100% GPU VRAM leaving 0 live agent workers"
    );
    assert_eq!(state.health_snapshot().active_workers, 0);

    let listed: ParkedWorkersResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/workers/parked"))
        .send()
        .await
        .expect("list parked")
        .json()
        .await
        .expect("parse parked list");
    assert_eq!(listed.parked_workers.len(), 1);
    assert_eq!(listed.parked_workers[0].worker_id, "w-g8d-initial");

    // 4. Concurrent auto-wake on incoming `/v1/chat/completions` requests:
    //    both must succeed 200 OK while triggering strictly 1 `/agent/deploy`!
    let deploys_before_wake = deploy_reqs.lock().expect("lock").len();
    let (res_a, res_b) = tokio::join!(
        send_chat(
            &client,
            gw_port,
            json!({
                "model": "coder",
                "messages": [{"role": "user", "content": "Auto-wake from zero-VRAM park A"}]
            }),
        ),
        send_chat(
            &client,
            gw_port,
            json!({
                "model": "coder",
                "messages": [{"role": "user", "content": "Auto-wake from zero-VRAM park B"}]
            }),
        )
    );
    assert_eq!(res_a.0, StatusCode::OK, "auto-wake A body: {}", res_a.1);
    assert_eq!(res_b.0, StatusCode::OK, "auto-wake B body: {}", res_b.1);
    assert_eq!(
        res_a.1["choices"][0]["message"]["content"],
        "awake-and-ready"
    );
    assert_eq!(
        res_b.1["choices"][0]["message"]["content"],
        "awake-and-ready"
    );
    assert_eq!(
        deploy_reqs.lock().expect("lock").len() - deploys_before_wake,
        1,
        "concurrent auto-wake must serialize through GraceQueue with strictly 1 deploy"
    );
    assert_eq!(agent_workers.lock().expect("lock").len(), 1);
    let woken_id = agent_workers.lock().expect("lock")[0].worker_id.clone();

    let listed_after_auto: ParkedWorkersResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/workers/parked"))
        .send()
        .await
        .expect("list parked after auto-wake")
        .json()
        .await
        .expect("parse parked");
    assert!(listed_after_auto.parked_workers.is_empty());

    // 5. Park again and test explicit manual `POST /api/workers/:id/wake` + silent KV pre-warm!
    let park2 = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/{woken_id}/park"
        ))
        .send()
        .await
        .expect("park 2");
    assert_eq!(park2.status(), StatusCode::OK);
    assert_eq!(agent_workers.lock().expect("lock").len(), 0);

    recorded_chats.lock().expect("lock").clear();
    let wake_resp = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/{woken_id}/wake"
        ))
        .send()
        .await
        .expect("manual wake");
    assert_eq!(wake_resp.status(), StatusCode::OK);
    let woken_deploy: DeployResponse = wake_resp.json().await.expect("parse wake deploy");
    assert_eq!(woken_deploy.worker.model_name, "g8d-park-35b");
    assert_eq!(agent_workers.lock().expect("lock").len(), 1);
    assert!(
        recorded_chats
            .lock()
            .expect("lock")
            .iter()
            .any(|r| r["max_tokens"] == 1 && r["stream"] == false),
        "manual wake must fire silent max_tokens=1 stream=false KV pre-warm"
    );

    // 6. Park once more and delete parked card via `DELETE /api/workers/parked/:id`.
    let w_last = woken_deploy.worker.worker_id;
    let park3 = client
        .post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/{w_last}/park"
        ))
        .send()
        .await
        .expect("park 3");
    assert_eq!(park3.status(), StatusCode::OK);

    let del_resp = client
        .delete(format!(
            "http://127.0.0.1:{gw_port}/api/workers/parked/{w_last}"
        ))
        .send()
        .await
        .expect("delete parked");
    assert_eq!(del_resp.status(), StatusCode::OK);
    let del_body: RemoveParkedWorkerResponse = del_resp.json().await.expect("parse del");
    assert!(del_body.removed);

    let del_404 = client
        .delete(format!(
            "http://127.0.0.1:{gw_port}/api/workers/parked/{w_last}"
        ))
        .send()
        .await
        .expect("delete parked missing");
    assert_eq!(del_404.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn qa_phase2e_updates_manifest_apply_security_gates_and_runtime_hot_pair() {
    let _env_guard = env_lock().lock().await;

    use invram_switchboard::gateway::updates::{
        compute_file_sha256, current_platform_target, ApplyUpdateResponse,
        PreInstallManifestResponse, RuntimeStatusResponse,
    };
    use tempfile::TempDir;

    let install_dir = TempDir::new().expect("install dir");
    let artifact_dir = TempDir::new().expect("artifact dir");
    let platform = current_platform_target();
    let asset_name = if cfg!(windows) {
        format!("invram-run-{platform}.exe")
    } else {
        format!("invram-run-{platform}")
    };

    let artifact_bytes = versioned_runtime().to_vec();
    let artifact_tmp = artifact_dir.path().join(&asset_name);
    std::fs::write(&artifact_tmp, &artifact_bytes).expect("write mock artifact");
    let exact_sha256 = compute_file_sha256(&artifact_tmp).expect("compute sha256");
    let wrong_sha256 = "0".repeat(64);

    // Spawn real Node Agent so `POST /agent/runtime` hot-registration & `GET /agent/runtime` are live!
    let _g_install = EnvVarGuard::set("SWITCHBOARD_RUNTIME_INSTALL_DIR", install_dir.path());
    let _g_loopback = EnvVarGuard::set("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", "1");

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build real agent router");
    let (agent_port, _h_agent) = spawn_router(agent_router).await;

    // Mock GitHub Releases + binary download server on loopback.
    let dl_bytes = artifact_bytes.clone();
    let asset_for_release = asset_name.clone();
    let sha_for_release = exact_sha256.clone();
    let dl_port_slot = Arc::new(OnceLock::<u16>::new());
    let dl_port_c = Arc::clone(&dl_port_slot);

    let mock_release_router = Router::new()
        .route(
            "/switchboard/latest",
            get(move || async move {
                Json(json!({
                    "tag_name": "v0.2.0",
                    "html_url": "https://github.com/invram-labs/invram-switchboard/releases/tag/v0.2.0",
                    "assets": [{
                        "name": format!("switchboard-{platform}"),
                        "browser_download_url": format!("https://github.com/invram-labs/invram-switchboard/releases/download/v0.2.0/switchboard-{platform}"),
                        "digest": format!("sha256:{}", "a".repeat(64))
                    }]
                }))
            }),
        )
        .route(
            "/runtime/latest",
            get(move || {
                let asset = asset_for_release.clone();
                let sha = sha_for_release.clone();
                let port = *dl_port_c.get().unwrap_or(&0);
                async move {
                    Json(json!({
                        "tag_name": "v0.3.0",
                        "html_url": "https://github.com/invram-labs/invram-run/releases/tag/v0.3.0",
                        "assets": [{
                            "name": asset,
                            "browser_download_url": format!("http://127.0.0.1:{port}/download/runtime"),
                            "digest": format!("sha256:{sha}")
                        }]
                    }))
                }
            }),
        )
        .route(
            "/download/runtime",
            get(move || {
                let bytes = dl_bytes.clone();
                async move { (StatusCode::OK, bytes) }
            }),
        );
    let (mock_port, _h_mock) = spawn_router(mock_release_router).await;
    let _ = dl_port_slot.set(mock_port);

    let _g_sb_url = EnvVarGuard::set(
        "SWITCHBOARD_UPDATE_URL",
        format!("http://127.0.0.1:{mock_port}/switchboard/latest"),
    );
    let _g_rt_url = EnvVarGuard::set(
        "SWITCHBOARD_RUNTIME_UPDATE_URL",
        format!("http://127.0.0.1:{mock_port}/runtime/latest"),
    );

    let gw = build_gateway_router(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088));
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 1. Click-triggered `POST /api/updates/manifest` returns verifiable candidates & prompt.
    let manifest_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/updates/manifest"))
        .send()
        .await
        .expect("manifest req");
    assert_eq!(manifest_resp.status(), StatusCode::OK);
    let manifest: PreInstallManifestResponse =
        manifest_resp.json().await.expect("parse manifest");
    assert_eq!(manifest.switchboard_audit.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
    assert!(manifest
        .candidates
        .iter()
        .any(|c| c.target == "switchboard"));
    let rt_cand = manifest
        .candidates
        .iter()
        .find(|c| c.target == "invram_run")
        .expect("invram_run candidate");
    assert_eq!(rt_cand.expected_sha256.as_deref(), Some(exact_sha256.as_str()));
    assert!(rt_cand.can_apply);
    assert!(manifest.agent_verify_prompt.contains(&exact_sha256));

    let download_url = format!("http://127.0.0.1:{mock_port}/download/runtime");

    // 2. Security gate: `user_approved: false` -> 400 Bad Request.
    let unapproved = client
        .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
        .json(&json!({
            "target": "invram_run",
            "download_url": download_url,
            "asset_name": asset_name,
            "expected_sha256": exact_sha256,
            "user_approved": false
        }))
        .send()
        .await
        .expect("unapproved apply");
    assert_eq!(unapproved.status(), StatusCode::BAD_REQUEST);

    // 3. Security gate: path traversal `asset_name` -> 400 Bad Request.
    let bad_asset = client
        .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
        .json(&json!({
            "target": "invram_run",
            "download_url": download_url,
            "asset_name": "../escape-bin",
            "expected_sha256": exact_sha256,
            "user_approved": true
        }))
        .send()
        .await
        .expect("bad asset apply");
    assert_eq!(bad_asset.status(), StatusCode::BAD_REQUEST);

    // 4. Security gate: untrusted download domain, path traversal & userinfo spoofing -> 403 Forbidden.
    for bad_url in [
        "https://evil.example.com/invram-run",
        "https://github.com/invram-labs/../attacker/evil/invram-run",
        "https://github.com/invram-labs/%2e%2e/attacker/evil/invram-run",
        "http://127.0.0.1:@evil.example.com/invram-run",
    ] {
        let untrusted = client
            .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
            .json(&json!({
                "target": "invram_run",
                "download_url": bad_url,
                "asset_name": asset_name,
                "expected_sha256": exact_sha256,
                "user_approved": true
            }))
            .send()
            .await
            .expect("untrusted domain apply");
        assert_eq!(
            untrusted.status(),
            StatusCode::FORBIDDEN,
            "malicious download URL `{bad_url}` must return 403 Forbidden"
        );
    }

    // 5. Security gate: SHA-256 mismatch -> 422 Unprocessable Entity AND 0 temp files left!
    let mismatch = client
        .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
        .json(&json!({
            "target": "invram_run",
            "download_url": download_url,
            "asset_name": asset_name,
            "expected_sha256": wrong_sha256,
            "user_approved": true
        }))
        .send()
        .await
        .expect("sha mismatch apply");
    assert_eq!(mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let remaining_entries: Vec<_> = std::fs::read_dir(install_dir.path())
        .expect("read install dir")
        .flatten()
        .collect();
    assert!(
        remaining_entries.is_empty(),
        "SHA-256 mismatch must immediately unlink temporary download file, found: {remaining_entries:?}"
    );

    // 6. Valid SHA-256 + explicit approval -> 200 OK, atomic install + live `POST /agent/runtime` hot-pair!
    let applied_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
        .json(&json!({
            "target": "invram_run",
            "download_url": download_url,
            "asset_name": asset_name,
            "expected_sha256": exact_sha256,
            "user_approved": true
        }))
        .send()
        .await
        .expect("valid apply");
    assert_eq!(applied_resp.status(), StatusCode::OK);
    let applied: ApplyUpdateResponse = applied_resp.json().await.expect("parse apply resp");
    assert_eq!(applied.target, "invram_run");
    assert_eq!(applied.verified_sha256, exact_sha256);
    assert!(applied.hot_registered);

    let installed_file = install_dir.path().join(&asset_name);
    assert!(installed_file.exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&installed_file)
            .expect("stat installed")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755, "installed runtime binary must be chmod 0755");
    }

    // 7. `GET /api/runtime/status` immediately reflects the hot-paired binary & SHA-256!
    let rt_status: RuntimeStatusResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/runtime/status"))
        .send()
        .await
        .expect("get runtime status")
        .json()
        .await
        .expect("parse runtime status");
    assert!(rt_status.installed);
    assert_eq!(rt_status.sha256.as_deref(), Some(exact_sha256.as_str()));
    assert_eq!(
        rt_status.version.as_deref(),
        Some("invram-run 0.3.0-qa-verified")
    );
}

#[tokio::test]
async fn qa_phase2e_sticky_ui_mode_persistence_and_zero_retention_backwards_compat() {
    let _env_guard = env_lock().lock().await;

    use invram_switchboard::gateway::presets::{ProfilesStateResponse, UiChatMessage};
    use tempfile::TempDir;

    let persist_dir = TempDir::new().expect("persist dir");
    let profiles_path = persist_dir.path().join("profiles_state.json");

    let state = {
        let _g_profiles = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_path);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    let gw = build_gateway_router_with_state(state.clone());
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    // 1. Default `ui_mode` is `"friendly"` and `checkpoint_context_enabled` is `true`.
    let initial: ProfilesStateResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .send()
        .await
        .expect("get profiles")
        .json()
        .await
        .expect("parse profiles");
    assert_eq!(initial.ui_mode, "friendly");
    assert!(initial.checkpoint_context_enabled);

    // Save a profile with a Playground chat transcript so we verify partial settings don't wipe it.
    let saved_chat = vec![UiChatMessage {
        role: "user".into(),
        content: "Retain while switching UI mode".into(),
        thinking: None,
        model: Some("default".into()),
        timestamp_ms: Some(1_735_100_000),
    }];
    let saved: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .json(&json!({
            "id": "ui-mode-test",
            "name": "UI Mode Test",
            "empty_free_gpu": true,
            "chat_messages": saved_chat
        }))
        .send()
        .await
        .expect("save profile")
        .json()
        .await
        .expect("parse save");
    assert!(saved
        .profiles
        .iter()
        .any(|p| p.preset.id == "ui-mode-test" && p.has_checkpoint));

    // 2. Invalid `ui_mode` rejected with 400 Bad Request.
    let invalid = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "ui_mode": "invalid-mode" }))
        .send()
        .await
        .expect("invalid ui_mode");
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);

    // 3. Partial update `{"ui_mode": "dev"}` switches mode WITHOUT wiping checkpointing.
    let dev_state: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "ui_mode": "dev" }))
        .send()
        .await
        .expect("switch to dev")
        .json()
        .await
        .expect("parse dev");
    assert_eq!(dev_state.ui_mode, "dev");
    assert!(dev_state.checkpoint_context_enabled);
    assert!(dev_state
        .profiles
        .iter()
        .any(|p| p.preset.id == "ui-mode-test" && p.has_checkpoint));

    // 4. Reload fresh `GatewayState` from disk -> sticky `ui_mode == "dev"` persisted!
    let reloaded = {
        let _g_profiles = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_path);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    assert_eq!(reloaded.profiles_state().ui_mode, "dev");

    // 5. Backwards-compat `{"checkpoint_context_enabled": false}` preserves `ui_mode == "dev"`
    //    while immediately wiping all stored checkpoints from memory and disk!
    let wiped: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "checkpoint_context_enabled": false }))
        .send()
        .await
        .expect("disable checkpointing")
        .json()
        .await
        .expect("parse wiped");
    assert_eq!(wiped.ui_mode, "dev");
    assert!(!wiped.checkpoint_context_enabled);
    assert!(wiped
        .profiles
        .iter()
        .all(|p| !p.has_checkpoint && p.chat_messages.is_empty()));

    let disk_raw = std::fs::read_to_string(&profiles_path).expect("read profiles_state.json");
    assert!(!disk_raw.contains("Retain while switching UI mode"));

    // 6. Toggle back to `"friendly"` -> persisted on disk.
    let friendly_again: ProfilesStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "ui_mode": "friendly" }))
        .send()
        .await
        .expect("switch back to friendly")
        .json()
        .await
        .expect("parse friendly");
    assert_eq!(friendly_again.ui_mode, "friendly");
    let reloaded2 = {
        let _g_profiles = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_path);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 8088))
    };
    assert_eq!(reloaded2.profiles_state().ui_mode, "friendly");
    assert!(!reloaded2.profiles_state().checkpoint_context_enabled);
}

#[tokio::test]
async fn qa_phase2f_magnitude_subpath_cors_and_admin_csrf_guard() {
    use invram_switchboard::core::agent_api::{PreflightLevel, VramPreflightResponse};

    // 1. Mock Magnitude server listening strictly under `/inference/v1/*`.
    let inference_hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&inference_hits);
    let mock_magnitude = Router::new()
        .route(
            "/inference/v1/models",
            get(|| async move {
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "magnitude-qwen-35b",
                        "object": "model",
                        "owned_by": "magnitude"
                    }]
                }))
            }),
        )
        .route(
            "/inference/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let hits = Arc::clone(&hits_c);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    let model = body["model"]
                        .as_str()
                        .unwrap_or("magnitude-qwen-35b")
                        .to_string();
                    Json(json!({
                        "id": "chatcmpl-magnitude-subpath",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "routed-via-magnitude-inference-subpath"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
                    }))
                }
            }),
        );
    let (mag_port, _h_mag) = spawn_router(mock_magnitude).await;

    // 2. Real Node Agent + real Gateway wired over loopback.
    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build real agent router");
    let (agent_port, _h_agent) = spawn_router(agent_router).await;

    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 8088))
    };
    // Verify multi-byte UTF-8 sub-path URL never panics during worker registration (`ORD-016`).
    let mut utf8_worker = make_worker(
        "w-utf8-subpath",
        "utf8-model",
        mag_port,
        None,
        8_192,
        false,
        true,
    );
    utf8_worker.provider = ProviderKind::Vllm;
    utf8_worker.model_path = format!("http://127.0.0.1:{mag_port}/\u{00e9}\u{00e9}");
    state.register_worker("local", &utf8_worker, false);
    state.remove_worker("w-utf8-subpath");

    let gw = build_gateway_router_with_state(state);
    let (gw_port, _h_gw) = spawn_router(gw).await;
    let client = reqwest::Client::new();

    let raw_mag_url_with_v1 = format!("http://127.0.0.1:{mag_port}/inference/v1/");
    let expected_norm_url = format!("http://127.0.0.1:{mag_port}/inference");

    // 3. Preflight accepts sub-path URL with trailing `/v1/` as Green (0 extra VRAM).
    let pf_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/deploy/preflight"))
        .json(&json!({
            "gpu_index": 0,
            "model_path": raw_mag_url_with_v1,
            "max_seq_len": 32768,
            "engram": { "kind": "none" }
        }))
        .send()
        .await
        .expect("preflight magnitude subpath");
    assert_eq!(pf_resp.status(), StatusCode::OK);
    let pf: VramPreflightResponse = pf_resp.json().await.expect("parse preflight");
    assert_eq!(pf.level, PreflightLevel::Green);
    assert_eq!(pf.estimated_weights_mib, 0);
    assert_eq!(pf.estimated_kv_mib, 0);

    // 4. Attach via `/api/deploy` passing trailing `/inference/v1/`:
    //    must normalize to `http://127.0.0.1:<port>/inference` and retain `/inference`!
    let deploy_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/deploy"))
        .json(&DeployRequest {
            provider: ProviderKind::Vllm,
            model_path: raw_mag_url_with_v1,
            model_name: "magnitude-qwen-35b".into(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: 32_768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .send()
        .await
        .expect("deploy magnitude subpath");
    assert_eq!(deploy_resp.status(), StatusCode::OK);
    let deployed: DeployResponse = deploy_resp.json().await.expect("parse DeployResponse");
    assert_eq!(deployed.worker.model_path, expected_norm_url);
    assert_eq!(deployed.worker.slot, Some(SlotAlias::Default));

    // 5. Route OpenAI `/v1/chat/completions` through Gateway -> hits `/inference/v1/chat/completions`
    //    AND carries `Access-Control-Allow-Origin: *`!
    let oai_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "messages": [{"role": "user", "content": "Ping Magnitude via OpenAI"}]
        }))
        .send()
        .await
        .expect("openai chat to magnitude");
    assert_eq!(oai_resp.status(), StatusCode::OK);
    assert_eq!(
        oai_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*"),
        "POST /v1/chat/completions must expose Access-Control-Allow-Origin: *"
    );
    let oai_body: Value = oai_resp.json().await.expect("parse openai body");
    assert_eq!(
        oai_body["choices"][0]["message"]["content"],
        "routed-via-magnitude-inference-subpath"
    );

    // 6. Route Anthropic `/v1/messages` through Gateway -> ALSO hits `/inference/v1/chat/completions`!
    let anth_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Ping Magnitude via Anthropic"}]
        }))
        .send()
        .await
        .expect("anthropic messages to magnitude");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    assert_eq!(
        anth_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*"),
        "POST /v1/messages must expose Access-Control-Allow-Origin: *"
    );
    let anth_body: Value = anth_resp.json().await.expect("parse anthropic body");
    assert_eq!(
        anth_body["content"][0]["text"],
        "routed-via-magnitude-inference-subpath"
    );
    assert_eq!(
        inference_hits.load(Ordering::SeqCst),
        2,
        "both OpenAI and Anthropic requests must reach `/inference/v1/chat/completions`"
    );

    // 7. Browser CORS preflights on `/v1/chat/completions` and `/v1/messages` -> 204 + wildcard CORS.
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let opt = client
            .request(
                reqwest::Method::OPTIONS,
                format!("http://127.0.0.1:{gw_port}{path}"),
            )
            .header(header::ORIGIN, "https://openwebui.local")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .send()
            .await
            .expect("cors preflight");
        assert_eq!(
            opt.status(),
            StatusCode::NO_CONTENT,
            "OPTIONS {path} must return 204 No Content"
        );
        assert_eq!(
            opt.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
        let allow_headers = opt
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(allow_headers.contains("Authorization"));
        assert!(allow_headers.contains("Anthropic-Dangerous-Direct-Browser-Access"));
    }

    // `GET /health` exposes wildcard CORS for browser front-end health probes.
    let health = client
        .get(format!("http://127.0.0.1:{gw_port}/health"))
        .send()
        .await
        .expect("health");
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(
        health
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );

    // 8. `/api/*` & `/ui` MUST NEVER expose wildcard CORS (`Access-Control-Allow-Origin`).
    let api_profiles = client
        .get(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .header(header::ORIGIN, "https://evil.example")
        .send()
        .await
        .expect("get profiles");
    assert_eq!(api_profiles.status(), StatusCode::OK);
    assert!(
        api_profiles
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none(),
        "GET /api/profiles must NEVER emit Access-Control-Allow-Origin"
    );

    let ui_resp = client
        .get(format!("http://127.0.0.1:{gw_port}/ui"))
        .header(header::ORIGIN, "https://evil.example")
        .send()
        .await
        .expect("get ui");
    assert_eq!(ui_resp.status(), StatusCode::OK);
    assert!(
        ui_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none(),
        "GET /ui must NEVER emit Access-Control-Allow-Origin"
    );

    // 9. Mutating `/api/*` CSRF Origin Guard:
    //    - Foreign Origin (`https://evil.example`) -> 403 Forbidden (`forbidden_origin`)
    //    - `Origin: null` -> 403 Forbidden (`forbidden_origin`)
    //    - Loopback Origins (`http://127.0.0.1:8088`, `http://127.0.0.1:54321`) -> 200 OK
    //    - No Origin header (CLI curl) -> 200 OK
    for bad_origin in ["https://evil.example", "null"] {
        let blocked = client
            .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
            .header(header::ORIGIN, bad_origin)
            .json(&json!({ "ui_mode": "dev" }))
            .send()
            .await
            .expect("csrf blocked req");
        assert_eq!(
            blocked.status(),
            StatusCode::FORBIDDEN,
            "mutating /api/* with Origin `{bad_origin}` must return 403 Forbidden"
        );
        let err_body: ApiErrorResponse = blocked.json().await.expect("parse 403 error");
        assert_eq!(err_body.error.code, "forbidden_origin");
    }

    for ok_origin in ["http://127.0.0.1:8088", "http://127.0.0.1:54321"] {
        let allowed = client
            .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
            .header(header::ORIGIN, ok_origin)
            .json(&json!({ "ui_mode": "dev" }))
            .send()
            .await
            .expect("loopback origin allowed");
        assert_eq!(
            allowed.status(),
            StatusCode::OK,
            "mutating /api/* with loopback Origin `{ok_origin}` must return 200 OK"
        );
    }

    let cli_ok = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "ui_mode": "friendly" }))
        .send()
        .await
        .expect("no origin cli allowed");
    assert_eq!(cli_ok.status(), StatusCode::OK);
}

#[tokio::test]
async fn qa_bugfixer_sweep_regressions() {
    let _env_guard = env_lock().lock().await;

    // 1. Cross-crate DNS-rebinding Host guard (GET + POST /api/* -> 403) + u64::MAX grace clamp.
    let agent_install_dir = tempfile::TempDir::new().expect("agent install dir");
    let _env_install = EnvVarGuard::set("SWITCHBOARD_RUNTIME_INSTALL_DIR", agent_install_dir.path());
    let suffix = std::env::consts::EXE_SUFFIX;
    let good_bin = agent_install_dir.path().join(format!("invram-run{suffix}"));
    let sibling_bin = agent_install_dir.path().join(format!("switchboard-helper{suffix}"));
    let invalid_bin = agent_install_dir.path().join(format!("invram-run-invalid{suffix}"));
    std::fs::write(&good_bin, versioned_runtime()).expect("write valid runtime");
    std::fs::write(&invalid_bin, b"not an executable").expect("write invalid runtime");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&good_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod runtime");
    }
    std::fs::copy(&good_bin, &sibling_bin).expect("copy same binary under disallowed name");

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("agent router");
    let (agent_port, _h_agent) = spawn_router(agent_router).await;

    // 2. /agent/runtime rejects sibling non-invram-run* binary (403) and accepts invram-run* (200).
    let client = reqwest::Client::new();
    let rt_bad = client
        .post(format!("http://127.0.0.1:{agent_port}/agent/runtime"))
        .json(&json!({ "binary_path": sibling_bin.display().to_string() }))
        .send()
        .await
        .expect("rt bad");
    assert_eq!(rt_bad.status(), StatusCode::FORBIDDEN);
    let invalid = client
        .post(format!("http://127.0.0.1:{agent_port}/agent/runtime"))
        .json(&json!({ "binary_path": invalid_bin.display().to_string() }))
        .send()
        .await
        .expect("register invalid runtime");
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
    let rt_ok = client
        .post(format!("http://127.0.0.1:{agent_port}/agent/runtime"))
        .json(&json!({ "binary_path": good_bin.display().to_string() }))
        .send()
        .await
        .expect("rt ok");
    assert_eq!(rt_ok.status(), StatusCode::OK);

    // 3. Mock agent + worker supporting park/wake (fresh UUID on deploy) + interleaved multi-tool SSE.
    let wake_deploys = Arc::new(AtomicUsize::new(0));
    let wake_deploys_c = Arc::clone(&wake_deploys);
    let sse_mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let sse = concat!(
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"fn_a\",\"arguments\":\"{\\\"x\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"fn_b\",\"arguments\":\"{\\\"y\\\":2}\"}}]},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: [DONE]\n\n",
            );
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
                sse,
            )
        }),
    );
    let (mock_worker_port, _h_worker) = spawn_router(sse_mock_router).await;

    let mut initial_worker = make_worker(
        "w-parked-orig",
        "qa-parallel-model",
        mock_worker_port,
        None,
        16384,
        false,
        true,
    );
    initial_worker.provider = ProviderKind::InvramNative;
    initial_worker.model_path = "/models/qa.g8d".into();

    let deployed_workers: Arc<Mutex<Vec<WorkerInfo>>> =
        Arc::new(Mutex::new(vec![initial_worker]));
    let w_status = Arc::clone(&deployed_workers);
    let w_deploy = Arc::clone(&deployed_workers);
    let w_unload = Arc::clone(&deployed_workers);

    let mock_agent_router = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = w_status.lock().expect("status lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: std::env::consts::OS.into(),
                            arch: std::env::consts::ARCH.into(),
                            hostname: "qa-host".into(),
                            cpu_cores: 8,
                            ram_total_mib: 32768,
                            ram_free_mib: 16384,
                        },
                        gpus: vec![invram_switchboard::core::agent_api::GpuTelemetry {
                            index: 0,
                            name: "QA-GPU".into(),
                            total_vram_mib: 12288,
                            used_vram_mib: 0,
                            free_vram_mib: 12288,
                            util_pct: Some(0),
                            temperature_c: None,
                            power_watts: None,
                            is_unified_memory: false,
                        }],
                        workers,
                        uptime_secs: 1,
                    })
                }
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let workers = Arc::clone(&w_deploy);
                let count = wake_deploys_c.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    let mut info = make_worker(
                        &format!("w-woken-{count}"),
                        &req.model_name,
                        mock_worker_port,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    info.provider = req.provider;
                    info.gpu_index = req.gpu_index;
                    info.engram = req.engram;
                    info.mtp_enabled = req.mtp;
                    info.thinking_enabled = !req.no_think;
                    info.model_path = req.model_path;
                    workers.lock().expect("deploy lock").push(info.clone());
                    (StatusCode::OK, Json(DeployResponse { worker: info }))
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                w_unload
                    .lock()
                    .expect("unload lock")
                    .retain(|w| w.worker_id != req.worker_id);
                async {
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(0),
                    })
                }
            }),
        )
        .route(
            "/agent/switch-engram",
            post(|Json(_req): Json<Value>| async {
                (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "error": { "code": "not_found", "message": "not found" } })),
                )
            }),
        );
    let (mock_agent_port, _h_mock_agent) = spawn_router(mock_agent_router).await;

    let gw_state = GatewayState::new(gw_config(format!("http://127.0.0.1:{mock_agent_port}"), 0));
    gw_state.sync_all_nodes().await;
    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(gw_state)).await;

    // DNS-rebinding Host: evil.example:<port> blocked on BOTH GET and POST /api/*.
    let rebind_get = client
        .get(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .header(header::HOST, format!("evil.example:{gw_port}"))
        .send()
        .await
        .expect("rebind get");
    assert_eq!(rebind_get.status(), StatusCode::FORBIDDEN);
    let rebind_post = client
        .post(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .header(header::HOST, format!("evil.example:{gw_port}"))
        .header(header::ORIGIN, format!("http://evil.example:{gw_port}"))
        .json(&json!({ "grace_queue_timeout_secs": 20 }))
        .send()
        .await
        .expect("rebind post");
    assert_eq!(rebind_post.status(), StatusCode::FORBIDDEN);

    // Extreme u64::MAX grace_queue_timeout_secs is clamped cleanly without panic.
    let clamp_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .json(&json!({ "grace_queue_timeout_secs": u64::MAX }))
        .send()
        .await
        .expect("clamp routing");
    assert_eq!(clamp_resp.status(), StatusCode::OK);
    let routing_json: Value = clamp_resp.json().await.expect("routing json");
    assert!(
        routing_json["config"]["grace_queue_timeout_secs"]
            .as_u64()
            .unwrap_or(u64::MAX)
            <= 3600
    );

    // Park `w-parked-orig`, then send Anthropic streaming request directly by old `worker_id`
    // ("w-parked-orig") -> must auto-wake to a new UUID, alias seamlessly (no 404/misroute!),
    // AND emit valid interleaved multi-tool Anthropic SSE (no delta after stop for same index).
    let park_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/workers/w-parked-orig/park"))
        .send()
        .await
        .expect("park");
    assert_eq!(park_resp.status(), StatusCode::OK);

    let anth_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/messages"))
        .json(&json!({
            "model": "w-parked-orig",
            "max_tokens": 64,
            "stream": true,
            "messages": [{ "role": "user", "content": "call two tools" }]
        }))
        .send()
        .await
        .expect("anthropic wake by old worker_id");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let sse_text = anth_resp.text().await.expect("sse text");
    assert_eq!(wake_deploys.load(Ordering::SeqCst), 1);

    let mut stopped = std::collections::HashSet::<u64>::new();
    let mut saw_tool_use_stop = false;
    let mut deltas = 0usize;
    for frame in sse_text.split("\n\n") {
        let mut ev_name = "";
        let mut data = "";
        for line in frame.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                ev_name = rest.trim();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data = rest.trim();
            }
        }
        if data.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(data).expect("valid sse json");
        if ev_name == "content_block_stop" {
            stopped.insert(val["index"].as_u64().expect("stop index"));
        } else if ev_name == "content_block_delta" {
            let idx = val["index"].as_u64().expect("delta index");
            assert!(
                !stopped.contains(&idx),
                "delta emitted after stop for block {idx}"
            );
            deltas += 1;
        } else if ev_name == "message_delta" && val["delta"]["stop_reason"] == "tool_use" {
            saw_tool_use_stop = true;
        }
    }
    assert!(deltas >= 3, "expected >= 3 tool_use deltas, got {deltas}");
    assert!(saw_tool_use_stop, "expected stop_reason == tool_use");
}

#[tokio::test]
async fn qa_ord018_v1_models_lists_virtual_switchboard_at_index_zero() {
    let (port_a, _h_a) = spawn_router(make_tagged_chat_worker("main-a")).await;
    let (port_b, _h_b) = spawn_router(make_tagged_chat_worker("coder-b")).await;

    // 1. With `default` + `coder` workers registered, GET /v1/models emits `"switchboard"` at index 0.
    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    let w_default = make_worker(
        "w-default",
        "active-main",
        port_a,
        Some(SlotAlias::Default),
        32_768,
        false,
        true,
    );
    let w_coder = make_worker(
        "w-coder",
        "co-packed-coder",
        port_b,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    state.register_worker("local", &w_default, true);
    state.register_worker("local", &w_coder, true);

    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let client = reqwest::Client::new();

    let resp = client
        .get(format!("http://127.0.0.1:{gw_port}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models");
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("parse models JSON");
    let data = body["data"].as_array().expect("data array");
    assert!(
        !data.is_empty(),
        "expected non-empty /v1/models data array when workers exist"
    );
    assert_eq!(
        data[0]["id"], "switchboard",
        "virtual `switchboard` model must appear at index 0"
    );
    assert_eq!(data[0]["owned_by"], "invram-switchboard");
    assert_eq!(data[0]["root"], "active-main");
    assert_eq!(data[0]["slot"], "default");
    assert!(data.iter().any(|m| m["id"] == "default"));
    assert!(data.iter().any(|m| m["id"] == "coder"));
    assert!(data.iter().any(|m| m["id"] == "active-main"));
    assert!(data.iter().any(|m| m["id"] == "co-packed-coder"));

    // 2. Even with only a non-default worker (no `default` slot), `"switchboard"` is still index 0.
    let state_non_def = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    let w_only = make_worker(
        "w-solo",
        "solo-fast",
        port_b,
        Some(SlotAlias::Fast),
        16_384,
        false,
        true,
    );
    state_non_def.register_worker("local", &w_only, true);
    let (gw2_port, _h_gw2) = spawn_router(build_gateway_router_with_state(state_non_def)).await;
    let resp2 = client
        .get(format!("http://127.0.0.1:{gw2_port}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models solo");
    assert_eq!(resp2.status(), StatusCode::OK);
    let body2: Value = resp2.json().await.expect("parse solo models JSON");
    let data2 = body2["data"].as_array().expect("solo data array");
    assert_eq!(data2[0]["id"], "switchboard");
    assert_eq!(data2[0]["root"], "solo-fast");
}

#[tokio::test]
async fn qa_ord018_enforce_active_model_routing_and_persistence() {
    let _env_guard = env_lock().lock().await;
    let tmp_dir = tempfile::TempDir::new().expect("tempdir for profiles");
    let profiles_file = tmp_dir.path().join("profiles_state.json");

    let (port_default, _h_def) = spawn_router(make_tagged_chat_worker("w-default")).await;
    let (port_other, _h_oth) = spawn_router(make_tagged_chat_worker("w-other")).await;

    let w_default = make_worker(
        "w-default",
        "active-main",
        port_default,
        Some(SlotAlias::Default),
        32_768,
        false,
        true,
    );
    let w_other = make_worker(
        "w-other",
        "co-packed-coder",
        port_other,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );

    // 1. Persisted GatewayState (via SWITCHBOARD_PROFILES_PATH) defaults `enforce_active_model == true`.
    let state = {
        let _profiles_env = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_file);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    state.register_worker("local", &w_default, true);
    state.register_worker("local", &w_other, true);

    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let client = reqwest::Client::new();

    let profiles_resp: Value = client
        .get(format!("http://127.0.0.1:{gw_port}/api/profiles"))
        .send()
        .await
        .expect("GET /api/profiles")
        .json()
        .await
        .expect("parse profiles");
    assert_eq!(
        profiles_resp["enforce_active_model"],
        json!(true),
        "persisted GatewayState must default enforce_active_model to true"
    );

    // 2. `"model": "switchboard"` routes to `w-default`.
    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Hello there"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "handled-by:w-default");

    // 3. Stale external dropdown names (`"gpt-4o"` AND `"co-packed-coder"`) route to `w-default`
    //    when `enforce_active_model == true`.
    for stale_model in ["gpt-4o", "co-packed-coder"] {
        let (st, body) = send_chat(
            &client,
            gw_port,
            json!({
                "model": stale_model,
                "messages": [{"role": "user", "content": "General chat message"}]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "stale model `{stale_model}` failed");
        assert_eq!(
            body["choices"][0]["message"]["content"], "handled-by:w-default",
            "stale model `{stale_model}` must route to active w-default when enforce_active_model is true"
        );
    }

    // 4. Explicit SlotAlias (`"coder"`) AND explicit worker_id (`"w-other"`) STILL route to `w-other`.
    for explicit_target in ["coder", "w-other"] {
        let (st, body) = send_chat(
            &client,
            gw_port,
            json!({
                "model": explicit_target,
                "messages": [{"role": "user", "content": "General chat message"}]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "explicit target `{explicit_target}` failed");
        assert_eq!(
            body["choices"][0]["message"]["content"], "handled-by:w-other",
            "explicit target `{explicit_target}` must bypass enforce_active_model and hit w-other"
        );
    }

    // 5. `POST /api/profiles/settings` `{ "enforce_active_model": false }` restores direct
    //    `"model": "co-packed-coder"` -> `w-other` routing and persists across reload!
    let disable_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/profiles/settings"))
        .json(&json!({ "enforce_active_model": false }))
        .send()
        .await
        .expect("POST /api/profiles/settings");
    assert_eq!(disable_resp.status(), StatusCode::OK);
    let disable_body: Value = disable_resp.json().await.expect("parse settings resp");
    assert_eq!(disable_body["enforce_active_model"], json!(false));

    let (st, body) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "co-packed-coder",
            "messages": [{"role": "user", "content": "General chat message"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"]["content"], "handled-by:w-other",
        "disabling enforce_active_model must restore direct co-packed-coder -> w-other routing"
    );

    // Reload a fresh GatewayState from the exact same SWITCHBOARD_PROFILES_PATH.
    let reloaded_state = {
        let _profiles_env = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_file);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    reloaded_state.register_worker("local", &w_default, true);
    reloaded_state.register_worker("local", &w_other, true);
    let (reloaded_port, _h_reloaded) =
        spawn_router(build_gateway_router_with_state(reloaded_state)).await;

    let reloaded_profiles: Value = client
        .get(format!("http://127.0.0.1:{reloaded_port}/api/profiles"))
        .send()
        .await
        .expect("GET /api/profiles reloaded")
        .json()
        .await
        .expect("parse reloaded profiles");
    assert_eq!(
        reloaded_profiles["enforce_active_model"],
        json!(false),
        "enforce_active_model=false must persist across gateway reload"
    );

    let (st, body) = send_chat(
        &client,
        reloaded_port,
        json!({
            "model": "co-packed-coder",
            "messages": [{"role": "user", "content": "General chat message"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        body["choices"][0]["message"]["content"], "handled-by:w-other",
        "direct co-packed-coder -> w-other routing must hold after reload"
    );
}

#[tokio::test]
async fn qa_ord018_universal_per_model_settings_enforcement_openai_and_anthropic() {
    let _env_guard = env_lock().lock().await;
    let tmp_dir = tempfile::TempDir::new().expect("tempdir for model settings");
    let profiles_file = tmp_dir.path().join("profiles_state.json");

    // Capture full upstream JSON payloads sent to Ollama and vLLM mock workers.
    let ollama_captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let vllm_captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));

    let ol_cap_c = Arc::clone(&ollama_captured);
    let ollama_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let cap = Arc::clone(&ol_cap_c);
            async move {
                *cap.lock().expect("ollama cap lock") = Some(body.clone());
                Json(json!({
                    "id": "chatcmpl-ollama",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": body["model"].as_str().unwrap_or("ollama-main"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ollama-ok"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
                }))
            }
        }),
    );

    let vl_cap_c = Arc::clone(&vllm_captured);
    let vllm_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let cap = Arc::clone(&vl_cap_c);
            async move {
                *cap.lock().expect("vllm cap lock") = Some(body.clone());
                Json(json!({
                    "id": "chatcmpl-vllm",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": body["model"].as_str().unwrap_or("vllm-main"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "vllm-ok"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
                }))
            }
        }),
    );

    let (ollama_port, _h_ol) = spawn_router(ollama_router).await;
    let (vllm_port, _h_vl) = spawn_router(vllm_router).await;

    let mut w_ollama = make_worker(
        "w-ollama",
        "ollama-main",
        ollama_port,
        Some(SlotAlias::Default),
        32_768,
        false,
        true,
    );
    w_ollama.provider = ProviderKind::Ollama;

    let mut w_vllm = make_worker(
        "w-vllm",
        "vllm-main",
        vllm_port,
        Some(SlotAlias::Coder),
        32_768,
        false,
        true,
    );
    w_vllm.provider = ProviderKind::Vllm;

    let state = {
        let _profiles_env = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_file);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    state.register_worker("local", &w_ollama, true);
    state.register_worker("local", &w_vllm, true);
    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let client = reqwest::Client::new();

    // 1. Validation: out-of-range temperature (9.0) and empty model_name return 400 Bad Request.
    for invalid_payload in [
        json!({
            "model_name": "ollama-main",
            "settings": { "enforce": true, "temperature": 9.0 }
        }),
        json!({
            "model_name": "",
            "settings": { "enforce": true, "temperature": 0.25 }
        }),
        json!({
            "model_name": "   ",
            "settings": { "enforce": true, "temperature": 0.25 }
        }),
    ] {
        let bad = client
            .post(format!("http://127.0.0.1:{gw_port}/api/models/settings"))
            .json(&invalid_payload)
            .send()
            .await
            .expect("POST invalid model settings");
        assert_eq!(
            bad.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 Bad Request for payload: {invalid_payload}"
        );
    }

    // 2. Persist valid ModelGenerationSettings for both `ollama-main` and `vllm-main`.
    let enforced_settings = json!({
        "enforce": true,
        "temperature": 0.25,
        "top_p": 0.85,
        "max_tokens": 512,
        "system_prompt": "Always respond tersely.",
        "thinking_enabled": false,
        "num_ctx": 32768
    });

    for target_model in ["ollama-main", "vllm-main"] {
        let save_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/api/models/settings"))
            .json(&json!({
                "model_name": target_model,
                "settings": enforced_settings
            }))
            .send()
            .await
            .expect("POST valid model settings");
        assert_eq!(save_resp.status(), StatusCode::OK);
    }

    // 3. Reload GatewayState from disk to verify persistence before exercising enforcement.
    let reloaded = {
        let _profiles_env = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_file);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    reloaded.register_worker("local", &w_ollama, true);
    reloaded.register_worker("local", &w_vllm, true);
    let (reloaded_port, _h_reloaded) =
        spawn_router(build_gateway_router_with_state(reloaded)).await;

    let persisted_settings: Value = client
        .get(format!("http://127.0.0.1:{reloaded_port}/api/models/settings"))
        .send()
        .await
        .expect("GET /api/models/settings after reload")
        .json()
        .await
        .expect("parse persisted model settings");
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["temperature"],
        json!(0.25)
    );
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["top_p"],
        json!(0.85)
    );
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["max_tokens"],
        json!(512)
    );
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["system_prompt"],
        json!("Always respond tersely.")
    );
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["thinking_enabled"],
        json!(false)
    );
    assert_eq!(
        persisted_settings["models"]["ollama-main"]["num_ctx"],
        json!(32768)
    );
    assert!(persisted_settings["models"]["vllm-main"].is_object());

    // 4a. Ollama via OpenAI POST /v1/chat/completions (prepends system prompt & enforces all fields).
    let (st, _) = send_chat(
        &client,
        reloaded_port,
        json!({
            "model": "default",
            "temperature": 1.4,
            "top_p": 0.99,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "Explain Rust ownership."}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let ol_openai = ollama_captured
        .lock()
        .expect("lock")
        .take()
        .expect("ollama captured openai");
    assert_eq!(ol_openai["think"], json!(false));
    assert_eq!(ol_openai["options"]["num_ctx"], json!(32768));
    assert_eq!(ol_openai["temperature"], json!(0.25));
    assert_eq!(ol_openai["top_p"], json!(0.85));
    assert_eq!(ol_openai["max_tokens"], json!(512));
    assert_eq!(ol_openai["messages"][0]["role"], "system");
    let ol_sys = ol_openai["messages"][0]["content"]
        .as_str()
        .expect("leading system content");
    assert!(ol_sys.contains("Always respond tersely."));

    // 4b. Ollama via OpenAI when leading system prompt ALREADY starts with enforced prompt: NO duplication!
    let (st, _) = send_chat(
        &client,
        reloaded_port,
        json!({
            "model": "default",
            "messages": [
                {"role": "system", "content": "Always respond tersely.\n\nFocus on facts."},
                {"role": "user", "content": "Hi"}
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let ol_dedup = ollama_captured
        .lock()
        .expect("lock")
        .take()
        .expect("ollama captured dedup");
    assert_eq!(
        ol_dedup["messages"][0]["content"],
        "Always respond tersely.\n\nFocus on facts."
    );
    assert_eq!(
        ol_dedup["messages"][0]["content"]
            .as_str()
            .unwrap_or("")
            .matches("Always respond tersely.")
            .count(),
        1,
        "enforced system prompt must NOT be duplicated when already present"
    );

    // 4c. Ollama via Anthropic POST /v1/messages (enforces think, num_ctx, sampling, and system prompt).
    let ol_anth_resp = client
        .post(format!("http://127.0.0.1:{reloaded_port}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 1024,
            "temperature": 1.2,
            "system": "Extra user rule.",
            "messages": [{"role": "user", "content": "Hello Anthropic"}]
        }))
        .send()
        .await
        .expect("POST /v1/messages to ollama");
    assert_eq!(ol_anth_resp.status(), StatusCode::OK);
    let ol_anth = ollama_captured
        .lock()
        .expect("lock")
        .take()
        .expect("ollama captured anthropic");
    assert_eq!(ol_anth["think"], json!(false));
    assert_eq!(ol_anth["options"]["num_ctx"], json!(32768));
    assert_eq!(ol_anth["temperature"], json!(0.25));
    assert_eq!(ol_anth["top_p"], json!(0.85));
    assert_eq!(ol_anth["max_tokens"], json!(512));
    assert_eq!(ol_anth["messages"][0]["role"], "system");
    assert_eq!(
        ol_anth["messages"][0]["content"],
        "Always respond tersely.\n\nExtra user rule."
    );

    // 5a. vLLM via OpenAI POST /v1/chat/completions (enable_thinking + chat_template_kwargs + sampling + system).
    let (st, _) = send_chat(
        &client,
        reloaded_port,
        json!({
            "model": "coder",
            "temperature": 1.1,
            "messages": [{"role": "user", "content": "Write a function."}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let vl_openai = vllm_captured
        .lock()
        .expect("lock")
        .take()
        .expect("vllm captured openai");
    assert_eq!(vl_openai["enable_thinking"], json!(false));
    assert_eq!(
        vl_openai["chat_template_kwargs"]["enable_thinking"],
        json!(false)
    );
    assert_eq!(vl_openai["temperature"], json!(0.25));
    assert_eq!(vl_openai["top_p"], json!(0.85));
    assert_eq!(vl_openai["max_tokens"], json!(512));
    assert_eq!(vl_openai["messages"][0]["role"], "system");
    assert_eq!(vl_openai["messages"][0]["content"], "Always respond tersely.");

    // 5b. vLLM via Anthropic POST /v1/messages (also no duplication when system prompt already matches).
    let vl_anth_resp = client
        .post(format!("http://127.0.0.1:{reloaded_port}/v1/messages"))
        .json(&json!({
            "model": "coder",
            "max_tokens": 1024,
            "system": "Always respond tersely.\n\nKeep code clean.",
            "messages": [{"role": "user", "content": "Write a helper."}]
        }))
        .send()
        .await
        .expect("POST /v1/messages to vllm");
    assert_eq!(vl_anth_resp.status(), StatusCode::OK);
    let vl_anth = vllm_captured
        .lock()
        .expect("lock")
        .take()
        .expect("vllm captured anthropic");
    assert_eq!(vl_anth["enable_thinking"], json!(false));
    assert_eq!(
        vl_anth["chat_template_kwargs"]["enable_thinking"],
        json!(false)
    );
    assert_eq!(vl_anth["temperature"], json!(0.25));
    assert_eq!(vl_anth["top_p"], json!(0.85));
    assert_eq!(vl_anth["max_tokens"], json!(512));
    assert_eq!(vl_anth["messages"][0]["role"], "system");
    assert_eq!(
        vl_anth["messages"][0]["content"],
        "Always respond tersely.\n\nKeep code clean."
    );

    // 6. `POST /api/models/settings` with `settings: null` cleanly clears the override & persists.
    let clear_resp = client
        .post(format!("http://127.0.0.1:{reloaded_port}/api/models/settings"))
        .json(&json!({
            "model_name": "ollama-main",
            "settings": null
        }))
        .send()
        .await
        .expect("POST clear model settings");
    assert_eq!(clear_resp.status(), StatusCode::OK);
    let cleared_body: Value = clear_resp.json().await.expect("parse cleared body");
    assert!(
        cleared_body["models"]["ollama-main"].is_null(),
        "ollama-main override must be removed from response"
    );
    assert!(
        cleared_body["models"]["vllm-main"].is_object(),
        "other model settings must remain intact"
    );

    let reloaded_after_clear = {
        let _profiles_env = EnvVarGuard::set("SWITCHBOARD_PROFILES_PATH", &profiles_file);
        GatewayState::new(gw_config("http://127.0.0.1:1".into(), 0))
    };
    let (clear_port, _h_clear) =
        spawn_router(build_gateway_router_with_state(reloaded_after_clear)).await;
    let final_settings: Value = client
        .get(format!("http://127.0.0.1:{clear_port}/api/models/settings"))
        .send()
        .await
        .expect("GET /api/models/settings after clear reload")
        .json()
        .await
        .expect("parse final settings");
    assert!(final_settings["models"]["ollama-main"].is_null());
    assert!(final_settings["models"]["vllm-main"].is_object());
}

// ============================================================================
// ORD-020: Self-Describing Agent Control API, Pure-JSON CLI & Native MCP QA
// ============================================================================

#[tokio::test]
async fn qa_ord020_agent_manifest_and_origin_host_security() {
    use invram_switchboard::core::agent_api::{
        AgentInventoryResponse, DiscoveredEngram, DiscoveredModel, GpuTelemetry,
    };
    use invram_switchboard::core::invram_flags::EngramMode;

    let mock_agent = Router::new()
        .route(
            "/agent/status",
            get(|| async {
                Json(AgentStatusResponse {
                    node_id: "local".into(),
                    version: "0.1.0".into(),
                    host: HostTelemetry {
                        os: "linux".into(),
                        arch: "x86_64".into(),
                        hostname: "ord020-host".into(),
                        cpu_cores: 16,
                        ram_total_mib: 65_536,
                        ram_free_mib: 40_960,
                    },
                    gpus: vec![GpuTelemetry {
                        index: 0,
                        name: "Mock GPU 24GB".into(),
                        total_vram_mib: 24_576,
                        used_vram_mib: 1_024,
                        free_vram_mib: 23_552,
                        temperature_c: Some(42),
                        power_watts: Some(25.0),
                        util_pct: Some(5),
                        is_unified_memory: false,
                    }],
                    workers: vec![],
                    uptime_secs: 120,
                })
            }),
        )
        .route(
            "/agent/inventory",
            get(|| async {
                Json(AgentInventoryResponse {
                    models: vec![DiscoveredModel {
                        id: "qwen-pack".into(),
                        name: "Qwen-Coder-14B".into(),
                        provider: ProviderKind::InvramNative,
                        path: "/models/qwen-coder-14b.g8d".into(),
                        size_bytes: 8_000_000_000,
                        estimated_vram_mib: 8_192,
                        supports_engram: true,
                        supports_vision: false,
                        supports_tools: true,
                    }],
                    engrams: vec![DiscoveredEngram {
                        id: "engram-coding".into(),
                        name: "coding_engram.bin".into(),
                        path: "/engrams/coding_engram.bin".into(),
                        size_bytes: 512_000_000,
                        recommended_mode: EngramMode::Ram,
                    }],
                    available_providers: vec![ProviderKind::InvramNative, ProviderKind::Ollama],
                })
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = {
        let _env_guard = env_lock().lock().await;
        GatewayState::new(gw_config(
            format!("http://127.0.0.1:{agent_port}"),
            8088,
        ))
    };
    let app = build_gateway_router_with_state(state);

    // 1. Both GET /api/agent and alias GET /api/schema return 200 OK with full manifest & ZERO wildcard CORS.
    for path in ["/api/agent", "/api/schema"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(path)
                    .header(header::HOST, "127.0.0.1:8088")
                    .body(Body::empty())
                    .expect("build manifest request"),
            )
            .await
            .expect("send manifest request");
        assert_eq!(resp.status(), StatusCode::OK, "GET {path} must return 200");
        assert!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "GET {path} MUST NOT emit wildcard CORS"
        );
        let bytes = resp
            .into_body()
            .collect()
            .await
            .expect("read manifest body")
            .to_bytes();
        let body: Value = serde_json::from_slice(&bytes).expect("parse manifest JSON");
        assert_eq!(body["schema_version"], "1.0");
        assert_eq!(body["service"], "invram-switchboard");
        assert!(
            body["quick_summary"]
                .as_str()
                .is_some_and(|s| s.contains("Mock GPU 24GB")),
            "quick_summary should include live GPU summary: {}",
            body["quick_summary"]
        );
        assert!(
            body["cli_quickstart"]
                .as_array()
                .is_some_and(|a| a.len() >= 8),
            "cli_quickstart must list ready-to-run commands"
        );
        assert_eq!(
            body["mcp_config"]["mcpServers"]["invram-switchboard"]["command"],
            "switchboard"
        );
        assert!(body["live_state"]["health"].is_object());
        assert!(body["live_state"]["fleet"].is_object());
        assert!(body["live_state"]["routing"].is_object());
        assert!(body["live_state"]["profiles_and_settings"].is_object());
        assert_eq!(
            body["live_state"]["local_inventory"]["models"][0]["name"],
            "Qwen-Coder-14B"
        );
        assert!(
            body["actions"].as_array().is_some_and(|a| a.len() >= 15),
            "actions catalog must expose self-describing schemas"
        );
    }

    // 2. Non-loopback Host header rejected with 403 Forbidden on GET /api/agent, GET /api/schema, POST /api/agent/act.
    for (method, path, body_bytes) in [
        (Method::GET, "/api/agent", Vec::new()),
        (Method::GET, "/api/schema", Vec::new()),
        (
            Method::POST,
            "/api/agent/act",
            br#"{"action":"status"}"#.to_vec(),
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method.clone())
                    .uri(path)
                    .header(header::HOST, "evil.example.com:8088")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body_bytes))
                    .expect("build bad-host request"),
            )
            .await
            .expect("send bad-host request");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "{method} {path} with non-loopback Host must return 403"
        );
        assert!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "403 error on {path} must not emit CORS headers"
        );
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let err: ApiErrorResponse = serde_json::from_slice(&bytes).expect("parse 403 JSON");
        assert_eq!(err.error.code, "forbidden_origin");
    }

    // 3. Foreign Origin & `Origin: null` rejected with 403 Forbidden on POST /api/agent/act.
    for bad_origin in ["https://evil.example.com", "null", "http://192.168.1.99:8088"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/agent/act")
                    .header(header::HOST, "127.0.0.1:8088")
                    .header(header::ORIGIN, bad_origin)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"action":"status"}"#))
                    .expect("build bad-origin request"),
            )
            .await
            .expect("send bad-origin request");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "POST /api/agent/act with Origin `{bad_origin}` must return 403"
        );
        assert!(resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());
    }

    // 4. Loopback Origin & no-Origin POST /api/agent/act succeed with 200 OK and NO wildcard CORS.
    for opt_origin in [None, Some("http://127.0.0.1:8088")] {
        let mut req_builder = Request::builder()
            .method(Method::POST)
            .uri("/api/agent/act")
            .header(header::HOST, "127.0.0.1:8088")
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(o) = opt_origin {
            req_builder = req_builder.header(header::ORIGIN, o);
        }
        let resp = app
            .clone()
            .oneshot(
                req_builder
                    .body(Body::from(r#"{"action":"status"}"#))
                    .expect("build valid act request"),
            )
            .await
            .expect("send valid act request");
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());
    }
}

#[tokio::test]
async fn qa_ord020_agent_act_end_to_end_lifecycle() {
    let _env_guard = env_lock().lock().await;
    use invram_switchboard::core::agent_api::{
        AgentInventoryResponse, DiscoveredEngram, DiscoveredModel,
    };
    use invram_switchboard::core::invram_flags::EngramMode;

    // Recording upstream worker captures every OpenAI chat completion payload sent by Gateway.
    let captured_payloads = Arc::new(Mutex::new(Vec::<Value>::new()));
    let cap_c = Arc::clone(&captured_payloads);
    let recording_worker = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let cap = Arc::clone(&cap_c);
            async move {
                let model = body["model"].as_str().unwrap_or("recorded").to_string();
                cap.lock().expect("lock").push(body);
                Json(json!({
                    "id": "chatcmpl-ord020",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
                }))
            }
        }),
    );
    let (worker_port, _h_worker) = spawn_router(recording_worker).await;

    // Stateful mock local agent supporting status, inventory, deploy, reconfigure, and unload.
    let live_workers = Arc::new(Mutex::new(Vec::<WorkerInfo>::new()));
    let reconfig_calls = Arc::new(Mutex::new(Vec::<Value>::new()));
    let next_id = Arc::new(AtomicUsize::new(1));

    let lw_status = Arc::clone(&live_workers);
    let lw_deploy = Arc::clone(&live_workers);
    let lw_reconf = Arc::clone(&live_workers);
    let lw_unload = Arc::clone(&live_workers);
    let rc_reconf = Arc::clone(&reconfig_calls);
    let next_id_c = Arc::clone(&next_id);

    let mock_agent = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = lw_status.lock().expect("lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: "linux".into(),
                            arch: "x86_64".into(),
                            hostname: "ord020-local".into(),
                            cpu_cores: 8,
                            ram_total_mib: 32_768,
                            ram_free_mib: 24_576,
                        },
                        gpus: vec![],
                        workers,
                        uptime_secs: 55,
                    })
                }
            }),
        )
        .route(
            "/agent/inventory",
            get(|| async {
                Json(AgentInventoryResponse {
                    models: vec![
                        DiscoveredModel {
                            id: "g8d-main".into(),
                            name: "main-g8d".into(),
                            provider: ProviderKind::InvramNative,
                            path: "/models/main-g8d.g8d".into(),
                            size_bytes: 6_000_000_000,
                            estimated_vram_mib: 6_144,
                            supports_engram: true,
                            supports_vision: false,
                            supports_tools: true,
                        },
                        DiscoveredModel {
                            id: "ollama-coder".into(),
                            name: "qwen3:8b".into(),
                            provider: ProviderKind::Ollama,
                            path: "qwen3:8b".into(),
                            size_bytes: 5_000_000_000,
                            estimated_vram_mib: 5_120,
                            supports_engram: false,
                            supports_vision: false,
                            supports_tools: true,
                        },
                    ],
                    engrams: vec![DiscoveredEngram {
                        id: "eng-coding".into(),
                        name: "coding.bin".into(),
                        path: "/engrams/coding.bin".into(),
                        size_bytes: 128_000_000,
                        recommended_mode: EngramMode::Ram,
                    }],
                    available_providers: vec![ProviderKind::InvramNative, ProviderKind::Ollama],
                })
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let store = Arc::clone(&lw_deploy);
                let seq = Arc::clone(&next_id_c);
                async move {
                    let n = seq.fetch_add(1, Ordering::SeqCst);
                    let mut w = make_worker(
                        &format!("w-ord020-{n}"),
                        &req.model_name,
                        worker_port,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    w.provider = req.provider;
                    w.model_path = req.model_path;
                    w.thinking_enabled = !req.no_think;
                    w.mtp_enabled = req.mtp;
                    w.engram = req.engram;
                    store.lock().expect("lock").push(w.clone());
                    Json(DeployResponse { worker: w })
                }
            }),
        )
        .route(
            "/agent/reconfigure",
            post(move |Json(body): Json<Value>| {
                let store = Arc::clone(&lw_reconf);
                let rec = Arc::clone(&rc_reconf);
                async move {
                    rec.lock().expect("lock").push(body.clone());
                    let wid = body["worker_id"].as_str().unwrap_or("").to_string();
                    let mut guard = store.lock().expect("lock");
                    let worker = guard
                        .iter_mut()
                        .find(|w| w.worker_id == wid)
                        .expect("reconfigure worker must exist");
                    if let Some(no_think) = body["no_think"].as_bool() {
                        worker.thinking_enabled = !no_think;
                    }
                    if let Some(seq_len) = body["max_seq_len"].as_u64() {
                        worker.max_seq_len = seq_len as u32;
                    }
                    if let Some(mtp) = body["mtp"].as_bool() {
                        worker.mtp_enabled = mtp;
                    }
                    Json(DeployResponse {
                        worker: worker.clone(),
                    })
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let store = Arc::clone(&lw_unload);
                async move {
                    store
                        .lock()
                        .expect("lock")
                        .retain(|w| w.worker_id != req.worker_id);
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4_096),
                    })
                }
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 0));
    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let client = reqwest::Client::new();
    let act = |payload: Value| {
        let c = client.clone();
        async move {
            let resp = c
                .post(format!("http://127.0.0.1:{gw_port}/api/agent/act"))
                .json(&payload)
                .send()
                .await
                .expect("POST /api/agent/act");
            let status = resp.status();
            let body: Value = resp.json().await.expect("parse act JSON");
            (status, body)
        }
    };

    // 1. status & list_models
    let (st, body) = act(json!({"action": "status"})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["ok"], true);
    assert!(body["quick_summary"].is_string());
    assert!(body["live_state"].is_object());

    let (st, body) = act(json!({"action": "list_models"})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["ok"], true);
    assert_eq!(body["discovered_models"].as_array().unwrap().len(), 2);
    assert_eq!(body["discovered_engrams"].as_array().unwrap().len(), 1);

    // 2. load with auto-provider detection: `.g8d` -> invram_native, Ollama tag -> ollama
    let (st, load_g8d) = act(json!({
        "action": "load",
        "model": "/models/main-g8d.g8d",
        "role": "default"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "load g8d failed: {load_g8d}");
    assert_eq!(load_g8d["ok"], true);
    assert_eq!(load_g8d["provider"], "invram_native");
    assert_eq!(load_g8d["worker"]["model_name"], "main-g8d");

    let (st, load_ollama) = act(json!({
        "action": "load",
        "model": "qwen3:8b",
        "role": "coder"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "load ollama failed: {load_ollama}");
    assert_eq!(load_ollama["ok"], true);
    assert_eq!(load_ollama["provider"], "ollama");
    assert_eq!(load_ollama["worker"]["model_name"], "qwen3:8b");

    // 3. set_model_settings using `"active"` -> resolves to `"main-g8d"` (default slot) + live reconfigure + enforced upstream payload!
    let (st, set_active) = act(json!({
        "action": "set_model_settings",
        "model": "active",
        "temperature": 0.2,
        "top_p": 0.85,
        "max_tokens": 256,
        "system_prompt": "ORD020 enforced system.",
        "thinking_enabled": false
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "set_model_settings failed: {set_active}");
    assert_eq!(set_active["ok"], true);
    assert_eq!(set_active["model_name"], "main-g8d");
    assert_eq!(set_active["settings"]["thinking_enabled"], false);
    assert_eq!(set_active["reconfigured_worker"]["thinking_enabled"], false);
    assert_eq!(reconfig_calls.lock().expect("lock").len(), 1);

    // Also set settings on the Ollama coder worker by role alias `"coder"` to check Ollama `think` + `options.num_ctx`.
    let (st, set_coder) = act(json!({
        "action": "set_model_settings",
        "role": "coder",
        "temperature": 0.15,
        "thinking": false,
        "num_ctx": 16384
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "set coder settings failed: {set_coder}");
    assert_eq!(set_coder["model_name"], "qwen3:8b");

    // Verify enforced settings actually hit the recording upstream worker!
    let (st, _) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "default",
            "temperature": 1.5,
            "messages": [{"role": "user", "content": "Hello active"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_chat(
        &client,
        gw_port,
        json!({
            "model": "coder",
            "temperature": 1.3,
            "messages": [{"role": "user", "content": "Hello coder"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let payloads = captured_payloads.lock().expect("lock").clone();
    assert_eq!(payloads.len(), 2);
    let active_req = &payloads[0];
    assert!((active_req["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-4);
    assert!((active_req["top_p"].as_f64().unwrap() - 0.85).abs() < 1e-4);
    assert_eq!(active_req["max_tokens"], 256);
    assert_eq!(active_req["messages"][0]["role"], "system");
    assert_eq!(active_req["messages"][0]["content"], "ORD020 enforced system.");

    let coder_req = &payloads[1];
    assert!((coder_req["temperature"].as_f64().unwrap() - 0.15).abs() < 1e-4);
    assert_eq!(coder_req["think"], false);
    assert_eq!(coder_req["options"]["num_ctx"], 16384);

    // 4. set_mode: ui_mode, enforce_active_model, smart_routing
    let (st, mode_resp) = act(json!({
        "action": "set_mode",
        "ui_mode": "dev",
        "enforce_active_model": true,
        "smart_routing": true
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "set_mode failed: {mode_resp}");
    assert_eq!(mode_resp["profiles_and_settings"]["ui_mode"], "dev");
    assert_eq!(mode_resp["profiles_and_settings"]["enforce_active_model"], true);
    assert_eq!(mode_resp["routing"]["config"]["global_mode"], "smart");

    // 5. bind_role by model name
    let (st, role_resp) = act(json!({
        "action": "bind_role",
        "role": "planner",
        "target": "qwen3:8b"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "bind_role failed: {role_resp}");
    assert_eq!(role_resp["role"], "planner");
    assert!(role_resp["routing"]["slots"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["slot"] == "planner" && s["model_name"] == "qwen3:8b"));

    // 6. save_profile + activate_profile by human name (case-insensitive)
    let (st, save_work) = act(json!({
        "action": "save_profile",
        "name": "Coding Stack",
        "description": "Two-worker coding stack"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "save_profile failed: {save_work}");
    assert_eq!(save_work["profile_name"], "Coding Stack");

    let (st, save_empty) = act(json!({
        "action": "save_profile",
        "name": "Free All GPUs",
        "free_gpu": true
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "save free_gpu profile failed: {save_empty}");

    let (st, act_empty) = act(json!({
        "action": "activate_profile",
        "profile": "free all gpus"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "activate empty profile failed: {act_empty}");
    assert_eq!(live_workers.lock().expect("lock").len(), 0);

    let (st, act_coding) = act(json!({
        "action": "activate_profile",
        "profile": "coding stack"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "activate coding profile failed: {act_coding}");
    assert_eq!(live_workers.lock().expect("lock").len(), 2);

    // 7. park + wake by role ("default") AND by model name ("main-g8d")
    let (st, park_by_role) = act(json!({
        "action": "park",
        "target": "default"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "park by role failed: {park_by_role}");
    assert_eq!(park_by_role["parked"]["model_name"], "main-g8d");
    assert_eq!(live_workers.lock().expect("lock").len(), 1);

    let (st, wake_by_role) = act(json!({
        "action": "wake",
        "target": "default"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "wake by role failed: {wake_by_role}");
    assert_eq!(wake_by_role["worker"]["model_name"], "main-g8d");
    assert_eq!(live_workers.lock().expect("lock").len(), 2);

    let (st, park_by_name) = act(json!({
        "action": "park",
        "target": "main-g8d"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "park by model name failed: {park_by_name}");
    assert_eq!(live_workers.lock().expect("lock").len(), 1);

    let (st, wake_by_name) = act(json!({
        "action": "wake",
        "target": "main-g8d"
    }))
    .await;
    assert_eq!(st, StatusCode::OK, "wake by model name failed: {wake_by_name}");
    assert_eq!(wake_by_name["worker"]["model_name"], "main-g8d");
    assert_eq!(live_workers.lock().expect("lock").len(), 2);

    // 8. pause + resume
    let (st, pause_resp) = act(json!({"action": "pause"})).await;
    assert_eq!(st, StatusCode::OK, "pause failed: {pause_resp}");
    assert_eq!(live_workers.lock().expect("lock").len(), 0);
    assert_eq!(
        pause_resp["pause"]["unloaded_workers"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let (st, resume_resp) = act(json!({"action": "resume"})).await;
    assert_eq!(st, StatusCode::OK, "resume failed: {resume_resp}");
    assert_eq!(live_workers.lock().expect("lock").len(), 2);
    assert_eq!(
        resume_resp["resume"]["deployed"].as_array().unwrap().len(),
        2
    );

    // 9. unload by role then unload all
    let (st, unload_coder) = act(json!({"action": "unload", "target": "coder"})).await;
    assert_eq!(st, StatusCode::OK, "unload coder failed: {unload_coder}");
    assert_eq!(
        unload_coder["unloaded_worker_ids"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(live_workers.lock().expect("lock").len(), 1);

    let (st, unload_all) = act(json!({"action": "unload", "target": "all"})).await;
    assert_eq!(st, StatusCode::OK, "unload all failed: {unload_all}");
    assert_eq!(live_workers.lock().expect("lock").len(), 0);
}

#[tokio::test]
async fn qa_ord020_compiled_switchboard_cli_subprocesses_pure_json() {
    let _env_guard = env_lock().lock().await;
    use invram_switchboard::core::agent_api::{AgentInventoryResponse, DiscoveredModel};

    let (worker_port, _h_worker) = spawn_router(make_tagged_chat_worker("cli-worker")).await;

    let initial_worker = make_worker(
        "w-cli-1",
        "cli-main-model",
        worker_port,
        Some(SlotAlias::Default),
        32_768,
        false,
        true,
    );
    let live_workers = Arc::new(Mutex::new(vec![initial_worker.clone()]));
    let lw_status = Arc::clone(&live_workers);
    let lw_deploy = Arc::clone(&live_workers);
    let lw_reconf = Arc::clone(&live_workers);
    let lw_unload = Arc::clone(&live_workers);
    let seq = Arc::new(AtomicUsize::new(2));

    let mock_agent = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = lw_status.lock().expect("lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: "linux".into(),
                            arch: "x86_64".into(),
                            hostname: "cli-test".into(),
                            cpu_cores: 8,
                            ram_total_mib: 32_768,
                            ram_free_mib: 16_384,
                        },
                        gpus: vec![],
                        workers,
                        uptime_secs: 10,
                    })
                }
            }),
        )
        .route(
            "/agent/inventory",
            get(|| async {
                Json(AgentInventoryResponse {
                    models: vec![DiscoveredModel {
                        id: "cli-main".into(),
                        name: "cli-main-model".into(),
                        provider: ProviderKind::InvramNative,
                        path: "/models/cli-main-model.g8d".into(),
                        size_bytes: 4_000_000_000,
                        estimated_vram_mib: 4_096,
                        supports_engram: true,
                        supports_vision: false,
                        supports_tools: true,
                    }],
                    engrams: vec![],
                    available_providers: vec![ProviderKind::InvramNative],
                })
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let store = Arc::clone(&lw_deploy);
                let seq_c = Arc::clone(&seq);
                async move {
                    let n = seq_c.fetch_add(1, Ordering::SeqCst);
                    let w = make_worker(
                        &format!("w-cli-{n}"),
                        &req.model_name,
                        worker_port,
                        req.slot,
                        req.max_seq_len,
                        false,
                        true,
                    );
                    store.lock().expect("lock").push(w.clone());
                    Json(DeployResponse { worker: w })
                }
            }),
        )
        .route(
            "/agent/reconfigure",
            post(move |Json(body): Json<Value>| {
                let store = Arc::clone(&lw_reconf);
                async move {
                    let wid = body["worker_id"].as_str().unwrap_or("");
                    let mut guard = store.lock().expect("lock");
                    let w = guard
                        .iter_mut()
                        .find(|w| w.worker_id == wid)
                        .expect("worker exists for cli reconfigure");
                    if let Some(no_think) = body["no_think"].as_bool() {
                        w.thinking_enabled = !no_think;
                    }
                    Json(DeployResponse { worker: w.clone() })
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let store = Arc::clone(&lw_unload);
                async move {
                    store
                        .lock()
                        .expect("lock")
                        .retain(|w| w.worker_id != req.worker_id);
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4_096),
                    })
                }
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 0));
    state.register_worker("local", &initial_worker, true);
    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let bin = env!("CARGO_BIN_EXE_switchboard");

    let run_cli_json = |args: Vec<String>| {
        let bin_path = bin.to_string();
        tokio::task::spawn_blocking(move || {
            let output = std::process::Command::new(&bin_path)
                .args(&args)
                .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
                .env("RUST_LOG", "debug")
                .output()
                .expect("spawn compiled switchboard CLI");
            let stdout = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            assert!(
                output.status.success(),
                "CLI `{args:?}` failed with {:?}\nstdout: {stdout}\nstderr: {stderr}",
                output.status.code()
            );
            let parsed: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
                panic!(
                    "CLI `{args:?}` emitted non-JSON or noisy stdout ({e}):\nstdout: {stdout}\nstderr: {stderr}"
                )
            });
            parsed
        })
    };

    // 1. status --json
    let status_out = run_cli_json(vec![
        "status".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join status");
    assert_eq!(status_out["ok"], true);
    assert_eq!(status_out["action"], "status");
    assert!(status_out["quick_summary"].is_string());

    // 2. schema (always pure JSON)
    let schema_out = run_cli_json(vec!["schema".into(), "--url".into(), gw_url.clone()])
        .await
        .expect("join schema");
    assert_eq!(schema_out["schema_version"], "1.0");
    assert!(schema_out["actions"].is_array());
    assert!(schema_out["mcp_config"].is_object());

    // 3. models --json
    let models_out = run_cli_json(vec![
        "models".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join models");
    assert_eq!(models_out["ok"], true);
    assert_eq!(models_out["active_workers"].as_array().unwrap().len(), 1);
    assert_eq!(
        models_out["discovered_models"][0]["name"],
        "cli-main-model"
    );

    // 4. mode --ui dev --auto-follow on --smart-routing on --json
    let mode_out = run_cli_json(vec![
        "mode".into(),
        "--ui".into(),
        "dev".into(),
        "--auto-follow".into(),
        "on".into(),
        "--smart-routing".into(),
        "on".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join mode");
    assert_eq!(mode_out["ok"], true);
    assert_eq!(mode_out["profiles_and_settings"]["ui_mode"], "dev");
    assert_eq!(
        mode_out["profiles_and_settings"]["enforce_active_model"],
        true
    );
    assert_eq!(mode_out["routing"]["config"]["global_mode"], "smart");

    // 5. set --temp 0.3 --thinking off --json
    let set_out = run_cli_json(vec![
        "set".into(),
        "--temp".into(),
        "0.3".into(),
        "--thinking".into(),
        "off".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join set");
    assert_eq!(set_out["ok"], true);
    assert_eq!(set_out["model_name"], "cli-main-model");
    assert!((set_out["settings"]["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-4);
    assert_eq!(set_out["settings"]["thinking_enabled"], false);

    // 6. pause --json
    let pause_out = run_cli_json(vec![
        "pause".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join pause");
    assert_eq!(pause_out["ok"], true);
    assert_eq!(
        pause_out["pause"]["unloaded_workers"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 7. resume --json
    let resume_out = run_cli_json(vec![
        "resume".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join resume");
    assert_eq!(resume_out["ok"], true);
    assert_eq!(resume_out["resume"]["deployed"].as_array().unwrap().len(), 1);

    // 8. act '{"action":"status"}'
    let act_out = run_cli_json(vec![
        "act".into(),
        r#"{"action":"status"}"#.into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join act");
    assert_eq!(act_out["ok"], true);
    assert_eq!(act_out["action"], "status");
}

#[tokio::test]
async fn qa_ord020_compiled_switchboard_mcp_subprocesses() {
    let _env_guard = env_lock().lock().await;
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mock_agent = Router::new()
        .route(
            "/agent/status",
            get(|| async {
                Json(AgentStatusResponse {
                    node_id: "local".into(),
                    version: "0.1.0".into(),
                    host: HostTelemetry {
                        os: "linux".into(),
                        arch: "x86_64".into(),
                        hostname: "mcp-test".into(),
                        cpu_cores: 8,
                        ram_total_mib: 32_768,
                        ram_free_mib: 20_000,
                    },
                    gpus: vec![],
                    workers: vec![],
                    uptime_secs: 5,
                })
            }),
        )
        .route(
            "/agent/inventory",
            get(|| async {
                Json(json!({
                    "node_id": "local",
                    "models": [],
                    "engrams": [],
                    "available_providers": ["invram_native"]
                }))
            }),
        );
    let (agent_port, _h_agent) = spawn_router(mock_agent).await;

    let state = GatewayState::new(gw_config(format!("http://127.0.0.1:{agent_port}"), 0));
    let (gw_port, _h_gw) = spawn_router(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let bin = env!("CARGO_BIN_EXE_switchboard");

    let run_mcp_session = |stdin_bytes: Vec<u8>| {
        let bin_path = bin.to_string();
        let url = gw_url.clone();
        tokio::task::spawn_blocking(move || {
            let mut child = Command::new(&bin_path)
                .args(["mcp", "--url", &url])
                .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
                .env("RUST_LOG", "debug")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn compiled switchboard mcp");
            {
                let mut stdin = child.stdin.take().expect("mcp stdin");
                stdin.write_all(&stdin_bytes).expect("write mcp stdin");
                stdin.flush().expect("flush mcp stdin");
            }
            let output = child.wait_with_output().expect("wait for switchboard mcp");
            let stdout = String::from_utf8(output.stdout).expect("mcp stdout must be UTF-8");
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            assert!(
                output.status.success(),
                "switchboard mcp exited {:?}\nstdout: {stdout}\nstderr: {stderr}",
                output.status.code()
            );
            stdout
        })
    };

    // Helper to parse consecutive Content-Length frames from raw stdout.
    fn parse_content_length_frames(raw: &str) -> Vec<Value> {
        let bytes = raw.as_bytes();
        let mut pos = 0usize;
        let mut frames = Vec::new();
        while pos < bytes.len() {
            let rest = &raw[pos..];
            let Some(hdr_end) = rest.find("\r\n\r\n") else {
                panic!("missing CRLFCRLF header terminator in MCP output at offset {pos}: {rest:?}");
            };
            let hdr_block = &rest[..hdr_end];
            let len_str = hdr_block
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| v.trim())
                })
                .expect("Content-Length header present");
            let body_len: usize = len_str.parse().expect("valid Content-Length integer");
            let body_start = pos + hdr_end + 4;
            let body_end = body_start + body_len;
            assert!(
                body_end <= bytes.len(),
                "truncated Content-Length frame: expected {body_len} bytes, remaining {}",
                bytes.len() - body_start
            );
            let val: Value =
                serde_json::from_slice(&bytes[body_start..body_end]).expect("valid JSON-RPC frame");
            frames.push(val);
            pos = body_end;
        }
        frames
    }

    // 1. Newline-delimited JSON-RPC: initialize -> notifications/initialized (ZERO reply) -> tools/list (12 tools) -> tools/call status & set_global_mode.
    let newline_input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"switchboard_status\",\"arguments\":{}}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"switchboard_set_global_mode\",\"arguments\":{\"ui_mode\":\"dev\",\"enforce_active_model\":true,\"smart_routing\":true}}}\n"
    );
    let nl_stdout = tokio::time::timeout(
        Duration::from_secs(10),
        run_mcp_session(newline_input.as_bytes().to_vec()),
    )
    .await
    .expect("newline MCP session timed out")
    .expect("join newline MCP");

    let nl_lines: Vec<&str> = nl_stdout.lines().collect();
    assert_eq!(
        nl_lines.len(),
        4,
        "expected exactly 4 replies (notifications/initialized must emit zero reply), got: {nl_stdout}"
    );
    let r_init: Value = serde_json::from_str(nl_lines[0]).expect("parse init");
    assert_eq!(r_init["id"], 1);
    assert_eq!(r_init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(r_init["result"]["serverInfo"]["name"], "invram-switchboard");

    let r_tools: Value = serde_json::from_str(nl_lines[1]).expect("parse tools/list");
    assert_eq!(r_tools["id"], 2);
    assert_eq!(
        r_tools["result"]["tools"].as_array().unwrap().len(),
        12,
        "MCP server must expose exactly 12 typed tools"
    );

    let r_status: Value = serde_json::from_str(nl_lines[2]).expect("parse switchboard_status");
    assert_eq!(r_status["id"], 3);
    assert_eq!(r_status["result"]["isError"], false);
    let status_inner: Value = serde_json::from_str(
        r_status["result"]["content"][0]["text"]
            .as_str()
            .expect("status content text"),
    )
    .expect("parse inner status JSON");
    assert_eq!(status_inner["ok"], true);
    assert_eq!(status_inner["action"], "status");

    let r_mode: Value =
        serde_json::from_str(nl_lines[3]).expect("parse switchboard_set_global_mode");
    assert_eq!(r_mode["id"], 4);
    assert_eq!(r_mode["result"]["isError"], false);
    let mode_inner: Value = serde_json::from_str(
        r_mode["result"]["content"][0]["text"]
            .as_str()
            .expect("mode content text"),
    )
    .expect("parse inner mode JSON");
    assert_eq!(mode_inner["ok"], true);
    assert_eq!(mode_inner["profiles_and_settings"]["ui_mode"], "dev");
    assert_eq!(
        mode_inner["profiles_and_settings"]["enforce_active_model"],
        true
    );
    assert_eq!(mode_inner["routing"]["config"]["global_mode"], "smart");

    // 2. Content-Length framed JSON-RPC: initialize -> tools/list -> tools/call switchboard_status.
    let frame = |s: &str| format!("Content-Length: {}\r\n\r\n{}", s.len(), s);
    let framed_input = format!(
        "{}{}{}",
        frame(r#"{"jsonrpc":"2.0","id":10,"method":"initialize","params":{}}"#),
        frame(r#"{"jsonrpc":"2.0","id":11,"method":"tools/list"}"#),
        frame(
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"switchboard_status","arguments":{}}}"#
        )
    );
    let cl_stdout = tokio::time::timeout(
        Duration::from_secs(10),
        run_mcp_session(framed_input.into_bytes()),
    )
    .await
    .expect("Content-Length MCP session timed out")
    .expect("join Content-Length MCP");

    let cl_frames = parse_content_length_frames(&cl_stdout);
    assert_eq!(cl_frames.len(), 3);
    assert_eq!(cl_frames[0]["id"], 10);
    assert_eq!(cl_frames[0]["result"]["serverInfo"]["name"], "invram-switchboard");
    assert_eq!(cl_frames[1]["id"], 11);
    assert_eq!(cl_frames[1]["result"]["tools"].as_array().unwrap().len(), 12);
    assert_eq!(cl_frames[2]["id"], 12);
    assert_eq!(cl_frames[2]["result"]["isError"], false);
    let cl_status_inner: Value = serde_json::from_str(
        cl_frames[2]["result"]["content"][0]["text"]
            .as_str()
            .expect("framed status text"),
    )
    .expect("parse framed inner status JSON");
    assert_eq!(cl_status_inner["ok"], true);

    // 3. Oversized and malformed Content-Length headers return clean JSON-RPC -32600 error without hanging or OOM.
    for bad_header in [
        "Content-Length: 999999999\r\n\r\n",
        "Content-Length: not-a-number\r\n\r\n",
    ] {
        let err_stdout = tokio::time::timeout(
            Duration::from_secs(5),
            run_mcp_session(bad_header.as_bytes().to_vec()),
        )
        .await
        .unwrap_or_else(|_| panic!("MCP hung on bad header `{bad_header:?}`"))
        .expect("join bad-header MCP");
        let err_frames = parse_content_length_frames(&err_stdout);
        assert_eq!(err_frames.len(), 1);
        assert_eq!(
            err_frames[0]["error"]["code"], -32600,
            "expected -32600 Invalid Request for `{bad_header:?}`, got {}",
            err_frames[0]
        );
    }
}
/// Exercise the actual authenticated agent, curl, SHA verification, and the
/// native --version probe. The gateway and other machine must remain unpaired.
#[tokio::test]
async fn engine_setup_binds_approval_and_verified_release_to_one_agent() {
    use invram_switchboard::gateway::updates::{compute_file_sha256, current_platform_target};
    let _guard = env_lock().lock().await;
    let temp = tempfile::tempdir().unwrap();
    let install = temp.path().join("runtime");
    let _dir = EnvVarGuard::set("SWITCHBOARD_RUNTIME_INSTALL_DIR", &install);
    let _loopback = EnvVarGuard::set("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", "1");
    let asset = format!(
        "invram-run-{}{}",
        current_platform_target(),
        std::env::consts::EXE_SUFFIX
    );
    let license = "QA engine license";
    let digest = |name: &str, bytes: &[u8]| {
        let path = temp.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        compute_file_sha256(&path).unwrap()
    };
    let file_sha = digest("fixture", versioned_runtime());
    let license_sha = digest("license", license.as_bytes());
    let requests = Arc::new(AtomicUsize::new(0));
    let downloads = requests.clone();
    let port = Arc::new(OnceLock::<u16>::new());
    let service_port = port.clone();
    let bad_license = Arc::new(AtomicBool::new(true));
    let tamper = bad_license.clone();
    let release = Router::new().route("/release",get(move || {
        let base = format!("http://127.0.0.1:{}",service_port.get().unwrap());
        let data = json!({"tag_name":"v0.3.0-qa-verified","assets":[
            {"name":asset, "browser_download_url":format!("{base}/engine"),"digest":format!("sha256:{file_sha}")},
            {"name":"LICENSE","browser_download_url":format!("{base}/terms"),"digest":format!("sha256:{license_sha}")}
        ]});
        async move { Json(data) }
    })).route("/terms",get(move || {
        let text = if tamper.load(Ordering::SeqCst) { "Different license" } else {license};
        async move { text }
    })).route("/engine", get(move || {
        let index=downloads.fetch_add(1,Ordering::SeqCst);
        async move { if index==0 { b"corrupt".as_slice() } else { versioned_runtime() } }
    }));
    let (p, _release) = spawn_router(release).await;
    port.set(p).unwrap();
    let _source = EnvVarGuard::set(
        "SWITCHBOARD_RUNTIME_UPDATE_URL",
        format!("http://127.0.0.1:{p}/release"),
    );
    let agent = |token| {
        build_agent_router(AgentServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            bearer_token: token,
            token_file: None,
            model_dirs: vec![],
            engram_dirs: vec![],
            invram_bin: None,
        })
        .unwrap()
    };
    let token = generate_bearer_token_hex().unwrap();
    let (local, _local) = spawn_router(agent(None)).await;
    let (remote, _remote) = spawn_router(agent(Some(token.clone()))).await;
    let gw = build_gateway_router(gw_config(format!("http://127.0.0.1:{local}"), 8088));
    let (gateway, _gw) = spawn_router(gw).await;
    let base = format!("http://127.0.0.1:{gateway}/api");
    let client = reqwest::Client::new();
    let remote_url = format!("http://127.0.0.1:{remote}");
    let preview = json!({"action":"preview"});
    assert_eq!(
        client
            .post(format!("{remote_url}/agent/runtime/setup"))
            .json(&preview)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let connected: NodeFleetEntry = client
        .post(format!("{base}/nodes"))
        .json(&json!({
            "name":"Studio","endpoint_url":remote_url,"transport":"lan","bearer_token":token
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let node = connected.descriptor.node_id;
    let send = |id: &str, request: &serde_json::Value| {
        client
            .post(format!("{base}/runtime/setup"))
            .json(&json!({"node_id":id,"request":request}))
            .send()
    };
    assert_eq!(
        send("", &preview).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send(
            &node,
            &json!({"action":"preview","download_url":"https://invalid.example/"})
        )
        .await
        .unwrap()
        .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        send(&node, &preview).await.unwrap().status(),
        StatusCode::BAD_GATEWAY
    );
    bad_license.store(false, Ordering::SeqCst);
    let reviewed: serde_json::Value = send(&node, &preview)
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reviewed["license"], license);
    assert_eq!(reviewed["candidate"]["can_apply"], true);
    // A second dashboard can inspect this agent without revoking the first
    // review. After either approval succeeds, both reviews must be stale.
    let second: serde_json::Value = send(&node, &preview).await.unwrap().json().await.unwrap();
    assert_ne!(second["review_id"], reviewed["review_id"]);
    let mut approval = json!({"action":"install","user_approved":false,"review_id":reviewed["review_id"],
        "expected_sha256":reviewed["candidate"]["expected_sha256"],"license_sha256":reviewed["license_sha256"]});
    assert_eq!(
        send(&node, &approval).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
    approval["user_approved"] = json!(true);
    for key in ["review_id", "expected_sha256", "license_sha256"] {
        let mut mismatch = approval.clone();
        mismatch[key] = json!("0".repeat(64));
        assert_eq!(
            send(&node, &mismatch).await.unwrap().status(),
            StatusCode::CONFLICT
        );
    }
    assert_eq!(
        send("local", &approval).await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    assert!(!install.exists());
    assert_eq!(
        send(&node, &approval).await.unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(std::fs::read_dir(&install).unwrap().count(), 0);
    let result: serde_json::Value = send(&node, &approval)
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(result["installed"], true);
    assert_eq!(result["version"], "invram-run 0.3.0-qa-verified");
    assert_eq!(
        send(&node, &approval).await.unwrap().status(),
        StatusCode::CONFLICT
    );
    approval["review_id"] = second["review_id"].clone();
    assert_eq!(send(&node, &approval).await.unwrap().status(), StatusCode::CONFLICT);
    let current: serde_json::Value = send(&node, &preview).await.unwrap().json().await.unwrap();
    assert_eq!(current["candidate"]["can_apply"], false);
    assert_eq!(requests.load(Ordering::SeqCst), 2);
    let local: serde_json::Value = client
        .get(format!("{base}/runtime/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(local["installed"], false);
}
