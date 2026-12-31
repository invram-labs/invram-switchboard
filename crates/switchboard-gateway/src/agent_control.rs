//! Self-describing AI Agent Control Plane (`GET /api/agent`, alias `GET /api/schema`)
//! and forgiving single-endpoint intent executor (`POST /api/agent/act`) (`ORD-020`).
//!
//! Strictly mounted inside `api_routes` under `admin_origin_guard_middleware`
//! (zero wildcard CORS). Reuses existing `GatewayState`, `GraceQueue` `ReloadGuard`s,
//! and atomic `presets` persistence so external agents (Hermes, Skydive, Claude Code,
//! Codex, Cursor, OpenClaw, or local models) inspect live state and toggle every
//! Switchboard setting cleanly without guessing internal schemas.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use switchboard_agent::transports::tailscale::discover_tailscale_peers;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, normalize_gpu_indices,
    AgentInventoryResponse, DeployRequest, DeployResponse, DiscoveredEngram, DiscoveredModel,
    SwitchEngramRequest, UnloadRequest, UnloadResponse, VramPreflightRequest,
    VramPreflightResponse, WorkerInfo, WorkerState,
};
use switchboard_core::constants::{
    MAX_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP2_DEPTH_PCT, MAX_SEQ_LEN_AUTO, MAX_SEQ_LEN_MAX,
    MAX_SEQ_LEN_MIN, MIN_CASCADE_STOP1_DEPTH_PCT, MIN_CASCADE_STOP2_DEPTH_PCT,
    SWITCHBOARD_VERSION,
};
use switchboard_core::invram_flags::{EngramMode, EngramSelection};
use switchboard_core::provider::ProviderKind;
use switchboard_core::routing::{ConfidenceThreshold, RoutingMode, SlotAlias, SlotBinding};
use switchboard_core::transport::{SshTunnelSpec, TransportKind};
use switchboard_core::ui_api::AddNodeRequest;
use switchboard_core::SwitchboardError;

use crate::presets::{
    activate_profile_inner, is_valid_ui_mode, pause_profile_inner, resume_profile_inner,
    unload_workers_parallel, ProfilePauseRequest, SaveProfileRequest, UpdateModelSettingsRequest,
};
use crate::state::{
    unix_timestamp_ms, validate_cascade_classifier_url, GatewayState, ParkedWorkerEntry,
};

/// Default context length used when an agent omits `max_seq_len` / `ctx` on `preflight` or `load`.
const DEFAULT_AGENT_MAX_SEQ_LEN: u32 = 32_768;

/// Short timeout for best-effort node inventory fetches so offline agents never stall `/api/agent`.
const INVENTORY_FETCH_TIMEOUT: Duration = Duration::from_secs(2);

/// Forgiving GPU list input accepted on `POST /api/agent/act` (`gpus` / `gpu_indices`) (`ORD-021`).
///
/// Accepts a JSON array (`[0, 1]`), a comma-separated string (`"0,1"`), or a single integer (`0`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum GpuListInput {
    List(Vec<u32>),
    Csv(String),
    Single(u32),
}

impl GpuListInput {
    /// Parse into an ordered list of non-negative GPU ordinal indices.
    pub fn parse_indices(&self) -> Result<Vec<u32>, String> {
        match self {
            Self::List(v) => Ok(v.clone()),
            Self::Single(idx) => Ok(vec![*idx]),
            Self::Csv(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Ok(Vec::new());
                }
                let mut out = Vec::new();
                for part in trimmed.split(',') {
                    let seg = part.trim();
                    if seg.is_empty() {
                        return Err(format!(
                            "invalid `gpus` value `{raw}`: empty entry between commas"
                        ));
                    }
                    let idx = seg.parse::<u32>().map_err(|_| {
                        format!(
                            "invalid `gpus` entry `{seg}` in `{raw}`: expected non-negative GPU integer index"
                        )
                    })?;
                    out.push(idx);
                }
                Ok(out)
            }
        }
    }
}

/// Forgiving context-length input accepted on `POST /api/agent/act` (`max_seq_len` / `ctx` / `num_ctx`) (`ORD-022`).
///
/// Accepts an integer (`0` or `512..=1048576`), a numeric string (`"32768"`), or `"auto"` (`0`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum MaxSeqLenInput {
    Number(u32),
    Text(String),
}

impl MaxSeqLenInput {
    /// Parse into `0` (`auto`) or an unsigned integer context window length.
    pub fn parse_u32(&self) -> Result<u32, String> {
        match self {
            Self::Number(v) => Ok(*v),
            Self::Text(raw) => {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("auto") {
                    Ok(MAX_SEQ_LEN_AUTO)
                } else {
                    trimmed.parse::<u32>().map_err(|_| {
                        format!(
                            "invalid max_seq_len `{trimmed}`; expected `auto`, `0`, or non-negative integer"
                        )
                    })
                }
            }
        }
    }
}

/// Forgiving flat JSON request accepted by `POST /api/agent/act` (`ORD-020`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AgentActionRequest {
    pub action: String,

    // Target / node / model selectors
    #[serde(default)]
    pub node_id: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub worker_id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub slot: Option<String>,

    // GPU / runtime deployment & reconfigure parameters
    #[serde(default)]
    pub gpu: Option<u32>,
    #[serde(default)]
    pub gpu_index: Option<u32>,
    #[serde(default)]
    pub gpus: Option<GpuListInput>,
    #[serde(default)]
    pub gpu_indices: Option<GpuListInput>,
    #[serde(default)]
    pub max_seq_len: Option<MaxSeqLenInput>,
    #[serde(default)]
    pub ctx: Option<MaxSeqLenInput>,
    #[serde(default)]
    pub num_ctx: Option<MaxSeqLenInput>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub thinking_enabled: Option<bool>,
    #[serde(default)]
    pub mtp: Option<bool>,
    #[serde(default)]
    pub engram: Option<String>,
    #[serde(default)]
    pub engram_mode: Option<String>,
    #[serde(default)]
    pub allow_multi_model: Option<bool>,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,

    // Per-model generation enforcement parameters
    #[serde(default)]
    pub enforce: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub temp: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub reset: Option<bool>,

    // Global mode & calibrated cascade parameters
    #[serde(default)]
    pub ui_mode: Option<String>,
    #[serde(default)]
    pub ui: Option<String>,
    #[serde(default)]
    pub enforce_active_model: Option<bool>,
    #[serde(default)]
    pub auto_follow: Option<bool>,
    #[serde(default)]
    pub checkpoint_context_enabled: Option<bool>,
    #[serde(default)]
    pub checkpoint: Option<bool>,
    #[serde(default)]
    pub smart_routing: Option<bool>,
    #[serde(default)]
    pub cascade: Option<bool>,
    #[serde(default)]
    pub enable_calibrated_cascade: Option<bool>,
    #[serde(default)]
    pub cascade_threshold: Option<ConfidenceThreshold>,
    #[serde(default)]
    pub cascade_confidence_threshold: Option<ConfidenceThreshold>,
    #[serde(default)]
    pub cascade_max_ms: Option<u32>,
    #[serde(default)]
    pub cascade_max_latency_ms: Option<u32>,
    #[serde(default)]
    pub cascade_fast_role: Option<String>,
    #[serde(default)]
    pub cascade_fast_slot: Option<String>,
    #[serde(default)]
    pub cascade_escalate_role: Option<String>,
    #[serde(default)]
    pub cascade_escalate_slot: Option<String>,
    #[serde(default)]
    pub cascade_url: Option<String>,
    #[serde(default)]
    pub cascade_classifier_url: Option<String>,
    #[serde(default)]
    pub cascade_two_stop: Option<bool>,
    #[serde(default)]
    pub cascade_two_stop_enabled: Option<bool>,
    #[serde(default)]
    pub cascade_stop1_pct: Option<u8>,
    #[serde(default)]
    pub cascade_stop1_depth_pct: Option<u8>,
    #[serde(default)]
    pub cascade_stop2_pct: Option<u8>,
    #[serde(default)]
    pub cascade_stop2_depth_pct: Option<u8>,

    // Profile & pause parameters
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub profile_name: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub free_gpu: Option<bool>,

    // Remote node management parameters
    #[serde(default)]
    pub transport: Option<String>,
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub bearer_token: Option<String>,
    #[serde(default)]
    pub tailscale_host: Option<String>,
    #[serde(default)]
    pub ssh_tunnel: Option<SshTunnelSpec>,

    // Tolerate any unknown extra keys gracefully instead of failing deserialization
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Serialize)]
struct AgentReconfigurePayload {
    worker_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    engram: Option<EngramSelection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_seq_len: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    no_think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drain_timeout_secs: Option<u64>,
}

/// `GET /api/agent` (alias `GET /api/schema`) — self-describing live capability
/// manifest, quick summary, CLI quickstart, MCP config, live state, and action schemas.
pub async fn get_agent_manifest(State(state): State<GatewayState>) -> Response {
    state.sync_all_nodes().await;
    let local_inventory = fetch_node_inventory_opt(&state, "local").await;
    let (quick_summary, live_state) = build_live_state_and_summary(&state, local_inventory);

    let port = state.config.port;
    let gateway_url = format!("http://127.0.0.1:{port}");
    let openai_base_url = format!("{gateway_url}/v1");
    let anthropic_base_url = gateway_url.clone();

    let cli_quickstart = vec![
        "switchboard status --json".to_string(),
        "switchboard schema".to_string(),
        "switchboard models --json".to_string(),
        "switchboard preflight <MODEL> --gpu 0 --ctx auto --json".to_string(),
        "switchboard load <MODEL> --role default --ctx auto --thinking off --json".to_string(),
        "switchboard load <MODEL> --gpus 0,1 --json".to_string(),
        "switchboard set --thinking off --temp 0.2 --ctx auto --json".to_string(),
        "switchboard mode --auto-follow on --smart-routing on --cascade on --cascade-threshold 0.85 --cascade-two-stop on --cascade-stop1-pct 33 --cascade-stop2-pct 50 --json".to_string(),
        "switchboard role coder <MODEL_OR_WORKER> --json".to_string(),
        "switchboard park default --json && switchboard wake default --json".to_string(),
        "switchboard profile save Coding --json && switchboard pause --json && switchboard resume --json".to_string(),
        format!("switchboard mcp --url {gateway_url}"),
    ];

    let mcp_config = json!({
        "mcpServers": {
            "invram-switchboard": {
                "command": "switchboard",
                "args": ["mcp", "--url", gateway_url]
            }
        }
    });

    let payload = json!({
        "schema_version": "1.0",
        "service": "invram-switchboard",
        "version": SWITCHBOARD_VERSION,
        "gateway_url": gateway_url,
        "openai_base_url": openai_base_url,
        "anthropic_base_url": anthropic_base_url,
        "virtual_model": "switchboard",
        "quick_summary": quick_summary,
        "cli_quickstart": cli_quickstart,
        "mcp_config": mcp_config,
        "live_state": live_state,
        "actions": action_schema_descriptors(),
    });

    (StatusCode::OK, Json(payload)).into_response()
}

/// `POST /api/agent/act` — forgiving single-endpoint intent executor for AI agents.
pub async fn execute_agent_action(State(state): State<GatewayState>, body: Bytes) -> Response {
    let req: AgentActionRequest = match serde_json::from_slice(&body) {
        Ok(parsed) => parsed,
        Err(err) => {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!("invalid JSON body for /api/agent/act: {err}"),
            );
        }
    };

    let normalized = req
        .action
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");

    match normalized.as_str() {
        "status" => handle_status(&state).await,
        "list_models" | "models" => handle_list_models(&state, &req).await,
        "preflight" | "preflight_model" => handle_preflight(&state, &req).await,
        "load" | "load_model" | "deploy" => handle_load(&state, &req).await,
        "unload" | "unload_model" => handle_unload(&state, &req).await,
        "park" | "park_model" => handle_park(&state, &req).await,
        "wake" | "wake_model" => handle_wake(&state, &req).await,
        "switch_engram" => handle_switch_engram(&state, &req).await,
        "set_model_settings" | "set_settings" | "set" => {
            handle_set_model_settings(&state, &req).await
        }
        "set_mode" | "set_global_mode" | "mode" => handle_set_mode(&state, &req),
        "bind_role" | "role" => handle_bind_role(&state, &req).await,
        "list_profiles" => handle_list_profiles(&state),
        "save_profile" => handle_save_profile(&state, &req),
        "activate_profile" => handle_activate_profile(&state, &req).await,
        "delete_profile" => handle_delete_profile(&state, &req),
        "pause" | "pause_gpus" => handle_pause(&state, &req).await,
        "resume" | "resume_gpus" => handle_resume(&state).await,
        "list_nodes" | "nodes" => handle_list_nodes(&state).await,
        "discover_tailscale" => handle_discover_tailscale(&state).await,
        "add_node" => handle_add_node(&state, &req).await,
        "remove_node" | "delete_node" => handle_remove_node(&state, &req),
        other => action_error(
            StatusCode::BAD_REQUEST,
            format!(
                "unknown action `{other}`; valid actions: status, list_models, preflight, load, unload, park, wake, switch_engram, set_model_settings, set_mode, bind_role, list_profiles, save_profile, activate_profile, delete_profile, pause, resume, list_nodes, discover_tailscale, add_node, remove_node"
            ),
        ),
    }
}

// ============================================================================
// Action Implementations
// ============================================================================

async fn handle_status(state: &GatewayState) -> Response {
    state.sync_all_nodes().await;
    let local_inventory = fetch_node_inventory_opt(state, "local").await;
    let (quick_summary, live_state) = build_live_state_and_summary(state, local_inventory);
    action_ok(
        "status",
        json!({
            "quick_summary": quick_summary,
            "live_state": live_state,
        }),
    )
}

async fn handle_list_models(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let node_id = clean_opt(req.node_id.as_deref()).unwrap_or("local");
    if state.get_node_entry(node_id).is_none() {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "unknown node `{node_id}`; registered nodes: {}",
                state.registered_node_ids().join(", ")
            ),
        );
    }

    state.sync_all_nodes().await;
    let inventory = fetch_node_inventory_opt(state, node_id).await;
    let active_workers: Vec<Value> = state
        .live_worker_snapshots()
        .into_iter()
        .filter(|s| s.node_id == node_id)
        .map(|s| {
            let slots = state.slots_for_worker(&s.worker.worker_id);
            json!({
                "node_id": s.node_id,
                "bound_slots": slots,
                "worker": s.worker,
            })
        })
        .collect();
    let parked_workers: Vec<ParkedWorkerEntry> = state
        .list_parked_workers()
        .into_iter()
        .filter(|p| p.node_id == node_id)
        .collect();

    let (discovered_models, discovered_engrams, available_providers, inventory_available) =
        match inventory {
            Some(inv) => (inv.models, inv.engrams, inv.available_providers, true),
            None => (Vec::new(), Vec::new(), Vec::new(), false),
        };

    action_ok(
        "list_models",
        json!({
            "node_id": node_id,
            "inventory_available": inventory_available,
            "active_workers": active_workers,
            "parked_workers": parked_workers,
            "discovered_models": discovered_models,
            "discovered_engrams": discovered_engrams,
            "available_providers": available_providers,
        }),
    )
}

async fn handle_preflight(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let node_id = clean_opt(req.node_id.as_deref()).unwrap_or("local");
    let Some(raw_model) = clean_opt(req.model.as_deref())
        .or_else(|| clean_opt(req.model_path.as_deref()))
        .or_else(|| clean_opt(req.target.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`preflight` requires `model` (discovered model name/id, file path, Ollama tag, or endpoint URL)",
        );
    };

    let (gpu_index, gpu_indices) = match resolve_requested_gpus(req) {
        Ok(pair) => pair,
        Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
    };

    let inventory = fetch_node_inventory_opt(state, node_id).await;
    let matched_model = inventory
        .as_ref()
        .and_then(|inv| match_discovered_model(&inv.models, raw_model));
    let resolved_model_path = matched_model
        .map(|m| m.path.clone())
        .unwrap_or_else(|| raw_model.to_string());
    let inferred_provider =
        parse_provider_or_auto(req.provider.as_deref(), matched_model, &resolved_model_path)
            .unwrap_or(ProviderKind::Ollama);

    let default_ctx = if inferred_provider == ProviderKind::InvramNative {
        MAX_SEQ_LEN_AUTO
    } else {
        DEFAULT_AGENT_MAX_SEQ_LEN
    };
    let max_seq_len = match resolve_requested_max_seq_len(req, default_ctx) {
        Ok(v) => v,
        Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
    };
    if max_seq_len != MAX_SEQ_LEN_AUTO && !(MAX_SEQ_LEN_MIN..=MAX_SEQ_LEN_MAX).contains(&max_seq_len)
    {
        return action_error(
            StatusCode::BAD_REQUEST,
            format!(
                "max_seq_len `{max_seq_len}` must be 0 (`auto`) or within {MAX_SEQ_LEN_MIN}..={MAX_SEQ_LEN_MAX}"
            ),
        );
    }

    let engram = match resolve_engram_selection(
        req.engram.as_deref(),
        req.engram_mode.as_deref(),
        inventory.as_ref().map(|i| i.engrams.as_slice()),
    ) {
        Ok(sel) => sel,
        Err((status, msg)) => return action_error(status, msg),
    };

    let payload = VramPreflightRequest {
        gpu_index,
        gpu_indices,
        model_path: resolved_model_path.clone(),
        max_seq_len,
        engram,
    };

    let agent_req = match state.agent_request(node_id, reqwest::Method::POST, "/agent/preflight") {
        Ok(r) => r.json(&payload),
        Err(err) => return switchboard_action_error(err),
    };

    let upstream = match agent_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("agent preflight request failed on node `{node_id}`: {err}"),
            );
        }
    };

    let status = upstream.status();
    let bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("failed reading agent preflight response: {err}"),
            );
        }
    };

    if !status.is_success() {
        return upstream_action_error(status, &bytes, "agent preflight failed");
    }

    match serde_json::from_slice::<VramPreflightResponse>(&bytes) {
        Ok(preflight) => action_ok(
            "preflight",
            json!({
                "node_id": node_id,
                "resolved_model_path": resolved_model_path,
                "matched_inventory_model": matched_model.map(|m| &m.name),
                "preflight": preflight,
            }),
        ),
        Err(err) => action_error(
            StatusCode::BAD_GATEWAY,
            format!("invalid preflight JSON from node `{node_id}`: {err}"),
        ),
    }
}

async fn handle_load(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let node_id = clean_opt(req.node_id.as_deref()).unwrap_or("local");
    let Some(raw_model) = clean_opt(req.model.as_deref())
        .or_else(|| clean_opt(req.model_path.as_deref()))
        .or_else(|| clean_opt(req.target.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`load` requires `model` (discovered model name/id, file path, Ollama tag, or endpoint URL)",
        );
    };

    let parsed_slot = match clean_opt(req.role.as_deref()).or_else(|| clean_opt(req.slot.as_deref()))
    {
        Some(raw_role) => match raw_role.parse::<SlotAlias>() {
            Ok(slot) => Some(slot),
            Err(_) => {
                return action_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "invalid role `{raw_role}`; valid roles: {}",
                        valid_roles_csv()
                    ),
                );
            }
        },
        None => None,
    };

    let (gpu_index, gpu_indices) = match resolve_requested_gpus(req) {
        Ok(pair) => pair,
        Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
    };

    let inventory = fetch_node_inventory_opt(state, node_id).await;
    let matched_model = inventory
        .as_ref()
        .and_then(|inv| match_discovered_model(&inv.models, raw_model));

    let model_path = matched_model
        .map(|m| m.path.clone())
        .unwrap_or_else(|| raw_model.to_string());

    let provider = match parse_provider_or_auto(req.provider.as_deref(), matched_model, &model_path)
    {
        Ok(p) => p,
        Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
    };

    let default_ctx = if provider == ProviderKind::InvramNative {
        MAX_SEQ_LEN_AUTO
    } else {
        DEFAULT_AGENT_MAX_SEQ_LEN
    };
    let max_seq_len = match resolve_requested_max_seq_len(req, default_ctx) {
        Ok(v) => v,
        Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
    };
    if max_seq_len != MAX_SEQ_LEN_AUTO && !(MAX_SEQ_LEN_MIN..=MAX_SEQ_LEN_MAX).contains(&max_seq_len)
    {
        return action_error(
            StatusCode::BAD_REQUEST,
            format!(
                "max_seq_len `{max_seq_len}` must be 0 (`auto`) or within {MAX_SEQ_LEN_MIN}..={MAX_SEQ_LEN_MAX}"
            ),
        );
    }

    let model_name = clean_opt(req.model_name.as_deref())
        .or_else(|| clean_opt(req.name.as_deref()))
        .map(ToString::to_string)
        .or_else(|| matched_model.map(|m| m.name.clone()))
        .unwrap_or_else(|| derive_model_name(&model_path));

    let engram = match resolve_engram_selection(
        req.engram.as_deref(),
        req.engram_mode.as_deref(),
        inventory.as_ref().map(|i| i.engrams.as_slice()),
    ) {
        Ok(sel) => sel,
        Err((status, msg)) => return action_error(status, msg),
    };

    let thinking = req.thinking.or(req.thinking_enabled).unwrap_or(true);
    let mtp = req.mtp.unwrap_or(true);
    let allow_multi_model = req.allow_multi_model.unwrap_or(true);

    let deploy_req = DeployRequest {
        provider,
        model_path,
        model_name,
        gpu_index,
        gpu_indices,
        slot: parsed_slot,
        engram,
        max_seq_len,
        mtp,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: !thinking,
        cubin_dir: None,
        allow_multi_model,
    };

    let reload_guard = parsed_slot.map(|s| state.grace.begin_reload(vec![s], None));

    let agent_req = match state.agent_request(node_id, reqwest::Method::POST, "/agent/deploy") {
        Ok(r) => r.json(&deploy_req),
        Err(err) => {
            drop(reload_guard);
            return switchboard_action_error(err);
        }
    };

    let upstream = match agent_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("agent deploy failed on node `{node_id}`: {err}"),
            );
        }
    };

    let status = upstream.status();
    let bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("failed reading agent deploy response: {err}"),
            );
        }
    };

    if !status.is_success() {
        drop(reload_guard);
        return upstream_action_error(status, &bytes, "agent deploy failed");
    }

    let mut deploy_resp: DeployResponse = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("invalid agent deploy JSON from node `{node_id}`: {err}"),
            );
        }
    };

    if deploy_resp.worker.slot.is_none() {
        deploy_resp.worker.slot = parsed_slot;
    }
    state.register_worker(node_id, &deploy_resp.worker, true);
    if let Some(slot) = parsed_slot {
        state.rebind_worker_slots(node_id, &deploy_resp.worker, &[slot]);
    }
    drop(reload_guard);

    action_ok(
        "load",
        json!({
            "node_id": node_id,
            "provider": provider,
            "worker": deploy_resp.worker,
        }),
    )
}

async fn handle_unload(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_target) = clean_opt(req.target.as_deref())
        .or_else(|| clean_opt(req.worker_id.as_deref()))
        .or_else(|| clean_opt(req.model_name.as_deref()))
        .or_else(|| clean_opt(req.model.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`unload` requires `target` (`\"all\"`, worker_id, model_name, or role/slot)",
        );
    };

    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    if raw_target.eq_ignore_ascii_case("all") {
        let mut all_ids: Vec<String> = state
            .live_worker_snapshots()
            .into_iter()
            .map(|s| s.worker.worker_id)
            .collect();
        all_ids.sort();
        let (unloaded_worker_ids, errors) = if all_ids.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            unload_workers_parallel(state, &all_ids).await
        };
        return action_ok(
            "unload",
            json!({
                "target": "all",
                "unloaded_worker_ids": unloaded_worker_ids,
                "errors": errors,
            }),
        );
    }

    let matched_ids = resolve_live_worker_ids(state, raw_target);
    if !matched_ids.is_empty() {
        let (unloaded_worker_ids, errors) = unload_workers_parallel(state, &matched_ids).await;
        if unloaded_worker_ids.is_empty() && !errors.is_empty() {
            return action_error(StatusCode::BAD_GATEWAY, errors.join("; "));
        }
        return action_ok(
            "unload",
            json!({
                "target": raw_target,
                "unloaded_worker_ids": unloaded_worker_ids,
                "errors": errors,
            }),
        );
    }

    // If no live worker matched, check parked workers so unloading a parked card also succeeds cleanly.
    if let Some(parked) = resolve_parked_worker(state, raw_target) {
        state.remove_parked_worker(&parked.worker_id);
        return action_ok(
            "unload",
            json!({
                "target": raw_target,
                "unloaded_worker_ids": vec![parked.worker_id],
                "removed_from_parked": true,
                "errors": Vec::<String>::new(),
            }),
        );
    }

    action_error(
        StatusCode::NOT_FOUND,
        format!(
            "no live or parked worker matched target `{raw_target}`; {}",
            describe_available_targets(state)
        ),
    )
}

async fn handle_park(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_target) = clean_opt(req.target.as_deref())
        .or_else(|| clean_opt(req.worker_id.as_deref()))
        .or_else(|| clean_opt(req.model_name.as_deref()))
        .or_else(|| clean_opt(req.role.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`park` requires `target` (worker_id, model_name, or role/slot)",
        );
    };

    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    let Some(worker_id) = resolve_single_live_worker_id(state, raw_target) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "no live worker matched park target `{raw_target}`; {}",
                describe_available_targets(state)
            ),
        );
    };

    let Some((node_id, info, target, bound_slots)) = state.worker_info_and_target(&worker_id)
    else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!("worker `{worker_id}` not found"),
        );
    };

    if info.provider != ProviderKind::InvramNative {
        return action_error(
            StatusCode::BAD_REQUEST,
            format!(
                "zero-VRAM parking is exclusive to native .g8d workers (`{worker_id}` uses `{}`)",
                info.provider
            ),
        );
    }

    let _reload_guard = state
        .grace
        .begin_reload(bound_slots.clone(), Some(worker_id.clone()));

    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while target.in_flight_count() > 0 && Instant::now() < drain_deadline {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let unload_req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/unload") {
        Ok(r) => r.json(&UnloadRequest {
            worker_id: worker_id.clone(),
        }),
        Err(err) => return switchboard_action_error(err),
    };

    let upstream = match unload_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("agent unload failed while parking `{worker_id}`: {err}"),
            );
        }
    };

    let status = upstream.status();
    let bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("failed reading park unload response: {err}"),
            );
        }
    };

    if !status.is_success() {
        return upstream_action_error(status, &bytes, "agent unload failed during park");
    }

    let previous_vram_mib = info.vram_weights_mib + info.vram_kv_mib;
    let released_vram_mib = serde_json::from_slice::<UnloadResponse>(&bytes)
        .ok()
        .and_then(|u| u.released_vram_mib)
        .or_else(|| Some(previous_vram_mib.round().max(0.0) as u64));

    let primary_slot = SlotAlias::ALL
        .iter()
        .copied()
        .find(|s| bound_slots.contains(s))
        .or_else(|| bound_slots.first().copied());
    let effective_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
    let compact_gpus = compact_gpu_indices_field(&effective_gpus);
    let deploy_req = DeployRequest {
        provider: info.provider,
        model_path: info.model_path.clone(),
        model_name: info.model_name.clone(),
        gpu_index: effective_gpus[0],
        gpu_indices: compact_gpus.clone(),
        slot: primary_slot,
        engram: info.engram.clone(),
        max_seq_len: info.max_seq_len,
        mtp: info.mtp_enabled,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: !info.thinking_enabled,
        cubin_dir: None,
        allow_multi_model: true,
    };

    let entry = ParkedWorkerEntry {
        worker_id: info.worker_id.clone(),
        node_id,
        gpu_index: effective_gpus[0],
        gpu_indices: compact_gpus,
        model_name: info.model_name,
        model_path: info.model_path,
        slot: primary_slot,
        deploy_req,
        previous_vram_mib,
        parked_at_ms: unix_timestamp_ms(),
    };

    state.park_worker_record(entry.clone(), &bound_slots);

    action_ok(
        "park",
        json!({
            "parked": entry,
            "released_vram_mib": released_vram_mib,
        }),
    )
}

async fn handle_wake(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_target) = clean_opt(req.target.as_deref())
        .or_else(|| clean_opt(req.worker_id.as_deref()))
        .or_else(|| clean_opt(req.model_name.as_deref()))
        .or_else(|| clean_opt(req.role.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`wake` requires `target` (parked worker_id, model_name, or role/slot)",
        );
    };

    let Some(parked) = resolve_parked_worker(state, raw_target) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "no parked worker matched wake target `{raw_target}`; {}",
                describe_available_targets(state)
            ),
        );
    };

    match state.wake_parked_worker(&parked.worker_id).await {
        Ok(deploy_resp) => action_ok(
            "wake",
            json!({
                "previous_worker_id": parked.worker_id,
                "worker": deploy_resp.worker,
            }),
        ),
        Err(err) => switchboard_action_error(err),
    }
}

async fn handle_switch_engram(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_target) = clean_opt(req.target.as_deref())
        .or_else(|| clean_opt(req.worker_id.as_deref()))
        .or_else(|| clean_opt(req.model_name.as_deref()))
        .or_else(|| clean_opt(req.role.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`switch_engram` requires `target` (worker_id, model_name, or role/slot) and `engram`",
        );
    };

    let Some(raw_engram) = clean_opt(req.engram.as_deref()) else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`switch_engram` requires `engram` (`\"none\"`, `\"coding\"`, `\"prose\"`, or allow-listed `.bin` path)",
        );
    };

    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    let Some(worker_id) = resolve_single_live_worker_id(state, raw_target) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "no live worker matched target `{raw_target}`; {}",
                describe_available_targets(state)
            ),
        );
    };

    let node_id = state.node_for_worker(&worker_id);
    let bound_slots = state.slots_for_worker(&worker_id);
    let inventory = fetch_node_inventory_opt(state, &node_id).await;

    let engram = match resolve_engram_selection(
        Some(raw_engram),
        req.engram_mode.as_deref(),
        inventory.as_ref().map(|i| i.engrams.as_slice()),
    ) {
        Ok(sel) => sel,
        Err((status, msg)) => return action_error(status, msg),
    };

    let reload_guard = state
        .grace
        .begin_reload(bound_slots.clone(), Some(worker_id.clone()));

    let agent_payload = SwitchEngramRequest {
        worker_id: worker_id.clone(),
        engram,
        drain_timeout_secs: req.drain_timeout_secs,
    };

    let agent_req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/switch-engram")
    {
        Ok(r) => r.json(&agent_payload),
        Err(err) => {
            drop(reload_guard);
            return switchboard_action_error(err);
        }
    };

    let upstream = match agent_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("agent switch-engram failed for `{worker_id}`: {err}"),
            );
        }
    };

    let status = upstream.status();
    let bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("failed reading switch-engram response: {err}"),
            );
        }
    };

    if !status.is_success() {
        drop(reload_guard);
        return upstream_action_error(status, &bytes, "agent switch-engram failed");
    }

    let deploy_resp: DeployResponse = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            drop(reload_guard);
            return action_error(
                StatusCode::BAD_GATEWAY,
                format!("invalid switch-engram JSON response: {err}"),
            );
        }
    };

    state.register_worker(&node_id, &deploy_resp.worker, false);
    state.rebind_worker_slots(&node_id, &deploy_resp.worker, &bound_slots);
    drop(reload_guard);

    action_ok(
        "switch_engram",
        json!({
            "worker": deploy_resp.worker,
        }),
    )
}

async fn handle_set_model_settings(state: &GatewayState, req: &AgentActionRequest) -> Response {
    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    let raw_selector = clean_opt(req.model_name.as_deref())
        .or_else(|| clean_opt(req.model.as_deref()))
        .or_else(|| clean_opt(req.target.as_deref()))
        .or_else(|| clean_opt(req.role.as_deref()));

    let model_name = match resolve_model_name_for_settings(state, raw_selector) {
        Ok(name) => name,
        Err((status, msg)) => return action_error(status, msg),
    };

    if req.reset == Some(true) {
        let updated = match state.update_model_settings(UpdateModelSettingsRequest {
            model_name: model_name.clone(),
            settings: None,
        }) {
            Ok(resp) => resp,
            Err(err) => return switchboard_action_error(err),
        };
        return action_ok(
            "set_model_settings",
            json!({
                "model_name": model_name,
                "reset": true,
                "settings": Value::Null,
                "all_settings": updated,
            }),
        );
    }

    let temperature = req.temperature.or(req.temp);
    let thinking_enabled = req.thinking_enabled.or(req.thinking);
    let num_ctx = match req
        .num_ctx
        .as_ref()
        .or(req.ctx.as_ref())
        .or(req.max_seq_len.as_ref())
    {
        Some(raw_ctx) => match raw_ctx.parse_u32() {
            Ok(v) => Some(v),
            Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
        },
        None => None,
    };

    let mut merged = state
        .model_settings_state()
        .models
        .get(&model_name)
        .cloned()
        .unwrap_or_default();

    if let Some(enforce) = req.enforce {
        merged.enforce = enforce;
    }
    if let Some(temp) = temperature {
        merged.temperature = Some(temp);
    }
    if let Some(top_p) = req.top_p {
        merged.top_p = Some(top_p);
    }
    if let Some(max_tokens) = req.max_tokens {
        merged.max_tokens = Some(max_tokens);
    }
    if let Some(ref sys) = req.system_prompt {
        merged.system_prompt = Some(sys.clone());
    }
    if let Some(th) = thinking_enabled {
        merged.thinking_enabled = Some(th);
    }
    if let Some(ctx) = num_ctx {
        if ctx == MAX_SEQ_LEN_AUTO {
            // `auto` clears any fixed external `num_ctx` override while forwarding `0` to `.g8d` reconfigure.
            merged.num_ctx = None;
        } else {
            merged.num_ctx = Some(ctx);
        }
    }

    let updated = match state.update_model_settings(UpdateModelSettingsRequest {
        model_name: model_name.clone(),
        settings: Some(merged),
    }) {
        Ok(resp) => resp,
        Err(err) => return switchboard_action_error(err),
    };

    let saved_settings = updated.models.get(&model_name).cloned();

    // If a live InvramNative worker serves `model_name` and any live-reconfigurable
    // native field (`thinking_enabled`, `num_ctx`, `mtp`, `engram`) was explicitly
    // provided, apply live reconfigure under GraceQueue protection.
    let wants_native_reconfig = thinking_enabled.is_some()
        || num_ctx.is_some()
        || req.mtp.is_some()
        || clean_opt(req.engram.as_deref()).is_some();

    let mut reconfigured_worker: Option<WorkerInfo> = None;
    let mut reconfigure_warning: Option<String> = None;

    if wants_native_reconfig {
        let native_match = state.live_worker_snapshots().into_iter().find(|s| {
            s.worker.provider == ProviderKind::InvramNative
                && s.worker.model_name.eq_ignore_ascii_case(&model_name)
        });

        if let Some(snap) = native_match {
            let wid = snap.worker.worker_id.clone();
            let node_id = snap.node_id.clone();
            let bound_slots = state.slots_for_worker(&wid);

            let resolved_engram = if clean_opt(req.engram.as_deref()).is_some() {
                let inv = fetch_node_inventory_opt(state, &node_id).await;
                match resolve_engram_selection(
                    req.engram.as_deref(),
                    req.engram_mode.as_deref(),
                    inv.as_ref().map(|i| i.engrams.as_slice()),
                ) {
                    Ok(sel) => Some(sel),
                    Err((_, msg)) => {
                        reconfigure_warning = Some(msg);
                        None
                    }
                }
            } else {
                None
            };

            if reconfigure_warning.is_none() {
                let reconfig_seq = num_ctx.filter(|&c| {
                    c == MAX_SEQ_LEN_AUTO || (MAX_SEQ_LEN_MIN..=MAX_SEQ_LEN_MAX).contains(&c)
                });
                if num_ctx.is_some() && reconfig_seq.is_none() {
                    reconfigure_warning = Some(format!(
                        "persisted num_ctx, but native .g8d live reconfigure requires max_seq_len=0 (`auto`) or {MAX_SEQ_LEN_MIN}..={MAX_SEQ_LEN_MAX}"
                    ));
                } else {
                    let reload_guard = state
                        .grace
                        .begin_reload(bound_slots.clone(), Some(wid.clone()));
                    let payload = AgentReconfigurePayload {
                        worker_id: wid.clone(),
                        engram: resolved_engram,
                        max_seq_len: reconfig_seq,
                        mtp: req.mtp,
                        no_think: thinking_enabled.map(|t| !t),
                        drain_timeout_secs: req.drain_timeout_secs,
                    };

                    match state.agent_request(&node_id, reqwest::Method::POST, "/agent/reconfigure")
                    {
                        Ok(builder) => match builder.json(&payload).send().await {
                            Ok(resp) if resp.status().is_success() => {
                                match resp.json::<DeployResponse>().await {
                                    Ok(deploy_resp) => {
                                        state.register_worker(&node_id, &deploy_resp.worker, false);
                                        state.rebind_worker_slots(
                                            &node_id,
                                            &deploy_resp.worker,
                                            &bound_slots,
                                        );
                                        reconfigured_worker = Some(deploy_resp.worker);
                                    }
                                    Err(err) => {
                                        reconfigure_warning = Some(format!(
                                            "settings saved, but reconfigure JSON parse failed: {err}"
                                        ));
                                    }
                                }
                            }
                            Ok(resp) => {
                                let status = resp.status();
                                let raw = resp.bytes().await.unwrap_or_default();
                                let detail = extract_error_message(&raw, "reconfigure rejected");
                                reconfigure_warning = Some(format!(
                                    "settings saved, but live .g8d reconfigure returned HTTP {status}: {detail}"
                                ));
                            }
                            Err(err) => {
                                reconfigure_warning = Some(format!(
                                    "settings saved, but live .g8d reconfigure failed: {err}"
                                ));
                            }
                        },
                        Err(err) => {
                            reconfigure_warning = Some(format!(
                                "settings saved, but node request failed: {err}"
                            ));
                        }
                    }

                    drop(reload_guard);
                }
            }
        }
    }

    let mut data = Map::new();
    data.insert("model_name".to_string(), json!(model_name));
    data.insert("settings".to_string(), json!(saved_settings));
    data.insert("all_settings".to_string(), json!(updated));
    if let Some(worker) = reconfigured_worker {
        data.insert("reconfigured_worker".to_string(), json!(worker));
    }
    if let Some(warn) = reconfigure_warning {
        data.insert("reconfigure_warning".to_string(), json!(warn));
    }

    action_ok("set_model_settings", Value::Object(data))
}

fn handle_set_mode(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let ui_mode = clean_opt(req.ui_mode.as_deref())
        .or_else(|| clean_opt(req.ui.as_deref()))
        .map(|m| m.to_ascii_lowercase());
    let enforce_active_model = req.enforce_active_model.or(req.auto_follow);
    let checkpoint_context_enabled = req.checkpoint_context_enabled.or(req.checkpoint);
    let smart_routing = req.smart_routing;

    let enable_cascade = req.enable_calibrated_cascade.or(req.cascade);
    let cascade_threshold = req.cascade_confidence_threshold.or(req.cascade_threshold);
    let cascade_max_ms = req.cascade_max_latency_ms.or(req.cascade_max_ms);
    let cascade_two_stop = req.cascade_two_stop_enabled.or(req.cascade_two_stop);
    let cascade_stop1_pct = req.cascade_stop1_depth_pct.or(req.cascade_stop1_pct);
    let cascade_stop2_pct = req.cascade_stop2_depth_pct.or(req.cascade_stop2_pct);
    let cascade_fast_slot_update = match req
        .cascade_fast_slot
        .as_deref()
        .or(req.cascade_fast_role.as_deref())
    {
        Some(raw) => match parse_optional_cascade_slot("cascade_fast_slot", raw) {
            Ok(slot_opt) => Some(slot_opt),
            Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
        },
        None => None,
    };
    let cascade_escalate_slot_update = match req
        .cascade_escalate_slot
        .as_deref()
        .or(req.cascade_escalate_role.as_deref())
    {
        Some(raw) => match parse_optional_cascade_slot("cascade_escalate_slot", raw) {
            Ok(slot_opt) => Some(slot_opt),
            Err(msg) => return action_error(StatusCode::BAD_REQUEST, msg),
        },
        None => None,
    };
    let cascade_url_update = match req
        .cascade_classifier_url
        .as_deref()
        .or(req.cascade_url.as_deref())
    {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                Some(None)
            } else {
                match validate_cascade_classifier_url(trimmed) {
                    Ok(validated) => Some(Some(validated)),
                    Err(err) => return switchboard_action_error(err),
                }
            }
        }
        None => None,
    };

    if let Some(ms) = cascade_max_ms {
        if !(1..=250).contains(&ms) {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!("invalid cascade_max_ms `{ms}`: expected integer in 1..=250"),
            );
        }
    }

    if let Some(s1) = cascade_stop1_pct {
        if !(MIN_CASCADE_STOP1_DEPTH_PCT..=MAX_CASCADE_STOP1_DEPTH_PCT).contains(&s1) {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid cascade_stop1_pct `{s1}`: expected integer in {MIN_CASCADE_STOP1_DEPTH_PCT}..={MAX_CASCADE_STOP1_DEPTH_PCT}"
                ),
            );
        }
    }

    if let Some(s2) = cascade_stop2_pct {
        if !(MIN_CASCADE_STOP2_DEPTH_PCT..=MAX_CASCADE_STOP2_DEPTH_PCT).contains(&s2) {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid cascade_stop2_pct `{s2}`: expected integer in {MIN_CASCADE_STOP2_DEPTH_PCT}..={MAX_CASCADE_STOP2_DEPTH_PCT}"
                ),
            );
        }
    }

    if let Some(ref mode) = ui_mode {
        if !is_valid_ui_mode(mode) {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!("invalid ui_mode `{mode}`: expected \"friendly\" or \"dev\""),
            );
        }
    }

    let has_routing_update = smart_routing.is_some()
        || enable_cascade.is_some()
        || cascade_threshold.is_some()
        || cascade_max_ms.is_some()
        || cascade_fast_slot_update.is_some()
        || cascade_escalate_slot_update.is_some()
        || cascade_url_update.is_some()
        || cascade_two_stop.is_some()
        || cascade_stop1_pct.is_some()
        || cascade_stop2_pct.is_some();

    if ui_mode.is_none()
        && enforce_active_model.is_none()
        && checkpoint_context_enabled.is_none()
        && !has_routing_update
    {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`set_mode` requires at least one of: `ui_mode`, `enforce_active_model`, `checkpoint_context_enabled`, `smart_routing`, `cascade`, `cascade_threshold`, `cascade_max_ms`, `cascade_fast_role`, `cascade_escalate_role`, `cascade_url`, `cascade_two_stop`, `cascade_stop1_pct`, `cascade_stop2_pct`",
        );
    }

    let profiles_and_settings = if ui_mode.is_some()
        || enforce_active_model.is_some()
        || checkpoint_context_enabled.is_some()
    {
        match state.update_profile_settings(
            checkpoint_context_enabled,
            ui_mode,
            enforce_active_model,
        ) {
            Ok(updated) => updated,
            Err(err) => return switchboard_action_error(err),
        }
    } else {
        state.profiles_state()
    };

    let routing = if has_routing_update {
        let mut cfg = state.routing_state().config;
        let next_stop1 = cascade_stop1_pct.unwrap_or(cfg.cascade_stop1_depth_pct);
        let next_stop2 = cascade_stop2_pct.unwrap_or(cfg.cascade_stop2_depth_pct);
        if next_stop2 <= next_stop1 {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid cascade stop depths: cascade_stop2_pct (`{next_stop2}`) must be strictly greater than cascade_stop1_pct (`{next_stop1}`)"
                ),
            );
        }
        if let Some(enable_smart) = smart_routing {
            cfg.global_mode = if enable_smart {
                RoutingMode::Smart
            } else {
                RoutingMode::ManualPin
            };
        }
        if let Some(enabled) = enable_cascade {
            cfg.enable_calibrated_cascade = enabled;
        }
        if let Some(threshold) = cascade_threshold {
            cfg.cascade_confidence_threshold = threshold;
        }
        if let Some(ms) = cascade_max_ms {
            cfg.cascade_max_latency_ms = ms;
        }
        if let Some(fast_slot) = cascade_fast_slot_update {
            cfg.cascade_fast_slot = fast_slot;
        }
        if let Some(escalate_slot) = cascade_escalate_slot_update {
            cfg.cascade_escalate_slot = escalate_slot;
        }
        if let Some(url_opt) = cascade_url_update {
            cfg.cascade_classifier_url = url_opt;
        }
        if let Some(two_stop) = cascade_two_stop {
            cfg.cascade_two_stop_enabled = two_stop;
        }
        if let Some(s1) = cascade_stop1_pct {
            cfg.cascade_stop1_depth_pct = s1;
        }
        if let Some(s2) = cascade_stop2_pct {
            cfg.cascade_stop2_depth_pct = s2;
        }
        match state.update_routing(Some(cfg), None) {
            Ok(updated) => updated,
            Err(err) => return switchboard_action_error(err),
        }
    } else {
        state.routing_state()
    };

    action_ok(
        "set_mode",
        json!({
            "profiles_and_settings": profiles_and_settings,
            "routing": routing,
        }),
    )
}

async fn handle_bind_role(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_role) = clean_opt(req.role.as_deref()).or_else(|| clean_opt(req.slot.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            format!("`bind_role` requires `role` (one of: {})", valid_roles_csv()),
        );
    };
    let slot = match raw_role.parse::<SlotAlias>() {
        Ok(s) => s,
        Err(_) => {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid role `{raw_role}`; valid roles: {}",
                    valid_roles_csv()
                ),
            );
        }
    };

    let Some(raw_target) = clean_opt(req.target.as_deref())
        .or_else(|| clean_opt(req.worker_id.as_deref()))
        .or_else(|| clean_opt(req.model_name.as_deref()))
        .or_else(|| clean_opt(req.model.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`bind_role` requires `target` (worker_id or model_name)",
        );
    };

    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    let Some(worker_id) = resolve_single_live_worker_id(state, raw_target) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "no live worker matched target `{raw_target}`; {}",
                describe_available_targets(state)
            ),
        );
    };

    let existing_binding = state
        .routing_state()
        .slots
        .into_iter()
        .find(|b| b.slot == slot);
    let (node_id, model_name) = match state.worker_info_and_target(&worker_id) {
        Some((nid, info, _, _)) => (nid, info.model_name),
        None => (state.node_for_worker(&worker_id), String::new()),
    };

    let binding = SlotBinding {
        slot,
        node_id,
        worker_id: worker_id.clone(),
        model_name,
        fallback_chain: existing_binding
            .as_ref()
            .map(|b| b.fallback_chain.clone())
            .unwrap_or_default(),
        mode_override: existing_binding.and_then(|b| b.mode_override),
    };

    match state.update_routing(None, Some(binding)) {
        Ok(routing) => action_ok(
            "bind_role",
            json!({
                "role": slot,
                "worker_id": worker_id,
                "routing": routing,
            }),
        ),
        Err(err) => switchboard_action_error(err),
    }
}

fn handle_list_profiles(state: &GatewayState) -> Response {
    action_ok(
        "list_profiles",
        json!({
            "profiles_and_settings": state.profiles_state(),
        }),
    )
}

fn handle_save_profile(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(name) = clean_opt(req.name.as_deref())
        .or_else(|| clean_opt(req.profile.as_deref()))
        .or_else(|| clean_opt(req.profile_name.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`save_profile` requires `name`",
        );
    };

    let free_gpu = req.free_gpu.unwrap_or(false);
    let description = req.description.clone().unwrap_or_default();

    // Update in place if a saved profile already has the same case-insensitive name.
    let existing_id = state
        .profiles_state()
        .profiles
        .into_iter()
        .find(|p| p.preset.name.eq_ignore_ascii_case(name))
        .map(|p| p.preset.id)
        .unwrap_or_default();

    let save_req = SaveProfileRequest {
        id: existing_id,
        name: name.to_string(),
        description,
        capture_live: Some(!free_gpu),
        empty_free_gpu: free_gpu,
        slots: Vec::new(),
        include_routing: Some(true),
        chat_messages: None,
    };

    match state.save_named_profile(save_req) {
        Ok(profiles_and_settings) => action_ok(
            "save_profile",
            json!({
                "profile_name": name,
                "free_gpu": free_gpu,
                "profiles_and_settings": profiles_and_settings,
            }),
        ),
        Err(err) => switchboard_action_error(err),
    }
}

async fn handle_activate_profile(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_profile) = clean_opt(req.profile.as_deref())
        .or_else(|| clean_opt(req.profile_id.as_deref()))
        .or_else(|| clean_opt(req.name.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`activate_profile` requires `profile` (profile ID or case-insensitive name)",
        );
    };

    let Some((profile_id, _profile_name)) = resolve_profile_id_and_name(state, raw_profile) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "profile `{raw_profile}` not found; saved profiles: {}",
                describe_saved_profiles(state)
            ),
        );
    };

    match activate_profile_inner(state, &profile_id, None).await {
        Ok(resp) => action_ok("activate_profile", json!({ "activation": resp })),
        Err(err) => switchboard_action_error(err),
    }
}

fn handle_delete_profile(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_profile) = clean_opt(req.profile.as_deref())
        .or_else(|| clean_opt(req.profile_id.as_deref()))
        .or_else(|| clean_opt(req.name.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`delete_profile` requires `profile` (profile ID or case-insensitive name)",
        );
    };

    let Some((profile_id, profile_name)) = resolve_profile_id_and_name(state, raw_profile) else {
        return action_error(
            StatusCode::NOT_FOUND,
            format!(
                "profile `{raw_profile}` not found; saved profiles: {}",
                describe_saved_profiles(state)
            ),
        );
    };

    state.delete_preset(&profile_id);
    action_ok(
        "delete_profile",
        json!({
            "deleted_profile_id": profile_id,
            "deleted_profile_name": profile_name,
            "profiles_and_settings": state.profiles_state(),
        }),
    )
}

async fn handle_pause(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let pause_req = ProfilePauseRequest {
        profile_name: clean_opt(req.profile_name.as_deref())
            .or_else(|| clean_opt(req.name.as_deref()))
            .map(ToString::to_string),
        chat_messages: None,
    };
    let resp = pause_profile_inner(state, pause_req).await;
    if !resp.errors.is_empty() {
        return action_error(StatusCode::BAD_GATEWAY, format!(
            "Pause incomplete. Retry the remaining workers. {}", resp.errors.join(". ")
        ));
    }
    action_ok("pause", json!({ "pause": resp }))
}

async fn handle_resume(state: &GatewayState) -> Response {
    match resume_profile_inner(state).await {
        Ok(resp) => action_ok("resume", json!({ "resume": resp })),
        Err(err) => switchboard_action_error(err),
    }
}

async fn handle_list_nodes(state: &GatewayState) -> Response {
    state.sync_all_nodes().await;
    action_ok(
        "list_nodes",
        json!({
            "nodes": state.list_nodes(),
        }),
    )
}

async fn handle_discover_tailscale(state: &GatewayState) -> Response {
    let discovery = discover_tailscale_peers(&state.http).await;
    action_ok(
        "discover_tailscale",
        json!({
            "tailscale": discovery,
        }),
    )
}

async fn handle_add_node(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(name) = clean_opt(req.name.as_deref()) else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`add_node` requires `name` and `transport` (`\"lan\"`, `\"tailscale\"`, or `\"ssh_tunnel\"`)",
        );
    };

    let Some(raw_transport) = clean_opt(req.transport.as_deref()) else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`add_node` requires `transport` (`\"lan\"`, `\"tailscale\"`, or `\"ssh_tunnel\"`)",
        );
    };

    let transport = match raw_transport.to_ascii_lowercase().replace('-', "_").as_str() {
        "lan" => TransportKind::Lan,
        "tailscale" => TransportKind::Tailscale,
        "ssh_tunnel" | "ssh" => TransportKind::SshTunnel,
        "local" => TransportKind::Local,
        other => {
            return action_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid transport `{other}`; expected `lan`, `tailscale`, or `ssh_tunnel`"
                ),
            );
        }
    };

    let add_req = AddNodeRequest {
        name: name.to_string(),
        transport,
        endpoint_url: req.endpoint_url.clone(),
        bearer_token: req.bearer_token.clone(),
        ssh_tunnel: req.ssh_tunnel.clone(),
        tailscale_host: req.tailscale_host.clone(),
    };

    let entry = match state.add_node(add_req) {
        Ok(e) => e,
        Err(err) => return switchboard_action_error(err),
    };

    let node_id = entry.descriptor.node_id.clone();
    let _ = state.sync_node(&node_id).await;
    let updated = state.get_node_entry(&node_id).unwrap_or(entry);

    action_ok(
        "add_node",
        json!({
            "node": updated,
        }),
    )
}

fn handle_remove_node(state: &GatewayState, req: &AgentActionRequest) -> Response {
    let Some(raw_node) = clean_opt(req.node_id.as_deref())
        .or_else(|| clean_opt(req.target.as_deref()))
        .or_else(|| clean_opt(req.name.as_deref()))
    else {
        return action_error(
            StatusCode::BAD_REQUEST,
            "`remove_node` requires `node_id`",
        );
    };

    let resolved_id = if state.get_node_entry(raw_node).is_some() {
        raw_node.to_string()
    } else {
        state
            .list_nodes()
            .into_iter()
            .find(|n| n.descriptor.name.eq_ignore_ascii_case(raw_node))
            .map(|n| n.descriptor.node_id)
            .unwrap_or_else(|| raw_node.to_string())
    };

    match state.remove_node(&resolved_id) {
        Ok(()) => action_ok(
            "remove_node",
            json!({
                "node_id": resolved_id,
                "deleted": true,
            }),
        ),
        Err(err) => switchboard_action_error(err),
    }
}

// ============================================================================
// Live State & Resolution Helpers
// ============================================================================

async fn fetch_node_inventory_opt(
    state: &GatewayState,
    node_id: &str,
) -> Option<AgentInventoryResponse> {
    let req = state
        .agent_request(node_id, reqwest::Method::GET, "/agent/inventory")
        .ok()?;
    let resp = req.timeout(INVENTORY_FETCH_TIMEOUT).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<AgentInventoryResponse>().await.ok()
}

fn build_live_state_and_summary(
    state: &GatewayState,
    local_inventory: Option<AgentInventoryResponse>,
) -> (String, Value) {
    let health = state.health_snapshot();
    let fleet = state.fleet_snapshot();
    let parked_workers = state.list_parked_workers();
    let routing = state.routing_state();
    let profiles = state.profiles_state();

    // Build concise 1-3 line LLM-friendly summary.
    let mut gpu_parts: Vec<String> = Vec::new();
    for node in &fleet.nodes {
        if let Some(ref st) = node.status {
            for gpu in &st.gpus {
                gpu_parts.push(format!(
                    "{}:GPU{} {} ({}/{} MiB free)",
                    node.descriptor.node_id,
                    gpu.index,
                    gpu.name,
                    gpu.free_vram_mib,
                    gpu.total_vram_mib
                ));
            }
        }
    }
    let gpu_line = if gpu_parts.is_empty() {
        format!(
            "GPUs: none reported ({}/{} nodes online)",
            health.online_nodes,
            fleet.nodes.len()
        )
    } else {
        format!("GPUs: {}", gpu_parts.join(", "))
    };

    let live_snaps = state.live_worker_snapshots();
    let worker_desc: Vec<String> = live_snaps
        .iter()
        .map(|s| {
            let slots: Vec<&str> = state
                .slots_for_worker(&s.worker.worker_id)
                .into_iter()
                .map(SlotAlias::as_str)
                .collect();
            if slots.is_empty() {
                format!("{} ({})", s.worker.model_name, s.worker.worker_id)
            } else {
                format!("{} [{}]", s.worker.model_name, slots.join(","))
            }
        })
        .collect();
    let workers_line = if worker_desc.is_empty() {
        format!("Workers: 0 active, {} parked", parked_workers.len())
    } else {
        format!(
            "Workers: {} active ({}), {} parked",
            worker_desc.len(),
            worker_desc.join("; "),
            parked_workers.len()
        )
    };

    let profile_status = if profiles.is_paused {
        format!(
            "PAUSED ({})",
            profiles
                .paused_profile_name
                .as_deref()
                .unwrap_or("Paused Session")
        )
    } else if let Some(ref name) = profiles.active_profile_name {
        format!("active profile `{name}`")
    } else {
        "no active profile".to_string()
    };

    let routing_mode_str = match routing.config.global_mode {
        RoutingMode::Smart => "smart",
        RoutingMode::ManualPin => "manual_pin",
    };

    let mode_line = format!(
        "Mode: {profile_status} | ui_mode={} | enforce_active_model={} | routing={routing_mode_str}",
        profiles.ui_mode, profiles.enforce_active_model
    );

    let quick_summary = format!("{gpu_line}\n{workers_line}\n{mode_line}");

    let inventory_val = match local_inventory {
        Some(inv) => json!(inv),
        None => json!({
            "models": [],
            "engrams": [],
            "available_providers": []
        }),
    };

    let live_state = json!({
        "health": health,
        "fleet": fleet,
        "parked_workers": parked_workers,
        "local_inventory": inventory_val,
        "routing": routing,
        "profiles_and_settings": profiles,
    });

    (quick_summary, live_state)
}

fn match_discovered_model<'a>(
    models: &'a [DiscoveredModel],
    query: &str,
) -> Option<&'a DiscoveredModel> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }

    // 1. Exact id, path, or name match (case-insensitive)
    if let Some(m) = models.iter().find(|m| {
        m.id.eq_ignore_ascii_case(q)
            || m.path.eq_ignore_ascii_case(q)
            || m.name.eq_ignore_ascii_case(q)
    }) {
        return Some(m);
    }

    // 2. Basename / stem match on path
    let q_lower = q.to_ascii_lowercase();
    if let Some(m) = models.iter().find(|m| {
        let path_lower = m.path.to_ascii_lowercase();
        path_lower.ends_with(&format!("/{q_lower}")) || path_lower.ends_with(&format!("\\{q_lower}"))
    }) {
        return Some(m);
    }

    // 3. Unique substring match on name or id
    let partial: Vec<&DiscoveredModel> = models
        .iter()
        .filter(|m| {
            m.name.to_ascii_lowercase().contains(&q_lower)
                || m.id.to_ascii_lowercase().contains(&q_lower)
        })
        .collect();
    if partial.len() == 1 {
        return Some(partial[0]);
    }

    None
}

fn parse_provider_or_auto(
    raw_provider: Option<&str>,
    matched_model: Option<&DiscoveredModel>,
    model_path: &str,
) -> Result<ProviderKind, String> {
    if let Some(raw) = clean_opt(raw_provider) {
        let norm = raw.to_ascii_lowercase().replace('-', "_");
        if norm != "auto" {
            return match norm.as_str() {
                "invram_native" | "invram" | "g8d" | "native" => Ok(ProviderKind::InvramNative),
                "ollama" => Ok(ProviderKind::Ollama),
                "llama_cpp" | "llamacpp" | "gguf" => Ok(ProviderKind::LlamaCpp),
                "vllm" | "openai" | "lmstudio" | "lm_studio" | "magnitude" => {
                    Ok(ProviderKind::Vllm)
                }
                "mlx" => Ok(ProviderKind::Mlx),
                other => Err(format!(
                    "unknown provider `{other}`; expected auto, invram_native, ollama, llama_cpp, vllm, or mlx"
                )),
            };
        }
    }

    if let Some(m) = matched_model {
        return Ok(m.provider);
    }

    let lower = model_path.trim().to_ascii_lowercase();
    if lower.ends_with(".g8d") || lower.contains(".g8d/") || lower.contains(".g8d\\") {
        Ok(ProviderKind::InvramNative)
    } else if lower.ends_with(".gguf") {
        Ok(ProviderKind::LlamaCpp)
    } else if lower.starts_with("http://") || lower.starts_with("https://") {
        Ok(ProviderKind::Vllm)
    } else {
        Ok(ProviderKind::Ollama)
    }
}

fn derive_model_name(model_path: &str) -> String {
    let trimmed = model_path.trim().trim_end_matches(['/', '\\']);
    if trimmed.to_ascii_lowercase().starts_with("http://")
        || trimmed.to_ascii_lowercase().starts_with("https://")
    {
        return trimmed
            .split("://")
            .nth(1)
            .unwrap_or(trimmed)
            .replace(['/', ':'], "-");
    }
    if let Some(last) = trimmed.rsplit(['/', '\\']).next() {
        let stripped = last
            .strip_suffix(".g8d")
            .or_else(|| last.strip_suffix(".gguf"))
            .unwrap_or(last);
        if !stripped.is_empty() {
            return stripped.to_string();
        }
    }
    trimmed.to_string()
}

fn resolve_engram_selection(
    raw_engram: Option<&str>,
    raw_mode: Option<&str>,
    discovered: Option<&[DiscoveredEngram]>,
) -> Result<EngramSelection, (StatusCode, String)> {
    let Some(raw) = clean_opt(raw_engram) else {
        return Ok(EngramSelection::None);
    };

    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "none" | "off" | "disable" | "disabled") {
        return Ok(EngramSelection::None);
    }

    let explicit_mode = match clean_opt(raw_mode) {
        Some(m) => match m.to_ascii_lowercase().as_str() {
            "ram" => Some(EngramMode::Ram),
            "nvme" => Some(EngramMode::Nvme),
            "auto" => Some(EngramMode::Auto),
            other => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("invalid engram_mode `{other}`; expected `ram`, `nvme`, or `auto`"),
                ));
            }
        },
        None => None,
    };

    // Resolve shorthand ("coding" / "prose") or inventory id/name against discovered Engrams.
    if let Some(engrams) = discovered {
        if let Some(found) = engrams.iter().find(|e| {
            e.id.eq_ignore_ascii_case(raw)
                || e.name.eq_ignore_ascii_case(raw)
                || e.path.eq_ignore_ascii_case(raw)
        }) {
            return Ok(EngramSelection::File {
                path: PathBuf::from(&found.path),
                mode: explicit_mode.unwrap_or(found.recommended_mode),
            });
        }

        if matches!(lower.as_str(), "coding" | "prose") {
            if let Some(found) = engrams.iter().find(|e| {
                e.name.to_ascii_lowercase().contains(&lower)
                    || e.path.to_ascii_lowercase().contains(&lower)
            }) {
                return Ok(EngramSelection::File {
                    path: PathBuf::from(&found.path),
                    mode: explicit_mode.unwrap_or(found.recommended_mode),
                });
            }
            let available: Vec<String> = engrams.iter().map(|e| e.name.clone()).collect();
            return Err((
                StatusCode::NOT_FOUND,
                format!(
                    "no `{lower}` engram `.bin` found in node inventory; available engrams: {}",
                    if available.is_empty() {
                        "none".to_string()
                    } else {
                        available.join(", ")
                    }
                ),
            ));
        }
    } else if matches!(lower.as_str(), "coding" | "prose") {
        return Err((
            StatusCode::NOT_FOUND,
            format!(
                "cannot resolve engram shorthand `{lower}` because node inventory is unavailable; pass an explicit allow-listed `.bin` file path"
            ),
        ));
    }

    Ok(EngramSelection::File {
        path: PathBuf::from(raw),
        mode: explicit_mode.unwrap_or(EngramMode::Ram),
    })
}

fn resolve_live_worker_ids(state: &GatewayState, raw_target: &str) -> Vec<String> {
    let t = raw_target.trim();
    if t.is_empty() {
        return Vec::new();
    }

    // 1. Exact worker_id
    if state.worker_info_and_target(t).is_some() {
        return vec![t.to_string()];
    }

    // 2. Role / SlotAlias -> bound worker
    if let Some(slot) = SlotAlias::parse_opt(t) {
        if let Some(binding) = state
            .routing_state()
            .slots
            .into_iter()
            .find(|b| b.slot == slot)
        {
            if state.worker_info_and_target(&binding.worker_id).is_some() {
                return vec![binding.worker_id];
            }
        }
    }

    // 3. Exact case-insensitive model_name match (returns all replicas serving that model)
    let mut exact: Vec<String> = state
        .live_worker_snapshots()
        .into_iter()
        .filter(|s| s.worker.model_name.eq_ignore_ascii_case(t))
        .map(|s| s.worker.worker_id)
        .collect();
    if !exact.is_empty() {
        exact.sort();
        return exact;
    }

    // 4. Unique case-insensitive substring match on model_name
    let lower = t.to_ascii_lowercase();
    let partial: Vec<String> = state
        .live_worker_snapshots()
        .into_iter()
        .filter(|s| s.worker.model_name.to_ascii_lowercase().contains(&lower))
        .map(|s| s.worker.worker_id)
        .collect();
    if partial.len() == 1 {
        return partial;
    }

    Vec::new()
}

fn resolve_single_live_worker_id(state: &GatewayState, raw_target: &str) -> Option<String> {
    let t = raw_target.trim();
    if t.eq_ignore_ascii_case("active") {
        let routing = state.routing_state();
        if let Some(b) = routing
            .slots
            .iter()
            .find(|b| b.slot == SlotAlias::Default)
        {
            if state.worker_info_and_target(&b.worker_id).is_some() {
                return Some(b.worker_id.clone());
            }
        }
        return state
            .live_worker_snapshots()
            .into_iter()
            .find(|s| s.worker.state == WorkerState::Healthy)
            .map(|s| s.worker.worker_id);
    }

    resolve_live_worker_ids(state, t).into_iter().next()
}

fn resolve_parked_worker(state: &GatewayState, raw_target: &str) -> Option<ParkedWorkerEntry> {
    let t = raw_target.trim();
    if t.is_empty() {
        return None;
    }
    let parked = state.list_parked_workers();

    if let Some(found) = parked.iter().find(|p| p.worker_id == t) {
        return Some(found.clone());
    }
    if let Some(slot) = SlotAlias::parse_opt(t) {
        if let Some(found) = parked.iter().find(|p| p.slot == Some(slot)) {
            return Some(found.clone());
        }
        if let Some(binding) = state
            .routing_state()
            .slots
            .into_iter()
            .find(|b| b.slot == slot)
        {
            if let Some(found) = parked.iter().find(|p| p.worker_id == binding.worker_id) {
                return Some(found.clone());
            }
        }
    }
    if let Some(found) = parked
        .iter()
        .find(|p| p.model_name.eq_ignore_ascii_case(t))
    {
        return Some(found.clone());
    }
    let lower = t.to_ascii_lowercase();
    let partial: Vec<&ParkedWorkerEntry> = parked
        .iter()
        .filter(|p| p.model_name.to_ascii_lowercase().contains(&lower))
        .collect();
    if partial.len() == 1 {
        return Some(partial[0].clone());
    }
    None
}

fn resolve_model_name_for_settings(
    state: &GatewayState,
    raw_selector: Option<&str>,
) -> Result<String, (StatusCode, String)> {
    let selector = raw_selector.map(str::trim).filter(|s| !s.is_empty());

    // Omitted or "active" -> bound default slot's model_name, or sole/first live worker.
    if selector.is_none() || selector.is_some_and(|s| s.eq_ignore_ascii_case("active")) {
        let routing = state.routing_state();
        if let Some(default_binding) = routing
            .slots
            .iter()
            .find(|b| b.slot == SlotAlias::Default)
        {
            if !default_binding.model_name.is_empty() {
                return Ok(default_binding.model_name.clone());
            }
        }
        let live = state.live_worker_snapshots();
        if let Some(first) = live.first() {
            return Ok(first.worker.model_name.clone());
        }
        return Err((
            StatusCode::NOT_FOUND,
            "no active worker loaded to infer `model_name`; pass `model_name` explicitly"
                .to_string(),
        ));
    }

    let sel = selector.unwrap_or_default();

    // If selector is a SlotAlias, resolve to that slot's bound worker model_name.
    if let Some(slot) = SlotAlias::parse_opt(sel) {
        if let Some(binding) = state
            .routing_state()
            .slots
            .into_iter()
            .find(|b| b.slot == slot)
        {
            if !binding.model_name.is_empty() {
                return Ok(binding.model_name);
            }
        }
        return Err((
            StatusCode::NOT_FOUND,
            format!(
                "role `{slot}` is not currently bound to any worker; {}",
                describe_available_targets(state)
            ),
        ));
    }

    // If selector matches a live worker_id, map to its model_name.
    if let Some((_, info, _, _)) = state.worker_info_and_target(sel) {
        return Ok(info.model_name);
    }

    // Otherwise treat selector directly as the model_name key.
    Ok(sel.to_string())
}

fn resolve_profile_id_and_name(state: &GatewayState, query: &str) -> Option<(String, String)> {
    let q = query.trim();
    let profiles = state.profiles_state().profiles;
    if let Some(p) = profiles.iter().find(|p| p.preset.id == q) {
        return Some((p.preset.id.clone(), p.preset.name.clone()));
    }
    profiles
        .iter()
        .find(|p| p.preset.name.eq_ignore_ascii_case(q))
        .map(|p| (p.preset.id.clone(), p.preset.name.clone()))
}

fn describe_available_targets(state: &GatewayState) -> String {
    let live: Vec<String> = state
        .live_worker_snapshots()
        .into_iter()
        .map(|s| {
            let slots: Vec<&str> = state
                .slots_for_worker(&s.worker.worker_id)
                .into_iter()
                .map(SlotAlias::as_str)
                .collect();
            if slots.is_empty() {
                format!("{} ({})", s.worker.worker_id, s.worker.model_name)
            } else {
                format!(
                    "{} ({}, slots: {})",
                    s.worker.worker_id,
                    s.worker.model_name,
                    slots.join("/")
                )
            }
        })
        .collect();
    let parked: Vec<String> = state
        .list_parked_workers()
        .into_iter()
        .map(|p| format!("{} ({})", p.worker_id, p.model_name))
        .collect();
    format!(
        "active workers: [{}]; parked workers: [{}]",
        if live.is_empty() {
            "none".to_string()
        } else {
            live.join(", ")
        },
        if parked.is_empty() {
            "none".to_string()
        } else {
            parked.join(", ")
        }
    )
}

fn describe_saved_profiles(state: &GatewayState) -> String {
    let names: Vec<String> = state
        .profiles_state()
        .profiles
        .into_iter()
        .map(|p| format!("{} ({})", p.preset.name, p.preset.id))
        .collect();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}

fn valid_roles_csv() -> String {
    SlotAlias::ALL
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn resolve_requested_max_seq_len(req: &AgentActionRequest, default_val: u32) -> Result<u32, String> {
    match req
        .max_seq_len
        .as_ref()
        .or(req.ctx.as_ref())
        .or(req.num_ctx.as_ref())
    {
        Some(input) => input.parse_u32(),
        None => Ok(default_val),
    }
}

fn parse_optional_cascade_slot(field: &str, raw: &str) -> Result<Option<SlotAlias>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok(None);
    }
    trimmed.parse::<SlotAlias>().map(Some).map_err(|_| {
        format!(
            "invalid {field} `{trimmed}`; expected `auto`, `none`, or one of: {}",
            valid_roles_csv()
        )
    })
}

fn resolve_requested_gpus(req: &AgentActionRequest) -> Result<(u32, Vec<u32>), String> {
    let primary_gpu = req.gpu.or(req.gpu_index).unwrap_or(0);
    let raw_list = match req.gpus.as_ref().or(req.gpu_indices.as_ref()) {
        Some(input) => input.parse_indices()?,
        None => Vec::new(),
    };
    let normalized =
        normalize_gpu_indices(primary_gpu, &raw_list).map_err(|err| err.to_string())?;
    let primary = normalized[0];
    let compact = compact_gpu_indices_field(&normalized);
    Ok((primary, compact))
}

fn clean_opt(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

fn action_ok(action: &str, data: Value) -> Response {
    let mut obj = Map::new();
    obj.insert("ok".to_string(), Value::Bool(true));
    obj.insert("action".to_string(), Value::String(action.to_string()));
    if let Value::Object(map) = data {
        for (k, v) in map {
            obj.insert(k, v);
        }
    } else {
        obj.insert("result".to_string(), data);
    }
    (StatusCode::OK, Json(Value::Object(obj))).into_response()
}

fn action_error(status: StatusCode, error: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "ok": false,
            "error": error.into(),
        })),
    )
        .into_response()
}

fn switchboard_action_error(err: SwitchboardError) -> Response {
    let status = match &err {
        SwitchboardError::GraceQueueTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
        SwitchboardError::PreflightRejected(_) => StatusCode::UNPROCESSABLE_ENTITY,
        other => other.status_code(),
    };
    action_error(status, err.to_string())
}

fn extract_error_message(body: &[u8], fallback: &str) -> String {
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        if let Some(msg) = val
            .pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| val.get("error").and_then(Value::as_str))
            .or_else(|| val.get("message").and_then(Value::as_str))
        {
            return msg.to_string();
        }
    }
    let text = String::from_utf8_lossy(body).trim().to_string();
    if text.is_empty() {
        fallback.to_string()
    } else {
        text
    }
}

fn upstream_action_error(status: StatusCode, body: &[u8], fallback: &str) -> Response {
    let msg = extract_error_message(body, fallback);
    let mapped_status = if status.is_client_error() || status.is_server_error() {
        status
    } else {
        StatusCode::BAD_GATEWAY
    };
    action_error(mapped_status, msg)
}

// ============================================================================
// Self-Describing Action Catalog & 12 Typed MCP Tool Definitions (`ORD-020`)
// ============================================================================

fn action_schema_descriptors() -> Value {
    let set_mode_action = json!({
        "name": "set_mode",
        "description": "Atomically update Switchboard global toggles: ui_mode (friendly/dev), enforce_active_model (auto-follow), checkpoint_context_enabled (false wipes saved prefixes), smart_routing, and Two-Stop Calibrated Cascade routing (enable_calibrated_cascade, cascade_threshold, cascade_max_ms, cascade_fast_role, cascade_escalate_role, cascade_url, cascade_two_stop, cascade_stop1_pct, cascade_stop2_pct).",
        "http_equiv": "POST /api/profiles/settings + POST /api/routing",
        "cli_equiv": "switchboard mode --ui friendly --auto-follow on --smart-routing on --cascade on --cascade-threshold 0.85 --cascade-two-stop on --cascade-stop1-pct 33 --cascade-stop2-pct 50 --json",
        "mcp_tool": "switchboard_set_global_mode",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": { "const": "set_mode" },
                "ui_mode": { "type": "string", "enum": ["friendly", "dev"] },
                "enforce_active_model": { "type": "boolean" },
                "checkpoint_context_enabled": { "type": "boolean" },
                "smart_routing": { "type": "boolean" },
                "cascade": { "type": "boolean", "description": "Enable/disable Calibrated Cascade Routing (alias: enable_calibrated_cascade)." },
                "cascade_threshold": { "type": "number", "minimum": 0.05, "maximum": 0.99, "default": 0.85, "description": "Confidence threshold below which requests auto-escalate to the Heavy tier." },
                "cascade_max_ms": { "type": "integer", "minimum": 1, "maximum": 250, "default": 5, "description": "Hard latency timeout (ms) for an optional external cascade classifier." },
                "cascade_fast_role": { "type": "string", "description": "Explicit Fast tier slot alias or \"auto\"/\"none\" to clear." },
                "cascade_escalate_role": { "type": "string", "description": "Explicit Heavy escalation slot alias or \"auto\"/\"none\" to clear." },
                "cascade_url": { "type": "string", "description": "Optional external http(s):// classifier endpoint URL, or \"none\"/\"\" to clear." },
                "cascade_two_stop": { "type": "boolean", "default": true, "description": "Enable/disable Two-Stop Single-Pass Calibrated Cascade (alias: cascade_two_stop_enabled)." },
                "cascade_stop1_pct": { "type": "integer", "minimum": 15, "maximum": 33, "default": 33, "description": "Stop 1 Early Peek depth percentage (15..=33, alias: cascade_stop1_depth_pct)." },
                "cascade_stop2_pct": { "type": "integer", "minimum": 34, "maximum": 67, "default": 50, "description": "Stop 2 Murky Deep Check depth percentage (34..=67 ceiling, alias: cascade_stop2_depth_pct)." }
            },
            "required": ["action"]
        },
        "example": { "action": "set_mode", "ui_mode": "dev", "enforce_active_model": true, "smart_routing": true, "cascade": true, "cascade_threshold": 0.85, "cascade_two_stop": true, "cascade_stop1_pct": 33, "cascade_stop2_pct": 50 }
    });
    json!([
        {
            "name": "status",
            "description": "Sync all compute nodes and return quick_summary plus complete live_state (health, fleet GPUs, workers, parked workers, local inventory, routing, profiles, and per-model settings).",
            "http_equiv": "GET /api/agent",
            "cli_equiv": "switchboard status --json",
            "mcp_tool": "switchboard_status",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "status" }
                },
                "required": ["action"]
            },
            "example": { "action": "status" }
        },
        {
            "name": "list_models",
            "description": "List active workers, zero-VRAM parked workers, discovered local/provider models, and discovered Engram .bin files for a node.",
            "http_equiv": "GET /api/nodes/:node_id/inventory",
            "cli_equiv": "switchboard models --node local --json",
            "mcp_tool": "switchboard_list_models",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "list_models" },
                    "node_id": { "type": "string", "default": "local" }
                },
                "required": ["action"]
            },
            "example": { "action": "list_models", "node_id": "local" }
        },
        {
            "name": "preflight",
            "description": "Estimate stacked GPU VRAM headroom (green/amber/red) before deploying a model on a single GPU or pooled across multiple GPUs on the same single workstation (node_id; strictly intra-node, zero cross-node model sharding). Accepts discovered model name/id, allow-listed path, Ollama tag, or HTTP endpoint URL.",
            "http_equiv": "POST /api/deploy/preflight",
            "cli_equiv": "switchboard preflight <MODEL> --gpu 0 [--gpus 0,1] --ctx auto --json",
            "mcp_tool": "switchboard_preflight_model",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "preflight" },
                    "model": { "type": "string" },
                    "gpu": { "type": "integer", "minimum": 0, "default": 0 },
                    "gpus": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Choose 2 to 16 GPU indices on the same single workstation (node_id). A comma-separated string such as \"0,1\" is also accepted. Native .g8d pooling requires --devices in invram-run --help. Otherwise, choose one GPU for .g8d."
                    },
                    "max_seq_len": {
                        "oneOf": [
                            { "type": "integer", "minimum": 0, "maximum": 1048576 },
                            { "type": "string", "enum": ["auto"] }
                        ],
                        "description": "Target context window length: \"auto\" / 0 (default for native .g8d) or integer 4096..=1048576 (default 32768 for external providers)."
                    },
                    "engram": { "type": "string", "description": "none, coding, prose, or allow-listed .bin path" },
                    "engram_mode": { "type": "string", "enum": ["ram", "nvme", "auto"], "default": "ram" },
                    "node_id": { "type": "string", "default": "local" }
                },
                "required": ["action", "model"]
            },
            "example": { "action": "preflight", "model": "qwen3-coder", "gpus": [0, 1], "max_seq_len": "auto" }
        },
        {
            "name": "load",
            "description": "Deploy or attach a model worker with smart provider auto-detection (inventory match, .g8d -> invram_native, .gguf -> llama_cpp, http(s):// -> vllm, else ollama) and optional role binding. Supports single-workstation multi-GPU pooling via `gpus` strictly across GPUs on the same single workstation (node_id; zero cross-node model sharding).",
            "http_equiv": "POST /api/deploy",
            "cli_equiv": "switchboard load <MODEL> --role default --gpu 0 [--gpus 0,1] --ctx auto --json",
            "mcp_tool": "switchboard_load_model",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "load" },
                    "model": { "type": "string" },
                    "provider": { "type": "string", "enum": ["auto", "invram_native", "ollama", "llama_cpp", "vllm", "mlx"], "default": "auto" },
                    "model_name": { "type": "string" },
                    "role": { "type": "string", "enum": ["default", "smart", "coder", "planner", "fast", "vision", "embed", "ocr", "tts", "stt"] },
                    "gpu": { "type": "integer", "minimum": 0, "default": 0 },
                    "gpus": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Choose 2 to 16 GPU indices on the same single workstation (node_id). A comma-separated string such as \"0,1\" is also accepted. Native .g8d pooling requires --devices in invram-run --help. Otherwise, choose one GPU for .g8d."
                    },
                    "max_seq_len": {
                        "oneOf": [
                            { "type": "integer", "minimum": 0, "maximum": 1048576 },
                            { "type": "string", "enum": ["auto"] }
                        ],
                        "description": "Context window length: \"auto\" / 0 (default for native .g8d dynamic KV sizing) or integer 4096..=1048576 (default 32768 for external providers)."
                    },
                    "thinking": { "type": "boolean", "default": true },
                    "mtp": { "type": "boolean", "default": true },
                    "engram": { "type": "string", "default": "none" },
                    "engram_mode": { "type": "string", "enum": ["ram", "nvme", "auto"], "default": "ram" },
                    "allow_multi_model": { "type": "boolean", "default": true },
                    "node_id": { "type": "string", "default": "local" }
                },
                "required": ["action", "model"]
            },
            "example": { "action": "load", "model": "qwen3-coder", "role": "default", "gpus": [0, 1], "thinking": false }
        },
        {
            "name": "unload",
            "description": "Unload one or more workers cleanly by worker_id, model_name, role/slot, or \"all\".",
            "http_equiv": "POST /api/workers/:worker_id/unload",
            "cli_equiv": "switchboard unload <TARGET> --json",
            "mcp_tool": "switchboard_unload_model",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "unload" },
                    "target": { "type": "string", "description": "\"all\", worker_id, model_name, or role alias" }
                },
                "required": ["action", "target"]
            },
            "example": { "action": "unload", "target": "default" }
        },
        {
            "name": "park",
            "description": "Park a native .g8d worker to release 100% GPU VRAM while keeping its role/auto-wake spec under Grace Queue protection.",
            "http_equiv": "POST /api/workers/:worker_id/park",
            "cli_equiv": "switchboard park <TARGET> --json",
            "mcp_tool": "switchboard_park_or_wake_model",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "park" },
                    "target": { "type": "string" }
                },
                "required": ["action", "target"]
            },
            "example": { "action": "park", "target": "default" }
        },
        {
            "name": "wake",
            "description": "Wake a zero-VRAM parked .g8d worker, restoring its roles and pre-warming checkpointed KV prefix cache under Grace Queue protection.",
            "http_equiv": "POST /api/workers/:worker_id/wake",
            "cli_equiv": "switchboard wake <TARGET> --json",
            "mcp_tool": "switchboard_park_or_wake_model",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "wake" },
                    "target": { "type": "string" }
                },
                "required": ["action", "target"]
            },
            "example": { "action": "wake", "target": "default" }
        },
        {
            "name": "switch_engram",
            "description": "Live-switch the 0-MiB-GPU-VRAM Engram cartridge on a running native .g8d worker under Grace Queue protection.",
            "http_equiv": "POST /api/workers/:worker_id/switch-engram",
            "cli_equiv": "switchboard set <TARGET> --engram coding --engram-mode ram --json",
            "mcp_tool": "switchboard_set_model_settings",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "switch_engram" },
                    "target": { "type": "string" },
                    "engram": { "type": "string", "description": "none, coding, prose, or allow-listed .bin path" },
                    "engram_mode": { "type": "string", "enum": ["ram", "nvme", "auto"], "default": "ram" }
                },
                "required": ["action", "target", "engram"]
            },
            "example": { "action": "switch_engram", "target": "default", "engram": "coding", "engram_mode": "ram" }
        },
        {
            "name": "set_model_settings",
            "description": "Update enforced per-model generation settings (temperature, top_p, max_tokens, system_prompt, thinking_enabled, num_ctx, enforce, reset) and live-reconfigure matching native .g8d workers for thinking/ctx/mtp/engram.",
            "http_equiv": "POST /api/models/settings",
            "cli_equiv": "switchboard set [MODEL_OR_ROLE] --thinking off --temp 0.2 --ctx 32768 --json",
            "mcp_tool": "switchboard_set_model_settings",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "set_model_settings" },
                    "model_name": { "type": "string", "description": "Omitted, \"active\", role alias, worker_id, or explicit model_name" },
                    "enforce": { "type": "boolean" },
                    "temperature": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                    "top_p": { "type": "number", "minimum": 0.01, "maximum": 1.0 },
                    "max_tokens": { "type": "integer", "minimum": 16, "maximum": 131072 },
                    "system_prompt": { "type": "string" },
                    "thinking_enabled": { "type": "boolean" },
                    "num_ctx": { "type": "integer", "minimum": 512, "maximum": 1048576 },
                    "engram": { "type": "string" },
                    "engram_mode": { "type": "string", "enum": ["ram", "nvme", "auto"] },
                    "mtp": { "type": "boolean" },
                    "reset": { "type": "boolean" }
                },
                "required": ["action"]
            },
            "example": { "action": "set_model_settings", "model_name": "active", "thinking_enabled": false, "temperature": 0.2 }
        },
        set_mode_action,
        {
            "name": "bind_role",
            "description": "Atomically bind a logical routing slot alias (default, smart, coder, planner, fast, vision, embed, ocr, tts, stt) to a live worker without dropping in-flight streams.",
            "http_equiv": "POST /api/routing",
            "cli_equiv": "switchboard role <ROLE> <TARGET> --json",
            "mcp_tool": "switchboard_bind_role",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "bind_role" },
                    "role": { "type": "string", "enum": ["default", "smart", "coder", "planner", "fast", "vision", "embed", "ocr", "tts", "stt"] },
                    "target": { "type": "string", "description": "worker_id or model_name" }
                },
                "required": ["action", "role", "target"]
            },
            "example": { "action": "bind_role", "role": "coder", "target": "qwen3-coder" }
        },
        {
            "name": "list_profiles",
            "description": "List saved named workstation profiles, active/paused status, and checkpoint metadata.",
            "http_equiv": "GET /api/profiles",
            "cli_equiv": "switchboard profile list --json",
            "mcp_tool": "switchboard_manage_profiles",
            "input_schema": {
                "type": "object",
                "properties": { "action": { "const": "list_profiles" } },
                "required": ["action"]
            },
            "example": { "action": "list_profiles" }
        },
        {
            "name": "save_profile",
            "description": "Save the current live stack (or a 0-worker Free All GPUs profile when free_gpu=true) as a named hot-swap profile.",
            "http_equiv": "POST /api/profiles",
            "cli_equiv": "switchboard profile save <NAME> [--desc ...] [--free-gpu] --json",
            "mcp_tool": "switchboard_manage_profiles",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "save_profile" },
                    "name": { "type": "string" },
                    "description": { "type": "string" },
                    "free_gpu": { "type": "boolean", "default": false }
                },
                "required": ["action", "name"]
            },
            "example": { "action": "save_profile", "name": "Coding", "description": "Primary coding stack" }
        },
        {
            "name": "activate_profile",
            "description": "Hot-swap to a saved profile by ID or case-insensitive name using minimal diffing and silent GPU KV prefix pre-warming.",
            "http_equiv": "POST /api/profiles/:profile_id/activate",
            "cli_equiv": "switchboard profile activate <NAME_OR_ID> --json",
            "mcp_tool": "switchboard_manage_profiles",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "activate_profile" },
                    "profile": { "type": "string", "description": "Profile ID or case-insensitive name" }
                },
                "required": ["action", "profile"]
            },
            "example": { "action": "activate_profile", "profile": "Coding" }
        },
        {
            "name": "delete_profile",
            "description": "Delete a saved profile by ID or case-insensitive name.",
            "http_equiv": "DELETE /api/profiles/:profile_id",
            "cli_equiv": "switchboard profile delete <NAME_OR_ID> --json",
            "mcp_tool": "switchboard_manage_profiles",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "delete_profile" },
                    "profile": { "type": "string" }
                },
                "required": ["action", "profile"]
            },
            "example": { "action": "delete_profile", "profile": "Coding" }
        },
        {
            "name": "pause",
            "description": "Autosave active session, checkpoint context if enabled, and unload all running workers to release 100% GPU VRAM.",
            "http_equiv": "POST /api/profiles/pause",
            "cli_equiv": "switchboard pause --json",
            "mcp_tool": "switchboard_pause_or_resume_gpus",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "pause" },
                    "profile_name": { "type": "string" }
                },
                "required": ["action"]
            },
            "example": { "action": "pause" }
        },
        {
            "name": "resume",
            "description": "Re-deploy all workers from the paused session in parallel and pre-warm checkpointed GPU KV prefix caches.",
            "http_equiv": "POST /api/profiles/resume",
            "cli_equiv": "switchboard resume --json",
            "mcp_tool": "switchboard_pause_or_resume_gpus",
            "input_schema": {
                "type": "object",
                "properties": { "action": { "const": "resume" } },
                "required": ["action"]
            },
            "example": { "action": "resume" }
        },
        {
            "name": "list_nodes",
            "description": "Sync and list all registered compute nodes (local, LAN, Tailscale, SSH Tunnel) with live online/GPU status.",
            "http_equiv": "GET /api/nodes",
            "cli_equiv": "switchboard act '{\"action\":\"list_nodes\"}'",
            "mcp_tool": "switchboard_manage_remote_nodes",
            "input_schema": {
                "type": "object",
                "properties": { "action": { "const": "list_nodes" } },
                "required": ["action"]
            },
            "example": { "action": "list_nodes" }
        },
        {
            "name": "discover_tailscale",
            "description": "Discover Tailscale mesh peers and probe Switchboard Node Agent (:8089) reachability.",
            "http_equiv": "GET /api/tailscale/discover",
            "cli_equiv": "switchboard act '{\"action\":\"discover_tailscale\"}'",
            "mcp_tool": "switchboard_manage_remote_nodes",
            "input_schema": {
                "type": "object",
                "properties": { "action": { "const": "discover_tailscale" } },
                "required": ["action"]
            },
            "example": { "action": "discover_tailscale" }
        },
        {
            "name": "add_node",
            "description": "Register a remote compute node over LAN, Tailscale, or SSH Tunnel and perform an immediate heartbeat sync.",
            "http_equiv": "POST /api/nodes",
            "cli_equiv": "switchboard act '{\"action\":\"add_node\",\"name\":\"rig\",\"transport\":\"lan\",\"endpoint_url\":\"http://192.168.1.50:8089\"}'",
            "mcp_tool": "switchboard_manage_remote_nodes",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "add_node" },
                    "name": { "type": "string" },
                    "transport": { "type": "string", "enum": ["lan", "tailscale", "ssh_tunnel"] },
                    "endpoint_url": { "type": "string" },
                    "bearer_token": { "type": "string" },
                    "tailscale_host": { "type": "string" },
                    "ssh_tunnel": { "type": "object" }
                },
                "required": ["action", "name", "transport"]
            },
            "example": { "action": "add_node", "name": "gpu-rig", "transport": "lan", "endpoint_url": "http://192.168.1.50:8089" }
        },
        {
            "name": "remove_node",
            "description": "Remove a registered remote compute node and stop any managed SSH tunnel (rejects removing built-in \"local\").",
            "http_equiv": "DELETE /api/nodes/:node_id",
            "cli_equiv": "switchboard act '{\"action\":\"remove_node\",\"node_id\":\"gpu-rig\"}'",
            "mcp_tool": "switchboard_manage_remote_nodes",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": { "const": "remove_node" },
                    "node_id": { "type": "string" }
                },
                "required": ["action", "node_id"]
            },
            "example": { "action": "remove_node", "node_id": "gpu-rig" }
        }
    ])
}

/// Exact **12 typed MCP tools** exposed by `switchboard mcp` (`tools/list`) (`ORD-020`).
#[must_use]
pub fn mcp_tool_definitions() -> Value {
    let set_global_mode_tool = json!({
        "name": "switchboard_set_global_mode",
        "description": "Toggle global Switchboard settings atomically: UI mode (friendly/dev), active-model auto-follow, sticky context checkpointing, smart auto-routing, and Two-Stop Calibrated Cascade routing controls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ui_mode": { "type": "string", "enum": ["friendly", "dev"] },
                "enforce_active_model": { "type": "boolean" },
                "checkpoint_context_enabled": { "type": "boolean" },
                "smart_routing": { "type": "boolean" },
                "cascade": {
                    "type": "boolean",
                    "description": "Enable or disable Calibrated Cascade Routing (p < threshold auto-escalation)."
                },
                "enable_calibrated_cascade": {
                    "type": "boolean",
                    "description": "Alias for `cascade`."
                },
                "cascade_threshold": {
                    "type": "number",
                    "minimum": 0.05,
                    "maximum": 0.99,
                    "description": "Calibrated confidence threshold in 0.05..=0.99 (default: 0.85)."
                },
                "cascade_max_ms": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 250,
                    "description": "Maximum external cascade classifier timeout in milliseconds (1..=250, default: 5)."
                },
                "cascade_fast_role": {
                    "type": "string",
                    "description": "Optional Fast tier slot alias (`fast`, `default`, etc.) or \"auto\"/\"none\" to clear."
                },
                "cascade_escalate_role": {
                    "type": "string",
                    "description": "Optional Heavy escalation slot alias (`planner`, `coder`, etc.) or \"auto\"/\"none\" to clear."
                },
                "cascade_url": {
                    "type": "string",
                    "description": "Optional external http(s):// classifier endpoint URL, or \"none\"/\"\" to clear."
                },
                "cascade_two_stop": {
                    "type": "boolean",
                    "description": "Enable or disable Two-Stop Single-Pass Calibrated Cascade (default: true)."
                },
                "cascade_two_stop_enabled": {
                    "type": "boolean",
                    "description": "Alias for `cascade_two_stop`."
                },
                "cascade_stop1_pct": {
                    "type": "integer",
                    "minimum": 15,
                    "maximum": 33,
                    "description": "Stop 1 Early Peek depth percentage (15..=33, default: 33)."
                },
                "cascade_stop1_depth_pct": {
                    "type": "integer",
                    "minimum": 15,
                    "maximum": 33,
                    "description": "Alias for `cascade_stop1_pct`."
                },
                "cascade_stop2_pct": {
                    "type": "integer",
                    "minimum": 34,
                    "maximum": 67,
                    "description": "Stop 2 Murky Deep Check depth percentage (34..=67 hard ceiling, default: 50)."
                },
                "cascade_stop2_depth_pct": {
                    "type": "integer",
                    "minimum": 34,
                    "maximum": 67,
                    "description": "Alias for `cascade_stop2_pct`."
                }
            },
            "additionalProperties": false
        }
    });
    json!([
        {
            "name": "switchboard_status",
            "description": "Inspect live InVRAM Switchboard fleet status: GPUs, free VRAM, active and parked workers, active profile, pause state, routing mode, and per-model settings.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_list_models",
            "description": "List active workers, parked workers, discovered local/external models, and discovered Engram .bin cartridges on a compute node.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Target compute node ID (default: \"local\")."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_preflight_model",
            "description": "Check stacked GPU VRAM headroom (green/amber/red) before loading a model on a specific GPU or pooled across multiple GPUs on the same single workstation (node_id; zero cross-node model sharding).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Discovered model name/ID, allow-listed file path, Ollama tag, or HTTP endpoint URL."
                    },
                    "gpu": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "GPU index (default: 0)."
                    },
                    "gpus": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Choose 2 to 16 GPU indices on the same single workstation (node_id). Native .g8d pooling requires --devices in invram-run --help. Otherwise, choose one GPU for .g8d."
                    },
                    "max_seq_len": {
                        "oneOf": [
                            { "type": "integer", "minimum": 0, "maximum": 1048576 },
                            { "type": "string", "enum": ["auto"] }
                        ],
                        "description": "Target context window length: accepts \"auto\" / 0 (default for native .g8d) or integer 4096..=1048576 (default: 32768 for external providers)."
                    },
                    "engram": {
                        "type": "string",
                        "description": "Optional Engram selection: none, coding, prose, or allow-listed .bin path."
                    },
                    "engram_mode": {
                        "type": "string",
                        "enum": ["ram", "nvme", "auto"],
                        "description": "Engram storage tier (0 MiB GPU VRAM across ram, nvme, and auto)."
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Target compute node ID (default: \"local\")."
                    }
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_load_model",
            "description": "Load or attach a model worker on Switchboard with automatic provider detection (.g8d, .gguf, Ollama, vLLM/LM Studio/Magnitude URL, MLX) and optional role assignment. Supports single-workstation multi-GPU pooling via `gpus` strictly across GPUs on the same workstation (node_id; zero cross-node sharding).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Discovered model name/ID, file path, Ollama tag, or OpenAI-compatible base URL."
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "invram_native", "ollama", "llama_cpp", "vllm", "mlx"],
                        "description": "Explicit provider override (default: \"auto\")."
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Optional display/API model name override."
                    },
                    "role": {
                        "type": "string",
                        "enum": ["default", "smart", "coder", "planner", "fast", "vision", "embed", "ocr", "tts", "stt"],
                        "description": "Optional logical routing role to bind."
                    },
                    "gpu": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "GPU index (default: 0)."
                    },
                    "gpus": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Choose 2 to 16 GPU indices on the same single workstation (node_id). Native .g8d pooling requires --devices in invram-run --help. Otherwise, choose one GPU for .g8d."
                    },
                    "max_seq_len": {
                        "oneOf": [
                            { "type": "integer", "minimum": 0, "maximum": 1048576 },
                            { "type": "string", "enum": ["auto"] }
                        ],
                        "description": "Context window size: accepts \"auto\" / 0 (default for native .g8d dynamic KV sizing) or integer 4096..=1048576 (default: 32768 for external providers)."
                    },
                    "thinking": {
                        "type": "boolean",
                        "description": "Enable or disable model thinking/reasoning mode (default: true)."
                    },
                    "mtp": {
                        "type": "boolean",
                        "description": "Enable or disable speculative MTP on native .g8d workers (default: true)."
                    },
                    "engram": {
                        "type": "string",
                        "description": "Optional Engram cartridge: none, coding, prose, or allow-listed .bin path."
                    },
                    "engram_mode": {
                        "type": "string",
                        "enum": ["ram", "nvme", "auto"],
                        "description": "Engram backing tier (default: \"ram\"; \"auto\" enables Auto-Engram on v0.3.6+)."
                    },
                    "allow_multi_model": {
                        "type": "boolean",
                        "description": "Allow stacking alongside existing models on the same GPU (default: true)."
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Target compute node ID (default: \"local\")."
                    }
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_unload_model",
            "description": "Unload a running worker (or \"all\" workers) by worker_id, model_name, or role alias to free GPU memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "\"all\", worker_id, model_name, or role alias (e.g. \"default\", \"coder\")."
                    }
                },
                "required": ["target"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_park_or_wake_model",
            "description": "Park a native .g8d worker to free 100% GPU VRAM (retaining auto-wake) or wake a parked worker back onto the GPU.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["park", "wake"],
                        "description": "Whether to park (free VRAM) or wake (restore to GPU) the target worker."
                    },
                    "target": {
                        "type": "string",
                        "description": "worker_id, model_name, or role alias (e.g. \"default\")."
                    }
                },
                "required": ["operation", "target"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_set_model_settings",
            "description": "Update enforced per-model generation settings (thinking, temperature, top_p, max_tokens, system_prompt, num_ctx, enforce, reset) and live-reconfigure matching native .g8d workers (thinking/ctx/mtp/engram).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_name": {
                        "type": "string",
                        "description": "Model name, role alias, worker_id, or \"active\" (default when omitted)."
                    },
                    "enforce": { "type": "boolean" },
                    "temperature": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                    "top_p": { "type": "number", "minimum": 0.01, "maximum": 1.0 },
                    "max_tokens": { "type": "integer", "minimum": 16, "maximum": 131072 },
                    "system_prompt": { "type": "string" },
                    "thinking_enabled": { "type": "boolean" },
                    "num_ctx": { "type": "integer", "minimum": 512, "maximum": 1048576 },
                    "engram": { "type": "string", "description": "none, coding, prose, or allow-listed .bin path." },
                    "engram_mode": { "type": "string", "enum": ["ram", "nvme", "auto"] },
                    "mtp": { "type": "boolean" },
                    "reset": { "type": "boolean", "description": "Set true to clear all saved overrides for this model." }
                },
                "additionalProperties": false
            }
        },
        set_global_mode_tool,
        {
            "name": "switchboard_bind_role",
            "description": "Atomically assign a logical routing role (default, smart, coder, planner, fast, vision, embed, ocr, tts, stt) to a running worker without interrupting active streams.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "enum": ["default", "smart", "coder", "planner", "fast", "vision", "embed", "ocr", "tts", "stt"]
                    },
                    "target": {
                        "type": "string",
                        "description": "Live worker_id or model_name."
                    }
                },
                "required": ["role", "target"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_manage_profiles",
            "description": "List, save, activate (minimal-diff hot-swap + KV pre-warm), or delete named Switchboard workstation profiles.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["list", "save", "activate", "delete"]
                    },
                    "profile": {
                        "type": "string",
                        "description": "Profile ID or case-insensitive name (for activate/delete)."
                    },
                    "name": {
                        "type": "string",
                        "description": "Profile name (for save)."
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional profile description (for save)."
                    },
                    "free_gpu": {
                        "type": "boolean",
                        "description": "If true on save, creates a 0-worker Free All GPUs profile."
                    }
                },
                "required": ["operation"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_pause_or_resume_gpus",
            "description": "Pause Switchboard (unload all models to free 100% GPU VRAM with optional context checkpoint) or resume the paused session.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["pause", "resume"]
                    },
                    "profile_name": {
                        "type": "string",
                        "description": "Optional label for the paused session."
                    }
                },
                "required": ["operation"],
                "additionalProperties": false
            }
        },
        {
            "name": "switchboard_manage_remote_nodes",
            "description": "List compute nodes, discover Tailscale peers, add a remote LAN/Tailscale/SSH node, or remove a remote node.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["list", "discover_tailscale", "add", "remove"]
                    },
                    "node_id": { "type": "string", "description": "Node ID or name to remove." },
                    "name": { "type": "string", "description": "Display name when adding a node." },
                    "transport": { "type": "string", "enum": ["lan", "tailscale", "ssh_tunnel"] },
                    "endpoint_url": { "type": "string" },
                    "bearer_token": { "type": "string" },
                    "tailscale_host": { "type": "string" },
                    "ssh_tunnel": { "type": "object" }
                },
                "required": ["operation"],
                "additionalProperties": false
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_tool_definitions_exposes_exact_twelve_typed_tools() {
        let defs = mcp_tool_definitions();
        let arr = defs.as_array().expect("tools array");
        assert_eq!(arr.len(), 12);
        let names: Vec<&str> = arr
            .iter()
            .map(|t| t["name"].as_str().expect("tool name"))
            .collect();
        assert_eq!(
            names,
            vec![
                "switchboard_status",
                "switchboard_list_models",
                "switchboard_preflight_model",
                "switchboard_load_model",
                "switchboard_unload_model",
                "switchboard_park_or_wake_model",
                "switchboard_set_model_settings",
                "switchboard_set_global_mode",
                "switchboard_bind_role",
                "switchboard_manage_profiles",
                "switchboard_pause_or_resume_gpus",
                "switchboard_manage_remote_nodes",
            ]
        );
        for tool in arr {
            assert!(tool["description"].as_str().is_some_and(|s| !s.is_empty()));
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
        for tool_name in ["switchboard_preflight_model", "switchboard_load_model"] {
            let tool = arr.iter().find(|t| t["name"] == tool_name).unwrap();
            let gpus = &tool["inputSchema"]["properties"]["gpus"];
            assert_eq!(gpus["type"], "array");
            assert_eq!(gpus["items"]["type"], "integer");
            assert!(gpus["description"]
                .as_str()
                .unwrap()
                .contains("same single workstation"));
        }
    }

    #[test]
    fn gpu_list_input_accepts_array_csv_and_single_and_rejects_invalid() {
        let arr: GpuListInput = serde_json::from_str("[0, 1, 0]").unwrap();
        assert_eq!(arr.parse_indices().unwrap(), vec![0, 1, 0]);

        let csv: GpuListInput = serde_json::from_str("\"1, 2\"").unwrap();
        assert_eq!(csv.parse_indices().unwrap(), vec![1, 2]);

        let single: GpuListInput = serde_json::from_str("3").unwrap();
        assert_eq!(single.parse_indices().unwrap(), vec![3]);

        let bad_csv: GpuListInput = serde_json::from_str("\"0,foo\"").unwrap();
        assert!(bad_csv.parse_indices().is_err());

        let req = AgentActionRequest {
            action: "load".into(),
            gpu: Some(0),
            gpus: Some(GpuListInput::Csv("2, 0, 2".into())),
            ..Default::default()
        };
        assert_eq!(resolve_requested_gpus(&req).unwrap(), (2, vec![2, 0]));

        let single_req = AgentActionRequest {
            action: "load".into(),
            gpu: Some(1),
            ..Default::default()
        };
        assert_eq!(resolve_requested_gpus(&single_req).unwrap(), (1, Vec::new()));

        let too_many_req = AgentActionRequest {
            action: "load".into(),
            gpus: Some(GpuListInput::List((0..17).collect())),
            ..Default::default()
        };
        assert!(resolve_requested_gpus(&too_many_req).is_err());
    }

    #[test]
    fn provider_auto_detection_handles_inventory_and_extensions() {
        assert_eq!(
            parse_provider_or_auto(None, None, "/models/qwen.g8d").unwrap(),
            ProviderKind::InvramNative
        );
        assert_eq!(
            parse_provider_or_auto(Some("auto"), None, "/models/llama.gguf").unwrap(),
            ProviderKind::LlamaCpp
        );
        assert_eq!(
            parse_provider_or_auto(None, None, "http://127.0.0.1:8000").unwrap(),
            ProviderKind::Vllm
        );
        assert_eq!(
            parse_provider_or_auto(None, None, "qwen3:8b").unwrap(),
            ProviderKind::Ollama
        );
        assert!(parse_provider_or_auto(Some("bogus"), None, "qwen3:8b").is_err());
    }

    #[test]
    fn pooling_guidance_requires_the_native_devices_flag_in_both_schemas() {
        for (items, schema, names) in [
            (
                action_schema_descriptors(),
                "input_schema",
                ["preflight", "load"],
            ),
            (
                mcp_tool_definitions(),
                "inputSchema",
                ["switchboard_preflight_model", "switchboard_load_model"],
            ),
        ] {
            for name in names {
                let tool = items
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["name"] == name)
                    .unwrap_or_else(|| panic!("missing {name}"));
                let help = tool[schema]["properties"]["gpus"]["description"]
                    .as_str()
                    .unwrap();
                assert!(help.contains("same single workstation"));
                assert!(help.contains("--devices in invram-run --help"));
                assert!(help.contains("choose one GPU"));
                assert!(!help.contains("v0.3.3"));
            }
        }
    }

    #[test]
    fn engram_mode_auto_parses_cleanly_and_is_exposed_in_all_schemas() {
        let sel = resolve_engram_selection(Some("/engrams/coding.bin"), Some("auto"), None)
            .expect("auto engram mode");
        assert_eq!(
            sel,
            EngramSelection::File {
                path: PathBuf::from("/engrams/coding.bin"),
                mode: EngramMode::Auto,
            }
        );

        let discovered = vec![DiscoveredEngram {
            id: "coding-pack".to_string(),
            name: "engram_coding.bin".to_string(),
            path: "/engrams/engram_coding.bin".to_string(),
            size_bytes: 64 * 1024 * 1024,
            recommended_mode: EngramMode::Ram,
        }];
        let sel_disc =
            resolve_engram_selection(Some("coding"), Some("AUTO"), Some(&discovered))
                .expect("discovered auto engram mode");
        assert_eq!(
            sel_disc,
            EngramSelection::File {
                path: PathBuf::from("/engrams/engram_coding.bin"),
                mode: EngramMode::Auto,
            }
        );

        let (status, err_msg) =
            resolve_engram_selection(Some("/engrams/coding.bin"), Some("bogus"), None)
                .expect_err("bogus engram_mode");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            err_msg.contains("expected `ram`, `nvme`, or `auto`"),
            "unexpected error: {err_msg}"
        );

        let expected_enum = json!(["ram", "nvme", "auto"]);
        let actions = action_schema_descriptors();
        for action_name in ["preflight", "load", "switch_engram", "set_model_settings"] {
            let entry = actions
                .as_array()
                .unwrap()
                .iter()
                .find(|a| a["name"] == action_name)
                .unwrap_or_else(|| panic!("missing action {action_name}"));
            assert_eq!(
                entry["input_schema"]["properties"]["engram_mode"]["enum"],
                expected_enum,
                "action {action_name} engram_mode enum mismatch"
            );
        }

        let mcp_tools = mcp_tool_definitions();
        for tool_name in [
            "switchboard_preflight_model",
            "switchboard_load_model",
            "switchboard_set_model_settings",
        ] {
            let tool = mcp_tools
                .as_array()
                .unwrap()
                .iter()
                .find(|t| t["name"] == tool_name)
                .unwrap_or_else(|| panic!("missing mcp tool {tool_name}"));
            assert_eq!(
                tool["inputSchema"]["properties"]["engram_mode"]["enum"],
                expected_enum,
                "mcp tool {tool_name} engram_mode enum mismatch"
            );
        }
    }
}
