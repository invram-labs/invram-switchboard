//! InVRAM Switchboard `:8088` Gateway Router (`REQ-06`..`REQ-10`, `REQ-17`..`REQ-21`, `REQ-29`).
//!
//! Provides:
//! - OpenAI-compatible surface (`/v1/models`, `/v1/chat/completions`,
//!   `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`)
//! - Native Anthropic Messages API translator (`/v1/messages` + 6-event SSE,
//!   `/v1/messages/count_tokens`)
//! - Deterministic `0 ms` Smart-Switch routing across all 10 slot aliases,
//!   queue-depth spillover, multi-node failover alerts, and idle-sleep auto-wake
//! - Zero-drop mid-session hot-swap (`Arc<WorkerTarget>` + `InFlightGuard`) and
//!   bounded Grace Queue during active-slot Engram switches / reloads
//! - Multi-node `/api/*` control plane (Local, LAN, Tailscale, Managed SSH Tunnel),
//!   diff-based Workstation Presets, 3-OS native terminal launcher, and manual
//!   update / binary SHA-256 audit endpoint
//! - Offline single-file UI host at `GET /ui` with strict `UI_CSP_HEADER`.

pub mod agent_control;
pub mod anthropic_handlers;
pub mod anthropic_translator;
pub mod api_handlers;
pub mod cli_ctl;
pub mod desktop_app;
pub mod mcp_stdio;
pub mod openai_handlers;
pub mod presets;
pub mod smart_router;
pub mod state;
pub mod terminal;
pub mod updates;

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{OriginalUri, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use switchboard_core::constants::{AGENT_HEARTBEAT_INTERVAL_SECS, UI_CSP_HEADER};
use switchboard_core::{ApiErrorResponse, SwitchboardError};
use tokio::net::TcpListener;

use crate::state::{json_error_response, GatewayState};

/// Configuration passed to [`build_gateway_router`] and [`run_gateway`].
#[derive(Debug, Clone)]
pub struct GatewayServerConfig {
    pub host: String,
    pub port: u16,
    pub local_agent_url: String,
    pub local_agent_token: Option<String>,
    pub grace_queue_timeout_secs: u64,
    pub ui_html: &'static str,
}

/// Build the Axum [`Router`] for the `:8088` Switchboard Gateway.
pub fn build_gateway_router(config: GatewayServerConfig) -> Router {
    let state = GatewayState::new(config);
    build_gateway_router_with_state(state)
}

/// Build the Axum [`Router`] using an externally constructed [`GatewayState`].
pub fn build_gateway_router_with_state(state: GatewayState) -> Router {
    // Inference & health routes ONLY get wildcard browser front-end CORS (`ORD-016`).
    let inference_routes = Router::new()
        .route(
            "/health",
            get(api_handlers::gateway_health).options(cors_preflight_ok),
        )
        // OpenAI surface (REQ-06, REQ-07, REQ-17..REQ-19)
        .route(
            "/v1/models",
            get(openai_handlers::list_models).options(cors_preflight_ok),
        )
        .route(
            "/v1/chat/completions",
            post(openai_handlers::chat_completions).options(cors_preflight_ok),
        )
        .route(
            "/v1/embeddings",
            post(openai_handlers::embeddings).options(cors_preflight_ok),
        )
        .route(
            "/v1/audio/speech",
            post(openai_handlers::audio_speech).options(cors_preflight_ok),
        )
        .route(
            "/v1/audio/transcriptions",
            post(openai_handlers::audio_transcriptions).options(cors_preflight_ok),
        )
        // Native Anthropic surface (REQ-08, REQ-09, REQ-17..REQ-19)
        .route(
            "/v1/messages",
            post(anthropic_handlers::messages).options(cors_preflight_ok),
        )
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_handlers::count_tokens).options(cors_preflight_ok),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            record_inference_activity_middleware,
        ))
        .layer(middleware::from_fn(inference_cors_middleware));

    // Control-plane `/api/*` routes NEVER emit wildcard CORS and enforce
    // `admin_origin_guard_middleware` against cross-origin CSRF (`ORD-016`).
    let api_routes = Router::new()
        // Fleet & Multi-Node Transport Control Plane (REQ-11..REQ-14, REQ-23, REQ-24)
        .route("/api/fleet", get(api_handlers::get_fleet))
        .route(
            "/api/nodes",
            get(api_handlers::list_nodes).post(api_handlers::add_node),
        )
        .route(
            "/api/nodes/bootstrap-ssh",
            post(api_handlers::bootstrap_ssh_node),
        )
        .route("/api/nodes/:node_id", delete(api_handlers::delete_node))
        .route(
            "/api/nodes/:node_id/logs",
            get(api_handlers::get_node_logs),
        )
        .route(
            "/api/nodes/:node_id/inventory",
            get(api_handlers::get_node_inventory),
        )
        .route(
            "/api/nodes/:node_id/model-dirs",
            get(api_handlers::get_node_model_dirs).post(api_handlers::add_node_model_dir),
        )
        .route(
            "/api/peers/discover",
            get(api_handlers::discover_peers),
        )
        .route(
            "/api/tailscale/discover",
            get(api_handlers::discover_tailscale),
        )
        // Worker Lifecycle & Smart Routing (REQ-10, REQ-17..REQ-19, ORD-015)
        .route("/api/deploy/preflight", post(api_handlers::deploy_preflight))
        .route("/api/deploy", post(api_handlers::deploy_worker))
        .route("/api/workers/parked", get(api_handlers::list_parked_workers))
        .route(
            "/api/workers/parked/:worker_id",
            delete(api_handlers::delete_parked_worker),
        )
        .route(
            "/api/workers/:worker_id/switch-engram",
            post(api_handlers::switch_engram),
        )
        .route(
            "/api/workers/:worker_id/reconfigure",
            post(api_handlers::reconfigure_worker),
        )
        .route(
            "/api/workers/:worker_id/pack-replica",
            post(api_handlers::pack_replica),
        )
        .route(
            "/api/workers/:worker_id/park",
            post(api_handlers::park_worker),
        )
        .route(
            "/api/workers/:worker_id/wake",
            post(api_handlers::wake_worker),
        )
        .route(
            "/api/workers/:worker_id/unload",
            post(api_handlers::unload_worker),
        )
        .route(
            "/api/routing",
            get(api_handlers::get_routing).post(api_handlers::update_routing),
        )
        .route(
            "/api/client-activity",
            get(api_handlers::get_client_activity),
        )
        .route("/api/test-prompt", post(api_handlers::test_prompt))
        // Workstation Presets (REQ-20, backwards-compatible)
        .route(
            "/api/presets",
            get(presets::list_presets).post(presets::save_preset),
        )
        .route("/api/presets/:preset_id", delete(presets::delete_preset))
        .route("/api/presets/:preset_id/diff", post(presets::diff_preset))
        .route(
            "/api/presets/:preset_id/activate",
            post(presets::activate_preset),
        )
        // Named Hot-Swap Profiles, Pause/Resume & Sticky Context Checkpointing (ORD-014)
        .route(
            "/api/profiles",
            get(presets::get_profiles).post(presets::save_profile),
        )
        .route(
            "/api/profiles/settings",
            post(presets::update_profile_settings),
        )
        .route("/api/profiles/pause", post(presets::pause_profile))
        .route("/api/profiles/resume", post(presets::resume_profile))
        .route("/api/profiles/:profile_id", delete(presets::delete_profile))
        .route(
            "/api/profiles/:profile_id/activate",
            post(presets::activate_profile),
        )
        // Universal Per-Model Generation Settings Enforcement (ORD-018)
        .route(
            "/api/models/settings",
            get(presets::get_model_settings).post(presets::update_model_settings),
        )
        // Self-Describing AI Agent Control Plane (ORD-020 — strictly under Origin CSRF guard, ZERO wildcard CORS)
        .route("/api/agent", get(agent_control::get_agent_manifest))
        .route("/api/schema", get(agent_control::get_agent_manifest))
        .route("/api/agent/act", post(agent_control::execute_agent_action))
        // 3-OS Native Terminal Launcher (REQ-21), Desktop App Controls (ORD-025), Runtime Pairing & Gated Security Updates (REQ-29, ORD-015)
        .route("/api/launch-terminal", post(terminal::launch_terminal))
        .route("/api/app/status", get(desktop_app::api_app_status))
        .route("/api/app/install", post(desktop_app::api_app_install))
        .route("/api/app/open-window", post(desktop_app::api_app_open_window))
        .route("/api/app/quit", post(desktop_app::api_app_quit))
        .route("/api/check-updates", post(updates::check_updates))
        .route("/api/runtime/status", get(updates::runtime_status))
        .route("/api/runtime/setup", post(updates::engine_setup))
        .route("/api/runtime/retry-pairing", post(updates::retry_runtime_pairing))
        .route("/api/updates/manifest", post(updates::updates_manifest))
        .route("/api/updates/apply", post(updates::apply_update))
        // Unknown /api/* fallback -> typed JSON 501
        .route("/api", any(phase_reserved_route))
        .route("/api/*rest", any(phase_reserved_route))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            admin_origin_guard_middleware,
        ));

    Router::new()
        // Offline UI, Icons & Web App Manifest (no wildcard CORS)
        .route("/", get(redirect_root_to_ui))
        .route("/ui", get(serve_embedded_ui))
        .route("/icon.svg", get(desktop_app::serve_icon_svg))
        .route("/icon-256.png", get(desktop_app::serve_icon_png))
        .route("/favicon.ico", get(desktop_app::serve_favicon))
        .route("/manifest.webmanifest", get(desktop_app::serve_web_manifest))
        .merge(inference_routes)
        .merge(api_routes)
        .with_state(state)
}

/// Bind and run the `:8088` Switchboard Gateway HTTP server with background
/// 3-second multi-node heartbeat synchronization, optional idle-sleep checks,
/// and private atomic profile/setting persistence (`ORD-014`).
pub async fn run_gateway(config: GatewayServerConfig) -> Result<(), SwitchboardError> {
    run_gateway_with_shutdown(config, Arc::new(tokio::sync::Notify::new())).await
}

/// Bind and run the `:8088` Switchboard Gateway HTTP server wired to a shared
/// graceful shutdown notifier (`ORD-025`), so `POST /api/app/quit` and `Ctrl+C`
/// shut down both Gateway and co-hosted Node Agent cleanly.
pub async fn run_gateway_with_shutdown(
    config: GatewayServerConfig,
    shutdown_notify: Arc<tokio::sync::Notify>,
) -> Result<(), SwitchboardError> {
    let host = config.host.clone();
    let port = config.port;
    let listener = TcpListener::bind((host.as_str(), port)).await?;
    let local_addr = listener.local_addr()?;

    let state = GatewayState::new_with_profiles_and_shutdown(
        config,
        presets::default_profiles_state_path(),
        Arc::clone(&shutdown_notify),
    );
    let sync_state = state.clone();
    let sync_handle = tokio::spawn(async move {
        let mut interval =
            tokio::time::interval(Duration::from_secs(AGENT_HEARTBEAT_INTERVAL_SECS));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            sync_state.sync_all_nodes().await;
            let _ = sync_state.check_idle_sleep().await;
        }
    });

    let router = build_gateway_router_with_state(state);
    tracing::info!(addr = %local_addr, "switchboard gateway listening");
    let serve_result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_notify.notified().await;
        })
        .await;
    sync_handle.abort();
    serve_result?;
    Ok(())
}

async fn redirect_root_to_ui() -> impl IntoResponse {
    (StatusCode::FOUND, [(header::LOCATION, "/ui")])
}

async fn serve_embedded_ui(State(state): State<GatewayState>) -> Response {
    let mut response = (StatusCode::OK, state.config.ui_html).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(UI_CSP_HEADER),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    response
}

const CORS_ALLOW_METHODS: &str = "GET, POST, OPTIONS";
const CORS_ALLOW_HEADERS: &str = "Authorization, Content-Type, Accept, X-Api-Key, Anthropic-Version, Anthropic-Beta, Anthropic-Dangerous-Direct-Browser-Access, OpenAI-Beta, OpenAI-Organization, X-Requested-With, X-Switchboard-Internal, HTTP-Referer, X-Title, X-Client-Name, Anthropic-Client";
const CORS_EXPOSE_HEADERS: &str = "Content-Type, X-Request-Id";
const CORS_MAX_AGE: &str = "86400";

fn attach_inference_cors_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static(CORS_ALLOW_METHODS),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(CORS_ALLOW_HEADERS),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static(CORS_EXPOSE_HEADERS),
    );
    headers.insert(
        HeaderName::from_static("access-control-max-age"),
        HeaderValue::from_static(CORS_MAX_AGE),
    );
}

async fn cors_preflight_ok() -> StatusCode {
    StatusCode::NO_CONTENT
}

/// Pure-Rust scoped CORS middleware attached strictly to `/v1/*` and `/health`
/// so browser/desktop front-ends (`Open WebUI`, `LobeChat`, `SillyTavern`,
/// `AnythingLLM`, `Msty`, `Page Assist`) connect seamlessly (`ORD-016`).
async fn inference_cors_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        attach_inference_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    attach_inference_cors_headers(resp.headers_mut());
    resp
}

/// Post-routing `/v1/*` client activity middleware (`ORD-034`).
///
/// Skips `OPTIONS` CORS preflights and non-`/v1/` routes (such as `/health`),
/// runs the downstream route + extractors first, and records the actual HTTP
/// response status, chat-completion flag, and empty-fleet `no_worker_available`
/// state alongside safe client attribution hints.
async fn record_inference_activity_middleware(
    State(state): State<GatewayState>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !req.uri().path().starts_with("/v1/") {
        return next.run(req).await;
    }
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let req_headers = req.headers().clone();

    let resp = next.run(req).await;

    let status_u16 = resp.status().as_u16();
    let protocol = if path.starts_with("/v1/messages") {
        "anthropic"
    } else {
        "openai"
    };
    let is_chat_completion =
        method == Method::POST && (path == "/v1/chat/completions" || path == "/v1/messages");
    let no_worker_available = state.has_no_workers()
        && (status_u16 == StatusCode::NOT_FOUND.as_u16() || !is_chat_completion);

    state.record_client_request_outcome(
        &path,
        protocol,
        &req_headers,
        status_u16,
        is_chat_completion,
        no_worker_available,
    );
    resp
}

/// Cross-origin CSRF & DNS-rebinding guard on `/api/*` endpoints (`ORD-016`).
///
/// When bound to a loopback address, ANY `/api/*` request carrying a `Host`
/// header whose parsed host is not loopback is rejected with `403 forbidden_origin`
/// (defending against DNS rebinding on both `GET` and mutating routes), and the
/// arbitrary `Origin == Host` fallback is disabled on mutating requests.
async fn admin_origin_guard_middleware(
    State(state): State<GatewayState>,
    req: Request,
    next: Next,
) -> Response {
    let bound_loopback = is_loopback_host(&state.config.host);

    let host_values: Vec<&HeaderValue> = req.headers().get_all(header::HOST).iter().collect();
    if host_values.len() > 1 {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            "multiple Host headers are forbidden on /api/* requests",
        );
    }
    let host_header = match host_values.first() {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => {
                return json_error_response(
                    StatusCode::FORBIDDEN,
                    "forbidden_origin",
                    "invalid non-ASCII Host header on /api/* request",
                );
            }
        },
        None => None,
    };

    if bound_loopback {
        if let Some(raw_host) = host_header {
            if !is_loopback_host(raw_host) {
                return json_error_response(
                    StatusCode::FORBIDDEN,
                    "forbidden_origin",
                    format!("non-loopback Host `{raw_host}` is forbidden on loopback-bound /api/*"),
                );
            }
        }
    }

    let is_mutating = matches!(
        req.method(),
        &Method::POST | &Method::PUT | &Method::PATCH | &Method::DELETE
    );
    if !is_mutating {
        return next.run(req).await;
    }

    let origin_values: Vec<&HeaderValue> = req.headers().get_all(header::ORIGIN).iter().collect();
    if origin_values.is_empty() {
        return next.run(req).await;
    }
    if origin_values.len() > 1 {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            "multiple Origin headers are forbidden on mutating /api/* requests",
        );
    }

    let Ok(raw_origin) = origin_values[0].to_str() else {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            "invalid non-ASCII Origin header on mutating /api/* request",
        );
    };

    if is_allowed_admin_origin(raw_origin, host_header, !bound_loopback) {
        next.run(req).await
    } else {
        json_error_response(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            format!("cross-origin mutating request from `{raw_origin}` to /api/* is forbidden"),
        )
    }
}

pub(crate) fn is_loopback_host(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('@')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    if trimmed.eq_ignore_ascii_case("localhost")
        || trimmed == "127.0.0.1"
        || trimmed == "::1"
        || trimmed == "[::1]"
    {
        return true;
    }
    let candidate = format!("http://{trimmed}");
    reqwest::Url::parse(&candidate).ok().is_some_and(|u| {
        u.username().is_empty()
            && u.password().is_none()
            && u.query().is_none()
            && u.fragment().is_none()
            && (u.path().is_empty() || u.path() == "/")
            && u.host_str().is_some_and(|h| {
                matches!(
                    h.to_ascii_lowercase().as_str(),
                    "127.0.0.1" | "localhost" | "[::1]" | "::1"
                )
            })
    })
}

fn is_allowed_admin_origin(
    raw_origin: &str,
    host_header: Option<&str>,
    allow_same_host_fallback: bool,
) -> bool {
    let origin = raw_origin.trim();
    if origin.is_empty() || origin.eq_ignore_ascii_case("null") {
        return false;
    }

    let Ok(parsed) = reqwest::Url::parse(origin) else {
        return false;
    };

    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || !(parsed.path().is_empty() || parsed.path() == "/")
    {
        return false;
    }

    let Some(origin_host) = parsed.host_str() else {
        return false;
    };

    if matches!(
        origin_host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "[::1]" | "::1"
    ) {
        return true;
    }

    if !allow_same_host_fallback {
        return false;
    }

    if let Some(raw_host) = host_header.map(str::trim).filter(|h| !h.is_empty()) {
        if raw_host.contains('/')
            || raw_host.contains('@')
            || raw_host.contains('?')
            || raw_host.contains('#')
            || raw_host.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return false;
        }
        let candidate = format!("{}://{raw_host}", parsed.scheme());
        if let Ok(host_url) = reqwest::Url::parse(&candidate) {
            if host_url.username().is_empty()
                && host_url.password().is_none()
                && host_url.query().is_none()
                && host_url.fragment().is_none()
                && (host_url.path().is_empty() || host_url.path() == "/")
                && host_url
                    .host_str()
                    .is_some_and(|h| h.eq_ignore_ascii_case(origin_host))
                && host_url.port_or_known_default() == parsed.port_or_known_default()
            {
                return true;
            }
        }
    }

    false
}

async fn phase_reserved_route(
    OriginalUri(uri): OriginalUri,
) -> (StatusCode, Json<ApiErrorResponse>) {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(ApiErrorResponse::not_implemented(uri.path())),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    use axum::body::Body;
    use axum::http::{Method, Request};
    use bytes::Bytes;
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use switchboard_core::agent_api::{
        AgentStatusResponse, DeployResponse, HostTelemetry, SwitchEngramRequest, UnloadResponse,
        WorkerInfo, WorkerState,
    };
    use switchboard_core::anthropic::{
        AnthropicCountTokensResponse, AnthropicMessagesResponse, AnthropicStopReason,
    };
    use switchboard_core::invram_flags::{EngramMode, EngramSelection};
    use switchboard_core::openai::OpenAiModelsResponse;
    use switchboard_core::provider::{ProviderCapabilities, ProviderKind};
    use switchboard_core::routing::{SlotAlias, SlotBinding};
    use switchboard_core::ui_api::{GatewayHealthResponse, RoutingStateResponse};
    use tokio::sync::Notify;
    use tower::ServiceExt;

    fn test_config(local_agent_url: String, grace_secs: u64) -> GatewayServerConfig {
        GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            local_agent_url,
            local_agent_token: None,
            grace_queue_timeout_secs: grace_secs,
            ui_html: "<!doctype html><html><body>InVRAM Switchboard</body></html>",
        }
    }

    fn make_worker_info(id: &str, model_name: &str, port: u16, slot: Option<SlotAlias>) -> WorkerInfo {
        WorkerInfo {
            worker_id: id.to_string(),
            provider: ProviderKind::InvramNative,
            model_name: model_name.to_string(),
            model_path: format!("/models/{model_name}.g8d"),
            slot,
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port,
            pid: Some(1234),
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len: 32768,
            mtp_enabled: true,
            thinking_enabled: true,
            capabilities: ProviderCapabilities {
                supports_vision: false,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: true,
                max_seq_len: 32768,
            },
            vram_weights_mib: 4096.0,
            vram_kv_mib: 256.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: Some(95.0),
            ttft_ms: Some(45.0),
            started_at_ms: 1,
            last_error: None,
        }
    }

    async fn spawn_axum(router: Router) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (port, handle)
    }

    #[tokio::test]
    async fn ui_health_and_phase2_reserved_routes_work() {
        let app = build_gateway_router(test_config("http://127.0.0.1:1".into(), 5));

        let root = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).expect("req"))
            .await
            .expect("resp");
        assert_eq!(root.status(), StatusCode::FOUND);

        let ui = app
            .clone()
            .oneshot(Request::builder().uri("/ui").body(Body::empty()).expect("req"))
            .await
            .expect("resp");
        assert_eq!(ui.status(), StatusCode::OK);
        assert_eq!(
            ui.headers()
                .get(header::CONTENT_SECURITY_POLICY)
                .and_then(|v| v.to_str().ok()),
            Some(UI_CSP_HEADER)
        );

        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(health.status(), StatusCode::OK);
        let bytes = health.into_body().collect().await.expect("body").to_bytes();
        let parsed: GatewayHealthResponse = serde_json::from_slice(&bytes).expect("health");
        assert_eq!(parsed.status, "ok");
        assert!(parsed.pure_native_rust);

        let unknown_api = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/unimplemented-future-route")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(unknown_api.status(), StatusCode::NOT_IMPLEMENTED);

        // Live Phase 2 GET routes respond 200 OK.
        for path in ["/api/nodes", "/api/presets"] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::GET)
                        .uri(path)
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(resp.status(), StatusCode::OK, "path {path}");
        }
    }

    #[tokio::test]
    async fn openai_modality_and_anthropic_end_to_end_including_6_event_sse() {
        // Mock worker supporting chat (non-stream + SSE with reasoning & tool_calls),
        // embeddings, audio speech, and audio transcriptions.
        let worker_router = Router::new()
            .route(
                "/v1/chat/completions",
                post(|Json(body): Json<Value>| async move {
                    let model = body["model"].as_str().unwrap_or("unknown").to_string();
                    if body["stream"].as_bool() == Some(true) {
                        let sse = concat!(
                            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Step 1\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello world\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"{\\\"ok\\\":true}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":7,\"total_tokens\":17}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let mut resp = (StatusCode::OK, sse).into_response();
                        resp.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        );
                        resp
                    } else {
                        Json(json!({
                            "id": "chatcmpl-1",
                            "object": "chat.completion",
                            "created": 1,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "Checked.",
                                    "content": "Done."
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
                        }))
                        .into_response()
                    }
                }),
            )
            .route(
                "/v1/embeddings",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({
                        "object": "list",
                        "model": body["model"],
                        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]
                    }))
                }),
            )
            .route(
                "/v1/audio/speech",
                post(|| async move {
                    let mut resp = (StatusCode::OK, Bytes::from_static(b"ID3AUDIO")).into_response();
                    resp.headers_mut()
                        .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/mpeg"));
                    resp
                }),
            )
            .route(
                "/v1/audio/transcriptions",
                post(|headers: axum::http::HeaderMap, body: Bytes| async move {
                    let ct = headers
                        .get(header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Json(json!({
                        "text": "transcribed ok",
                        "received_content_type": ct,
                        "received_bytes": body.len()
                    }))
                }),
            );

        let (worker_port, _worker_handle) = spawn_axum(worker_router).await;

        let workers = vec![
            make_worker_info("w-coder", "coder-35b", worker_port, Some(SlotAlias::Coder)),
            make_worker_info("w-embed", "bge-embed", worker_port, Some(SlotAlias::Embed)),
            make_worker_info("w-tts", "kokoro-tts", worker_port, Some(SlotAlias::Tts)),
            make_worker_info("w-stt", "whisper-stt", worker_port, Some(SlotAlias::Stt)),
        ];
        let agent_status = AgentStatusResponse {
            node_id: "local".into(),
            version: "0.1.0".into(),
            host: HostTelemetry {
                os: "linux".into(),
                arch: "x86_64".into(),
                hostname: "test".into(),
                cpu_cores: 8,
                ram_total_mib: 32768,
                ram_free_mib: 16384,
            },
            gpus: vec![],
            workers: workers.clone(),
            uptime_secs: 10,
        };
        let agent_router = Router::new().route(
            "/agent/status",
            get(move || {
                let st = agent_status.clone();
                async move { Json(st) }
            }),
        );
        let (agent_port, _agent_handle) = spawn_axum(agent_router).await;

        let gw = build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        // 1. GET /v1/models triggers on-demand sync and returns bound slots + workers.
        let models_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models: OpenAiModelsResponse = serde_json::from_slice(
            &models_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("models json");
        assert!(models.data.iter().any(|m| m.id == "coder"));
        assert!(models.data.iter().any(|m| m.id == "coder-35b"));

        // 2. OpenAI non-streaming /v1/chat/completions rewrites outbound model to worker's model_name.
        let chat_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(chat_resp.status(), StatusCode::OK);
        let chat_json: Value = serde_json::from_slice(
            &chat_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("chat json");
        assert_eq!(chat_json["model"], "coder-35b");

        // 3. Modality routing: embeddings -> embed, speech -> tts, transcriptions -> stt.
        let emb_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/embeddings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "anything", "input": "hello"}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(emb_resp.status(), StatusCode::OK);
        let emb_json: Value = serde_json::from_slice(
            &emb_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("emb json");
        assert_eq!(emb_json["model"], "bge-embed");

        let tts_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "tts", "input": "hello", "voice": "alloy"}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(tts_resp.status(), StatusCode::OK);
        assert_eq!(
            tts_resp.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("audio/mpeg")
        );
        assert_eq!(
            tts_resp.into_body().collect().await.expect("b").to_bytes(),
            Bytes::from_static(b"ID3AUDIO")
        );

        let stt_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/transcriptions")
                    .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BOUND")
                    .body(Body::from("--BOUND--\r\n"))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(stt_resp.status(), StatusCode::OK);
        let stt_json: Value = serde_json::from_slice(
            &stt_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("stt json");
        assert_eq!(stt_json["text"], "transcribed ok");
        assert_eq!(
            stt_json["received_content_type"],
            "multipart/form-data; boundary=BOUND"
        );

        // 4. Anthropic /v1/messages/count_tokens.
        let count_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages/count_tokens")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "system": "System prompt",
                            "messages": [{"role": "user", "content": "Hello Anthropic!"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(count_resp.status(), StatusCode::OK);
        let count: AnthropicCountTokensResponse = serde_json::from_slice(
            &count_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("count json");
        assert!(count.input_tokens >= 1);

        // 5. Anthropic /v1/messages non-streaming (no x-api-key required locally).
        let msg_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "max_tokens": 128,
                            "messages": [{"role": "user", "content": "Status?"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(msg_resp.status(), StatusCode::OK);
        let anth_msg: AnthropicMessagesResponse = serde_json::from_slice(
            &msg_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("anth json");
        assert_eq!(anth_msg.stop_reason, Some(AnthropicStopReason::EndTurn));
        assert_eq!(anth_msg.content.len(), 2);

        // 6. Anthropic /v1/messages streaming emits all 6 SSE lifecycle events.
        let sse_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "max_tokens": 128,
                            "stream": true,
                            "messages": [{"role": "user", "content": "Ping?"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_bytes = sse_resp.into_body().collect().await.expect("b").to_bytes();
        let sse_text = std::str::from_utf8(&sse_bytes).expect("utf8");
        for ev_name in [
            "event: message_start",
            "event: content_block_start",
            "event: content_block_delta",
            "event: content_block_stop",
            "event: message_delta",
            "event: message_stop",
        ] {
            assert!(
                sse_text.contains(ev_name),
                "missing `{ev_name}` in Anthropic SSE stream:\n{sse_text}"
            );
        }
        assert!(sse_text.contains("\"thinking_delta\""));
        assert!(sse_text.contains("\"text_delta\""));
        assert!(sse_text.contains("\"input_json_delta\""));
        assert!(sse_text.contains("\"stop_reason\":\"tool_use\""));
    }

    #[tokio::test]
    async fn zero_drop_mid_session_hot_swap_and_bounded_grace_queue() {
        let release_worker_a = Arc::new(Notify::new());
        let worker_a_started = Arc::new(Notify::new());

        let rel_a = Arc::clone(&release_worker_a);
        let started_a = Arc::clone(&worker_a_started);
        let worker_a_router = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let rel = Arc::clone(&rel_a);
                let started = Arc::clone(&started_a);
                async move {
                    let stream = futures_util::stream::unfold(0u8, move |step| {
                        let rel = Arc::clone(&rel);
                        let started = Arc::clone(&started);
                        async move {
                            match step {
                                0 => {
                                    started.notify_one();
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                            b"data: {\"id\":\"a\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"from-A-1\"},\"finish_reason\":null}]}\n\n",
                                        )),
                                        1,
                                    ))
                                }
                                1 => {
                                    rel.notified().await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                            b"data: {\"id\":\"a\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"from-A-2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                                        )),
                                        2,
                                    ))
                                }
                                _ => None,
                            }
                        }
                    });
                    let mut resp = Response::new(Body::from_stream(stream));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                }
            }),
        );
        let (port_a, _ha) = spawn_axum(worker_a_router).await;

        let worker_b_router = Router::new().route(
            "/v1/chat/completions",
            post(|| async move {
                Json(json!({
                    "id": "b",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "model-b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-B"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let (port_b, _hb) = spawn_axum(worker_b_router).await;

        // Mock agent with delayed switch-engram to exercise the bounded Grace Queue.
        let worker_b_info = make_worker_info("w-b", "model-b", port_b, Some(SlotAlias::Planner));
        let switch_target = worker_b_info.clone();
        let agent_router = Router::new()
            .route(
                "/agent/switch-engram",
                post(move |Json(req): Json<SwitchEngramRequest>| {
                    let mut updated = switch_target.clone();
                    updated.engram = req.engram;
                    async move {
                        tokio::time::sleep(Duration::from_millis(120)).await;
                        Json(DeployResponse { worker: updated })
                    }
                }),
            )
            .route(
                "/agent/unload",
                post(|Json(req): Json<switchboard_core::agent_api::UnloadRequest>| async move {
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4096),
                    })
                }),
            );
        let (agent_port, _h_agent) = spawn_axum(agent_router).await;

        let state = GatewayState::new(test_config(format!("http://127.0.0.1:{agent_port}"), 5));
        state.register_worker(
            "local",
            &make_worker_info("w-a", "model-a", port_a, Some(SlotAlias::Coder)),
            true,
        );
        state.register_worker("local", &worker_b_info, true);

        let gw = build_gateway_router_with_state(state.clone());
        let (gw_port, _h_gw) = spawn_axum(gw).await;
        let client = reqwest::Client::new();

        // 1. Open SSE stream on `coder` (currently bound to `w-a`).
        let stream_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
            .json(&json!({
                "model": "coder",
                "stream": true,
                "messages": [{"role": "user", "content": "stream"}]
            }))
            .send()
            .await
            .expect("open SSE");
        assert_eq!(stream_resp.status(), StatusCode::OK);
        worker_a_started.notified().await;

        // 2. Atomically re-bind `coder` -> `w-b` WHILE `w-a` SSE stream is mid-flight!
        let rebind_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/api/routing"))
            .json(&json!({
                "bind_slot": SlotBinding {
                    slot: SlotAlias::Coder,
                    node_id: "local".into(),
                    worker_id: "w-b".into(),
                    model_name: "model-b".into(),
                    fallback_chain: vec![],
                    mode_override: None
                }
            }))
            .send()
            .await
            .expect("rebind");
        assert_eq!(rebind_resp.status(), StatusCode::OK);
        let routing_state: RoutingStateResponse = rebind_resp.json().await.expect("routing json");
        assert!(routing_state
            .slots
            .iter()
            .any(|s| s.slot == SlotAlias::Coder && s.worker_id == "w-b"));

        // 3. New request on `coder` IMMEDIATELY routes to `w-b`.
        let next_resp: Value = client
            .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
            .json(&json!({
                "model": "coder",
                "messages": [{"role": "user", "content": "after swap"}]
            }))
            .send()
            .await
            .expect("next req")
            .json()
            .await
            .expect("next json");
        assert_eq!(next_resp["choices"][0]["message"]["content"], "from-B");

        // 4. Release `w-a` and verify the original in-flight SSE stream finished with zero drops!
        release_worker_a.notify_one();
        let full_sse = stream_resp.text().await.expect("read full sse");
        assert!(full_sse.contains("from-A-1"));
        assert!(full_sse.contains("from-A-2"));

        // 5. Trigger `switch-engram` on `w-b` and concurrently fire a request on `coder`:
        //    Grace Queue MUST hold the request until switch-engram completes and return 200 OK!
        let c1 = client.clone();
        let switch_task = tokio::spawn(async move {
            c1.post(format!(
                "http://127.0.0.1:{gw_port}/api/workers/w-b/switch-engram"
            ))
            .json(&json!({
                "engram": EngramSelection::File {
                    path: "/engrams/coding.bin".into(),
                    mode: EngramMode::Ram
                }
            }))
            .send()
            .await
            .expect("switch-engram")
        });

        tokio::time::sleep(Duration::from_millis(25)).await;
        let queued_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
            .json(&json!({
                "model": "coder",
                "messages": [{"role": "user", "content": "during engram switch"}]
            }))
            .send()
            .await
            .expect("queued req");
        assert_eq!(queued_resp.status(), StatusCode::OK);
        let queued_json: Value = queued_resp.json().await.expect("queued json");
        assert_eq!(queued_json["choices"][0]["message"]["content"], "from-B");
        assert_eq!(switch_task.await.expect("join").status(), StatusCode::OK);

        // 6. Grace Queue timeout returns 504 Gateway Timeout (`grace_queue_timeout`).
        let short_state = GatewayState::new(test_config("http://127.0.0.1:1".into(), 0));
        short_state.register_worker("local", &worker_b_info, true);
        let _hold_reload = short_state
            .grace
            .begin_reload(vec![SlotAlias::Planner], Some("w-b".into()));
        let short_gw = build_gateway_router_with_state(short_state);
        let timeout_resp = short_gw
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "planner",
                            "messages": [{"role": "user", "content": "will timeout"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(timeout_resp.status(), StatusCode::GATEWAY_TIMEOUT);
        let err_json: Value = serde_json::from_slice(
            &timeout_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("err json");
        assert_eq!(err_json["error"]["code"], "grace_queue_timeout");
    }

    #[tokio::test]
    async fn api_deploy_sse_json_unload_preflight_inventory_and_test_prompt() {
        use switchboard_core::agent_api::{
            AgentInventoryResponse, DeployBootEvent, DeployRequest, VramPreflightRequest,
            VramPreflightResponse,
        };
        use switchboard_core::ui_api::{FleetSnapshotResponse, TestPromptResponse};

        let worker_router = Router::new().route(
            "/v1/chat/completions",
            post(|| async move {
                let sse = concat!(
                    "data: {\"id\":\"tp1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"demo\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"tp1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"demo\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"pong\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":3,\"total_tokens\":7}}\n\n",
                    "data: [DONE]\n\n"
                );
                let mut resp = (StatusCode::OK, sse).into_response();
                resp.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                resp
            }),
        );
        let (worker_port, _hw) = spawn_axum(worker_router).await;

        let deployed_worker =
            make_worker_info("w-sse", "demo-model", worker_port, Some(SlotAlias::Coder));
        let dw1 = deployed_worker.clone();
        let dw2 = deployed_worker.clone();
        let agent_router = Router::new()
            .route(
                "/agent/status",
                get(move || {
                    let w = dw1.clone();
                    async move {
                        Json(AgentStatusResponse {
                            node_id: "local".into(),
                            version: "0.1.0".into(),
                            host: HostTelemetry {
                                os: "linux".into(),
                                arch: "x86_64".into(),
                                hostname: "box".into(),
                                cpu_cores: 8,
                                ram_total_mib: 32768,
                                ram_free_mib: 16384,
                            },
                            gpus: vec![],
                            workers: vec![w],
                            uptime_secs: 5,
                        })
                    }
                }),
            )
            .route(
                "/agent/inventory",
                get(|| async move {
                    Json(AgentInventoryResponse {
                        models: vec![],
                        engrams: vec![],
                        available_providers: vec![ProviderKind::InvramNative],
                    })
                }),
            )
            .route(
                "/agent/preflight",
                post(|Json(req): Json<VramPreflightRequest>| async move {
                    Json(VramPreflightResponse::evaluate(
                        req.gpu_index,
                        12288,
                        512,
                        4096,
                        256,
                        vec![],
                    ))
                }),
            )
            .route(
                "/agent/deploy",
                post(move |headers: axum::http::HeaderMap, Json(_req): Json<DeployRequest>| {
                    let w = dw2.clone();
                    async move {
                        let wants_sse = headers
                            .get(header::ACCEPT)
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.contains("text/event-stream"));
                        if wants_sse {
                            let ev1 = serde_json::to_string(&DeployBootEvent::SpawningWorker {
                                worker_id: w.worker_id.clone(),
                                port: w.port,
                                pid: w.pid,
                            })
                            .expect("ev1");
                            let ev2 = serde_json::to_string(&DeployBootEvent::Healthy {
                                worker: Box::new(w),
                            })
                            .expect("ev2");
                            let body = format!("data: {ev1}\n\ndata: {ev2}\n\n");
                            let mut resp = (StatusCode::OK, body).into_response();
                            resp.headers_mut().insert(
                                header::CONTENT_TYPE,
                                HeaderValue::from_static("text/event-stream"),
                            );
                            resp
                        } else {
                            Json(DeployResponse { worker: w }).into_response()
                        }
                    }
                }),
            )
            .route(
                "/agent/unload",
                post(|Json(req): Json<switchboard_core::agent_api::UnloadRequest>| async move {
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4096),
                    })
                }),
            );
        let (agent_port, _ha) = spawn_axum(agent_router).await;

        let gw = build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        // 1. Deploy via SSE pass-through auto-binds `coder` and `default`.
        let deploy_req = DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: "/models/demo.g8d".into(),
            model_name: "demo-model".into(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Coder),
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: true,
            mtp_k: Some(4),
            mtp_vocab_limit: Some(65536),
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let deploy_sse = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/deploy")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::ACCEPT, "text/event-stream")
                    .body(Body::from(serde_json::to_string(&deploy_req).expect("ser")))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(deploy_sse.status(), StatusCode::OK);
        let sse_body = deploy_sse.into_body().collect().await.expect("b").to_bytes();
        let sse_str = std::str::from_utf8(&sse_body).expect("utf8");
        assert!(sse_str.contains("\"phase\":\"healthy\""));

        // 2. GET /api/fleet & /api/nodes/local/inventory & POST /api/deploy/preflight.
        let fleet_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/fleet")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(fleet_resp.status(), StatusCode::OK);
        let fleet: FleetSnapshotResponse = serde_json::from_slice(
            &fleet_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("fleet");
        assert!(fleet.nodes[0].online);
        assert!(fleet.slots.iter().any(|s| s.slot == SlotAlias::Coder));
        assert!(fleet.slots.iter().any(|s| s.slot == SlotAlias::Default));

        let inv_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/nodes/local/inventory")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(inv_resp.status(), StatusCode::OK);

        let pre_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/deploy/preflight")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "gpu_index": 0,
                            "model_path": "/models/demo.g8d",
                            "max_seq_len": 32768
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(pre_resp.status(), StatusCode::OK);

        // 3. POST /api/test-prompt returns output, reasoning, TTFT, tok/s.
        let tp_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/test-prompt")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"slot_or_model": "coder", "prompt": "ping"}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(tp_resp.status(), StatusCode::OK);
        let tp: TestPromptResponse = serde_json::from_slice(
            &tp_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("tp");
        assert_eq!(tp.output, "pong");
        assert_eq!(tp.reasoning.as_deref(), Some("hmm"));
        assert!(tp.tok_per_sec > 0.0);

        // 4. POST /api/workers/w-sse/unload removes worker & bound slots.
        let unload_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-sse/unload")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(unload_resp.status(), StatusCode::OK);

        let routing_after = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/routing")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        let routing_json: RoutingStateResponse = serde_json::from_slice(
            &routing_after
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes(),
        )
        .expect("routing");
        assert!(routing_json.slots.is_empty());
    }

    #[test]
    fn grace_queue_enforces_128_waiter_bound() {
        let q = Arc::new(crate::state::GraceQueue::new());
        let mut guards = Vec::new();
        for _ in 0..crate::state::MAX_GRACE_QUEUE_WAITERS {
            guards.push(q.try_acquire_waiter().expect("acquire waiter"));
        }
        assert_eq!(q.active_waiters(), crate::state::MAX_GRACE_QUEUE_WAITERS);
        assert!(q.try_acquire_waiter().is_none());
        drop(guards);
        assert_eq!(q.active_waiters(), 0);
    }

    #[tokio::test]
    async fn phase2_smart_switch_rules_spillover_failover_and_idle_sleep_autowake() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use switchboard_core::routing::{RoutingMode, SmartRoutingConfig, SmartRuleId};
        use switchboard_core::transport::TransportKind;
        use switchboard_core::ui_api::{AddNodeRequest, FleetSnapshotResponse};

        // Echo worker that returns the requested model name so we know exactly
        // which worker served each request.
        let echo_worker = Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                let model = body["model"].as_str().unwrap_or("unknown").to_string();
                Json(json!({
                    "id": "chatcmpl-smart",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": format!("served-by:{model}")},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
                }))
            }),
        );
        let (worker_port, _hw) = spawn_axum(echo_worker).await;

        // Mock remote node agent supporting /agent/status and authenticated
        // single-port worker proxy `/agent/workers/:id/proxy/v1/chat/completions`.
        let remote_online = Arc::new(AtomicBool::new(true));
        let remote_proxy_hits = Arc::new(AtomicUsize::new(0));
        let r_online_status = Arc::clone(&remote_online);
        let r_hits = Arc::clone(&remote_proxy_hits);

        let mut remote_worker = make_worker_info(
            "w-remote-coder",
            "remote-coder-70b",
            18100,
            Some(SlotAlias::Coder),
        );
        remote_worker.capabilities.supports_tools = true;
        let rw_for_status = remote_worker.clone();

        let remote_agent_router = Router::new()
            .route(
                "/agent/status",
                get(move |headers: axum::http::HeaderMap| {
                    let online = Arc::clone(&r_online_status);
                    let w = rw_for_status.clone();
                    async move {
                        let auth = headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("");
                        if auth != "Bearer secret-remote-tok" {
                            return StatusCode::UNAUTHORIZED.into_response();
                        }
                        if !online.load(Ordering::Acquire) {
                            return StatusCode::SERVICE_UNAVAILABLE.into_response();
                        }
                        Json(AgentStatusResponse {
                            node_id: "remote-rig".into(),
                            version: "0.1.0".into(),
                            host: HostTelemetry {
                                os: "linux".into(),
                                arch: "x86_64".into(),
                                hostname: "remote-rig".into(),
                                cpu_cores: 16,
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
            )
            .route(
                "/agent/workers/:wid/proxy/v1/chat/completions",
                post(
                    move |headers: axum::http::HeaderMap,
                          axum::extract::Path(wid): axum::extract::Path<String>,
                          Json(body): Json<Value>| {
                        let hits = Arc::clone(&r_hits);
                        async move {
                            let auth = headers
                                .get(header::AUTHORIZATION)
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("");
                            if auth != "Bearer secret-remote-tok" {
                                return StatusCode::UNAUTHORIZED.into_response();
                            }
                            hits.fetch_add(1, Ordering::AcqRel);
                            let model = body["model"].as_str().unwrap_or("unknown").to_string();
                            Json(json!({
                                "id": "chatcmpl-remote",
                                "object": "chat.completion",
                                "created": 1,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": format!("proxied:{wid}:{model}")},
                                    "finish_reason": "stop"
                                }],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                            }))
                            .into_response()
                        }
                    },
                ),
            );
        let (remote_agent_port, _hr) = spawn_axum(remote_agent_router).await;

        // Local mock agent supporting unload + auto-wake deploy for idle sleep test.
        let wake_deploy_count = Arc::new(AtomicUsize::new(0));
        let wake_cnt = Arc::clone(&wake_deploy_count);
        let local_agent_router = Router::new()
            .route(
                "/agent/unload",
                post(|Json(req): Json<switchboard_core::agent_api::UnloadRequest>| async move {
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(2048),
                    })
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<switchboard_core::agent_api::DeployRequest>| {
                    let cnt = Arc::clone(&wake_cnt);
                    async move {
                        cnt.fetch_add(1, Ordering::AcqRel);
                        let mut w = make_worker_info(
                            "w-planner-awake",
                            &req.model_name,
                            worker_port,
                            req.slot,
                        );
                        w.capabilities.supports_tools = true;
                        Json(DeployResponse { worker: w })
                    }
                }),
            );
        let (local_agent_port, _hla) = spawn_axum(local_agent_router).await;

        let state = GatewayState::new(test_config(
            format!("http://127.0.0.1:{local_agent_port}"),
            5,
        ));

        // Register local workers with distinct capabilities.
        let mut w_default = make_worker_info("w-default", "base-no-tools", worker_port, Some(SlotAlias::Default));
        w_default.capabilities.supports_tools = false;
        w_default.capabilities.supports_vision = false;
        w_default.max_seq_len = 32768;
        w_default.capabilities.max_seq_len = 32768;

        let mut w_vision = make_worker_info("w-vision", "vision-vl", worker_port, Some(SlotAlias::Vision));
        w_vision.capabilities.supports_vision = true;
        w_vision.capabilities.supports_tools = true;

        let mut w_1m = make_worker_info("w-1m", "longctx-1m", worker_port, Some(SlotAlias::Fast));
        w_1m.max_seq_len = 1_048_576;
        w_1m.capabilities.max_seq_len = 1_048_576;
        w_1m.capabilities.supports_tools = true;

        let mut w_planner = make_worker_info("w-planner", "planner-35b", worker_port, Some(SlotAlias::Planner));
        w_planner.capabilities.supports_tools = true;

        let mut w_local_coder = make_worker_info("w-local-coder", "local-coder-35b", worker_port, None);
        w_local_coder.capabilities.supports_tools = true;

        for w in [&w_default, &w_vision, &w_1m, &w_planner, &w_local_coder] {
            state.register_worker("local", w, true);
        }

        // Register remote LAN node & sync it so `w-remote-coder` is bound to `coder`.
        let remote_entry = state
            .add_node(AddNodeRequest {
                name: "GPU Rig 2".into(),
                transport: TransportKind::Lan,
                endpoint_url: Some(format!("http://127.0.0.1:{remote_agent_port}")),
                bearer_token: Some("secret-remote-tok".into()),
                ssh_tunnel: None,
                tailscale_host: None,
            })
            .expect("add remote LAN node");
        let remote_node_id = remote_entry.descriptor.node_id.clone();
        state.sync_node(&remote_node_id).await.expect("sync remote");

        // Configure `coder` fallback chain -> `w-local-coder`.
        state
            .update_routing(
                None,
                Some(SlotBinding {
                    slot: SlotAlias::Coder,
                    node_id: remote_node_id.clone(),
                    worker_id: "w-remote-coder".into(),
                    model_name: "remote-coder-70b".into(),
                    fallback_chain: vec!["w-local-coder".into()],
                    mode_override: None,
                }),
            )
            .expect("bind coder fallback");

        let gw = build_gateway_router_with_state(state.clone());

        // Helper to POST /v1/chat/completions and parse JSON.
        let post_chat = |body: Value| {
            let app = gw.clone();
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method(Method::POST)
                            .uri("/v1/chat/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .expect("req"),
                    )
                    .await
                    .expect("resp");
                assert_eq!(resp.status(), StatusCode::OK);
                serde_json::from_slice::<Value>(
                    &resp.into_body().collect().await.expect("b").to_bytes(),
                )
                .expect("json")
            }
        };

        // 1. Remote worker proxy routing + Coding heuristic on `smart` -> `w-remote-coder` via authenticated proxy!
        let coding_resp = post_chat(json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Fix this:\n```rust\nfn main() { panic!(); }\n```"}]
        }))
        .await;
        assert_eq!(
            coding_resp["choices"][0]["message"]["content"],
            "proxied:w-remote-coder:remote-coder-70b"
        );
        assert_eq!(remote_proxy_hits.load(Ordering::Acquire), 1);

        // 2. Planning heuristic on `smart` -> `planner`.
        let plan_resp = post_chat(json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Draft a milestone plan for next quarter."}]
        }))
        .await;
        assert_eq!(
            plan_resp["choices"][0]["message"]["content"],
            "served-by:planner-35b"
        );

        // 3. Multimodal Vision rule (image_url -> vision worker).
        let vis_resp = post_chat(json!({
            "model": "default",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this screenshot?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        }))
        .await;
        assert_eq!(
            vis_resp["choices"][0]["message"]["content"],
            "served-by:vision-vl"
        );

        // 4. Context Length Escalation (>32K tokens -> 1M worker).
        let huge_prompt = "a".repeat(130_000); // ~37,143 tokens > 32,768
        let ctx_resp = post_chat(json!({
            "model": "default",
            "messages": [{"role": "user", "content": huge_prompt}]
        }))
        .await;
        assert_eq!(
            ctx_resp["choices"][0]["message"]["content"],
            "served-by:longctx-1m"
        );

        // 5. Tool Calling Capability rule (default lacks supports_tools -> tool-capable worker).
        let tool_resp = post_chat(json!({
            "model": "default",
            "messages": [{"role": "user", "content": "Check status"}],
            "tools": [{"type": "function", "function": {"name": "get_status"}}]
        }))
        .await;
        assert_ne!(
            tool_resp["choices"][0]["message"]["content"],
            "served-by:base-no-tools"
        );

        // 6. Queue Depth Spillover: saturate `w-planner` to threshold=2 and verify spillover!
        let mut cfg = SmartRoutingConfig {
            queue_spillover_threshold: 2,
            ..SmartRoutingConfig::default()
        };
        state.update_routing(Some(cfg.clone()), None).expect("cfg");
        let hold_1 = state
            .resolve_target("planner", "/test", None)
            .await
            .expect("hold 1");
        let hold_2 = state
            .resolve_target("planner", "/test", None)
            .await
            .expect("hold 2");
        assert_eq!(hold_1.0.worker_id, "w-planner");
        assert_eq!(hold_2.0.worker_id, "w-planner");
        let spill = state
            .resolve_target("planner", "/test", None)
            .await
            .expect("spill");
        assert_eq!(spill.2.rule_id, SmartRuleId::QueueDepthSpillover);
        assert_eq!(spill.2.spillover_from.as_deref(), Some("w-planner"));
        assert_ne!(spill.0.worker_id, "w-planner");
        drop((hold_1, hold_2, spill));

        // 7. Node Failover + FailoverAlert banner + recovery clear!
        remote_online.store(false, Ordering::Release);
        assert!(state.sync_node(&remote_node_id).await.is_err());

        let failover_resp = post_chat(json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "compile fix"}]
        }))
        .await;
        assert_eq!(
            failover_resp["choices"][0]["message"]["content"],
            "served-by:local-coder-35b"
        );
        let fleet_down: FleetSnapshotResponse = state.fleet_snapshot();
        assert!(
            fleet_down
                .failover_alerts
                .iter()
                .any(|a| a.node_id == remote_node_id),
            "expected FailoverAlert for offline remote node"
        );
        let routing_feed = state.routing_state().feed;
        assert!(routing_feed
            .iter()
            .any(|e| e.decision.rule_id == SmartRuleId::NodeFailover
                && e.decision.failover_from.is_some()));

        // Remote node recovers -> heartbeat clears FailoverAlert!
        remote_online.store(true, Ordering::Release);
        state.sync_node(&remote_node_id).await.expect("recover");
        assert!(state
            .fleet_snapshot()
            .failover_alerts
            .iter()
            .all(|a| a.node_id != remote_node_id));

        // 8. ManualPin mode bypasses Smart rules (image on `default` stays on `w-default`).
        cfg.global_mode = RoutingMode::ManualPin;
        state.update_routing(Some(cfg.clone()), None).expect("pin");
        let pin_resp = post_chat(json!({
            "model": "default",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Stay pinned"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        }))
        .await;
        assert_eq!(
            pin_resp["choices"][0]["message"]["content"],
            "served-by:base-no-tools"
        );

        // 9. Idle sleep unloads secondary `w-planner` while preserving `planner` binding,
        //    and the next request auto-wakes it via `POST /agent/deploy`!
        state.set_worker_last_used_ms("w-planner", 1);
        let slept = state.check_idle_sleep_with_threshold_ms(1_000).await;
        assert!(slept.contains(&"w-planner".to_string()));
        assert!(!slept.contains(&"w-default".to_string()));
        assert!(state
            .routing_state()
            .slots
            .iter()
            .any(|s| s.slot == SlotAlias::Planner));

        let woke_resp = post_chat(json!({
            "model": "planner",
            "messages": [{"role": "user", "content": "Wake up!"}]
        }))
        .await;
        assert_eq!(
            woke_resp["choices"][0]["message"]["content"],
            "served-by:planner-35b"
        );
        assert_eq!(wake_deploy_count.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn phase2_presets_diff_and_parallel_activate() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use switchboard_core::routing::{PresetDiff, PresetSlotSpec, WorkstationPreset};

        let unloaded_ids = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
        let deployed_count = Arc::new(AtomicUsize::new(0));
        let u_ref = Arc::clone(&unloaded_ids);
        let d_ref = Arc::clone(&deployed_count);

        let agent_router = Router::new()
            .route(
                "/agent/unload",
                post(move |Json(req): Json<switchboard_core::agent_api::UnloadRequest>| {
                    let u = Arc::clone(&u_ref);
                    async move {
                        u.lock().push(req.worker_id.clone());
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
                post(move |Json(req): Json<switchboard_core::agent_api::DeployRequest>| {
                    let d = Arc::clone(&d_ref);
                    async move {
                        let idx = d.fetch_add(1, Ordering::AcqRel) + 1;
                        let mut w = make_worker_info(
                            &format!("w-new-{idx}"),
                            &req.model_name,
                            18110 + idx as u16,
                            req.slot,
                        );
                        w.model_path = req.model_path;
                        w.max_seq_len = req.max_seq_len;
                        w.mtp_enabled = req.mtp;
                        w.thinking_enabled = !req.no_think;
                        Json(DeployResponse { worker: w })
                    }
                }),
            );
        let (agent_port, _ha) = spawn_axum(agent_router).await;

        let state = GatewayState::new(test_config(format!("http://127.0.0.1:{agent_port}"), 5));
        let w_keep = make_worker_info("w-keep", "coder-35b", 18100, Some(SlotAlias::Coder));
        let w_displaced = make_worker_info("w-old", "old-fast", 18101, Some(SlotAlias::Fast));
        state.register_worker("local", &w_keep, true);
        state.register_worker("local", &w_displaced, true);

        let gw = build_gateway_router_with_state(state.clone());

        // Save preset that keeps `w-keep`, drops `w-old`, and adds two new specs in parallel.
        let save_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/presets")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "id": "coding-stack",
                            "name": "Coding Stack",
                            "description": "Coder + Vision + Planner",
                            "slots": [
                                PresetSlotSpec {
                                    slot: SlotAlias::Coder,
                                    node_id: "local".into(),
                                    gpu_index: 0,
                                    gpu_indices: Vec::new(),
                                    provider: ProviderKind::InvramNative,
                                    model_path: "/models/coder-35b.g8d".into(),
                                    model_name: "coder-35b".into(),
                                    engram: EngramSelection::None,
                                    max_seq_len: 32768,
                                    mtp: true,
                                    no_think: false,
                                },
                                PresetSlotSpec {
                                    slot: SlotAlias::Vision,
                                    node_id: "local".into(),
                                    gpu_index: 0,
                                    gpu_indices: Vec::new(),
                                    provider: ProviderKind::InvramNative,
                                    model_path: "/models/vision-8b.g8d".into(),
                                    model_name: "vision-8b".into(),
                                    engram: EngramSelection::None,
                                    max_seq_len: 32768,
                                    mtp: false,
                                    no_think: true,
                                },
                                PresetSlotSpec {
                                    slot: SlotAlias::Planner,
                                    node_id: "local".into(),
                                    gpu_index: 0,
                                    gpu_indices: Vec::new(),
                                    provider: ProviderKind::InvramNative,
                                    model_path: "/models/planner-35b.g8d".into(),
                                    model_name: "planner-35b".into(),
                                    engram: EngramSelection::None,
                                    max_seq_len: 65536,
                                    mtp: true,
                                    no_think: false,
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(save_resp.status(), StatusCode::OK);
        let saved: WorkstationPreset = serde_json::from_slice(
            &save_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("preset");
        assert_eq!(saved.id, "coding-stack");

        // Preview minimal diff.
        let diff_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/presets/coding-stack/diff")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(diff_resp.status(), StatusCode::OK);
        let diff: PresetDiff = serde_json::from_slice(
            &diff_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("diff");
        assert_eq!(diff.keep_warm, vec!["w-keep"]);
        assert_eq!(diff.unload_workers, vec!["w-old"]);
        assert_eq!(diff.deploy_specs.len(), 2);

        // Activate preset -> `w-keep` untouched, `w-old` unloaded, 2 new deployed in parallel.
        let act_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/presets/coding-stack/activate")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(act_resp.status(), StatusCode::OK);
        let act_json: Value = serde_json::from_slice(
            &act_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("act json");
        assert_eq!(act_json["kept_warm"], json!(["w-keep"]));
        assert_eq!(act_json["unloaded"], json!(["w-old"]));
        assert_eq!(act_json["deployed"].as_array().map(Vec::len), Some(2));
        assert!(act_json["errors"].as_array().is_some_and(Vec::is_empty));
        assert_eq!(*unloaded_ids.lock(), vec!["w-old".to_string()]);
        assert_eq!(deployed_count.load(Ordering::Acquire), 2);

        // Delete preset.
        let del_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/presets/coding-stack")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(del_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn phase2_nodes_ssh_injection_rejection_logs_and_terminal_launcher() {
        use switchboard_core::ui_api::{LaunchTerminalResponse, NodeFleetEntry, NodeLogsResponse};

        let gw = build_gateway_router(test_config("http://127.0.0.1:1".into(), 5));

        // 1. Reject SSH option injection with 400 Bad Request.
        let bad_ssh = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nodes")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "name": "Evil SSH",
                            "transport": "ssh_tunnel",
                            "ssh_tunnel": {
                                "user": null,
                                "host": "-oProxyCommand=id",
                                "ssh_port": 22,
                                "local_port": 19222,
                                "remote_port": 8089
                            }
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(bad_ssh.status(), StatusCode::BAD_REQUEST);

        // 2. Reject reserved SSH local ports (8088, 8089, 18100).
        for reserved in [8088u16, 8089, 18100] {
            let bad_port = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/nodes")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "name": "Bad Port",
                                "transport": "ssh_tunnel",
                                "ssh_tunnel": {
                                    "user": "ops",
                                    "host": "gpu-box.lan",
                                    "ssh_port": 22,
                                    "local_port": reserved,
                                    "remote_port": 8089
                                }
                            })
                            .to_string(),
                        ))
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(bad_port.status(), StatusCode::BAD_REQUEST);
        }

        // 3. Add a LAN node, inspect logs, delete it, and reject deleting `local`.
        let added = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nodes")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "name": "Lab Rig",
                            "transport": "lan",
                            "endpoint_url": "http://127.0.0.1:1/",
                            "bearer_token": "tok-123"
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(added.status(), StatusCode::OK);
        let node: NodeFleetEntry = serde_json::from_slice(
            &added.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("node");
        assert_eq!(node.descriptor.agent_base_url, "http://127.0.0.1:1");
        assert!(node.descriptor.has_bearer_token);

        let logs_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/nodes/{}/logs", node.descriptor.node_id))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(logs_resp.status(), StatusCode::OK);
        let logs: NodeLogsResponse = serde_json::from_slice(
            &logs_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("logs");
        assert!(!logs.lines.is_empty());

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
            .expect("resp");
        assert_eq!(del_local.status(), StatusCode::BAD_REQUEST);

        let del_remote = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri(format!("/api/nodes/{}", node.descriptor.node_id))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(del_remote.status(), StatusCode::OK);

        // 4. Terminal launcher rejects non-allow-listed binary with 400 and returns exact env vars.
        let bad_term = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/launch-terminal")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"preferred_terminal": "sh -c whoami"}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(bad_term.status(), StatusCode::BAD_REQUEST);

        let ok_term = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/launch-terminal")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"slot": "coder"}).to_string()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(ok_term.status(), StatusCode::OK);
        let term_body: LaunchTerminalResponse = serde_json::from_slice(
            &ok_term.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("term");
        assert_eq!(
            term_body.exported_env.get("OPENAI_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:8088/v1")
        );
        assert_eq!(
            term_body.exported_env.get("ANTHROPIC_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:8088")
        );
        assert_eq!(
            term_body.exported_env.get("OPENAI_API_KEY").map(String::as_str),
            Some("invram-local")
        );
        assert_eq!(
            term_body.exported_env.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("invram-local")
        );
        assert_eq!(
            term_body.exported_env.get("SWITCHBOARD_SLOT").map(String::as_str),
            Some("coder")
        );
    }

    static UPDATE_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn phase2_check_updates_mock_online_and_offline_fallback() {
        use switchboard_core::ui_api::UpdateCheckResponse;

        let _env_guard = UPDATE_ENV_LOCK.lock().await;

        let mock_release_router = Router::new().route(
            "/latest",
            get(|| async move {
                Json(json!({
                    "tag_name": "v9.9.9",
                    "html_url": "https://invram.ai/releases/v9.9.9",
                    "assets": [{
                        "name": "switchboard-linux-x86_64",
                        "browser_download_url": "https://github.com/invram-labs/invram-switchboard/releases/download/v9.9.9/switchboard-linux-x86_64",
                        "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    }]
                }))
            }),
        );
        let (rel_port, _hr) = spawn_axum(mock_release_router).await;

        let gw = build_gateway_router(test_config("http://127.0.0.1:1".into(), 5));

        // 1. Online check against local mock SWITCHBOARD_UPDATE_URL.
        std::env::set_var(
            "SWITCHBOARD_UPDATE_URL",
            format!("http://127.0.0.1:{rel_port}/latest"),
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
            .expect("resp");
        assert_eq!(online_resp.status(), StatusCode::OK);
        let online: UpdateCheckResponse = serde_json::from_slice(
            &online_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("update json");
        assert!(online.checked_online);
        assert_eq!(online.latest_version.as_deref(), Some("9.9.9"));
        assert_eq!(online.update_available, cfg!(all(target_os = "linux", target_arch = "x86_64")));
        assert_eq!(online.local_binary_sha256.len(), 64);
        assert_eq!(online.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
        assert!(online.agent_verify_prompt.contains(&online.local_binary_sha256));
        assert!(online.sha256_sums.contains_key("switchboard-linux-x86_64"));

        // 2. Offline fallback against unreachable loopback port returns 200 OK with checked_online=false.
        std::env::set_var("SWITCHBOARD_UPDATE_URL", "http://127.0.0.1:1/unreachable");
        let offline_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/check-updates")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        std::env::remove_var("SWITCHBOARD_UPDATE_URL");
        assert_eq!(offline_resp.status(), StatusCode::OK);
        let offline: UpdateCheckResponse = serde_json::from_slice(
            &offline_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("offline json");
        assert!(!offline.checked_online);
        assert!(!offline.update_available);
        assert_eq!(offline.local_binary_sha256.len(), 64);
        assert_eq!(offline.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
    }

    #[tokio::test]
    async fn phase2d_profiles_sticky_persistence_pause_resume_kv_prewarm_and_hotswap() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::presets::{
            ProfileActivateResponse, ProfilePauseResponse, ProfilesStateResponse,
        };
        use switchboard_core::routing::PresetSlotSpec;

        // Track every /v1/chat/completions payload hitting the mock worker so we
        // can prove exact silent `max_tokens: 1, stream: false` KV pre-warm requests!
        let captured_requests = Arc::new(parking_lot::Mutex::new(Vec::<Value>::new()));
        let reqs_ref = Arc::clone(&captured_requests);

        let worker_router = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&reqs_ref);
                async move {
                    cap.lock().push(body.clone());
                    let model = body["model"].as_str().unwrap_or("unknown").to_string();
                    Json(json!({
                        "id": "chatcmpl-2d",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": format!("ok:{model}")},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 2, "total_tokens": 18}
                    }))
                }
            }),
        );
        let (worker_port, _hw) = spawn_axum(worker_router).await;

        let deploy_seq = Arc::new(AtomicUsize::new(0));
        let unloaded_ids = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
        let d_seq = Arc::clone(&deploy_seq);
        let u_ref = Arc::clone(&unloaded_ids);

        let agent_router = Router::new()
            .route(
                "/agent/unload",
                post(move |Json(req): Json<switchboard_core::agent_api::UnloadRequest>| {
                    let u = Arc::clone(&u_ref);
                    async move {
                        u.lock().push(req.worker_id.clone());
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
                post(move |Json(req): Json<switchboard_core::agent_api::DeployRequest>| {
                    let seq = Arc::clone(&d_seq);
                    async move {
                        let id = seq.fetch_add(1, Ordering::AcqRel) + 1;
                        let mut w = make_worker_info(
                            &format!("w-prof-{id}"),
                            &req.model_name,
                            worker_port,
                            req.slot,
                        );
                        w.model_path = req.model_path;
                        w.max_seq_len = req.max_seq_len;
                        w.mtp_enabled = req.mtp;
                        w.thinking_enabled = !req.no_think;
                        Json(DeployResponse { worker: w })
                    }
                }),
            );
        let (agent_port, _ha) = spawn_axum(agent_router).await;

        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-phase2d-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let persist_path = tmp_dir.join("profiles_state.json");

        let state = GatewayState::new_with_profiles_path(
            test_config(format!("http://127.0.0.1:{agent_port}"), 5),
            Some(persist_path.clone()),
        );
        let w_coding = make_worker_info("w-coding-1", "coder-35b", worker_port, Some(SlotAlias::Coder));
        state.register_worker("local", &w_coding, true);

        let gw = build_gateway_router_with_state(state.clone());

        // 1. Default state: checkpoint_context_enabled = true, resume while unpaused returns 409.
        let init_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/profiles")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(init_resp.status(), StatusCode::OK);
        let init_state: ProfilesStateResponse = serde_json::from_slice(
            &init_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("profiles");
        assert!(init_state.checkpoint_context_enabled);
        assert!(!init_state.is_paused);

        let resume_409 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/resume")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resume_409.status(), StatusCode::CONFLICT);

        // 2. Save live Coding profile + send a Coding conversation on `coder` slot.
        let save_coding = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "id": "prof-coding",
                            "name": "Coding",
                            "description": "Daily Rust Coding",
                            "capture_live": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(save_coding.status(), StatusCode::OK);

        let chat_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "messages": [
                                {"role": "system", "content": "You are a Rust systems architect."},
                                {"role": "user", "content": "Refactor the async lock in state.rs"}
                            ]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(chat_resp.status(), StatusCode::OK);

        // 3. Pause & Free GPUs -> unloads all workers, checkpoints context & chat messages!
        let pause_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/pause")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "chat_messages": [
                                {"role": "user", "content": "Refactor the async lock in state.rs", "model": "coder"},
                                {"role": "assistant", "content": "ok:coder-35b", "model": "coder"}
                            ]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(pause_resp.status(), StatusCode::OK);
        let paused: ProfilePauseResponse = serde_json::from_slice(
            &pause_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("pause json");
        assert_eq!(paused.paused_profile_name, "Coding");
        assert_eq!(paused.unloaded_workers, vec!["w-coding-1".to_string()]);
        assert!(paused.checkpoint_saved);
        assert!(paused.checkpointed_slots.contains(&"coder".to_string()));
        assert!(paused.state.is_paused);
        assert!(paused.state.paused_has_checkpoint);
        assert!(state.has_no_workers());

        // 4. Resume -> re-deploys worker, sends silent `max_tokens: 1, stream: false`
        //    KV pre-warm with exact prior messages, and restores Playground chat!
        captured_requests.lock().clear();
        let resume_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/resume")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resume_resp.status(), StatusCode::OK);
        let resumed: ProfileActivateResponse = serde_json::from_slice(
            &resume_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("resume json");
        assert_eq!(resumed.profile_name, "Coding");
        assert_eq!(resumed.deployed.len(), 1);
        assert!(resumed.checkpoint_restored);
        assert_eq!(resumed.prewarmed_slots, vec!["coder".to_string()]);
        assert_eq!(resumed.restored_chat_messages.len(), 2);
        assert!(!resumed.state.is_paused);

        {
            let prewarms = captured_requests.lock();
            assert_eq!(prewarms.len(), 1, "expected 1 silent KV pre-warm request");
            assert_eq!(prewarms[0]["max_tokens"], 1);
            assert_eq!(prewarms[0]["stream"], false);
            assert_eq!(
                prewarms[0]["messages"][1]["content"],
                "Refactor the async lock in state.rs"
            );
        }

        // 5. Save Profile B ("Video Editing") & Profile C ("Free GPU (0 Models)").
        let save_video = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "id": "prof-video",
                            "name": "Video Editing",
                            "description": "Vision + Fast stack",
                            "slots": [
                                PresetSlotSpec {
                                    slot: SlotAlias::Vision,
                                    node_id: "local".into(),
                                    gpu_index: 0,
                                    gpu_indices: Vec::new(),
                                    provider: ProviderKind::InvramNative,
                                    model_path: "/models/vision-8b.g8d".into(),
                                    model_name: "vision-8b".into(),
                                    engram: EngramSelection::None,
                                    max_seq_len: 32768,
                                    mtp: true,
                                    no_think: false,
                                }
                            ]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(save_video.status(), StatusCode::OK);

        let save_free = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "id": "prof-free-gpu",
                            "name": "Video Gen — Free GPU",
                            "description": "Zero models loaded",
                            "empty_free_gpu": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(save_free.status(), StatusCode::OK);
        let after_free_save: ProfilesStateResponse = serde_json::from_slice(
            &save_free.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("free save");
        let free_summary = after_free_save
            .profiles
            .iter()
            .find(|p| p.preset.id == "prof-free-gpu")
            .expect("free profile");
        assert!(free_summary.is_free_gpu_profile);
        assert!(free_summary.preset.slots.is_empty());

        // 6. Hot-swap Coding -> Video Editing (autosaves Coding context & chat),
        //    then hot-swap Video Editing -> Coding (KV pre-warms Coding & restores chat!).
        let to_video = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/prof-video/activate")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "chat_messages": [
                                {"role": "user", "content": "Coding turn 2", "model": "coder"}
                            ]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(to_video.status(), StatusCode::OK);
        let to_video_body: ProfileActivateResponse = serde_json::from_slice(
            &to_video.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("to video");
        assert_eq!(to_video_body.profile_id, "prof-video");
        assert_eq!(to_video_body.deployed.len(), 1);
        assert_eq!(to_video_body.deployed[0].model_name, "vision-8b");

        captured_requests.lock().clear();
        let back_to_coding = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/prof-coding/activate")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(back_to_coding.status(), StatusCode::OK);
        let back_body: ProfileActivateResponse = serde_json::from_slice(
            &back_to_coding
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes(),
        )
        .expect("back coding");
        assert!(back_body.checkpoint_restored);
        assert_eq!(back_body.prewarmed_slots, vec!["coder".to_string()]);
        assert_eq!(back_body.restored_chat_messages.len(), 1);
        assert_eq!(back_body.restored_chat_messages[0].content, "Coding turn 2");
        assert_eq!(captured_requests.lock().len(), 1);
        assert_eq!(captured_requests.lock()[0]["max_tokens"], 1);

        // 7. Activate 0-worker Free GPU profile -> unloads all running workers!
        let act_free = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/prof-free-gpu/activate")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(act_free.status(), StatusCode::OK);
        assert!(state.has_no_workers());

        // 8. Verify 0600 Unix file permissions and immediate 0-retention wipe on
        //    `checkpoint_context_enabled = false`, surviving across Gateway restart!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&persist_path)
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let disable_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"checkpoint_context_enabled": false}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(disable_resp.status(), StatusCode::OK);
        let disabled: ProfilesStateResponse = serde_json::from_slice(
            &disable_resp
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes(),
        )
        .expect("disabled");
        assert!(!disabled.checkpoint_context_enabled);
        assert!(disabled.profiles.iter().all(|p| !p.has_checkpoint));
        assert!(disabled.profiles.iter().all(|p| p.chat_messages.is_empty()));

        let disk_raw = std::fs::read_to_string(&persist_path).expect("read disk");
        assert!(!disk_raw.contains("Refactor the async lock"));
        assert!(!disk_raw.contains("Coding turn 2"));

        // Reload fresh GatewayState from disk -> sticky `false` & profiles preserved!
        let reloaded = GatewayState::new_with_profiles_path(
            test_config(format!("http://127.0.0.1:{agent_port}"), 5),
            Some(persist_path.clone()),
        );
        let reloaded_state = reloaded.profiles_state();
        assert!(!reloaded_state.checkpoint_context_enabled);
        assert_eq!(reloaded_state.profiles.len(), 3);
        assert!(reloaded_state.profiles.iter().all(|p| !p.has_checkpoint));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn phase2e_ui_mode_persistence_and_validation() {
        use crate::presets::ProfilesStateResponse;

        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-gw-ui-mode-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let persist_path = tmp_dir.join("profiles_state.json");

        let state = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            Some(persist_path.clone()),
        );
        let gw = build_gateway_router_with_state(state);

        // 1. Default ui_mode is "friendly".
        let init_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/profiles")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(init_resp.status(), StatusCode::OK);
        let init: ProfilesStateResponse = serde_json::from_slice(
            &init_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("profiles");
        assert_eq!(init.ui_mode, "friendly");
        assert!(init.checkpoint_context_enabled);

        // 2. Reject invalid ui_mode with 400 Bad Request.
        let bad = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"ui_mode": "invalid"}).to_string()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        // 3. Switch to "dev" without touching checkpoint_context_enabled (backwards-compat partial update).
        let set_dev = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"ui_mode": "dev"}).to_string()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(set_dev.status(), StatusCode::OK);
        let dev_state: ProfilesStateResponse = serde_json::from_slice(
            &set_dev.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("dev state");
        assert_eq!(dev_state.ui_mode, "dev");
        assert!(dev_state.checkpoint_context_enabled);

        // 4. Reload fresh GatewayState from disk -> ui_mode="dev" survives!
        let reloaded = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            Some(persist_path),
        );
        assert_eq!(reloaded.profiles_state().ui_mode, "dev");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn phase2e_reconfigure_pack_replica_and_load_balance() {
        use switchboard_core::agent_api::{
            DeployRequest, GpuTelemetry, PreflightLevel, VramPreflightRequest,
            VramPreflightResponse,
        };

        let hits_a = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let hits_b = Arc::new(std::sync::atomic::AtomicU32::new(0));

        let ha_cnt = Arc::clone(&hits_a);
        let worker_a = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&ha_cnt);
                async move {
                    c.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    Json(json!({
                        "id": "ca",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "coder-35b",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-rep-a"}, "finish_reason": "stop"}]
                    }))
                }
            }),
        );
        let (port_a, _ha) = spawn_axum(worker_a).await;

        let hb_cnt = Arc::clone(&hits_b);
        let worker_b = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&hb_cnt);
                async move {
                    c.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    Json(json!({
                        "id": "cb",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "coder-35b",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-rep-b"}, "finish_reason": "stop"}]
                    }))
                }
            }),
        );
        let (port_b, _hb) = spawn_axum(worker_b).await;

        let force_all_red = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let red_flag = Arc::clone(&force_all_red);

        let agent_router = Router::new()
            .route(
                "/agent/status",
                get(move || async move {
                    Json(AgentStatusResponse {
                        node_id: "local".into(),
                        version: "0.1.0".into(),
                        host: HostTelemetry {
                            os: "linux".into(),
                            arch: "x86_64".into(),
                            hostname: "test".into(),
                            cpu_cores: 8,
                            ram_total_mib: 65536,
                            ram_free_mib: 32768,
                        },
                        gpus: vec![
                            GpuTelemetry {
                                index: 0,
                                name: "GPU 0".into(),
                                total_vram_mib: 12288,
                                used_vram_mib: 11500,
                                free_vram_mib: 788,
                                temperature_c: Some(55),
                                power_watts: Some(120.0),
                                util_pct: Some(50),
                                is_unified_memory: false,
                            },
                            GpuTelemetry {
                                index: 1,
                                name: "GPU 1".into(),
                                total_vram_mib: 24576,
                                used_vram_mib: 1024,
                                free_vram_mib: 23552,
                                temperature_c: Some(40),
                                power_watts: Some(30.0),
                                util_pct: Some(5),
                                is_unified_memory: false,
                            },
                        ],
                        workers: vec![make_worker_info(
                            "w-a",
                            "coder-35b",
                            port_a,
                            Some(SlotAlias::Coder),
                        )],
                        uptime_secs: 5,
                    })
                }),
            )
            .route(
                "/agent/reconfigure",
                post(move |Json(body): Json<Value>| async move {
                    let wid = body["worker_id"].as_str().unwrap_or("w-a").to_string();
                    let mut w = make_worker_info(&wid, "coder-35b", port_a, Some(SlotAlias::Coder));
                    if let Some(mtp) = body["mtp"].as_bool() {
                        w.mtp_enabled = mtp;
                    }
                    if let Some(msl) = body["max_seq_len"].as_u64() {
                        w.max_seq_len = msl as u32;
                        w.capabilities.max_seq_len = msl as u32;
                    }
                    Json(DeployResponse { worker: w })
                }),
            )
            .route(
                "/agent/preflight",
                post(move |Json(req): Json<VramPreflightRequest>| {
                    let all_red = Arc::clone(&red_flag);
                    async move {
                        if all_red.load(std::sync::atomic::Ordering::Acquire) || req.gpu_index == 0
                        {
                            Json(VramPreflightResponse {
                                level: PreflightLevel::Red,
                                gpu_index: req.gpu_index,
                                gpu_indices: req.gpu_indices,
                                gpu_total_mib: 12288,
                                currently_used_mib: 11500,
                                estimated_weights_mib: 4096,
                                estimated_kv_mib: 256,
                                engram_gpu_vram_mib: 0,
                                projected_total_mib: 15852,
                                projected_free_mib: -3564,
                                conflicting_worker_ids: vec!["w-a".into()],
                                message: "Red on GPU".into(),
                            })
                        } else {
                            Json(VramPreflightResponse {
                                level: PreflightLevel::Green,
                                gpu_index: req.gpu_index,
                                gpu_indices: req.gpu_indices,
                                gpu_total_mib: 24576,
                                currently_used_mib: 1024,
                                estimated_weights_mib: 4096,
                                estimated_kv_mib: 256,
                                engram_gpu_vram_mib: 0,
                                projected_total_mib: 5376,
                                projected_free_mib: 19200,
                                conflicting_worker_ids: vec![],
                                message: "Green on GPU 1".into(),
                            })
                        }
                    }
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<DeployRequest>| async move {
                    assert!(req.allow_multi_model);
                    let mut w = make_worker_info("w-b", &req.model_name, port_b, req.slot);
                    w.gpu_index = req.gpu_index;
                    w.max_seq_len = req.max_seq_len;
                    w.capabilities.max_seq_len = req.max_seq_len;
                    w.mtp_enabled = req.mtp;
                    Json(DeployResponse { worker: w })
                }),
            );

        let (agent_port, _h_agent) = spawn_axum(agent_router).await;
        let state = GatewayState::new(test_config(format!("http://127.0.0.1:{agent_port}"), 5));
        state.register_worker(
            "local",
            &make_worker_info("w-a", "coder-35b", port_a, Some(SlotAlias::Coder)),
            true,
        );
        let mut ext_worker = make_worker_info("w-ollama", "llama3", port_a, Some(SlotAlias::Fast));
        ext_worker.provider = ProviderKind::Ollama;
        state.register_worker("local", &ext_worker, true);

        let gw = build_gateway_router_with_state(state.clone());

        // 1. Reconfigure MTP & 1M KV on w-a.
        let reconf = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-a/reconfigure")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"mtp": false, "max_seq_len": 1_048_576}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(reconf.status(), StatusCode::OK);
        let reconf_body: DeployResponse = serde_json::from_slice(
            &reconf.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("reconf");
        assert!(!reconf_body.worker.mtp_enabled);
        assert_eq!(reconf_body.worker.max_seq_len, 1_048_576);

        // 2. Pack-replica rejects unknown (404) & external provider (400).
        let nf = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-nope/pack-replica")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(nf.status(), StatusCode::NOT_FOUND);

        let ext_rej = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-ollama/pack-replica")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(ext_rej.status(), StatusCode::BAD_REQUEST);

        // 3. Pack-replica with empty body sees GPU 0 Red -> falls back to GPU 1 Green!
        let packed = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-a/pack-replica")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(packed.status(), StatusCode::OK);
        let packed_body: DeployResponse = serde_json::from_slice(
            &packed.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("packed");
        assert_eq!(packed_body.worker.worker_id, "w-b");
        assert_eq!(packed_body.worker.gpu_index, 1);

        // Existing healthy SlotBinding for `coder` remains bound to w-a while w-b shares slot & model_name!
        let routing = state.routing_state();
        let coder_binding = routing
            .slots
            .iter()
            .find(|s| s.slot == SlotAlias::Coder)
            .expect("coder binding");
        assert_eq!(coder_binding.worker_id, "w-a");

        // Two requests to `coder` round-robin across BOTH replicas w-a and w-b!
        for _ in 0..2 {
            let chat = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "model": "coder",
                                "messages": [{"role": "user", "content": "hi"}]
                            })
                            .to_string(),
                        ))
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(chat.status(), StatusCode::OK);
        }
        assert_eq!(hits_a.load(std::sync::atomic::Ordering::Acquire), 1);
        assert_eq!(hits_b.load(std::sync::atomic::Ordering::Acquire), 1);

        // 4. When all GPUs are Red, pack-replica returns 422 UnprocessableEntity.
        force_all_red.store(true, std::sync::atomic::Ordering::Release);
        let red_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-a/pack-replica")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(red_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn phase2e_park_wake_kv_prewarm_and_direct_model_autowake() {
        use crate::api_handlers::{
            ParkWorkerResponse, ParkedWorkersResponse, RemoveParkedWorkerResponse,
        };
        use switchboard_core::agent_api::DeployRequest;

        let captured_chat = Arc::new(parking_lot::Mutex::new(Vec::<Value>::new()));
        let cap_clone = Arc::clone(&captured_chat);
        let worker_router = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    cap.lock().push(body.clone());
                    Json(json!({
                        "id": "cwake",
                        "object": "chat.completion",
                        "created": 1,
                        "model": body["model"],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "awake!"}, "finish_reason": "stop"}]
                    }))
                }
            }),
        );
        let (worker_port, _hw) = spawn_axum(worker_router).await;

        let wake_seq = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let wseq = Arc::clone(&wake_seq);
        let agent_router = Router::new()
            .route(
                "/agent/unload",
                post(|Json(req): Json<switchboard_core::agent_api::UnloadRequest>| async move {
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(4352),
                    })
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<DeployRequest>| {
                    let seq = wseq.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
                    async move {
                        let w = make_worker_info(
                            &format!("w-woken-{seq}"),
                            &req.model_name,
                            worker_port,
                            req.slot,
                        );
                        Json(DeployResponse { worker: w })
                    }
                }),
            );
        let (agent_port, _ha) = spawn_axum(agent_router).await;

        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-gw-park-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let persist_path = tmp_dir.join("profiles_state.json");

        let state = GatewayState::new_with_profiles_path(
            test_config(format!("http://127.0.0.1:{agent_port}"), 5),
            Some(persist_path.clone()),
        );
        state.register_worker(
            "local",
            &make_worker_info("w-parkme", "qwen-park-35b", worker_port, Some(SlotAlias::Coder)),
            true,
        );
        let gw = build_gateway_router_with_state(state.clone());

        // Capture a live conversation prefix on `coder` first.
        let first_chat = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "messages": [{"role": "user", "content": "Remember this parked prefix"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(first_chat.status(), StatusCode::OK);

        // 1. Park the worker -> unloads GPU VRAM and shows in GET /api/workers/parked.
        let park_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-parkme/park")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(park_resp.status(), StatusCode::OK);
        let parked: ParkWorkerResponse = serde_json::from_slice(
            &park_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("parked");
        assert_eq!(parked.parked.worker_id, "w-parkme");
        assert_eq!(parked.released_vram_mib, Some(4352));
        assert!(state.has_no_workers());

        let list_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/workers/parked")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(list_resp.status(), StatusCode::OK);
        let listed: ParkedWorkersResponse = serde_json::from_slice(
            &list_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("listed");
        assert_eq!(listed.parked_workers.len(), 1);
        assert_eq!(listed.parked_workers[0].model_name, "qwen-park-35b");

        // 2. Manual wake -> deploys worker AND fires silent max_tokens=1 KV pre-warm!
        captured_chat.lock().clear();
        let wake_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-parkme/wake")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(wake_resp.status(), StatusCode::OK);
        let woken: DeployResponse = serde_json::from_slice(
            &wake_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("woken");
        assert_eq!(woken.worker.worker_id, "w-woken-1");
        assert!(state.list_parked_workers().is_empty());
        assert_eq!(captured_chat.lock().len(), 1);
        assert_eq!(captured_chat.lock()[0]["max_tokens"], 1);

        // 3. Park again, then fire TWO CONCURRENT requests targeting direct `model_name`
        //    ("qwen-park-35b") -> proves strictly 1 `/agent/deploy` call (no double-wake race)
        //    while BOTH requests succeed 200 OK!
        let park2 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-woken-1/park")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(park2.status(), StatusCode::OK);
        assert!(state.has_no_workers());

        let deploys_before = wake_seq.load(std::sync::atomic::Ordering::Acquire);
        let mk_direct_req = || {
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen-park-35b",
                        "messages": [{"role": "user", "content": "Wake up by model_name!"}]
                    })
                    .to_string(),
                ))
                .expect("req")
        };
        let (r1, r2) = tokio::join!(
            gw.clone().oneshot(mk_direct_req()),
            gw.clone().oneshot(mk_direct_req())
        );
        assert_eq!(r1.expect("r1").status(), StatusCode::OK);
        assert_eq!(r2.expect("r2").status(), StatusCode::OK);
        assert_eq!(
            wake_seq.load(std::sync::atomic::Ordering::Acquire) - deploys_before,
            1,
            "concurrent requests to a parked worker must trigger strictly one deploy"
        );
        assert!(state.list_parked_workers().is_empty());

        // 4. Park once more and DELETE /api/workers/parked/:worker_id.
        let park3 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/workers/w-woken-2/park")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(park3.status(), StatusCode::OK);

        let del_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/workers/parked/w-woken-2")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(del_resp.status(), StatusCode::OK);
        let removed: RemoveParkedWorkerResponse = serde_json::from_slice(
            &del_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("removed");
        assert!(removed.removed);
        assert!(state.list_parked_workers().is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn phase2e_runtime_status_manifest_and_updates_apply_security_gates() {
        use crate::updates::{
            compute_file_sha256, ApplyUpdateResponse, PreInstallManifestResponse,
            RuntimeStatusResponse,
        };
        use sha2::{Digest, Sha256};

        let _env_guard = UPDATE_ENV_LOCK.lock().await;

        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-gw-updates-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let install_dir = tmp_dir.join("bin");
        std::fs::create_dir_all(&install_dir).expect("mkdir");

        // Create a dummy existing runtime file so GET /api/runtime/status fills sha256.
        let existing_bin = install_dir.join("existing-invram-run");
        std::fs::write(&existing_bin, b"existing-runtime-bytes").expect("write existing");
        let existing_sha = compute_file_sha256(&existing_bin).expect("hash existing");

        let payload_bytes = b"#!/bin/sh\necho invram-run-v0.3.1\n";
        let payload_sha = hex::encode(Sha256::digest(payload_bytes));
        let wrong_sha = "f".repeat(64);

        let registered_bin = Arc::new(parking_lot::Mutex::new(None::<String>));
        let reg_clone = Arc::clone(&registered_bin);
        let existing_path_str = existing_bin.to_string_lossy().to_string();

        let mock_agent = Router::new().route(
            "/agent/runtime",
            get(move || {
                let p = existing_path_str.clone();
                async move {
                    Json(json!({
                        "installed": true,
                        "binary_path": p,
                        "version": "0.3.0",
                        "sha256": null
                    }))
                }
            })
            .post(move |Json(body): Json<Value>| {
                let reg = Arc::clone(&reg_clone);
                async move {
                    let bp = body["binary_path"].as_str().unwrap_or("").to_string();
                    *reg.lock() = Some(bp.clone());
                    Json(json!({
                        "installed": true,
                        "binary_path": bp,
                        "version": "0.3.1",
                        "sha256": null
                    }))
                }
            }),
        );
        let (agent_port, _h_agent) = spawn_axum(mock_agent).await;

        let sha_for_rel = payload_sha.clone();
        let mock_downloads = Router::new()
            .route(
                "/switchboard-latest",
                get(move || async move {
                    Json(json!({
                        "tag_name": "v0.9.0",
                        "html_url": "https://github.com/invram-labs/invram-switchboard/releases/tag/v0.9.0",
                        "assets": [{
                            "name": "switchboard-linux-x86_64",
                            "browser_download_url": "https://github.com/invram-labs/invram-switchboard/releases/download/v0.9.0/switchboard-linux-x86_64",
                            "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                        }]
                    }))
                }),
            )
            .route(
                "/runtime-latest",
                get(move || {
                    let sha = sha_for_rel.clone();
                    async move {
                        Json(json!({
                            "tag_name": "v0.3.1",
                            "html_url": "https://github.com/invram-labs/invram-run/releases/tag/v0.3.1",
                            "assets": [{
                                "name": format!("invram-run-{}", crate::updates::current_platform_target()),
                                "browser_download_url": format!("https://github.com/invram-labs/invram-run/releases/download/v0.3.1/invram-run-{}",crate::updates::current_platform_target()),
                                "digest": format!("sha256:{sha}")
                            }]
                        }))
                    }
                }),
            )
            .route(
                "/invram-run-bin",
                get(move || async move { (StatusCode::OK, Bytes::from_static(payload_bytes)) }),
            );
        let (dl_port, _h_dl) = spawn_axum(mock_downloads).await;

        std::env::set_var(
            "SWITCHBOARD_UPDATE_URL",
            format!("http://127.0.0.1:{dl_port}/switchboard-latest"),
        );
        std::env::set_var(
            "SWITCHBOARD_RUNTIME_UPDATE_URL",
            format!("http://127.0.0.1:{dl_port}/runtime-latest"),
        );
        std::env::set_var("SWITCHBOARD_RUNTIME_INSTALL_DIR", &install_dir);
        std::env::remove_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST");

        let gw = build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        // 1. GET /api/runtime/status fills sha256 locally.
        let rt_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/runtime/status")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(rt_resp.status(), StatusCode::OK);
        let rt_status: RuntimeStatusResponse = serde_json::from_slice(
            &rt_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("rt status");
        assert!(rt_status.installed);
        assert_eq!(rt_status.sha256.as_deref(), Some(existing_sha.as_str()));

        // 2. POST /api/updates/manifest builds manifest with candidates + command_preview.
        let man_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/manifest")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(man_resp.status(), StatusCode::OK);
        let manifest: PreInstallManifestResponse = serde_json::from_slice(
            &man_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("manifest");
        assert_eq!(manifest.candidates.len(), 2);
        assert!(manifest.candidates.iter().any(|c| c.target == "invram_run"
            && c.expected_sha256.as_deref() == Some(payload_sha.as_str())
            && !c.command_preview.is_empty()));
        assert!(manifest.agent_verify_prompt.contains(&payload_sha));

        // 3. POST /api/updates/apply security gates:
        //    3a. user_approved = false -> 400
        let r_unapproved = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": "https://github.com/invram-labs/invram-run/releases/download/v0.3.1/invram-run",
                            "asset_name": "invram-run",
                            "expected_sha256": payload_sha,
                            "user_approved": false
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_unapproved.status(), StatusCode::BAD_REQUEST);

        //    3b. bad sha256 -> 400
        let r_bad_sha = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": "https://github.com/invram-labs/invram-run/releases/download/v0.3.1/invram-run",
                            "asset_name": "invram-run",
                            "expected_sha256": "not-hex",
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_bad_sha.status(), StatusCode::BAD_REQUEST);

        //    3c. path traversal asset_name -> 400
        let r_bad_name = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": "https://github.com/invram-labs/invram-run/releases/download/v0.3.1/invram-run",
                            "asset_name": "../escape-bin",
                            "expected_sha256": payload_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_bad_name.status(), StatusCode::BAD_REQUEST);

        //    3d. untrusted host, dot-segment/%2e org escape, userinfo `@` SSRF,
        //        and loopback without env override -> 403 Forbidden
        for bad_url in [
            "https://evil.example.com/invram-run".to_string(),
            "https://github.com/invram-labs/../evil/repo/bin".to_string(),
            "https://github.com/invram-labs/%2e%2e/evil/repo/bin".to_string(),
            "https://github.com@evil.com/invram-labs/bin".to_string(),
            "https://github.com:8443/invram-labs/invram-run/bin".to_string(),
            format!("http://127.0.0.1:{dl_port}/invram-run-bin"),
        ] {
            let r_forbid = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/updates/apply")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "target": "invram_run",
                                "download_url": bad_url,
                                "asset_name": "invram-run",
                                "expected_sha256": payload_sha,
                                "user_approved": true
                            })
                            .to_string(),
                        ))
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(
                r_forbid.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for {bad_url}"
            );
        }

        //    3e. loopback with SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST=1 still rejects
        //        userinfo `@` SSRF (`http://127.0.0.1:@evil.com/bin` -> 403) and
        //        rejects wrong SHA -> 422 + unlinked tmp!
        std::env::set_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", "1");
        let r_userinfo_ssrf = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": "http://127.0.0.1:@evil.com/bin",
                            "asset_name": "invram-run",
                            "expected_sha256": payload_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_userinfo_ssrf.status(), StatusCode::FORBIDDEN);
        let r_mismatch = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": format!("http://127.0.0.1:{dl_port}/invram-run-bin"),
                            "asset_name": "invram-run",
                            "expected_sha256": wrong_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(!install_dir.join("invram-run").exists());
        let leftover_tmps: Vec<_> = std::fs::read_dir(&install_dir)
            .expect("readdir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty(), "temp file must be unlinked on mismatch");

        //    3f. matching SHA-256 -> 200 OK, installed with 0755, hot_registered = true!
        let r_ok = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": format!("http://127.0.0.1:{dl_port}/invram-run-bin"),
                            "asset_name": "invram-run",
                            "expected_sha256": payload_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(r_ok.status(), StatusCode::OK);
        let applied: ApplyUpdateResponse = serde_json::from_slice(
            &r_ok.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("applied");
        assert_eq!(applied.target, "invram_run");
        assert_eq!(applied.verified_sha256, payload_sha);
        assert!(applied.hot_registered);
        assert_eq!(
            registered_bin.lock().as_deref(),
            Some(applied.installed_path.as_str())
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&applied.installed_path)
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o755);
        }

        std::env::remove_var("SWITCHBOARD_UPDATE_URL");
        std::env::remove_var("SWITCHBOARD_RUNTIME_UPDATE_URL");
        std::env::remove_var("SWITCHBOARD_RUNTIME_INSTALL_DIR");
        std::env::remove_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn phase2f_subpath_worker_base_url_routes_openai_and_anthropic() {
        use crate::state::normalize_worker_http_url;

        // 1. Sub-path preservation & trailing `/v1` normalization.
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:10100/inference/v1/").as_deref(),
            Some("http://127.0.0.1:10100/inference")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:10100/inference/V1").as_deref(),
            Some("http://127.0.0.1:10100/inference")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:10100/inference").as_deref(),
            Some("http://127.0.0.1:10100/inference")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:1234/v1/").as_deref(),
            Some("http://127.0.0.1:1234")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:1234/myv1").as_deref(),
            Some("http://127.0.0.1:1234/myv1")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:8000/éé").as_deref(),
            Some("http://127.0.0.1:8000/éé")
        );
        assert_eq!(
            normalize_worker_http_url("http://127.0.0.1:8000/éé/v1/").as_deref(),
            Some("http://127.0.0.1:8000/éé")
        );
        assert_eq!(normalize_worker_http_url("/models/local.g8d"), None);

        // 2. Live mock engine mounted under `/inference/v1/chat/completions` (Magnitude layout).
        let subpath_hits = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let hits_clone = Arc::clone(&subpath_hits);
        let mock_magnitude = Router::new().route(
            "/inference/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let c = Arc::clone(&hits_clone);
                async move {
                    c.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    Json(json!({
                        "id": "mag-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": body["model"],
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "magnitude subpath ok" },
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
                    }))
                }
            }),
        );
        let (mag_port, _h_mag) = spawn_axum(mock_magnitude).await;

        let state = GatewayState::new(test_config("http://127.0.0.1:1".into(), 5));
        let mut w = make_worker_info("w-mag", "magnitude-model", mag_port, Some(SlotAlias::Default));
        w.provider = ProviderKind::Vllm;
        w.model_path = format!("http://127.0.0.1:{mag_port}/inference");
        state.register_worker("local", &w, true);

        let gw = build_gateway_router_with_state(state);

        // OpenAI /v1/chat/completions -> /inference/v1/chat/completions
        let oa_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "hello magnitude"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(oa_resp.status(), StatusCode::OK);
        let oa_json: Value = serde_json::from_slice(
            &oa_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("oa json");
        assert_eq!(
            oa_json["choices"][0]["message"]["content"],
            "magnitude subpath ok"
        );

        // Anthropic /v1/messages -> translated to /inference/v1/chat/completions
        let anth_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "hello from claude"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(anth_resp.status(), StatusCode::OK);
        let anth_msg: AnthropicMessagesResponse = serde_json::from_slice(
            &anth_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("anth json");
        assert_eq!(anth_msg.stop_reason, Some(AnthropicStopReason::EndTurn));
        assert_eq!(subpath_hits.load(std::sync::atomic::Ordering::Acquire), 2);
    }

    #[tokio::test]
    async fn phase2f_scoped_inference_cors_and_api_origin_csrf_guard() {
        let worker_router = Router::new().route(
            "/v1/chat/completions",
            post(|| async move {
                Json(json!({
                    "id": "cors-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "cors-model",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "cors ok" },
                        "finish_reason": "stop"
                    }]
                }))
            }),
        );
        let (worker_port, _hw) = spawn_axum(worker_router).await;

        let state = GatewayState::new(test_config("http://127.0.0.1:1".into(), 5));
        state.register_worker(
            "local",
            &make_worker_info("w-cors", "cors-model", worker_port, Some(SlotAlias::Default)),
            true,
        );
        let gw = build_gateway_router_with_state(state);

        // 1. OPTIONS preflight on /v1/chat/completions and /v1/messages -> 204 + wildcard CORS.
        for path in ["/v1/chat/completions", "/v1/messages", "/health"] {
            let opt = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::OPTIONS)
                        .uri(path)
                        .header(header::ORIGIN, "https://openwebui.local")
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(opt.status(), StatusCode::NO_CONTENT, "OPTIONS {path}");
            assert_eq!(
                opt.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .and_then(|v| v.to_str().ok()),
                Some("*"),
                "CORS origin on OPTIONS {path}"
            );
            assert!(opt
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|h| h.contains("Anthropic-Dangerous-Direct-Browser-Access")));
            assert_eq!(
                opt.headers()
                    .get("access-control-max-age")
                    .and_then(|v| v.to_str().ok()),
                Some("86400")
            );
        }

        // 2. POST /v1/chat/completions returns Access-Control-Allow-Origin: *.
        let chat = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::ORIGIN, "https://openwebui.local")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(chat.status(), StatusCode::OK);
        assert_eq!(
            chat.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );

        // 3. /ui and /api/profiles emit NO Access-Control-Allow-Origin header.
        for path in ["/ui", "/api/profiles"] {
            let resp = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .header(header::ORIGIN, "https://evil.example")
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(resp.status(), StatusCode::OK, "GET {path}");
            assert!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .is_none(),
                "must NOT emit Access-Control-Allow-Origin on {path}"
            );
        }

        // 4. Mutating /api/profiles & /api/launch-terminal allow loopback
        //    origins (never emitting ACAO: *), and allow no-Origin requests.
        //    (Non-loopback Host/Origin is rejected when bound to loopback.)
        for (origin, host) in [
            (None, None),
            (Some("http://127.0.0.1:8088"), Some("127.0.0.1:8088")),
            (Some("http://127.0.0.1:54321"), Some("127.0.0.1:8088")),
            (Some("http://localhost:3000"), Some("127.0.0.1:8088")),
            (Some("http://[::1]:8088"), Some("127.0.0.1:8088")),
        ] {
            let mut b1 = Request::builder()
                .method(Method::POST)
                .uri("/api/profiles/settings")
                .header(header::CONTENT_TYPE, "application/json");
            let mut b2 = Request::builder()
                .method(Method::POST)
                .uri("/api/launch-terminal")
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(o) = origin {
                b1 = b1.header(header::ORIGIN, o);
                b2 = b2.header(header::ORIGIN, o);
            }
            if let Some(h) = host {
                b1 = b1.header(header::HOST, h);
                b2 = b2.header(header::HOST, h);
            }
            let r1 = gw
                .clone()
                .oneshot(b1.body(Body::from(json!({"ui_mode": "friendly"}).to_string())).expect("r"))
                .await
                .expect("resp");
            assert_eq!(r1.status(), StatusCode::OK, "origin={origin:?}");
            assert!(r1.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());

            let r2 = gw
                .clone()
                .oneshot(b2.body(Body::from(json!({"slot": "default"}).to_string())).expect("r"))
                .await
                .expect("resp");
            assert_eq!(r2.status(), StatusCode::OK, "launch-terminal origin={origin:?}");
            assert!(r2.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
        }

        // 5. Foreign & `null` Origins on mutating /api/* return 403 Forbidden (`forbidden_origin`).
        for bad_origin in [
            "https://evil.example",
            "null",
            "http://127.0.0.1.evil.example",
            "http://127.0.0.1@evil.example",
        ] {
            for uri in ["/api/profiles/settings", "/api/launch-terminal"] {
                let resp = gw
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method(Method::POST)
                            .uri(uri)
                            .header(header::CONTENT_TYPE, "application/json")
                            .header(header::HOST, "127.0.0.1:8088")
                            .header(header::ORIGIN, bad_origin)
                            .body(Body::from(json!({"ui_mode": "dev"}).to_string()))
                            .expect("req"),
                    )
                    .await
                    .expect("resp");
                assert_eq!(
                    resp.status(),
                    StatusCode::FORBIDDEN,
                    "expected 403 for origin `{bad_origin}` on {uri}"
                );
                assert!(resp
                    .headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .is_none());
                let err_body: ApiErrorResponse = serde_json::from_slice(
                    &resp.into_body().collect().await.expect("b").to_bytes(),
                )
                .expect("api error json");
                assert_eq!(err_body.error.code, "forbidden_origin");
            }
        }
    }

    #[tokio::test]
    async fn dns_rebinding_host_and_timeout_clamp_and_pause_idempotency() {
        let state = GatewayState::new_with_profiles_path(
            GatewayServerConfig {
                host: "127.0.0.1".to_string(),
                port: 8088,
                local_agent_url: "http://127.0.0.1:1".to_string(),
                local_agent_token: None,
                grace_queue_timeout_secs: u64::MAX,
                ui_html: "",
            },
            None,
        );
        // 1. `grace_queue_timeout_secs: u64::MAX` is clamped to `<= 3600`.
        assert_eq!(
            state.routing_state().config.grace_queue_timeout_secs,
            state::MAX_GRACE_QUEUE_TIMEOUT_SECS
        );
        let updated = state
            .update_routing(
                Some(switchboard_core::routing::SmartRoutingConfig {
                    grace_queue_timeout_secs: u64::MAX,
                    ..switchboard_core::routing::SmartRoutingConfig::default()
                }),
                None,
            )
            .expect("update_routing");
        assert_eq!(
            updated.config.grace_queue_timeout_secs,
            state::MAX_GRACE_QUEUE_TIMEOUT_SECS
        );

        let gw = build_gateway_router_with_state(state.clone());

        // 2. DNS-rebinding `Host: evil.example:8088` returns 403 `forbidden_origin`
        //    on BOTH `GET /api/profiles` and `POST /api/routing`.
        for (method, uri, body) in [
            (Method::GET, "/api/profiles", Body::empty()),
            (
                Method::POST,
                "/api/routing",
                Body::from(json!({"config": {"grace_queue_timeout_secs": 20}}).to_string()),
            ),
        ] {
            let resp = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method.clone())
                        .uri(uri)
                        .header(header::HOST, "evil.example:8088")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(body)
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for DNS-rebinding Host on {method} {uri}"
            );
            let err_body: ApiErrorResponse = serde_json::from_slice(
                &resp.into_body().collect().await.expect("b").to_bytes(),
            )
            .expect("api error json");
            assert_eq!(err_body.error.code, "forbidden_origin");
        }

        // 3. `pause_profile` is idempotent when already paused with zero live workers.
        let (name1, _, _, _) = state.prepare_pause_snapshot(Some("First Session".into()), None);
        assert_eq!(name1, "First Session");
        let _ = state.finalize_pause_state();
        let (name2, _, _, workers2) =
            state.prepare_pause_snapshot(Some("Overwrite Attempt".into()), None);
        assert_eq!(name2, "First Session");
        assert!(workers2.is_empty());
        assert_eq!(
            state.paused_session_snapshot().expect("paused").name,
            "First Session"
        );
    }

    #[tokio::test]
    async fn ord018_switchboard_virtual_model_and_active_model_enforcement_and_settings_api() {
        use crate::presets::{
            ModelGenerationSettings, ModelSettingsResponse, ProfilesStateResponse,
        };

        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-gw-ord018-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let persist_path = tmp_dir.join("profiles_state.json");

        // Capture last payloads received by mock Ollama and mock vLLM workers.
        let ollama_last = Arc::new(parking_lot::Mutex::new(Option::<Value>::None));
        let vllm_last = Arc::new(parking_lot::Mutex::new(Option::<Value>::None));

        let ol_cap = Arc::clone(&ollama_last);
        let ollama_worker = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&ol_cap);
                async move {
                    *cap.lock() = Some(body.clone());
                    Json(json!({
                        "id": "chatcmpl-ollama",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": body["model"].as_str().unwrap_or("qwen3:8b"),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok-ollama"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                    }))
                }
            }),
        );
        let (ollama_port, _ol_h) = spawn_axum(ollama_worker).await;

        let vl_cap = Arc::clone(&vllm_last);
        let vllm_worker = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&vl_cap);
                async move {
                    *cap.lock() = Some(body.clone());
                    Json(json!({
                        "id": "chatcmpl-vllm",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": body["model"].as_str().unwrap_or("vllm-coder"),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok-vllm"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
                    }))
                }
            }),
        );
        let (vllm_port, _vl_h) = spawn_axum(vllm_worker).await;

        // 1. Verify in-memory vs persisted `enforce_active_model` default invariant.
        let in_mem = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            None,
        );
        assert!(
            !in_mem.profiles_state().enforce_active_model,
            "pure in-memory GatewayState must default enforce_active_model to false"
        );

        let state = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            Some(persist_path.clone()),
        );
        assert!(
            state.profiles_state().enforce_active_model,
            "persisted GatewayState must default enforce_active_model to true"
        );

        // Register Ollama (`default`, thinking_enabled=false, max_seq_len=16384) and vLLM (`fast`, thinking_enabled=true).
        let mut ol_info = make_worker_info("w-ollama", "qwen3:8b", ollama_port, Some(SlotAlias::Default));
        ol_info.provider = ProviderKind::Ollama;
        ol_info.max_seq_len = 16_384;
        ol_info.thinking_enabled = false;
        ol_info.state = WorkerState::Healthy;
        ol_info.capabilities = ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: false,
            supports_mtp: false,
            max_seq_len: 16_384,
        };
        state.register_worker("local", &ol_info, true);

        let mut vl_info = make_worker_info("w-vllm", "vllm-coder", vllm_port, Some(SlotAlias::Fast));
        vl_info.provider = ProviderKind::Vllm;
        vl_info.max_seq_len = 32_768;
        vl_info.thinking_enabled = true;
        vl_info.state = WorkerState::Healthy;
        vl_info.capabilities = ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: false,
            supports_mtp: false,
            max_seq_len: 32_768,
        };
        state.register_worker("local", &vl_info, true);

        let gw = build_gateway_router_with_state(state.clone());

        // 2. GET /v1/models emits virtual `"switchboard"` at index 0 + bound slots + raw workers.
        let models_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models: OpenAiModelsResponse = serde_json::from_slice(
            &models_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("models json");
        assert_eq!(models.data[0].id, "switchboard");
        assert_eq!(models.data[0].owned_by, "invram-switchboard");
        assert_eq!(models.data[0].root.as_deref(), Some("qwen3:8b"));
        assert_eq!(models.data[0].slot.as_deref(), Some("default"));
        assert!(models.data.iter().any(|m| m.id == "default"));
        assert!(models.data.iter().any(|m| m.id == "qwen3:8b"));
        assert!(models.data.iter().any(|m| m.id == "vllm-coder"));

        // 3. `/api/models/settings` CSRF guard (no wildcard CORS, foreign origin 403) + validation (400).
        let csrf_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/models/settings")
                    .header(header::ORIGIN, "https://evil.example")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model_name": "qwen3:8b", "settings": {"enforce": true}}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(csrf_resp.status(), StatusCode::FORBIDDEN);
        assert!(csrf_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());

        for bad_payload in [
            json!({"model_name": "   ", "settings": {"enforce": true}}),
            json!({"model_name": "a".repeat(257), "settings": {"enforce": true}}),
            json!({"model_name": "qwen3:8b", "settings": {"enforce": true, "temperature": 2.5}}),
            json!({"model_name": "qwen3:8b", "settings": {"enforce": true, "top_p": 0.0}}),
            json!({"model_name": "qwen3:8b", "settings": {"enforce": true, "max_tokens": 8}}),
            json!({"model_name": "qwen3:8b", "settings": {"enforce": true, "num_ctx": 256}}),
            json!({"model_name": "qwen3:8b", "settings": {"enforce": true, "system_prompt": "x".repeat(16_385)}}),
        ] {
            let resp = gw
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/models/settings")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(bad_payload.to_string()))
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "expected 400 for payload {bad_payload}"
            );
        }

        // 4. Upsert per-model settings for Ollama (`qwen3:8b`) and vLLM (`vllm-coder`).
        let upsert_ol = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/models/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model_name": "qwen3:8b",
                            "settings": {
                                "enforce": true,
                                "temperature": 0.25,
                                "top_p": 0.85,
                                "max_tokens": 2048,
                                "system_prompt": "  Be concise.  ",
                                "thinking_enabled": false,
                                "num_ctx": 65536
                            }
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(upsert_ol.status(), StatusCode::OK);
        let ol_settings: ModelSettingsResponse = serde_json::from_slice(
            &upsert_ol.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("settings json");
        assert!(ol_settings.enforce_active_model);
        assert_eq!(
            ol_settings.models["qwen3:8b"].system_prompt.as_deref(),
            Some("Be concise.")
        );

        let upsert_vl = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/models/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model_name": "vllm-coder",
                            "settings": {
                                "enforce": true,
                                "temperature": 0.1,
                                "top_p": 0.9,
                                "max_tokens": 1024,
                                "system_prompt": "Strict JSON only.",
                                "thinking_enabled": false
                            }
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(upsert_vl.status(), StatusCode::OK);

        // 5. OpenAI `/v1/chat/completions` with stale raw model `"vllm-coder"` enforces active model -> Ollama `qwen3:8b`
        //    AND injects temperature, top_p, max_tokens, system_prompt, think=false, options.num_ctx=65536 while preserving options.seed.
        let chat_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "vllm-coder",
                            "temperature": 1.5,
                            "messages": [
                                {"role": "system", "content": "Existing system."},
                                {"role": "user", "content": "hello"}
                            ],
                            "options": {"seed": 42, "num_ctx": 4096}
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(chat_resp.status(), StatusCode::OK);
        let captured_ol = ollama_last.lock().clone().expect("ollama received request");
        assert_eq!(captured_ol["model"], "qwen3:8b");
        assert_eq!(captured_ol["temperature"], json!(0.25));
        assert_eq!(captured_ol["top_p"], json!(0.85));
        assert_eq!(captured_ol["max_tokens"], json!(2048));
        assert_eq!(captured_ol["think"], json!(false));
        assert_eq!(captured_ol["options"]["num_ctx"], json!(65536));
        assert_eq!(captured_ol["options"]["seed"], json!(42));
        assert_eq!(
            captured_ol["messages"][0]["content"],
            "Be concise.\n\nExisting system."
        );

        // Verify Routing Feed preserves the original requested_model `"vllm-coder"`.
        let feed = state.routing_state().feed;
        let last_entry = feed.last().expect("feed entry");
        assert_eq!(last_entry.decision.requested_model, "vllm-coder");
        assert_eq!(last_entry.decision.target_model, "qwen3:8b");

        // 6. Anthropic `/v1/messages` targeting explicit slot `fast` -> vLLM enforces `enable_thinking: false`
        //    + `chat_template_kwargs.enable_thinking: false`, sampling, and system prompt without duplication.
        let anth_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "fast",
                            "max_tokens": 512,
                            "system": "Strict JSON only.\n\nApp instructions.",
                            "messages": [{"role": "user", "content": "ping"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(anth_resp.status(), StatusCode::OK);
        let captured_vl = vllm_last.lock().clone().expect("vllm received request");
        assert_eq!(captured_vl["model"], "vllm-coder");
        assert_eq!(captured_vl["enable_thinking"], json!(false));
        assert_eq!(
            captured_vl["chat_template_kwargs"]["enable_thinking"],
            json!(false)
        );
        assert_eq!(captured_vl["temperature"], json!(0.1));
        assert_eq!(captured_vl["top_p"], json!(0.9));
        assert_eq!(captured_vl["max_tokens"], json!(1024));
        // Must NOT duplicate leading `Strict JSON only.`
        assert_eq!(
            captured_vl["messages"][0]["content"],
            "Strict JSON only.\n\nApp instructions."
        );

        // 7. Partial `POST /api/profiles/settings` toggling `enforce_active_model: false` persists cleanly
        //    and leaves `checkpoint_context_enabled` and `ui_mode` untouched.
        let toggle_off = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/profiles/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"enforce_active_model": false}).to_string()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(toggle_off.status(), StatusCode::OK);
        let toggled: ProfilesStateResponse = serde_json::from_slice(
            &toggle_off.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("profiles");
        assert!(!toggled.enforce_active_model);
        assert!(toggled.checkpoint_context_enabled);
        assert_eq!(toggled.ui_mode, "friendly");
        assert!(toggled.model_generation.contains_key("qwen3:8b"));

        // Delete `vllm-coder` settings via `settings: null`, then reload from disk to confirm persistence.
        let del_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/models/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model_name": "vllm-coder", "settings": null}).to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(del_resp.status(), StatusCode::OK);

        let reloaded = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            Some(persist_path),
        );
        let reloaded_models = reloaded.model_settings_state();
        assert!(!reloaded_models.enforce_active_model);
        assert!(reloaded_models.models.contains_key("qwen3:8b"));
        assert!(!reloaded_models.models.contains_key("vllm-coder"));
        assert_eq!(
            reloaded_models.models["qwen3:8b"],
            ModelGenerationSettings {
                enforce: true,
                temperature: Some(0.25),
                top_p: Some(0.85),
                max_tokens: Some(2048),
                system_prompt: Some("Be concise.".to_string()),
                thinking_enabled: Some(false),
                num_ctx: Some(65_536),
            }
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn ord018_model_settings_128_cap_and_enforce_false_and_thinking_true_edge_cases() {
        use crate::presets::{
            ModelGenerationSettings, UpdateModelSettingsRequest, MAX_MODEL_GENERATION_SETTINGS,
        };
        use switchboard_core::openai::{
            ChatCompletionRequest, ChatContent, ChatContentPart, ChatMessage,
        };

        let state = GatewayState::new_with_profiles_path(
            test_config("http://127.0.0.1:1".into(), 5),
            None,
        );

        // Fill up to MAX_MODEL_GENERATION_SETTINGS (128).
        for i in 0..MAX_MODEL_GENERATION_SETTINGS {
            let res = state.update_model_settings(UpdateModelSettingsRequest {
                model_name: format!("model-{i:03}"),
                settings: Some(ModelGenerationSettings {
                    enforce: true,
                    temperature: Some(0.5),
                    ..ModelGenerationSettings::default()
                }),
            });
            assert!(res.is_ok(), "insert #{i} failed");
        }

        // Updating an existing entry at 128 succeeds; inserting #129 returns InvalidFlag (400).
        assert!(state
            .update_model_settings(UpdateModelSettingsRequest {
                model_name: "model-000".to_string(),
                settings: Some(ModelGenerationSettings {
                    enforce: false,
                    temperature: Some(0.7),
                    thinking_enabled: Some(true),
                    num_ctx: Some(8192),
                    system_prompt: Some("Ignored when enforce=false".to_string()),
                    ..ModelGenerationSettings::default()
                }),
            })
            .is_ok());

        let err = state
            .update_model_settings(UpdateModelSettingsRequest {
                model_name: "model-overflow".to_string(),
                settings: Some(ModelGenerationSettings::default()),
            })
            .expect_err("129th entry must fail");
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);

        // Register an Ollama worker for `model-000` (enforce=false) and a LlamaCpp worker for `model-001`.
        let mut ol = make_worker_info("w-ol-edge", "model-000", 11434, Some(SlotAlias::Default));
        ol.provider = ProviderKind::Ollama;
        ol.max_seq_len = 12_288;
        ol.thinking_enabled = false;
        state.register_worker("local", &ol, true);

        let mut lc = make_worker_info("w-lc-edge", "model-001", 18105, Some(SlotAlias::Coder));
        lc.provider = ProviderKind::LlamaCpp;
        lc.thinking_enabled = false;
        state.register_worker("local", &lc, true);

        let _ = state.update_model_settings(UpdateModelSettingsRequest {
            model_name: "model-001".to_string(),
            settings: Some(ModelGenerationSettings {
                enforce: true,
                thinking_enabled: Some(true),
                system_prompt: Some("Rule A.".to_string()),
                ..ModelGenerationSettings::default()
            }),
        });

        // 1. With `enforce: false`, sampling/system_prompt/gen-num_ctx are NOT enforced,
        //    but worker-level `thinking_enabled=false` and missing `options.num_ctx` still apply!
        let mut req_ol = ChatCompletionRequest {
            model: "model-000".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(ChatContent::Text("hi".to_string())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            tools: None,
            tool_choice: None,
            response_format: None,
            stream: Some(false),
            stream_options: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: Some(1.1),
            top_p: None,
            stop: None,
            reasoning_effort: None,
            enable_thinking: None,
            extra: std::collections::BTreeMap::new(),
        };
        state.apply_enforced_generation_settings("w-ol-edge", "model-000", &mut req_ol);
        assert_eq!(req_ol.temperature, Some(1.1));
        assert_eq!(req_ol.messages.len(), 1);
        assert_eq!(req_ol.extra.get("think"), Some(&json!(false)));
        assert_eq!(req_ol.extra["options"]["num_ctx"], json!(12_288));

        // 2. With `enforce: true` and `thinking_enabled: Some(true)` on LlamaCpp + MultiPart system message:
        let mut req_lc = ChatCompletionRequest {
            model: "model-001".to_string(),
            messages: vec![ChatMessage {
                role: "system".to_string(),
                content: Some(ChatContent::MultiPart(vec![ChatContentPart::Text {
                    text: "Existing multipart.".to_string(),
                }])),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            tools: None,
            tool_choice: None,
            response_format: None,
            stream: Some(false),
            stream_options: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            reasoning_effort: None,
            enable_thinking: None,
            extra: std::collections::BTreeMap::new(),
        };
        state.apply_enforced_generation_settings("w-lc-edge", "model-001", &mut req_lc);
        assert_eq!(req_lc.enable_thinking, Some(true));
        assert_eq!(
            req_lc.extra["chat_template_kwargs"]["enable_thinking"],
            json!(true)
        );
        match &req_lc.messages[0].content {
            Some(ChatContent::MultiPart(parts)) => {
                assert_eq!(parts.len(), 2);
                assert_eq!(
                    parts[0],
                    ChatContentPart::Text {
                        text: "Rule A.".to_string()
                    }
                );
            }
            other => panic!("expected MultiPart system content, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn agent_control_manifest_actions_csrf_and_mcp_end_to_end() {
        use std::io::Cursor;
        use std::sync::Mutex;
        use switchboard_core::agent_api::{
            AgentInventoryResponse, DiscoveredEngram, DiscoveredModel, GpuTelemetry,
            VramPreflightRequest, VramPreflightResponse,
        };

        let deployed_worker = Arc::new(Mutex::new(Some(make_worker_info(
            "w-native-1",
            "qwen3-coder-35b",
            18100,
            Some(SlotAlias::Default),
        ))));
        let reconfig_calls = Arc::new(Mutex::new(Vec::<Value>::new()));

        let st_workers = Arc::clone(&deployed_worker);
        let load_workers = Arc::clone(&deployed_worker);
        let unload_workers = Arc::clone(&deployed_worker);
        let engram_workers = Arc::clone(&deployed_worker);
        let reconfig_workers = Arc::clone(&deployed_worker);
        let reconfig_log = Arc::clone(&reconfig_calls);

        let agent_router = Router::new()
            .route(
                "/agent/status",
                get(move || {
                    let workers = st_workers.lock().unwrap().clone().into_iter().collect();
                    async move {
                        Json(AgentStatusResponse {
                            node_id: "local".into(),
                            version: "0.1.0".into(),
                            host: HostTelemetry {
                                os: "linux".into(),
                                arch: "x86_64".into(),
                                hostname: "test-rig".into(),
                                cpu_cores: 8,
                                ram_total_mib: 32768,
                                ram_free_mib: 16384,
                            },
                            gpus: vec![GpuTelemetry {
                                index: 0,
                                name: "RTX 4060".into(),
                                total_vram_mib: 8192,
                                used_vram_mib: 512,
                                free_vram_mib: 7680,
                                temperature_c: Some(42),
                                power_watts: Some(15.0),
                                util_pct: Some(2),
                                is_unified_memory: false,
                            }],
                            workers,
                            uptime_secs: 60,
                        })
                    }
                }),
            )
            .route(
                "/agent/inventory",
                get(|| async {
                    Json(AgentInventoryResponse {
                        models: vec![DiscoveredModel {
                            id: "m-qwen".into(),
                            name: "qwen3-coder-35b".into(),
                            path: "/models/qwen3-coder-35b.g8d".into(),
                            provider: ProviderKind::InvramNative,
                            size_bytes: 1_000_000,
                            estimated_vram_mib: 4096,
                            supports_engram: true,
                            supports_vision: false,
                            supports_tools: true,
                        }],
                        engrams: vec![DiscoveredEngram {
                            id: "e-coding".into(),
                            name: "coding-engram".into(),
                            path: "/engrams/coding.bin".into(),
                            size_bytes: 512_000,
                            recommended_mode: EngramMode::Ram,
                        }],
                        available_providers: vec![ProviderKind::InvramNative, ProviderKind::Ollama],
                    })
                }),
            )
            .route(
                "/agent/preflight",
                post(|Json(req): Json<VramPreflightRequest>| async move {
                    Json(VramPreflightResponse::evaluate(
                        req.gpu_index,
                        8192,
                        512,
                        4096,
                        128,
                        vec![],
                    ))
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<switchboard_core::agent_api::DeployRequest>| {
                    let store = Arc::clone(&load_workers);
                    async move {
                        let mut w = make_worker_info(
                            "w-native-2",
                            &req.model_name,
                            18101,
                            req.slot,
                        );
                        w.provider = req.provider;
                        w.model_path = req.model_path;
                        w.engram = req.engram;
                        w.max_seq_len = req.max_seq_len;
                        w.mtp_enabled = req.mtp;
                        w.thinking_enabled = !req.no_think;
                        *store.lock().unwrap() = Some(w.clone());
                        Json(DeployResponse { worker: w })
                    }
                }),
            )
            .route(
                "/agent/unload",
                post(move |Json(req): Json<switchboard_core::agent_api::UnloadRequest>| {
                    let store = Arc::clone(&unload_workers);
                    async move {
                        *store.lock().unwrap() = None;
                        Json(UnloadResponse {
                            worker_id: req.worker_id,
                            unloaded: true,
                            released_vram_mib: Some(4352),
                        })
                    }
                }),
            )
            .route(
                "/agent/switch-engram",
                post(move |Json(req): Json<SwitchEngramRequest>| {
                    let store = Arc::clone(&engram_workers);
                    async move {
                        let mut w = store
                            .lock()
                            .unwrap()
                            .clone()
                            .unwrap_or_else(|| {
                                make_worker_info(
                                    &req.worker_id,
                                    "qwen3-coder-35b",
                                    18100,
                                    Some(SlotAlias::Default),
                                )
                            });
                        w.engram = req.engram;
                        *store.lock().unwrap() = Some(w.clone());
                        Json(DeployResponse { worker: w })
                    }
                }),
            )
            .route(
                "/agent/reconfigure",
                post(move |Json(body): Json<Value>| {
                    let store = Arc::clone(&reconfig_workers);
                    let log = Arc::clone(&reconfig_log);
                    async move {
                        log.lock().unwrap().push(body.clone());
                        let mut w = store.lock().unwrap().clone().unwrap();
                        if let Some(nt) = body.get("no_think").and_then(Value::as_bool) {
                            w.thinking_enabled = !nt;
                        }
                        if let Some(seq) = body.get("max_seq_len").and_then(Value::as_u64) {
                            w.max_seq_len = seq as u32;
                        }
                        if let Some(mtp) = body.get("mtp").and_then(Value::as_bool) {
                            w.mtp_enabled = mtp;
                        }
                        *store.lock().unwrap() = Some(w.clone());
                        Json(DeployResponse { worker: w })
                    }
                }),
            );

        let (agent_port, _agent_handle) = spawn_axum(agent_router).await;
        let gw_router =
            build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        // 1. GET /api/agent & alias GET /api/schema return 200 OK with ZERO wildcard CORS.
        for path in ["/api/agent", "/api/schema"] {
            let resp = gw_router
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "path {path}");
            assert!(resp.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["schema_version"], "1.0");
            assert_eq!(v["virtual_model"], "switchboard");
            assert!(v["quick_summary"].as_str().unwrap().contains("RTX 4060"));
            assert!(v["actions"].as_array().unwrap().len() >= 18);
            assert!(v["mcp_config"]["mcpServers"]["invram-switchboard"]["command"] == "switchboard");
        }

        // 2. Foreign Origin CSRF rejected on POST /api/agent/act with 403 forbidden_origin.
        let csrf_resp = gw_router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/agent/act")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::ORIGIN, "https://evil.example")
                    .body(Body::from(r#"{"action":"status"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(csrf_resp.status(), StatusCode::FORBIDDEN);

        // Helper for calling POST /api/agent/act on the router.
        let call_act = |app: Router, payload: Value| async move {
            let resp = app
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/agent/act")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let val: Value = serde_json::from_slice(&bytes).unwrap();
            (status, val)
        };

        // 3. list_models, preflight, switch_engram (coding shorthand!), set_model_settings (+ live reconfigure), set_mode, bind_role
        let (st, v) = call_act(gw_router.clone(), json!({"action": "list-models"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["ok"], true);
        assert_eq!(v["discovered_models"].as_array().unwrap().len(), 1);
        assert_eq!(v["discovered_engrams"].as_array().unwrap().len(), 1);

        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "preflight", "model": "qwen3-coder-35b", "gpu": 0, "engram": "coding"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["preflight"]["level"], "green");
        assert_eq!(v["preflight"]["engram_gpu_vram_mib"], 0);

        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "switch_engram", "target": "default", "engram": "coding", "engram_mode": "ram"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["worker"]["engram"]["kind"], "file");

        let (st, v) = call_act(
            gw_router.clone(),
            json!({
                "action": "set_model_settings",
                "model_name": "active",
                "thinking_enabled": false,
                "temperature": 0.2,
                "num_ctx": 16384,
                "mtp": false
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["model_name"], "qwen3-coder-35b");
        assert_eq!(v["settings"]["thinking_enabled"], false);
        assert_eq!(v["reconfigured_worker"]["thinking_enabled"], false);
        assert_eq!(v["reconfigured_worker"]["max_seq_len"], 16384);
        assert_eq!(v["reconfigured_worker"]["mtp_enabled"], false);
        assert_eq!(reconfig_calls.lock().unwrap().len(), 1);

        let (st, v) = call_act(
            gw_router.clone(),
            json!({
                "action": "set_mode",
                "ui_mode": "dev",
                "enforce_active_model": true,
                "smart_routing": false
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["profiles_and_settings"]["ui_mode"], "dev");
        assert_eq!(v["profiles_and_settings"]["enforce_active_model"], true);
        assert_eq!(v["routing"]["config"]["global_mode"], "manual_pin");

        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "bind_role", "role": "coder", "target": "qwen3-coder-35b"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["role"], "coder");

        // 4. park -> wake, save_profile -> list_profiles -> pause -> resume -> delete_profile
        let (st, v) = call_act(gw_router.clone(), json!({"action": "park", "target": "default"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["parked"]["model_name"], "qwen3-coder-35b");

        let (st, v) = call_act(gw_router.clone(), json!({"action": "wake", "target": "default"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["worker"]["worker_id"], "w-native-2");

        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "save_profile", "name": "Coding", "description": "Dev stack"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["profile_name"], "Coding");

        let (st, v) = call_act(gw_router.clone(), json!({"action": "pause"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["pause"]["state"]["is_paused"], true);

        let (st, v) = call_act(gw_router.clone(), json!({"action": "resume"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["resume"]["state"]["is_paused"], false);

        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "delete_profile", "profile": "coding"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["deleted_profile_name"], "Coding");

        // 5. Real spawned Gateway + MCP stdio `tools/call` end-to-end test!
        let (gw_port, _gw_handle) = spawn_axum(gw_router).await;
        let gw_url = format!("http://127.0.0.1:{gw_port}");

        struct VecWriter(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for VecWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mcp_input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"switchboard_status\",\"arguments\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"switchboard_set_global_mode\",\"arguments\":{\"ui_mode\":\"friendly\",\"smart_routing\":true}}}\n"
        );
        let mcp_out = Arc::new(Mutex::new(Vec::new()));
        mcp_stdio::run_mcp_io(
            gw_url.clone(),
            Cursor::new(mcp_input.as_bytes().to_vec()),
            VecWriter(Arc::clone(&mcp_out)),
        )
        .await
        .expect("mcp e2e ok");

        let out_str = String::from_utf8(mcp_out.lock().unwrap().clone()).unwrap();
        let out_lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(out_lines.len(), 2);
        let call1: Value = serde_json::from_str(out_lines[0]).unwrap();
        assert_eq!(call1["id"], 10);
        assert_eq!(call1["result"]["isError"], false);
        assert!(call1["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("RTX 4060"));

        let call2: Value = serde_json::from_str(out_lines[1]).unwrap();
        assert_eq!(call2["id"], 11);
        assert_eq!(call2["result"]["isError"], false);
        let call2_inner: Value =
            serde_json::from_str(call2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(call2_inner["profiles_and_settings"]["ui_mode"], "friendly");
        assert_eq!(call2_inner["routing"]["config"]["global_mode"], "smart");

        // 6. Verify cli_ctl client round-trip against live Gateway
        let client = cli_ctl::build_ctl_http_client();
        let schema_val = cli_ctl::ctl_get_json(&client, &gw_url, "/api/agent")
            .await
            .expect("ctl_get_json");
        assert_eq!(schema_val["schema_version"], "1.0");
    }

    #[tokio::test]
    async fn ord021_multi_gpu_pooling_agent_control_park_wake_profiles_and_runtime_status() {
        use std::sync::Mutex;
        use switchboard_core::agent_api::{
            AgentInventoryResponse, DeployRequest, DiscoveredModel, GpuTelemetry, UnloadRequest,
            VramPreflightRequest, VramPreflightResponse,
        };
        use crate::updates::RuntimeStatusResponse;

        let last_preflight = Arc::new(Mutex::new(None::<VramPreflightRequest>));
        let deploy_log = Arc::new(Mutex::new(Vec::<DeployRequest>::new()));
        let active_worker = Arc::new(Mutex::new(None::<WorkerInfo>));

        let pf_store = Arc::clone(&last_preflight);
        let dp_log = Arc::clone(&deploy_log);
        let st_worker = Arc::clone(&active_worker);
        let dp_worker = Arc::clone(&active_worker);
        let un_worker = Arc::clone(&active_worker);

        let agent_router = Router::new()
            .route(
                "/agent/status",
                get(move || {
                    let workers = st_worker.lock().unwrap().clone().into_iter().collect();
                    async move {
                        Json(AgentStatusResponse {
                            node_id: "local".into(),
                            version: "0.1.0".into(),
                            host: HostTelemetry {
                                os: "linux".into(),
                                arch: "x86_64".into(),
                                hostname: "dual-gpu-rig".into(),
                                cpu_cores: 16,
                                ram_total_mib: 65536,
                                ram_free_mib: 48000,
                            },
                            gpus: vec![
                                GpuTelemetry {
                                    index: 0,
                                    name: "RTX 4090".into(),
                                    total_vram_mib: 24576,
                                    used_vram_mib: 1024,
                                    free_vram_mib: 23552,
                                    temperature_c: Some(40),
                                    power_watts: Some(20.0),
                                    util_pct: Some(1),
                                    is_unified_memory: false,
                                },
                                GpuTelemetry {
                                    index: 1,
                                    name: "RTX 4090".into(),
                                    total_vram_mib: 24576,
                                    used_vram_mib: 1024,
                                    free_vram_mib: 23552,
                                    temperature_c: Some(41),
                                    power_watts: Some(21.0),
                                    util_pct: Some(1),
                                    is_unified_memory: false,
                                },
                            ],
                            workers,
                            uptime_secs: 120,
                        })
                    }
                }),
            )
            .route(
                "/agent/runtime",
                get(|| async {
                    Json(json!({
                        "installed": true,
                        "binary_path": "/usr/local/bin/invram-run",
                        "version": "0.3.3",
                        "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                        "supports_multi_gpu": true
                    }))
                }),
            )
            .route(
                "/agent/inventory",
                get(|| async {
                    Json(AgentInventoryResponse {
                        models: vec![DiscoveredModel {
                            id: "m-big".into(),
                            name: "qwen3-72b".into(),
                            path: "/models/qwen3-72b.g8d".into(),
                            provider: ProviderKind::InvramNative,
                            size_bytes: 36_000_000_000,
                            estimated_vram_mib: 34000,
                            supports_engram: true,
                            supports_vision: false,
                            supports_tools: true,
                        }],
                        engrams: vec![],
                        available_providers: vec![ProviderKind::InvramNative, ProviderKind::LlamaCpp],
                    })
                }),
            )
            .route(
                "/agent/preflight",
                post(move |Json(req): Json<VramPreflightRequest>| {
                    let store = Arc::clone(&pf_store);
                    async move {
                        *store.lock().unwrap() = Some(req.clone());
                        let eff = switchboard_core::agent_api::effective_gpu_indices(
                            req.gpu_index,
                            &req.gpu_indices,
                        );
                        Json(VramPreflightResponse::evaluate_pooled(
                            &eff,
                            24576 * eff.len() as u64,
                            1024 * eff.len() as u64,
                            23552,
                            34000,
                            512,
                            vec![],
                        ))
                    }
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<DeployRequest>| {
                    let log = Arc::clone(&dp_log);
                    let store = Arc::clone(&dp_worker);
                    async move {
                        let count = {
                            let mut g = log.lock().unwrap();
                            g.push(req.clone());
                            g.len()
                        };
                        let mut w = make_worker_info(
                            &format!("w-pooled-{count}"),
                            &req.model_name,
                            18100 + count as u16,
                            req.slot,
                        );
                        w.provider = req.provider;
                        w.model_path = req.model_path;
                        w.gpu_index = req.gpu_index;
                        w.gpu_indices = req.gpu_indices;
                        w.max_seq_len = req.max_seq_len;
                        w.mtp_enabled = req.mtp;
                        w.thinking_enabled = !req.no_think;
                        *store.lock().unwrap() = Some(w.clone());
                        Json(DeployResponse { worker: w })
                    }
                }),
            )
            .route(
                "/agent/unload",
                post(move |Json(req): Json<UnloadRequest>| {
                    let store = Arc::clone(&un_worker);
                    async move {
                        *store.lock().unwrap() = None;
                        Json(UnloadResponse {
                            worker_id: req.worker_id,
                            unloaded: true,
                            released_vram_mib: Some(34512),
                        })
                    }
                }),
            );

        let (agent_port, _agent_handle) = spawn_axum(agent_router).await;
        let gw_router =
            build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        let call_act = |app: Router, payload: Value| async move {
            let resp = app
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/agent/act")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let val: Value = serde_json::from_slice(&bytes).unwrap();
            (status, val)
        };

        // 1. GET /api/runtime/status preserves supports_multi_gpu = true.
        let rt_resp = gw_router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/runtime/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rt_resp.status(), StatusCode::OK);
        let rt: RuntimeStatusResponse =
            serde_json::from_slice(&rt_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(rt.installed);
        assert!(rt.supports_multi_gpu);

        // 2. GET /api/agent documents `gpus` on preflight & load + --gpus 0,1 cli_quickstart.
        let manifest_resp = gw_router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/agent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let manifest: Value =
            serde_json::from_slice(&manifest_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let quickstart = manifest["cli_quickstart"].as_array().unwrap();
        assert!(quickstart
            .iter()
            .any(|s| s.as_str() == Some("switchboard load <MODEL> --gpus 0,1 --json")));
        let actions = manifest["actions"].as_array().unwrap();
        for name in ["preflight", "load"] {
            let act = actions.iter().find(|a| a["name"] == name).unwrap();
            let gpus_prop = &act["input_schema"]["properties"]["gpus"];
            assert_eq!(gpus_prop["type"], "array");
            assert!(gpus_prop["description"]
                .as_str()
                .unwrap()
                .contains("same single workstation"));
        }

        // 3. Pooled preflight with CSV `"0,1"` forwards gpu_index=0, gpu_indices=[0,1].
        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "preflight", "model": "qwen3-72b", "gpus": "0,1"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["preflight"]["level"], "green");
        assert_eq!(v["preflight"]["gpu_indices"], json!([0, 1]));
        let recorded_pf = last_preflight.lock().unwrap().clone().unwrap();
        assert_eq!(recorded_pf.gpu_index, 0);
        assert_eq!(recorded_pf.gpu_indices, vec![0, 1]);

        // 4. Invalid gpus CSV and >16 GPUs return 400 Bad Request cleanly.
        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "preflight", "model": "qwen3-72b", "gpus": "0,abc"}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["ok"], false);

        let too_many: Vec<u32> = (0..17).collect();
        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "load", "model": "qwen3-72b", "gpus": too_many}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["ok"], false);

        // 5. Pooled load with JSON array [1, 0] preserves order (primary=1, gpu_indices=[1,0]).
        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "load", "model": "qwen3-72b", "role": "default", "gpus": [1, 0]}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["worker"]["gpu_index"], 1);
        assert_eq!(v["worker"]["gpu_indices"], json!([1, 0]));

        // 6. Park -> Wake preserves gpu_indices = [1, 0] on ParkedWorkerEntry and wake deploy!
        let (st, v) = call_act(gw_router.clone(), json!({"action": "park", "target": "default"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["parked"]["gpu_index"], 1);
        assert_eq!(v["parked"]["gpu_indices"], json!([1, 0]));
        assert_eq!(v["parked"]["deploy_req"]["gpu_indices"], json!([1, 0]));

        let (st, v) = call_act(gw_router.clone(), json!({"action": "wake", "target": "default"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["worker"]["gpu_index"], 1);
        assert_eq!(v["worker"]["gpu_indices"], json!([1, 0]));

        // 7. Named Profile save -> pause -> resume preserves pooled gpu_indices = [1, 0]!
        let (st, v) = call_act(
            gw_router.clone(),
            json!({"action": "save_profile", "name": "Dual4090"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["profile_name"], "Dual4090");

        let (st, _) = call_act(gw_router.clone(), json!({"action": "pause"})).await;
        assert_eq!(st, StatusCode::OK);

        let (st, v) = call_act(gw_router.clone(), json!({"action": "resume"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["resume"]["deployed"][0]["gpu_index"], 1);
        assert_eq!(v["resume"]["deployed"][0]["gpu_indices"], json!([1, 0]));

        let deploys = deploy_log.lock().unwrap();
        // 1: initial load, 2: wake, 3: resume
        assert_eq!(deploys.len(), 3);
        for d in deploys.iter() {
            assert_eq!(d.gpu_index, 1);
            assert_eq!(d.gpu_indices, vec![1, 0]);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ord022_archive_updater_extracts_bundle_and_rejects_symlinks_and_missing_exec() {
        use crate::updates::{compute_file_sha256, remove_dir_all_safe, ApplyUpdateResponse};
        use std::os::unix::fs::PermissionsExt;

        let _env_guard = UPDATE_ENV_LOCK.lock().await;
        let root = std::env::temp_dir().join(format!("sb-ord022-{}", uuid::Uuid::new_v4().simple()));
        let staging_src = root.join("src");
        let install_dir = root.join("install");
        std::fs::create_dir_all(staging_src.join("good/invram-run-v0.3.2/cubin")).unwrap();
        std::fs::create_dir_all(staging_src.join("bad_sym")).unwrap();
        std::fs::create_dir_all(staging_src.join("bad_missing")).unwrap();
        std::fs::create_dir_all(&install_dir).unwrap();

        // 1. Valid bundle archive: invram-run + libinvram_engine.so + cubin/sm_89.cubin + LICENSE
        let good_dir = staging_src.join("good/invram-run-v0.3.2");
        std::fs::write(good_dir.join("invram-run"), b"#!/bin/sh\necho ok\n").unwrap();
        std::fs::write(good_dir.join("libinvram_engine.so"), b"ELF-mock-so").unwrap();
        std::fs::write(good_dir.join("cubin/sm_89.cubin"), b"CUBIN-mock").unwrap();
        std::fs::write(good_dir.join("LICENSE"), b"Free Local Binary License").unwrap();

        let good_tgz = root.join("invram-run-v0.3.2-linux-x86_64.tar.gz");
        let st = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&good_tgz)
            .arg("-C")
            .arg(staging_src.join("good"))
            .arg("invram-run-v0.3.2")
            .status()
            .expect("tar create good");
        assert!(st.success());
        let good_bytes = Bytes::from(std::fs::read(&good_tgz).unwrap());
        let good_sha = compute_file_sha256(&good_tgz).unwrap();

        // 2. Malicious symlink archive
        std::os::unix::fs::symlink("/etc/passwd", staging_src.join("bad_sym/invram-run")).unwrap();
        let sym_tgz = root.join("bad-symlink.tar.gz");
        let st = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&sym_tgz)
            .arg("-C")
            .arg(staging_src.join("bad_sym"))
            .arg("invram-run")
            .status()
            .expect("tar create sym");
        assert!(st.success());
        let sym_bytes = Bytes::from(std::fs::read(&sym_tgz).unwrap());
        let sym_sha = compute_file_sha256(&sym_tgz).unwrap();

        // 3. Archive missing target executable
        std::fs::write(staging_src.join("bad_missing/README.txt"), b"no binary here").unwrap();
        let missing_tgz = root.join("missing-exec.tar.gz");
        let st = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&missing_tgz)
            .arg("-C")
            .arg(staging_src.join("bad_missing"))
            .arg("README.txt")
            .status()
            .expect("tar create missing");
        assert!(st.success());
        let missing_bytes = Bytes::from(std::fs::read(&missing_tgz).unwrap());
        let missing_sha = compute_file_sha256(&missing_tgz).unwrap();

        let registered_bin: Arc<std::sync::Mutex<Option<String>>> =
            Arc::new(std::sync::Mutex::new(None));
        let reg_clone = Arc::clone(&registered_bin);
        let mock_agent = Router::new().route(
            "/agent/runtime",
            post(move |Json(body): Json<serde_json::Value>| {
                let reg = Arc::clone(&reg_clone);
                async move {
                    *reg.lock().unwrap() = body["binary_path"].as_str().map(String::from);
                    Json(json!({"installed": true, "binary_path": body["binary_path"], "version": "0.3.1"}))
                }
            }),
        );
        let (agent_port, _h_ag) = spawn_axum(mock_agent).await;

        let mock_dl = Router::new()
            .route(
                "/good.tar.gz",
                get(move || {
                    let b = good_bytes.clone();
                    async move { (StatusCode::OK, b) }
                }),
            )
            .route(
                "/sym.tar.gz",
                get(move || {
                    let b = sym_bytes.clone();
                    async move { (StatusCode::OK, b) }
                }),
            )
            .route(
                "/missing.tar.gz",
                get(move || {
                    let b = missing_bytes.clone();
                    async move { (StatusCode::OK, b) }
                }),
            );
        let (dl_port, _h_dl) = spawn_axum(mock_dl).await;

        std::env::set_var("SWITCHBOARD_RUNTIME_INSTALL_DIR", &install_dir);
        std::env::set_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", "1");

        let gw = build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        // 1. Valid .tar.gz installs bundle, keeps companion files, sets 0755, and hot-registers.
        let r_ok = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": format!("http://127.0.0.1:{dl_port}/good.tar.gz"),
                            "asset_name": format!("invram-run-v0.3.2-{}.tar.gz", crate::updates::current_platform_target()),
                            "expected_sha256": good_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_ok.status(), StatusCode::OK);
        let applied: ApplyUpdateResponse =
            serde_json::from_slice(&r_ok.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(applied.hot_registered);
        assert_eq!(applied.verified_sha256, good_sha);
        let exec_path = std::path::PathBuf::from(&applied.installed_path);
        assert!(exec_path.exists());
        assert_eq!(
            std::fs::metadata(&exec_path).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let parent_dir = exec_path.parent().unwrap();
        assert!(parent_dir.join("libinvram_engine.so").exists());
        assert_eq!(
            std::fs::metadata(parent_dir.join("libinvram_engine.so"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        assert!(parent_dir.join("cubin/sm_89.cubin").exists());
        assert!(parent_dir.join("LICENSE").exists());
        assert_eq!(
            registered_bin.lock().unwrap().as_deref(),
            Some(applied.installed_path.as_str())
        );

        // 2. Symlink .tar.gz rejected with 422 invalid_archive before extraction.
        let r_sym = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": format!("http://127.0.0.1:{dl_port}/sym.tar.gz"),
                            "asset_name": format!("invram-run-v0.3.2-{}.tar.gz", crate::updates::current_platform_target()),
                            "expected_sha256": sym_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_sym.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let sym_err: serde_json::Value =
            serde_json::from_slice(&r_sym.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(sym_err["error"]["code"], "invalid_archive");

        // 3. Archive missing target executable rejected with 422 invalid_archive & cleaned up.
        let r_miss = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/updates/apply")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "target": "invram_run",
                            "download_url": format!("http://127.0.0.1:{dl_port}/missing.tar.gz"),
                            "asset_name": format!("invram-run-v0.3.2-{}.tar.gz", crate::updates::current_platform_target()),
                            "expected_sha256": missing_sha,
                            "user_approved": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_miss.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let miss_err: serde_json::Value =
            serde_json::from_slice(&r_miss.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(miss_err["error"]["code"], "invalid_archive");

        // Verify no leftover `.update-*.tmp` or `.extract-*` files in install_dir.
        for entry in std::fs::read_dir(&install_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.starts_with(".update-"), "leftover tmp: {name}");
            assert!(!name.starts_with(".extract-"), "leftover extract: {name}");
        }

        std::env::remove_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST");
        std::env::remove_var("SWITCHBOARD_RUNTIME_INSTALL_DIR");
        let _ = remove_dir_all_safe(&root, &std::env::temp_dir());
    }

    #[tokio::test]
    async fn ord023_calibrated_cascade_external_classifier_fail_open_and_json_sanitizer() {
        use switchboard_core::routing::{ConfidenceThreshold, SmartRoutingConfig, SmartRuleId};

        // Fast worker returns wrapped JSON (<think> + ```json ... ```); Heavy worker returns clean tag.
        let fast_worker = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "cmpl-fast",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "fast-7b",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "<think>checking schema</think>\n```json\n{\"tier\":\"fast\",\"ok\":true}\n```"
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}
                }))
            }),
        );
        let heavy_worker = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "cmpl-heavy",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "heavy-32b",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{\"tier\":\"heavy\",\"ok\":true}"
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}
                }))
            }),
        );
        let (fast_port, _hf) = spawn_axum(fast_worker).await;
        let (heavy_port, _hh) = spawn_axum(heavy_worker).await;

        // Mock external cascade classifier: /score-low -> 0.42, /score-escalate -> escalate:true, /score-slow -> sleeps 120ms.
        let classifier = Router::new()
            .route(
                "/score-low",
                post(|| async { Json(json!({ "confidence": 0.42 })) }),
            )
            .route(
                "/score-escalate",
                post(|| async { Json(json!({ "escalate": true })) }),
            )
            .route(
                "/score-slow",
                post(|| async {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    Json(json!({ "confidence": 0.10 }))
                }),
            );
        let (cls_port, _hc) = spawn_axum(classifier).await;

        let state = GatewayState::new(test_config("http://127.0.0.1:9".to_string(), 5));
        let mut w_fast = make_worker_info("w-fast", "fast-7b", fast_port, Some(SlotAlias::Fast));
        w_fast.vram_weights_mib = 4096.0;
        let mut w_heavy =
            make_worker_info("w-heavy", "heavy-32b", heavy_port, Some(SlotAlias::Planner));
        w_heavy.vram_weights_mib = 20_480.0;
        state.register_worker("local", &w_fast, true);
        state.register_worker("local", &w_heavy, true);
        state.rebind_worker_slots("local", &w_fast, &[SlotAlias::Fast, SlotAlias::Default]);
        state.rebind_worker_slots("local", &w_heavy, &[SlotAlias::Planner]);

        // 1. Malformed cascade_classifier_url rejected with InvalidFlag, latency clamped 1..=250.
        let bad_cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            cascade_classifier_url: Some("http://user:pass@127.0.0.1:9999/score".into()),
            ..SmartRoutingConfig::default()
        };
        assert!(state.update_routing(Some(bad_cfg), None).is_err());

        let clamp_cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            cascade_max_latency_ms: 999,
            cascade_classifier_url: Some(format!("  http://127.0.0.1:{cls_port}/score-low  ")),
            ..SmartRoutingConfig::default()
        };
        let updated = state.update_routing(Some(clamp_cfg), None).expect("clamp ok");
        assert_eq!(updated.config.cascade_max_latency_ms, 250);
        assert_eq!(
            updated.config.cascade_classifier_url.as_deref(),
            Some(format!("http://127.0.0.1:{cls_port}/score-low").as_str())
        );

        let gw = build_gateway_router_with_state(state.clone());

        // 2. External classifier returning 0.42 escalates simple prompt to Heavy!
        let r1 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "Say hi"}],
                            "stream": false
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let b1: serde_json::Value =
            serde_json::from_slice(&r1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b1["model"], "heavy-32b");
        let last_entry = state.routing_state().feed.into_iter().last().unwrap();
        assert_eq!(last_entry.decision.rule_id, SmartRuleId::CalibratedCascade);
        assert_eq!(
            last_entry.decision.cascade_confidence,
            ConfidenceThreshold::from_milli(420)
        );

        // 3. External classifier returning `escalate: true` escalates with 0.40.
        let esc_cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            cascade_max_latency_ms: 250,
            cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/score-escalate")),
            ..SmartRoutingConfig::default()
        };
        state.update_routing(Some(esc_cfg), None).unwrap();
        let r2 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "Hello"}],
                            "stream": false
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let last_entry2 = state.routing_state().feed.into_iter().last().unwrap();
        assert_eq!(
            last_entry2.decision.cascade_confidence,
            ConfidenceThreshold::from_milli(400)
        );

        // 4. Slow classifier (>5 ms budget) fails open silently to built-in scorer (simple -> Fast!)
        //    AND response_format=json_object triggers Zero-JSON-Error sanitizer on Fast's <think>+```json!
        let slow_cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            cascade_max_latency_ms: 5,
            cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/score-slow")),
            ..SmartRoutingConfig::default()
        };
        state.update_routing(Some(slow_cfg), None).unwrap();
        let r3 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "user", "content": "Return status"}],
                            "stream": false
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);
        let b3: serde_json::Value =
            serde_json::from_slice(&r3.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b3["model"], "fast-7b");
        let sanitized_str = b3["choices"][0]["message"]["content"].as_str().unwrap();
        let parsed_json: serde_json::Value =
            serde_json::from_str(sanitized_str).expect("sanitized response must be valid JSON");
        assert_eq!(parsed_json["tier"], "fast");
        assert_eq!(parsed_json["ok"], true);
    }

    #[tokio::test]
    async fn ord022_ord023_agent_act_auto_max_seq_len_and_cascade_mode_controls() {
        use switchboard_core::agent_api::{
            DeployRequest, VramPreflightRequest, VramPreflightResponse,
        };
        let last_pf: Arc<std::sync::Mutex<Option<VramPreflightRequest>>> =
            Arc::new(std::sync::Mutex::new(None));
        let last_deploy: Arc<std::sync::Mutex<Option<DeployRequest>>> =
            Arc::new(std::sync::Mutex::new(None));
        let last_reconf: Arc<std::sync::Mutex<Option<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(None));

        let pf_c = Arc::clone(&last_pf);
        let dep_c = Arc::clone(&last_deploy);
        let rec_c = Arc::clone(&last_reconf);

        let mock_agent = Router::new()
            .route(
                "/agent/inventory",
                get(|| async {
                    Json(json!({
                        "models": [{
                            "id": "demo-g8d",
                            "name": "demo-g8d",
                            "path": "/models/demo.g8d",
                            "provider": "invram_native",
                            "size_bytes": 4_000_000_000u64,
                            "estimated_vram_mib": 4096,
                            "supports_engram": true,
                            "supports_vision": false,
                            "supports_tools": true
                        }],
                        "engrams": [],
                        "available_providers": ["invram_native", "ollama"]
                    }))
                }),
            )
            .route(
                "/agent/preflight",
                post(move |Json(req): Json<VramPreflightRequest>| {
                    let pf = Arc::clone(&pf_c);
                    async move {
                        *pf.lock().unwrap() = Some(req.clone());
                        Json(VramPreflightResponse::evaluate(0, 12288, 512, 4096, 32, vec![]))
                    }
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<DeployRequest>| {
                    let dep = Arc::clone(&dep_c);
                    async move {
                        *dep.lock().unwrap() = Some(req.clone());
                        let mut w = make_worker_info("w-auto-1", &req.model_name, 18144, req.slot);
                        w.provider = req.provider;
                        w.model_path = req.model_path;
                        w.max_seq_len = if req.max_seq_len == 0 { 16_384 } else { req.max_seq_len };
                        Json(DeployResponse { worker: w })
                    }
                }),
            )
            .route(
                "/agent/reconfigure",
                post(move |Json(body): Json<serde_json::Value>| {
                    let rec = Arc::clone(&rec_c);
                    async move {
                        *rec.lock().unwrap() = Some(body);
                        let mut w = make_worker_info(
                            "w-auto-1",
                            "demo-g8d",
                            18144,
                            Some(SlotAlias::Default),
                        );
                        w.max_seq_len = 16_384;
                        Json(DeployResponse { worker: w })
                    }
                }),
            );
        let (agent_port, _ha) = spawn_axum(mock_agent).await;
        let gw = build_gateway_router(test_config(format!("http://127.0.0.1:{agent_port}"), 5));

        async fn act(gw: Router, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
            let resp = gw
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/api/agent/act")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let st = resp.status();
            let v: serde_json::Value =
                serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            (st, v)
        }

        // 1. Omitted ctx defaults to 0 (`auto`) for InvramNative and 32768 for Ollama!
        let (st, _) = act(gw.clone(), json!({"action": "preflight", "model": "demo-g8d"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(last_pf.lock().unwrap().as_ref().unwrap().max_seq_len, 0);

        let (st, _) = act(gw.clone(), json!({"action": "preflight", "model": "qwen3:8b"})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(last_pf.lock().unwrap().as_ref().unwrap().max_seq_len, 32_768);

        // 2. Explicit `"auto"` accepted on load & set_model_settings (.g8d reconfigure).
        let (st, _) = act(
            gw.clone(),
            json!({"action": "load", "model": "demo-g8d", "role": "default", "ctx": "auto"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(last_deploy.lock().unwrap().as_ref().unwrap().max_seq_len, 0);

        let (st, v) = act(
            gw.clone(),
            json!({"action": "set_model_settings", "model_name": "active", "ctx": "auto"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(v.get("reconfigure_warning").is_none());
        assert_eq!(last_reconf.lock().unwrap().as_ref().unwrap()["max_seq_len"], 0);

        // 3. `set_mode` updates all cascade controls, rejects bad URL, and clears with "auto"/"none".
        let (st, v) = act(
            gw.clone(),
            json!({
                "action": "set_mode",
                "cascade": true,
                "cascade_threshold": 0.78,
                "cascade_max_ms": 12,
                "cascade_fast_role": "fast",
                "cascade_escalate_role": "planner",
                "cascade_url": "http://127.0.0.1:9090/score"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let cfg = &v["routing"]["config"];
        assert_eq!(cfg["enable_calibrated_cascade"], true);
        assert_eq!(cfg["cascade_confidence_threshold"], 0.78);
        assert_eq!(cfg["cascade_max_latency_ms"], 12);
        assert_eq!(cfg["cascade_fast_slot"], "fast");
        assert_eq!(cfg["cascade_escalate_slot"], "planner");
        assert_eq!(cfg["cascade_classifier_url"], "http://127.0.0.1:9090/score");

        let (st_bad, _) = act(
            gw.clone(),
            json!({"action": "set_mode", "cascade_url": "ftp://bad.example/score"}),
        )
        .await;
        assert_eq!(st_bad, StatusCode::BAD_REQUEST);

        let (st_clr, v_clr) = act(
            gw.clone(),
            json!({
                "action": "set_mode",
                "cascade_fast_role": "auto",
                "cascade_escalate_role": "none",
                "cascade_url": "none"
            }),
        )
        .await;
        assert_eq!(st_clr, StatusCode::OK);
        assert!(v_clr["routing"]["config"].get("cascade_fast_slot").is_none());
        assert!(v_clr["routing"]["config"].get("cascade_escalate_slot").is_none());
        assert!(v_clr["routing"]["config"].get("cascade_classifier_url").is_none());

        // 4. ORD-024 two-stop controls accepted & validated in `set_mode`.
        let (st_ts, v_ts) = act(
            gw.clone(),
            json!({
                "action": "set_mode",
                "cascade_two_stop": false,
                "cascade_stop1_pct": 25,
                "cascade_stop2_pct": 60
            }),
        )
        .await;
        assert_eq!(st_ts, StatusCode::OK);
        assert_eq!(v_ts["routing"]["config"]["cascade_two_stop_enabled"], false);
        assert_eq!(v_ts["routing"]["config"]["cascade_stop1_depth_pct"], 25);
        assert_eq!(v_ts["routing"]["config"]["cascade_stop2_depth_pct"], 60);

        let (st_s1_bad, _) = act(
            gw.clone(),
            json!({"action": "set_mode", "cascade_stop1_pct": 10}),
        )
        .await;
        assert_eq!(st_s1_bad, StatusCode::BAD_REQUEST);

        let (st_s2_bad, _) = act(
            gw.clone(),
            json!({"action": "set_mode", "cascade_stop2_pct": 80}),
        )
        .await;
        assert_eq!(st_s2_bad, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn ord024_two_stop_external_payload_temp_cal_floor_and_depth_clamping() {
        use crate::smart_router::RequestSignals;
        use crate::state::{build_external_cascade_payload, parse_external_cascade_response};
        use switchboard_core::routing::{ConfidenceThreshold, SmartRoutingConfig, SmartRuleId};

        let threshold = ConfidenceThreshold::default(); // 0.85

        // 1. T_cal < 1.0 calibration floor softens overconfident head: p=0.90, temperature_cal=0.25 -> ~0.634.
        let (soft_p, soft_meta) = parse_external_cascade_response(
            &json!({
                "confidence": 0.90,
                "temperature_cal": 0.25,
                "tap_depth_pct": 85,
                "tap_layer": 16,
                "coding_engram_recommended": true
            }),
            threshold,
            true,
            33,
            50,
        )
        .expect("softened parse ok");
        assert!(
            (soft_p.as_f64() - 0.634).abs() <= 0.002,
            "expected ~0.634, got {}",
            soft_p.as_f64()
        );
        assert!(soft_meta.temp_floor_clamped);
        assert_eq!(soft_meta.stop_reached, Some(2));
        assert_eq!(soft_meta.tap_depth_pct, Some(67)); // hard <= 67% ceiling!
        assert_eq!(soft_meta.tap_layer, Some(16));
        assert_eq!(soft_meta.coding_engram_recommended, Some(true));

        // 2. Non-finite / <= 0.0 / >= 1.0 `temperature_cal` handled safely without NaN or softening.
        for bad_t in [json!(0.0), json!(-0.5), json!(1.0), json!(1.5), json!("NaN"), json!(null)] {
            let (p_safe, meta_safe) = parse_external_cascade_response(
                &json!({ "p": 0.90, "t_cal": bad_t }),
                threshold,
                true,
                33,
                50,
            )
            .expect("safe parse");
            assert_eq!(p_safe.as_milli(), 900);
            assert!(!meta_safe.temp_floor_clamped);
            assert_eq!(meta_safe.stop_reached, Some(1));
            assert_eq!(meta_safe.tap_depth_pct, Some(33));
        }

        // 3. Single-pass `two_stop` JSON payload includes exact contract fields and <= 67% ceiling.
        let sig = RequestSignals {
            estimated_tokens: 42,
            prompt_preview: "Test prompt".into(),
            turn_count: 1,
            ..RequestSignals::default()
        };
        let payload = build_external_cascade_payload("smart", &sig, threshold, true, 99, 99);
        assert_eq!(payload["threshold"], 0.85);
        assert_eq!(payload["two_stop"]["enabled"], true);
        assert_eq!(payload["two_stop"]["stop1_depth_pct"], 33);
        assert_eq!(payload["two_stop"]["stop1_layer_range"], json!([4, 12]));
        assert_eq!(payload["two_stop"]["stop2_depth_pct"], 67);
        assert_eq!(payload["two_stop"]["stop2_layer_range"], json!([12, 18]));
        assert_eq!(payload["two_stop"]["max_depth_pct"], 67);
        assert_eq!(payload["two_stop"]["early_exit_if_confident"], true);
        assert_eq!(payload["two_stop"]["min_calibration_temp"], 1.0);

        // 4. End-to-end gateway test: external classifier receives single-pass `two_stop` JSON,
        //    returns `p=0.90` with overconfident `temperature_cal=0.25` + `tap_depth_pct=88` ->
        //    Switchboard softens to ~0.634 (< 0.85), clamps depth to 67%, and escalates to Heavy!
        let seen_payload: Arc<std::sync::Mutex<Option<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(None));
        let seen_c = Arc::clone(&seen_payload);
        let classifier = Router::new().route(
            "/two-stop",
            post(move |Json(body): Json<serde_json::Value>| {
                let s = Arc::clone(&seen_c);
                async move {
                    *s.lock().unwrap() = Some(body);
                    Json(json!({
                        "confidence": 0.90,
                        "temperature_cal": 0.25,
                        "stop_reached": 2,
                        "tap_depth_pct": 88,
                        "tap_layer": 16,
                        "coding_engram": true
                    }))
                }
            }),
        );
        let fast_worker = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "cmpl-fast-24",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "fast-7b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "fast"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let heavy_worker = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "cmpl-heavy-24",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "heavy-32b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "heavy"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let (cls_port, _hc) = spawn_axum(classifier).await;
        let (fast_port, _hf) = spawn_axum(fast_worker).await;
        let (heavy_port, _hh) = spawn_axum(heavy_worker).await;

        let state = GatewayState::new(test_config("http://127.0.0.1:9".to_string(), 5));
        let w_fast = make_worker_info("w-fast", "fast-7b", fast_port, Some(SlotAlias::Fast));
        let w_heavy = make_worker_info("w-heavy", "heavy-32b", heavy_port, Some(SlotAlias::Planner));
        state.register_worker("local", &w_fast, true);
        state.register_worker("local", &w_heavy, true);
        state.rebind_worker_slots("local", &w_fast, &[SlotAlias::Fast, SlotAlias::Default]);
        state.rebind_worker_slots("local", &w_heavy, &[SlotAlias::Planner]);

        let updated = state
            .update_routing(
                Some(SmartRoutingConfig {
                    enable_calibrated_cascade: true,
                    cascade_max_latency_ms: 50,
                    cascade_two_stop_enabled: true,
                    cascade_stop1_depth_pct: 99, // clamped -> 33
                    cascade_stop2_depth_pct: 99, // clamped -> 67
                    cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/two-stop")),
                    ..SmartRoutingConfig::default()
                }),
                None,
            )
            .expect("update_routing two-stop");
        assert_eq!(updated.config.cascade_stop1_depth_pct, 33);
        assert_eq!(updated.config.cascade_stop2_depth_pct, 67);

        let gw = build_gateway_router_with_state(state.clone());
        let resp = gw
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "Quick check"}],
                            "stream": false
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["model"], "heavy-32b");

        let sent = seen_payload.lock().unwrap().clone().expect("classifier called");
        assert_eq!(sent["threshold"], 0.85);
        assert_eq!(sent["two_stop"]["enabled"], true);
        assert_eq!(sent["two_stop"]["stop1_depth_pct"], 33);
        assert_eq!(sent["two_stop"]["stop2_depth_pct"], 67);
        assert_eq!(sent["two_stop"]["max_depth_pct"], 67);
        assert_eq!(sent["two_stop"]["min_calibration_temp"], 1.0);

        let last_entry = state.routing_state().feed.into_iter().last().unwrap();
        assert_eq!(last_entry.decision.rule_id, SmartRuleId::CalibratedCascade);
        assert_eq!(last_entry.decision.cascade_stop_reached, Some(2));
        assert_eq!(last_entry.decision.cascade_tap_depth_pct, Some(67));
        assert_eq!(last_entry.decision.cascade_tap_layer, Some(16));
        assert_eq!(last_entry.decision.cascade_coding_engram_recommended, Some(true));
        assert!(last_entry.decision.cascade_confidence.unwrap().as_f64() < 0.85);
        assert!(last_entry.decision.reason.contains("T_cal>=1.0 floor"));
        assert!(last_entry.decision.reason.contains("escalated"));
    }

    #[tokio::test]
    async fn ord033_client_activity_router_endpoint_and_cors_guard() {
        let gw = build_gateway_router(test_config("http://127.0.0.1:1".into(), 5));

        // 1. OPTIONS /v1/chat/completions allows `X-Switchboard-Internal`.
        let opt = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(opt.status(), StatusCode::NO_CONTENT);
        assert!(opt
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|h| h.contains("X-Switchboard-Internal")));

        // 2. Built-in chat request (`X-Switchboard-Internal: builtin-chat`) increments
        //    `builtin_chat_requests` ONLY and never emits an external event.
        let _ = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .header("x-switchboard-internal", "builtin-chat")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");

        // 3. External OpenAI (`/v1/models` from Continue) & Anthropic (`/v1/messages/count_tokens` from Claude Code).
        let _ = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .header(header::USER_AGENT, "Continue/1.0")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        let _ = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages/count_tokens")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::USER_AGENT, "claude-cli/1.0")
                    .body(Body::from(
                        json!({
                            "model": "default",
                            "messages": [{"role": "user", "content": "hi"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");

        // 4. GET /api/client-activity returns sanitized external events, no wildcard CORS,
        //    and enforces loopback DNS-rebinding Host guard.
        let act_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/client-activity")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(act_resp.status(), StatusCode::OK);
        assert!(act_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());
        let act: state::ClientActivityResponse = serde_json::from_slice(
            &act_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("activity json");
        assert_eq!(act.builtin_chat_requests, 1);
        assert_eq!(act.total_external_requests, 2);
        assert_eq!(act.latest_seq, 2);
        assert_eq!(act.events.len(), 2);
        assert_eq!(act.events[0].endpoint, "/v1/models");
        assert_eq!(act.events[0].protocol, "openai");
        assert_eq!(act.events[0].client_hint.as_deref(), Some("continue"));
        assert_eq!(act.events[1].endpoint, "/v1/messages/count_tokens");
        assert_eq!(act.events[1].protocol, "anthropic");
        assert_eq!(act.events[1].client_hint.as_deref(), Some("claude-code"));

        let rebind = gw
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/client-activity")
                    .header(header::HOST, "evil.example:8088")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(rebind.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn ord034_post_routing_client_activity_status_and_no_worker_attribution() {
        let gw = build_gateway_router(test_config("http://127.0.0.1:1".into(), 1));

        // 1. OPTIONS preflight & GET /health are never recorded in client activity,
        //    and CORS_ALLOW_HEADERS exposes X-Client-Name & Anthropic-Client.
        let opt = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/v1/messages")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(opt.status(), StatusCode::NO_CONTENT);
        let allow_hdrs = opt
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(allow_hdrs.contains("X-Client-Name"));
        assert!(allow_hdrs.contains("Anthropic-Client"));

        let health = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/health")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(health.status(), StatusCode::OK);

        // 2. GET /v1/models with 0 workers -> http_status=200, is_chat_completion=false, no_worker_available=true.
        let _ = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer switchboard-openwebui")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");

        // 3. POST /v1/chat/completions with 0 workers -> http_status=404, is_chat_completion=true, no_worker_available=true.
        let chat_404 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer switchboard-cursor")
                    .body(Body::from(
                        json!({
                            "model": "switchboard",
                            "messages": [{"role": "user", "content": "ping"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(chat_404.status(), StatusCode::NOT_FOUND);

        // 4. POST /v1/messages with x-api-key: switchboard-claude & 0 workers -> 404 anthropic claude-code.
        let msg_404 = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-api-key", "switchboard-claude")
                    .body(Body::from(
                        json!({
                            "model": "switchboard",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "ping"}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(msg_404.status(), StatusCode::NOT_FOUND);

        let act_resp = gw
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/client-activity")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        let act: state::ClientActivityResponse = serde_json::from_slice(
            &act_resp.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("activity json");
        assert_eq!(act.total_external_requests, 3);
        assert_eq!(act.events.len(), 3);

        assert_eq!(act.events[0].endpoint, "/v1/models");
        assert_eq!(act.events[0].http_status, 200);
        assert!(!act.events[0].is_chat_completion);
        assert!(act.events[0].no_worker_available);
        assert_eq!(act.events[0].client_hint.as_deref(), Some("open-webui"));

        assert_eq!(act.events[1].endpoint, "/v1/chat/completions");
        assert_eq!(act.events[1].http_status, 404);
        assert!(act.events[1].is_chat_completion);
        assert!(act.events[1].no_worker_available);
        assert_eq!(act.events[1].client_hint.as_deref(), Some("cursor"));

        assert_eq!(act.events[2].endpoint, "/v1/messages");
        assert_eq!(act.events[2].protocol, "anthropic");
        assert_eq!(act.events[2].http_status, 404);
        assert!(act.events[2].is_chat_completion);
        assert!(act.events[2].no_worker_available);
        assert_eq!(act.events[2].client_hint.as_deref(), Some("claude-code"));
    }
}
