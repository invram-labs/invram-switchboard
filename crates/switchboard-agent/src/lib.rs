//! InVRAM Switchboard `:8089` Node Agent (`REQ-11`..`REQ-16`, `REQ-22`..`REQ-24`, `ORD-011`).
//!
//! Serves:
//! - `GET /health` (unauthenticated) -> `200 OK` JSON [`AgentHealthResponse`]
//! - `GET /agent/status` -> live [`AgentStatusResponse`] (3-OS host/GPU telemetry + multi-provider worker roster)
//! - `GET /agent/inventory` & `GET /agent/models` -> allow-listed [`AgentInventoryResponse`] across all providers
//! - `POST /agent/preflight` -> stacked VRAM [`VramPreflightResponse`] (`engram_gpu_vram_mib: 0`)
//! - `POST /agent/deploy` & `POST /agent/load` -> JSON [`DeployResponse`] OR `Accept: text/event-stream` [`DeployBootEvent`] SSE
//! - `POST /agent/reconfigure` -> live `.g8d` worker reconfigure with delta VRAM preflight returning [`DeployResponse`]
//! - `POST /agent/switch-engram` -> live Engram switch returning [`DeployResponse`]
//! - `POST /agent/unload` -> surgical single-worker unload returning `UnloadResponse`
//! - `POST /agent/probe` -> worker health & optional short completion probe returning `ProbeResponse`
//! - `GET /agent/runtime` & `POST /agent/runtime` -> paired `invram-run` runtime status & allow-listed hot-registration
//! - `GET /agent/workers/:worker_id/proxy/*path` & `POST /agent/workers/:worker_id/proxy/*path` ->
//!   authenticated single-port streaming proxy restricted to registered worker IDs and exact
//!   allow-listed OpenAI inference paths (`ORD-011`)
//!
//! Security (`REQ-12`, `ORD-011`):
//! - Constant-time 32-byte Bearer authentication on all `/agent/*` endpoints
//!   whenever non-loopback, token/token-file configured, or peer IP is non-loopback
//! - Strict canonical `PathGuard` containment on allow-listed `model_dirs` / `engram_dirs`
//! - Strict proxy path allow-list with `403 Forbidden` on disallowed paths and `404` on unknown workers

pub mod engine_setup;
pub mod installer;
pub mod inventory;
pub mod platform;
pub mod port_pool;
pub mod providers;
pub mod security;
pub mod transports;

use std::collections::HashSet;
use std::convert::Infallible;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::header::{ACCEPT, CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, normalize_gpu_indices, AgentHealthResponse,
    AgentInventoryResponse, AgentStatusResponse, DeployBootEvent, DeployRequest, DeployResponse,
    PreflightLevel, ProbeRequest, SwitchEngramRequest, UnloadRequest, VramPreflightRequest,
    VramPreflightResponse, WorkerInfo, WorkerState,
};
use switchboard_core::constants::{MAX_SEQ_LEN_AUTO, SWITCHBOARD_VERSION};
use switchboard_core::invram_flags::{parse_max_seq_len_str, EngramMode, EngramSelection};
use switchboard_core::provider::{ModelProvider, ProviderKind};
use switchboard_core::routing::SlotAlias;
use switchboard_core::{ApiErrorResponse, SwitchboardError};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use uuid::Uuid;

use crate::inventory::{
    compute_safetensors_dir_bytes, is_g8d_model_path, read_max_layers_override, scan_inventory,
};
use crate::providers::invram_native::{
    effective_unavailable_vram_mib, DeployError, InvramNativeProvider,
};
pub use crate::providers::invram_native::ReconfigureWorkerRequest;
use crate::providers::llama_cpp::LlamaCppProvider;
use crate::providers::mlx::MlxProvider;
use crate::providers::ollama::OllamaProvider;
use crate::providers::vllm::VllmProvider;
use crate::security::{
    agent_state_dir, discover_local_invram_binary, excluded_dir_reason, extract_peer_ip,
    is_forbidden_system_root, path_excluded_component_reason, resolve_allowed_runtime_binary,
    resolve_invram_binary, user_home_dir_opt, AgentAuth, AgentPathGuards,
};

/// Upper bound on proxied request body size (64 MiB, covering audio multipart uploads).
const PROXY_MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_LOAD_MAX_SEQ_LEN: u32 = 32_768;
const RUNTIME_VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const AUTO_DISCOVERY_THROTTLE: Duration = Duration::from_secs(5);
const MAX_MODEL_DISCOVERY_DEPTH: usize = 3;
const MAX_MODEL_DISCOVERY_DIRS: usize = 1_500;
const MODEL_DISCOVERY_BUDGET: Duration = Duration::from_millis(240);

/// Response returned by `GET /agent/model-dirs` (`ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentModelDirsResponse {
    pub model_dirs: Vec<String>,
}

/// Request payload for `POST /agent/model-dirs` (`ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddModelDirRequest {
    pub path: String,
}

/// Response returned by `POST /agent/model-dirs` (`ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddModelDirResponse {
    pub added: String,
    pub model_dirs: Vec<String>,
    pub discovered_models: usize,
}

/// Runtime pairing status returned by `GET /agent/runtime` and `POST /agent/runtime` (`ORD-015`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRuntimeStatusResponse {
    pub installed: bool,
    pub binary_path: Option<String>,
    pub version: Option<String>,
    pub sha256: Option<String>,
    #[serde(default)]
    pub supports_multi_gpu: bool,
}

/// Request payload for hot-pairing a verified local `invram-run` binary (`POST /agent/runtime`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterRuntimeRequest {
    pub binary_path: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum AgentLoadEngram {
    Structured(EngramSelection),
    Shorthand(String),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum BoolOrToggle {
    Bool(bool),
    Text(String),
}

/// Flexible `max_seq_len` input accepted by `POST /agent/load` (`"auto"`, numeric string, or `u32`).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MaxSeqLenInput {
    Number(u32),
    Text(String),
}

/// Ergonomic + canonical request payload accepted by `POST /agent/load` (`ORD-015`, `ORD-022`).
#[derive(Debug, Clone, Deserialize)]
pub struct AgentLoadRequest {
    #[serde(default = "default_load_provider")]
    pub provider: ProviderKind,
    #[serde(alias = "model")]
    pub model_path: String,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default, alias = "gpu")]
    pub gpu_index: u32,
    #[serde(default, alias = "gpus")]
    pub gpu_indices: Vec<u32>,
    #[serde(default)]
    pub slot: Option<SlotAlias>,
    #[serde(default)]
    engram: Option<AgentLoadEngram>,
    #[serde(default)]
    pub engram_mode: Option<String>,
    #[serde(default, alias = "kv_len")]
    pub max_seq_len: Option<MaxSeqLenInput>,
    #[serde(default)]
    mtp: Option<BoolOrToggle>,
    #[serde(default)]
    pub mtp_k: Option<u32>,
    #[serde(default)]
    pub mtp_vocab_limit: Option<u32>,
    #[serde(default)]
    pub no_think: bool,
    #[serde(default)]
    pub cubin_dir: Option<String>,
    #[serde(default = "default_true")]
    pub allow_multi_model: bool,
}

const fn default_load_provider() -> ProviderKind {
    ProviderKind::InvramNative
}

const fn default_true() -> bool {
    true
}

/// Configuration passed to [`build_agent_router`] and [`run_agent`].
#[derive(Debug, Clone)]
pub struct AgentServerConfig {
    pub host: String,
    pub port: u16,
    pub bearer_token: Option<String>,
    pub token_file: Option<PathBuf>,
    pub model_dirs: Vec<PathBuf>,
    pub engram_dirs: Vec<PathBuf>,
    pub invram_bin: Option<PathBuf>,
}

#[derive(Clone)]
struct AgentState {
    node_id: String,
    started_at: Instant,
    auth: Arc<AgentAuth>,
    invram: Arc<InvramNativeProvider>,
    ollama: Arc<OllamaProvider>,
    llama_cpp: Arc<LlamaCppProvider>,
    vllm: Arc<VllmProvider>,
    mlx: Arc<MlxProvider>,
    proxy_client: reqwest::Client,
    auto_discover_live: bool,
    last_auto_discovery: Arc<Mutex<Option<Instant>>>,
}

impl AgentState {
    fn total_worker_count(&self) -> usize {
        self.invram.worker_count()
            + self.ollama.worker_count()
            + self.llama_cpp.worker_count()
            + self.vllm.worker_count()
            + self.mlx.worker_count()
    }

    fn resolve_worker_base_url(&self, worker_id: &str) -> Option<String> {
        self.invram
            .worker_base_url(worker_id)
            .or_else(|| self.ollama.worker_base_url(worker_id))
            .or_else(|| self.llama_cpp.worker_base_url(worker_id))
            .or_else(|| self.vllm.worker_base_url(worker_id))
            .or_else(|| self.mlx.worker_base_url(worker_id))
    }

    async fn deploy_external(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        match req.provider {
            ProviderKind::Ollama => self.ollama.deploy(req).await,
            ProviderKind::LlamaCpp => self.llama_cpp.deploy(req).await,
            ProviderKind::Vllm => self.vllm.deploy(req).await,
            ProviderKind::Mlx => self.mlx.deploy(req).await,
            ProviderKind::InvramNative => self.invram.deploy(req).await,
        }
    }

    fn run_auto_discovery_sync(&self) {
        let guards = self.invram.guards();
        discover_saved_model_dirs(guards);

        let cur_configured = self.invram.configured_bin();
        let is_valid_bin = cur_configured.as_ref().is_some_and(|p| p.is_file());
        if is_valid_bin {
            if let Some(ref bin) = cur_configured {
                guards.register_invram_binary_cubin_dirs(bin);
            }
        } else if std::env::var_os("SWITCHBOARD_INVRAM_BIN").is_some() {
            if let Ok(env_bin) = resolve_invram_binary(None) {
                guards.register_invram_binary_cubin_dirs(&env_bin);
            }
        } else if let Some(discovered_bin) = paired_runtime(&agent_state_dir())
            .or_else(discover_local_invram_binary)
            .or_else(legacy_installed_runtime)
        {
            guards.register_invram_binary_cubin_dirs(&discovered_bin);
            self.invram.set_configured_bin(Some(discovered_bin));
        }
    }

    async fn refresh_auto_discovery_if_due(&self) {
        if !self.auto_discover_live {
            return;
        }
        {
            let mut last = self.last_auto_discovery.lock();
            if let Some(prev) = *last {
                if prev.elapsed() < AUTO_DISCOVERY_THROTTLE {
                    return;
                }
            }
            *last = Some(Instant::now());
        }
        let cloned = self.clone();
        let _ = tokio::task::spawn_blocking(move || {
            cloned.run_auto_discovery_sync();
        })
        .await;
    }
}

/// Build the Axum [`Router`] for the `:8089` Switchboard Node Agent (`auto_discover_live = false`
/// so isolated unit tests remain 100% deterministic).
///
/// Works cleanly both when served via `into_make_service_with_connect_info::<SocketAddr>()`
/// in [`run_agent`] and when exercised directly via `tower::ServiceExt::oneshot` in tests.
pub fn build_agent_router(config: AgentServerConfig) -> Result<Router, SwitchboardError> {
    build_agent_router_with_options(config, false)
}

/// Build the Axum [`Router`] for the `:8089` Switchboard Node Agent with optional live
/// local `.g8d`/`.gguf` & native `invram-run` auto-discovery (`ORD-028`).
pub fn build_agent_router_with_options(
    config: AgentServerConfig,
    auto_discover_live: bool,
) -> Result<Router, SwitchboardError> {
    let auth = Arc::new(AgentAuth::from_config(&config)?);
    let guards = AgentPathGuards::new(
        config.model_dirs.clone(),
        config.engram_dirs.clone(),
        config.invram_bin.as_deref(),
    );
    let invram = Arc::new(InvramNativeProvider::new(
        guards.clone(),
        config.invram_bin.clone(),
    )?);
    let ollama = Arc::new(OllamaProvider::from_env()?);
    let llama_cpp = Arc::new(LlamaCppProvider::from_env(guards.clone(), invram.port_pool())?);
    let vllm_bin = std::env::var_os("SWITCHBOARD_VLLM_BIN")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let vllm = Arc::new(
        VllmProvider::from_env()?.with_managed_runtime(guards, invram.port_pool(), vllm_bin),
    );
    let mlx = Arc::new(MlxProvider::from_env()?);
    let proxy_client = providers::build_non_pooling_client()?;

    let host_info = platform::collect_host_telemetry();
    let node_id = if host_info.hostname.is_empty() {
        "local".to_string()
    } else {
        host_info.hostname
    };

    let state = AgentState {
        node_id,
        started_at: Instant::now(),
        auth,
        invram,
        ollama,
        llama_cpp,
        vllm,
        mlx,
        proxy_client,
        auto_discover_live,
        last_auto_discovery: Arc::new(Mutex::new(None)),
    };

    if auto_discover_live {
        state.run_auto_discovery_sync();
        *state.last_auto_discovery.lock() = Some(Instant::now());
    }

    build_router_with_state(state)
}

fn build_router_with_state(state: AgentState) -> Result<Router, SwitchboardError> {
    let protected = Router::new()
        .route("/agent/status", get(agent_status))
        .route("/agent/inventory", get(agent_inventory))
        .route("/agent/models", get(agent_inventory))
        .route(
            "/agent/model-dirs",
            get(agent_get_model_dirs).post(agent_add_model_dir),
        )
        .route("/agent/preflight", post(agent_preflight))
        .route("/agent/deploy", post(agent_deploy))
        .route("/agent/load", post(agent_load))
        .route("/agent/reconfigure", post(agent_reconfigure))
        .route("/agent/switch-engram", post(agent_switch_engram))
        .route("/agent/unload", post(agent_unload))
        .route("/agent/probe", post(agent_probe))
        .route(
            "/agent/runtime/setup",
            post(engine_setup::setup).layer(axum::Extension(engine_setup::SetupSlot::default())),
        )
        .route(
            "/agent/runtime",
            get(agent_runtime_status).post(agent_runtime_register),
        )
        .route(
            "/agent/workers/:worker_id/proxy/*path",
            get(agent_worker_proxy).post(agent_worker_proxy),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_agent_auth,
        ));

    let router = Router::new()
        .route("/health", get(agent_health))
        .merge(protected)
        .with_state(state);

    Ok(router)
}

/// Bind and run the `:8089` Switchboard Node Agent HTTP server.
///
/// Uses `TcpListener::bind((config.host.as_str(), config.port))` for clean IPv4/IPv6
/// handling and injects `ConnectInfo<SocketAddr>` so remote peer IPs are always
/// authenticated.
///
/// When running as a live CLI daemon (and unless `SWITCHBOARD_STRICT_MODEL_DIRS=1`),
/// auto-discovers saved local `.g8d`/`.gguf`/Safetensors folders and native `invram-run` binaries.
pub async fn run_agent(config: AgentServerConfig) -> Result<(), SwitchboardError> {
    run_agent_with_shutdown(config, std::future::pending()).await
}

/// Bind and run the `:8089` Switchboard Node Agent HTTP server with a custom
/// graceful shutdown signal (`ORD-025`, `ORD-028`).
pub async fn run_agent_with_shutdown<F>(
    mut config: AgentServerConfig,
    shutdown: F,
) -> Result<(), SwitchboardError>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let auto_discover_live =
        std::env::var("SWITCHBOARD_STRICT_MODEL_DIRS").ok().as_deref() != Some("1");
    if auto_discover_live {
        append_standard_user_model_dirs(&mut config.model_dirs);
    }

    let bind_host = config.host.clone();
    let bind_port = config.port;
    let router = build_agent_router_with_options(config, auto_discover_live)?;
    let listener = TcpListener::bind((bind_host.as_str(), bind_port)).await?;
    let local_addr = listener.local_addr()?;

    let backend = platform::active_backend_info();
    tracing::info!(
        addr = %local_addr,
        os = backend.os,
        arch = backend.arch,
        telemetry = backend.gpu_telemetry_backend,
        supervision = backend.supervision_backend,
        "switchboard node agent listening"
    );

    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await?;
    Ok(())
}

fn append_standard_user_model_dirs(model_dirs: &mut Vec<PathBuf>) {
    let mut candidates = Vec::new();
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home_path = PathBuf::from(home);
        candidates.push(home_path.join("models"));
        candidates.push(home_path.join("Models"));
        candidates.push(home_path.join(".lmstudio").join("models"));
        candidates.push(home_path.join(".cache").join("huggingface").join("hub"));
        candidates.push(home_path.join(".cache").join("invram").join("models"));
    }
    #[cfg(unix)]
    {
        candidates.push(PathBuf::from("/models"));
    }

    for candidate in candidates {
        if !candidate.is_dir() {
            continue;
        }
        let canon = fs::canonicalize(&candidate).unwrap_or(candidate);
        let already_present = model_dirs.iter().any(|existing| {
            fs::canonicalize(existing)
                .map(|c| c == canon)
                .unwrap_or_else(|_| *existing == canon)
        });
        if !already_present {
            model_dirs.push(canon);
        }
    }
}

async fn require_agent_auth(
    State(state): State<AgentState>,
    request: Request,
    next: Next,
) -> Response {
    let peer_ip = extract_peer_ip(request.extensions());
    if let Err(err) = state.auth.verify_request(request.headers(), peer_ip) {
        return error_response(err);
    }
    next.run(request).await
}

async fn agent_health(State(state): State<AgentState>) -> Json<AgentHealthResponse> {
    let backend = platform::active_backend_info();
    Json(AgentHealthResponse {
        status: "ok".to_string(),
        version: SWITCHBOARD_VERSION.to_string(),
        os: backend.os.to_string(),
        arch: backend.arch.to_string(),
        auth_required: state.auth.auth_required(),
        worker_count: state.total_worker_count(),
    })
}

async fn agent_status(State(state): State<AgentState>) -> Json<AgentStatusResponse> {
    let host = platform::collect_host_telemetry();
    let gpus = state.invram.collect_gpus();

    let (invram_w, ollama_w, llama_w, vllm_w, mlx_w) = tokio::join!(
        state.invram.list_workers_with_live_health(),
        state.ollama.list_workers(),
        state.llama_cpp.list_workers(),
        state.vllm.list_workers(),
        state.mlx.list_workers(),
    );

    let mut workers = invram_w;
    if let Ok(w) = ollama_w {
        workers.extend(w);
    }
    if let Ok(w) = llama_w {
        workers.extend(w);
    }
    if let Ok(w) = vllm_w {
        workers.extend(w);
    }
    if let Ok(w) = mlx_w {
        workers.extend(w);
    }
    workers.sort_by_key(|w| w.started_at_ms);

    Json(AgentStatusResponse {
        node_id: state.node_id.clone(),
        version: SWITCHBOARD_VERSION.to_string(),
        host,
        gpus,
        workers,
        uptime_secs: state.started_at.elapsed().as_secs(),
    })
}

fn persisted_model_dirs_file_path() -> PathBuf {
    agent_state_dir().join("model_dirs.json")
}

fn load_persisted_model_dirs() -> Vec<PathBuf> {
    let path = persisted_model_dirs_file_path();
    let Ok(bytes) = fs::read(&path) else {
        return Vec::new();
    };
    if let Ok(resp) = serde_json::from_slice::<AgentModelDirsResponse>(&bytes) {
        return resp.model_dirs.into_iter().map(PathBuf::from).collect();
    }
    if let Ok(list) = serde_json::from_slice::<Vec<String>>(&bytes) {
        return list.into_iter().map(PathBuf::from).collect();
    }
    Vec::new()
}

fn save_persisted_model_dir(added_canonical: &Path) -> std::io::Result<()> {
    let mut existing = load_persisted_model_dirs();
    if !existing.iter().any(|p| p == added_canonical) {
        existing.push(added_canonical.to_path_buf());
    }
    let payload = serde_json::to_vec_pretty(&AgentModelDirsResponse {
        model_dirs: existing
            .into_iter()
            .map(|p| p.display().to_string())
            .collect(),
    })
    .map_err(std::io::Error::other)?;

    write_agent_state(&agent_state_dir(), "model_dirs.json", &payload)
}

// Revalidate the stored selection against the current install roots on each
// startup. The explicit CLI and environment overrides take precedence.
fn paired_runtime(dir: &Path) -> Option<PathBuf> {
    let raw = fs::read(dir.join("runtime.json")).ok()?;
    let saved: PathBuf = serde_json::from_slice(&raw).ok()?;
    let valid = resolve_allowed_runtime_binary(&saved).ok()?;
    (saved == valid).then_some(valid)
}

fn save_paired_runtime(dir: &Path, binary: &Path) -> std::io::Result<()> {
    let payload = serde_json::to_vec(binary).map_err(std::io::Error::other)?;
    write_agent_state(dir, "runtime.json", &payload)
}

// Older releases installed <bundle>/<platform>/invram-run without saving a
// selection. Limit the deeper search to our own checksum-named bundle folders.
fn legacy_installed_runtime() -> Option<PathBuf> {
    let mut bundles = Vec::new();
    for root in security::allowed_runtime_install_dirs() {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten().take(512) {
            let name = entry.file_name();
            let Some(hash) = name.to_str().and_then(|s| s.strip_prefix("invram_run-")) else {
                continue;
            };
            if hash.len() == 12
                && hash.bytes().all(|c| c.is_ascii_hexdigit())
                && entry.file_type().is_ok_and(|t| t.is_dir())
            {
                bundles.push(entry.path());
            }
        }
    }
    let path = security::discover_invram_binary_in_roots(&bundles)?;
    resolve_allowed_runtime_binary(&path).ok()
}

fn write_agent_state(dir: &Path, file_name: &str, payload: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    let target = dir.join(file_name);
    let tmp = dir.join(format!(".{file_name}.tmp.{}", Uuid::new_v4()));
    {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
        if let Err(err) = file.write_all(payload).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    }
    if let Err(err) = fs::rename(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

fn should_skip_model_walk_subdir(name: &str) -> bool {
    if name.is_empty() || name.starts_with('.') || excluded_dir_reason(name).is_some() {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("venv") {
        return true;
    }
    matches!(
        lower.as_str(),
        ".git"
            | "target"
            | "node_modules"
            | "blobs"
            | "refs"
            | "appdata"
            | "library"
            | "proc"
            | "sys"
            | "dev"
            | "etc"
            | "var"
            | "usr"
    )
}

fn has_ext_ci(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

#[must_use]
fn default_safe_model_target_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = user_home_dir_opt() {
        roots.push(home);
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        roots.push(PathBuf::from(local_app_data));
    }
    #[cfg(unix)]
    {
        for p in ["/models", "/mnt", "/media", "/opt"] {
            roots.push(PathBuf::from(p));
        }
    }
    roots
}

/// Bounded (`<250 ms`, `depth <= 3`, `max_dirs <= 1,500`) directory walk discovering
/// model folders containing `*.g8d`, `*.gguf`, or (`config.json` + `*.safetensors`) across
/// `roots`, plus safe canonical target parents for symlinked `.g8d`/`.gguf` files strictly
/// contained inside `safe_target_roots` (`ORD-028`).
pub fn discover_model_dirs_in_roots(
    roots: &[PathBuf],
    safe_target_roots: &[PathBuf],
    guards: &AgentPathGuards,
) {
    let started = Instant::now();
    let canon_safe_roots: Vec<PathBuf> = safe_target_roots
        .iter()
        .filter(|r| !is_forbidden_system_root(r) && path_excluded_component_reason(r).is_none())
        .filter_map(|r| fs::canonicalize(r).ok())
        .filter(|c| {
            c.is_dir()
                && !is_forbidden_system_root(c)
                && path_excluded_component_reason(c).is_none()
        })
        .collect();

    let mut visited_count = 0usize;
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn walk_model_root(
        dir: &Path,
        depth: usize,
        started: Instant,
        visited_count: &mut usize,
        visited_dirs: &mut HashSet<PathBuf>,
        canon_safe_roots: &[PathBuf],
        guards: &AgentPathGuards,
    ) {
        if depth > MAX_MODEL_DISCOVERY_DEPTH
            || *visited_count >= MAX_MODEL_DISCOVERY_DIRS
            || started.elapsed() >= MODEL_DISCOVERY_BUDGET
        {
            return;
        }
        if is_forbidden_system_root(dir) || path_excluded_component_reason(dir).is_some() {
            return;
        }
        let Ok(canon_dir) = fs::canonicalize(dir) else {
            return;
        };
        if !canon_dir.is_dir()
            || is_forbidden_system_root(&canon_dir)
            || path_excluded_component_reason(&canon_dir).is_some()
        {
            return;
        }
        if !visited_dirs.insert(canon_dir.clone()) {
            return;
        }
        *visited_count += 1;

        let Ok(entries) = fs::read_dir(&canon_dir) else {
            return;
        };

        let mut qualifies = false;
        let mut has_config_json = false;
        let mut has_safetensors = false;
        let mut subdirs = Vec::new();

        for entry in entries.flatten() {
            if started.elapsed() >= MODEL_DISCOVERY_BUDGET {
                break;
            }
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            if name_str.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };

            if ft.is_file() {
                if has_ext_ci(&path, "g8d") || has_ext_ci(&path, "gguf") {
                    qualifies = true;
                } else if has_ext_ci(&path, "safetensors") {
                    has_safetensors = true;
                } else if name_str == "config.json" {
                    has_config_json = true;
                }
            } else if ft.is_symlink() {
                let Ok(canon_target) = fs::canonicalize(&path) else {
                    continue;
                };
                if path_excluded_component_reason(&canon_target).is_some()
                    || is_forbidden_system_root(&canon_target)
                {
                    continue;
                }
                let target_is_safe = canon_safe_roots
                    .iter()
                    .any(|safe| canon_target.starts_with(safe));
                if !target_is_safe {
                    continue;
                }

                if canon_target.is_file() {
                    let is_g8d_or_gguf = has_ext_ci(&path, "g8d")
                        || has_ext_ci(&path, "gguf")
                        || has_ext_ci(&canon_target, "g8d")
                        || has_ext_ci(&canon_target, "gguf");
                    let is_st =
                        has_ext_ci(&path, "safetensors") || has_ext_ci(&canon_target, "safetensors");
                    if is_g8d_or_gguf {
                        qualifies = true;
                        if let Some(target_parent) = canon_target.parent() {
                            let _ = guards.add_model_dir(target_parent);
                        }
                    } else if is_st {
                        has_safetensors = true;
                        if let Some(target_parent) = canon_target.parent() {
                            let _ = guards.add_model_dir(target_parent);
                        }
                    } else if name_str == "config.json" {
                        has_config_json = true;
                    }
                } else if canon_target.is_dir()
                    && depth < MAX_MODEL_DISCOVERY_DEPTH
                    && !should_skip_model_walk_subdir(&name_str)
                {
                    subdirs.push(canon_target);
                }
            } else if ft.is_dir()
                && depth < MAX_MODEL_DISCOVERY_DEPTH
                && !should_skip_model_walk_subdir(&name_str)
            {
                subdirs.push(path);
            }
        }

        if qualifies || (has_config_json && has_safetensors) {
            let _ = guards.add_model_dir(&canon_dir);
        }

        for sub in subdirs {
            if *visited_count >= MAX_MODEL_DISCOVERY_DIRS
                || started.elapsed() >= MODEL_DISCOVERY_BUDGET
            {
                break;
            }
            walk_model_root(
                &sub,
                depth + 1,
                started,
                visited_count,
                visited_dirs,
                canon_safe_roots,
                guards,
            );
        }
    }

    for root in roots {
        if visited_count >= MAX_MODEL_DISCOVERY_DIRS
            || started.elapsed() >= MODEL_DISCOVERY_BUDGET
        {
            break;
        }
        if root.is_dir() {
            walk_model_root(
                root,
                0,
                started,
                &mut visited_count,
                &mut visited_dirs,
                &canon_safe_roots,
                guards,
            );
        }
    }
}

/// Auto-discover saved local `.g8d`, `.gguf`, and HuggingFace/Safetensors model directories
/// across standard user/system model roots plus persisted `<state_dir>/model_dirs.json` (`ORD-028`).
pub fn discover_saved_model_dirs(guards: &AgentPathGuards) {
    let mut roots = Vec::new();

    // 1. Restore any persisted user-added folders first.
    for persisted in load_persisted_model_dirs() {
        if persisted.is_dir() {
            let _ = guards.add_model_dir(&persisted);
            roots.push(persisted);
        }
    }

    // 2. High-priority standard user model locations.
    if let Some(home) = user_home_dir_opt() {
        for cand in [
            home.join("models"),
            home.join("Models"),
            home.join("Downloads"),
            home.join("Desktop"),
            home.join(".lmstudio").join("models"),
            home.join(".cache").join("huggingface").join("hub"),
            home.join(".cache").join("invram"),
        ] {
            if cand.is_dir() {
                roots.push(cand);
            }
        }
    }

    #[cfg(unix)]
    {
        let sys_models = PathBuf::from("/models");
        if sys_models.is_dir() {
            roots.push(sys_models);
        }
    }

    // 3. Non-hidden direct `$HOME` / `%USERPROFILE%` subdirectories.
    if let Some(home) = user_home_dir_opt() {
        if let Ok(entries) = fs::read_dir(&home) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if should_skip_model_walk_subdir(&name_str) {
                    continue;
                }
                let sub = entry.path();
                if sub.is_dir() && !roots.contains(&sub) {
                    roots.push(sub);
                }
            }
        }
    }

    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        let lad = PathBuf::from(local_app_data);
        if lad.is_dir() {
            roots.push(lad);
        }
    }

    #[cfg(unix)]
    {
        for p in ["/mnt", "/media", "/opt"] {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                roots.push(pb);
            }
        }
    }

    let safe_targets = default_safe_model_target_roots();
    discover_model_dirs_in_roots(&roots, &safe_targets, guards);
}

async fn agent_inventory(State(state): State<AgentState>) -> Json<AgentInventoryResponse> {
    state.refresh_auto_discovery_if_due().await;
    let max_layers = read_max_layers_override();
    let configured_bin = state.invram.configured_bin();
    let mut inv = scan_inventory(
        state.invram.guards(),
        configured_bin.as_deref(),
        max_layers,
    );
    for m in &mut inv.models {
        if m.provider == ProviderKind::InvramNative
            && providers::invram_native::check_invram_runner_pack_compatibility(Path::new(&m.path))
                .is_err()
        {
            m.supports_engram = false;
        }
    }

    let (ollama_res, llama_res, vllm_res, mlx_res, ollama_up, llama_up) = tokio::join!(
        state.ollama.discover_models(),
        state.llama_cpp.discover_models(),
        state.vllm.discover_models(),
        state.mlx.discover_models(),
        state.ollama.is_reachable(),
        state.llama_cpp.is_available(),
    );

    let ollama_models = ollama_res.unwrap_or_default();
    let llama_models = llama_res.unwrap_or_default();
    let vllm_models = vllm_res.unwrap_or_default();
    let mlx_models = mlx_res.unwrap_or_default();

    if ollama_up || !ollama_models.is_empty() {
        inv.available_providers.push(ProviderKind::Ollama);
    }
    if llama_up || !llama_models.is_empty() {
        inv.available_providers.push(ProviderKind::LlamaCpp);
    }
    if !vllm_models.is_empty() {
        inv.available_providers.push(ProviderKind::Vllm);
    }
    if !mlx_models.is_empty() {
        inv.available_providers.push(ProviderKind::Mlx);
    }

    inv.models.extend(ollama_models);
    inv.models.extend(llama_models);
    inv.models.extend(vllm_models);
    inv.models.extend(mlx_models);
    inv.models
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));

    Json(inv)
}

/// Model-size-proportional KV cache VRAM preflight estimate for non-`.g8d`
/// external formats (`.gguf`, Safetensors, and `Ollama` tags) (`ORD-029`).
#[must_use]
pub fn estimate_external_kv_cache_mib(estimated_weights_mib: u64, effective_seq_len: u32) -> u64 {
    let seq = u64::from(effective_seq_len.max(1024));
    let weight_factor = estimated_weights_mib.clamp(1024, 65_536).saturating_add(2048);
    let kv = seq.saturating_mul(weight_factor) / (4096 * 36);
    kv.max(64)
}

async fn agent_preflight(
    State(state): State<AgentState>,
    Json(req): Json<VramPreflightRequest>,
) -> Response {
    match evaluate_universal_preflight(&state, &req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => error_response(err),
    }
}

async fn evaluate_universal_preflight(
    state: &AgentState,
    req: &VramPreflightRequest,
) -> Result<VramPreflightResponse, SwitchboardError> {
    let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
    let compact_indices = compact_gpu_indices_field(&indices);
    let raw = req.model_path.trim();
    let lower = raw.to_ascii_lowercase();

    // Case A: Running HTTP(S) inference server attach (`http://` or `https://`).
    if lower.starts_with("http://") || lower.starts_with("https://") {
        let _ = providers::parse_endpoint_url(raw)?;
        let gpus = state.invram.collect_gpus();
        let (gpu_total_mib, currently_used_mib) = indices
            .iter()
            .filter_map(|&idx| gpus.iter().find(|g| g.index == idx))
            .fold((0u64, 0u64), |(tot, used), g| {
                (
                    tot.saturating_add(g.total_vram_mib),
                    used.saturating_add(effective_unavailable_vram_mib(g)),
                )
            });
        return Ok(VramPreflightResponse {
            level: PreflightLevel::Green,
            gpu_index: indices[0],
            gpu_indices: compact_indices,
            gpu_total_mib,
            currently_used_mib,
            estimated_weights_mib: 0,
            estimated_kv_mib: 0,
            engram_gpu_vram_mib: 0,
            projected_total_mib: currently_used_mib,
            projected_free_mib: (gpu_total_mib as i64) - (currently_used_mib as i64),
            conflicting_worker_ids: Vec::new(),
            message: "Attaching to running inference server (0 additional GPU VRAM allocated by Switchboard)".to_string(),
        });
    }

    // Case B: Filesystem path candidate — MUST pass canonical `PathGuard` containment (`403` on escape/missing).
    if is_filesystem_path_candidate(raw) {
        let canonical = state.invram.guards().resolve_model(Path::new(raw))?;
        if is_g8d_model_path(&canonical) {
            return state.invram.preflight(req);
        }

        let gpus = state.invram.collect_gpus();
        let mut matched_gpus = Vec::with_capacity(indices.len());
        for &idx in &indices {
            let gpu = gpus
                .iter()
                .find(|g| g.index == idx)
                .cloned()
                .ok_or_else(|| {
                    SwitchboardError::NotFound(format!("GPU index {idx} not found on this node"))
                })?;
            matched_gpus.push(gpu);
        }

        let bytes = if canonical.is_file() {
            fs::metadata(&canonical).map(|m| m.len()).unwrap_or(0)
        } else {
            compute_safetensors_dir_bytes(&canonical)
        };
        let estimated_weights_mib = bytes.div_ceil(1024 * 1024).max(256);
        let effective_seq_len = if req.max_seq_len == MAX_SEQ_LEN_AUTO {
            8192
        } else {
            req.max_seq_len
        };
        let estimated_kv_mib =
            estimate_external_kv_cache_mib(estimated_weights_mib, effective_seq_len);
        let conflicting_worker_ids = active_gpu_worker_ids(state, &indices).await;

        if indices.len() > 1 {
            let gpu_total_mib = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
            let currently_used_mib = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
            let min_per_gpu_free_mib = matched_gpus
                .iter()
                .map(|g| g.free_vram_mib)
                .min()
                .unwrap_or(0);
            return Ok(VramPreflightResponse::evaluate_pooled(
                &indices,
                gpu_total_mib,
                currently_used_mib,
                min_per_gpu_free_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            ));
        }

        let gpu = &matched_gpus[0];
        return Ok(VramPreflightResponse::evaluate(
            indices[0],
            gpu.total_vram_mib,
            effective_unavailable_vram_mib(gpu),
            estimated_weights_mib,
            estimated_kv_mib,
            conflicting_worker_ids,
        ));
    }

    // Case C: Clean model tag or repo ID (e.g. `qwen2.5-coder:7b` or `mlx-community/Qwen2.5-7B-4bit`).
    let (ollama_res, vllm_res, mlx_res) = tokio::join!(
        state.ollama.discover_models(),
        state.vllm.discover_models(),
        state.mlx.discover_models(),
    );
    let ollama_models = ollama_res.unwrap_or_default();
    let vllm_models = vllm_res.unwrap_or_default();
    let mlx_models = mlx_res.unwrap_or_default();

    let gpus = state.invram.collect_gpus();
    let matched_gpus: Vec<_> = indices
        .iter()
        .filter_map(|&idx| gpus.iter().find(|g| g.index == idx).cloned())
        .collect();

    if let Some(matched) = ollama_models.iter().find(|m| {
        m.name == raw
            || m.name == format!("{raw}:latest")
            || m.name.strip_suffix(":latest") == Some(raw)
    }) {
        let estimated_weights_mib = matched.estimated_vram_mib;
        let effective_seq_len = if req.max_seq_len == MAX_SEQ_LEN_AUTO {
            8192
        } else {
            req.max_seq_len
        };
        let estimated_kv_mib =
            estimate_external_kv_cache_mib(estimated_weights_mib, effective_seq_len);
        if !matched_gpus.is_empty() {
            let conflicting_worker_ids = active_gpu_worker_ids(state, &indices).await;
            if indices.len() > 1 {
                let gpu_total_mib = matched_gpus
                    .iter()
                    .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
                let currently_used_mib = matched_gpus
                    .iter()
                    .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
                let min_per_gpu_free_mib = matched_gpus
                    .iter()
                    .map(|g| g.free_vram_mib)
                    .min()
                    .unwrap_or(0);
                return Ok(VramPreflightResponse::evaluate_pooled(
                    &indices,
                    gpu_total_mib,
                    currently_used_mib,
                    min_per_gpu_free_mib,
                    estimated_weights_mib,
                    estimated_kv_mib,
                    conflicting_worker_ids,
                ));
            }
            let gpu = &matched_gpus[0];
            return Ok(VramPreflightResponse::evaluate(
                indices[0],
                gpu.total_vram_mib,
                effective_unavailable_vram_mib(gpu),
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            ));
        }
        return Ok(VramPreflightResponse {
            level: PreflightLevel::Green,
            gpu_index: indices[0],
            gpu_indices: compact_indices,
            gpu_total_mib: 0,
            currently_used_mib: 0,
            estimated_weights_mib,
            estimated_kv_mib,
            engram_gpu_vram_mib: 0,
            projected_total_mib: estimated_weights_mib.saturating_add(estimated_kv_mib),
            projected_free_mib: 0,
            conflicting_worker_ids: Vec::new(),
            message: format!(
                "Ollama model `{raw}` matched; Ollama manages GPU/RAM placement on this host"
            ),
        });
    }

    let (gpu_total_mib, currently_used_mib) = matched_gpus.iter().fold((0u64, 0u64), |(t, u), g| {
        (
            t.saturating_add(g.total_vram_mib),
            u.saturating_add(effective_unavailable_vram_mib(g)),
        )
    });

    let running_match = vllm_models
        .iter()
        .chain(mlx_models.iter())
        .any(|m| m.name == raw || m.id == raw);
    let message = if running_match {
        "Attaching to running inference server (0 additional GPU VRAM allocated by Switchboard)"
            .to_string()
    } else {
        "External inference engine manages GPU VRAM allocation for this model tag".to_string()
    };

    Ok(VramPreflightResponse {
        level: PreflightLevel::Green,
        gpu_index: indices[0],
        gpu_indices: compact_indices,
        gpu_total_mib,
        currently_used_mib,
        estimated_weights_mib: 0,
        estimated_kv_mib: 0,
        engram_gpu_vram_mib: 0,
        projected_total_mib: currently_used_mib,
        projected_free_mib: (gpu_total_mib as i64) - (currently_used_mib as i64),
        conflicting_worker_ids: Vec::new(),
        message,
    })
}

fn is_filesystem_path_candidate(raw: &str) -> bool {
    if raw.is_empty() {
        return true;
    }
    if raw.starts_with('/')
        || raw.starts_with('.')
        || raw.starts_with('~')
        || raw.starts_with('\\')
        || raw.contains("..")
        || raw.contains('\\')
    {
        return true;
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return true;
    }
    let lower = raw.to_ascii_lowercase();
    lower.ends_with(".g8d")
        || lower.ends_with(".gguf")
        || lower.ends_with(".bin")
        || lower.ends_with(".safetensors")
}

async fn active_gpu_worker_ids(state: &AgentState, gpu_indices: &[u32]) -> Vec<String> {
    let (invram_w, ollama_w, llama_w, vllm_w, mlx_w) = tokio::join!(
        state.invram.list_workers(),
        state.ollama.list_workers(),
        state.llama_cpp.list_workers(),
        state.vllm.list_workers(),
        state.mlx.list_workers(),
    );

    invram_w
        .into_iter()
        .flatten()
        .chain(ollama_w.into_iter().flatten())
        .chain(llama_w.into_iter().flatten())
        .chain(vllm_w.into_iter().flatten())
        .chain(mlx_w.into_iter().flatten())
        .filter(|w| {
            let worker_gpus = effective_gpu_indices(w.gpu_index, &w.gpu_indices);
            gpu_indices.iter().any(|idx| worker_gpus.contains(idx))
                && !matches!(w.state, WorkerState::Failed | WorkerState::Unloading)
        })
        .map(|w| w.worker_id)
        .collect()
}

async fn agent_deploy(
    State(state): State<AgentState>,
    headers: HeaderMap,
    Json(req): Json<DeployRequest>,
) -> Response {
    execute_deploy(state, headers, req).await
}

async fn agent_load(
    State(state): State<AgentState>,
    headers: HeaderMap,
    Json(req): Json<AgentLoadRequest>,
) -> Response {
    let deploy_req = match resolve_agent_load_request(&state, req) {
        Ok(r) => r,
        Err(err) => return error_response(err),
    };
    execute_deploy(state, headers, deploy_req).await
}

fn resolve_agent_load_request(
    state: &AgentState,
    req: AgentLoadRequest,
) -> Result<DeployRequest, SwitchboardError> {
    let model_path = req.model_path.trim().to_string();
    let model_name = req
        .model_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| default_model_name_from_path(&model_path));

    let engram_mode = parse_optional_engram_mode(req.engram_mode.as_deref())?;
    let engram = match req.engram {
        None => EngramSelection::None,
        Some(AgentLoadEngram::Structured(sel)) => sel,
        Some(AgentLoadEngram::Shorthand(raw)) => {
            resolve_engram_shorthand(state, &raw, engram_mode)?
        }
    };

    let mtp = match req.mtp {
        None => true,
        Some(BoolOrToggle::Bool(b)) => b,
        Some(BoolOrToggle::Text(raw)) => parse_toggle_flag("mtp", &raw)?,
    };

    let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
    let max_seq_len = match req.max_seq_len {
        None => {
            if req.provider == ProviderKind::InvramNative {
                MAX_SEQ_LEN_AUTO
            } else {
                DEFAULT_LOAD_MAX_SEQ_LEN
            }
        }
        Some(MaxSeqLenInput::Number(n)) => n,
        Some(MaxSeqLenInput::Text(raw)) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                MAX_SEQ_LEN_AUTO
            } else if req.provider == ProviderKind::InvramNative {
                parse_max_seq_len_str(trimmed)?
            } else {
                trimmed
                    .parse::<u32>()
                    .map_err(|_| SwitchboardError::InvalidFlag {
                        flag: "max_seq_len".to_string(),
                        reason: format!(
                            "invalid max_seq_len `{trimmed}`; expected `auto` or non-negative integer"
                        ),
                    })?
            }
        }
    };

    Ok(DeployRequest {
        provider: req.provider,
        model_path,
        model_name,
        gpu_index: indices[0],
        gpu_indices: compact_gpu_indices_field(&indices),
        slot: req.slot,
        engram,
        max_seq_len,
        mtp,
        mtp_k: req.mtp_k,
        mtp_vocab_limit: req.mtp_vocab_limit,
        no_think: req.no_think,
        cubin_dir: req.cubin_dir,
        allow_multi_model: req.allow_multi_model,
    })
}

fn default_model_name_from_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return trimmed.to_string();
    }
    let path = Path::new(trimmed);
    let has_model_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| {
            e.eq_ignore_ascii_case("g8d")
                || e.eq_ignore_ascii_case("gguf")
                || e.eq_ignore_ascii_case("safetensors")
                || e.eq_ignore_ascii_case("bin")
        });
    if has_model_ext {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty() {
                return stem.to_string();
            }
        }
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if !name.is_empty() {
                return name.to_string();
            }
        }
    }
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_optional_engram_mode(raw: Option<&str>) -> Result<EngramMode, SwitchboardError> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(EngramMode::Ram);
    };
    match val.to_ascii_lowercase().as_str() {
        "ram" => Ok(EngramMode::Ram),
        "nvme" => Ok(EngramMode::Nvme),
        "auto" => Ok(EngramMode::Auto),
        _ => Err(SwitchboardError::InvalidFlag {
            flag: "engram_mode".to_string(),
            reason: format!(
                "unsupported engram_mode `{val}`; expected `ram`, `nvme`, or `auto`"
            ),
        }),
    }
}

fn parse_toggle_flag(flag: &str, raw: &str) -> Result<bool, SwitchboardError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(SwitchboardError::InvalidFlag {
            flag: flag.to_string(),
            reason: format!("invalid boolean/toggle value `{other}`; expected true/false or on/off"),
        }),
    }
}

fn resolve_engram_shorthand(
    state: &AgentState,
    raw: &str,
    mode: EngramMode,
) -> Result<EngramSelection, SwitchboardError> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty() || lower == "none" || lower == "off" {
        return Ok(EngramSelection::None);
    }

    if lower == "coding" || lower == "prose" {
        let configured_bin = state.invram.configured_bin();
        let inv = scan_inventory(
            state.invram.guards(),
            configured_bin.as_deref(),
            read_max_layers_override(),
        );
        let matched = inv.engrams.into_iter().find(|e| {
            e.name.to_ascii_lowercase().contains(&lower)
                || e.id.to_ascii_lowercase().contains(&lower)
                || e.path.to_ascii_lowercase().contains(&lower)
        });
        let Some(engram) = matched else {
            return Err(SwitchboardError::NotFound(format!(
                "no allow-listed `{lower}` Engram `.bin` cartridge discovered on this node"
            )));
        };
        return Ok(EngramSelection::File {
            path: PathBuf::from(engram.path),
            mode,
        });
    }

    // Direct path string: validate canonical containment immediately via PathGuard.
    let selection = EngramSelection::File {
        path: PathBuf::from(trimmed),
        mode,
    };
    state.invram.guards().resolve_engram(&selection)
}

async fn execute_deploy(
    state: AgentState,
    headers: HeaderMap,
    req: DeployRequest,
) -> Response {
    let wants_sse = headers
        .get(ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"));

    if req.provider != ProviderKind::InvramNative {
        if wants_sse {
            let (tx, rx) = mpsc::unbounded_channel::<DeployBootEvent>();
            let state_clone = state.clone();
            tokio::spawn(async move {
                let label = if req.model_name.trim().is_empty() {
                    req.model_path.clone()
                } else {
                    req.model_name.clone()
                };
                let _ = tx.send(DeployBootEvent::LoadingWeights {
                    worker_id: format!("{}-booting", req.provider.as_str()),
                    message: format!("deploying `{label}` via {}", req.provider),
                });
                match state_clone.deploy_external(req).await {
                    Ok(worker) => {
                        let _ = tx.send(DeployBootEvent::Healthy {
                            worker: Box::new(worker),
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(DeployBootEvent::Failed {
                            worker_id: None,
                            error: err.to_string(),
                        });
                    }
                }
            });

            let stream = UnboundedReceiverStream::new(rx).map(|ev| {
                let event = Event::default()
                    .event("deploy")
                    .json_data(ev)
                    .unwrap_or_else(|_| Event::default().data("{}"));
                Ok::<Event, Infallible>(event)
            });

            return Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response();
        }

        let result = match tokio::spawn(async move { state.deploy_external(req).await }).await {
            Ok(res) => res,
            Err(join_err) => Err(SwitchboardError::Internal(format!(
                "deploy task failed: {join_err}"
            ))),
        };
        return match result {
            Ok(worker) => (StatusCode::OK, Json(DeployResponse { worker })).into_response(),
            Err(err) => error_response(err),
        };
    }

    // Phase 1 `InvramNativeProvider` path preserved verbatim.
    let prepared = match state.invram.prepare_deploy(req) {
        Ok(p) => p,
        Err(DeployError::PreflightRed(preflight)) => {
            return preflight_red_response(*preflight);
        }
        Err(DeployError::Other(err)) => return error_response(err),
    };

    if wants_sse {
        let (tx, rx) = mpsc::unbounded_channel::<DeployBootEvent>();
        let provider = Arc::clone(&state.invram);
        tokio::spawn(async move {
            let _ = provider.execute_prepared_deploy(prepared, Some(tx)).await;
        });

        let stream = UnboundedReceiverStream::new(rx).map(|ev| {
            let event = Event::default()
                .event("deploy")
                .json_data(ev)
                .unwrap_or_else(|_| Event::default().data("{}"));
            Ok::<Event, Infallible>(event)
        });

        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let provider = Arc::clone(&state.invram);
    let result = match tokio::spawn(async move {
        provider.execute_prepared_deploy(prepared, None).await
    })
    .await
    {
        Ok(res) => res,
        Err(join_err) => Err(SwitchboardError::Internal(format!(
            "deploy task failed: {join_err}"
        ))),
    };

    match result {
        Ok(worker) => (StatusCode::OK, Json(DeployResponse { worker })).into_response(),
        Err(err) => error_response(err),
    }
}

async fn agent_reconfigure(
    State(state): State<AgentState>,
    Json(req): Json<ReconfigureWorkerRequest>,
) -> Response {
    if state.ollama.has_worker(&req.worker_id)
        || state.llama_cpp.has_worker(&req.worker_id)
        || state.vllm.has_worker(&req.worker_id)
        || state.mlx.has_worker(&req.worker_id)
    {
        return error_response(SwitchboardError::InvalidFlag {
            flag: "worker_id".to_string(),
            reason: format!(
                "worker `{}` belongs to an external provider; live reconfigure is only supported for native .g8d workers",
                req.worker_id
            ),
        });
    }

    let provider = Arc::clone(&state.invram);
    let result = match tokio::spawn(async move { provider.reconfigure_worker(req).await }).await {
        Ok(res) => res,
        Err(join_err) => Err(DeployError::Other(SwitchboardError::Internal(format!(
            "reconfigure task failed: {join_err}"
        )))),
    };

    match result {
        Ok(worker) => (StatusCode::OK, Json(DeployResponse { worker })).into_response(),
        Err(DeployError::PreflightRed(preflight)) => preflight_red_response(*preflight),
        Err(DeployError::Other(err)) => error_response(err),
    }
}

async fn agent_get_model_dirs(State(state): State<AgentState>) -> Json<AgentModelDirsResponse> {
    state.refresh_auto_discovery_if_due().await;
    let model_dirs = state
        .invram
        .guards()
        .model_roots()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();
    Json(AgentModelDirsResponse { model_dirs })
}

async fn agent_add_model_dir(
    State(state): State<AgentState>,
    Json(req): Json<AddModelDirRequest>,
) -> Response {
    let guards = state.invram.guards();
    let added = match guards.add_model_dir(Path::new(&req.path)) {
        Ok(canon) => canon,
        Err(err) => return error_response(err),
    };

    if state.auto_discover_live {
        let safe_roots = default_safe_model_target_roots();
        discover_model_dirs_in_roots(std::slice::from_ref(&added), &safe_roots, guards);
        if let Err(err) = save_persisted_model_dir(&added) {
            tracing::warn!(
                path = %added.display(),
                error = %err,
                "failed to persist added model directory to model_dirs.json"
            );
        }
    }

    let configured_bin = state.invram.configured_bin();
    let inv = scan_inventory(guards, configured_bin.as_deref(), read_max_layers_override());
    let llama_local = state
        .llama_cpp
        .discover_models()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|m| !m.path.starts_with("http://") && !m.path.starts_with("https://"))
        .count();
    let discovered_models = inv.models.len() + llama_local;
    let model_dirs = guards
        .model_roots()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();

    (
        StatusCode::OK,
        Json(AddModelDirResponse {
            added: added.display().to_string(),
            model_dirs,
            discovered_models,
        }),
    )
        .into_response()
}

async fn agent_runtime_status(State(state): State<AgentState>) -> Json<AgentRuntimeStatusResponse> {
    state.refresh_auto_discovery_if_due().await;
    Json(collect_runtime_status(&state).await)
}

async fn agent_runtime_register(
    State(state): State<AgentState>,
    Json(req): Json<RegisterRuntimeRequest>,
) -> Response {
    let raw = req.binary_path.trim();
    let canonical = match resolve_allowed_runtime_binary(Path::new(raw)) {
        Ok(p) => p,
        Err(err) => return error_response(err),
    };

    if probe_runtime_version(&canonical).await.is_none() {
        return error_response(SwitchboardError::InvalidFlag {
            flag: "binary_path".to_string(),
            reason: "The engine could not report its version. Check execute permissions and platform compatibility.".to_string(),
        });
    }
    if state.auto_discover_live {
        if let Err(err) = save_paired_runtime(&agent_state_dir(), &canonical) {
            return error_response(SwitchboardError::Internal(format!(
                "Cannot save the paired runtime for future sessions: {err}"
            )));
        }
    }
    state
        .invram
        .guards()
        .register_invram_binary_cubin_dirs(&canonical);
    state.invram.set_configured_bin(Some(canonical));
    let status = collect_runtime_status(&state).await;
    (StatusCode::OK, Json(status)).into_response()
}

async fn collect_runtime_status(state: &AgentState) -> AgentRuntimeStatusResponse {
    let configured = state.invram.configured_bin();
    match resolve_invram_binary(configured.as_deref()) {
        Ok(bin_path) => {
            let version = probe_runtime_version(&bin_path).await;
            let invram = Arc::clone(&state.invram);
            let supports_multi_gpu = version.is_some()
                && tokio::task::spawn_blocking(move || invram.supports_multi_gpu_devices())
                    .await
                    .unwrap_or(false);
            AgentRuntimeStatusResponse {
                installed: version.is_some(),
                binary_path: Some(bin_path.display().to_string()),
                version,
                sha256: None,
                supports_multi_gpu,
            }
        }
        Err(_) => AgentRuntimeStatusResponse {
            installed: false,
            binary_path: None,
            version: None,
            sha256: None,
            supports_multi_gpu: false,
        },
    }
}

async fn probe_runtime_version(bin_path: &Path) -> Option<String> {
    let mut cmd = Command::new(bin_path);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = tokio::time::timeout(RUNTIME_VERSION_PROBE_TIMEOUT, cmd.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    if let Some(first) = stdout.lines().map(str::trim).find(|l| !l.is_empty()) {
        return Some(first.chars().take(128).collect());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    stderr
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|s| s.chars().take(128).collect())
}

async fn agent_switch_engram(
    State(state): State<AgentState>,
    Json(req): Json<SwitchEngramRequest>,
) -> Response {
    let result = match tokio::spawn(async move {
        if state.ollama.has_worker(&req.worker_id) {
            state.ollama.switch_engram(req).await
        } else if state.llama_cpp.has_worker(&req.worker_id) {
            state.llama_cpp.switch_engram(req).await
        } else if state.vllm.has_worker(&req.worker_id) {
            state.vllm.switch_engram(req).await
        } else if state.mlx.has_worker(&req.worker_id) {
            state.mlx.switch_engram(req).await
        } else {
            state.invram.switch_engram_live(req).await
        }
    })
    .await
    {
        Ok(res) => res,
        Err(join_err) => Err(SwitchboardError::Internal(format!(
            "switch-engram task failed: {join_err}"
        ))),
    };

    match result {
        Ok(worker) => (StatusCode::OK, Json(DeployResponse { worker })).into_response(),
        Err(err) => error_response(err),
    }
}

async fn agent_unload(
    State(state): State<AgentState>,
    Json(req): Json<UnloadRequest>,
) -> Response {
    let result = match tokio::spawn(async move {
        if state.ollama.has_worker(&req.worker_id) {
            state.ollama.unload(&req.worker_id).await
        } else if state.llama_cpp.has_worker(&req.worker_id) {
            state.llama_cpp.unload(&req.worker_id).await
        } else if state.vllm.has_worker(&req.worker_id) {
            state.vllm.unload(&req.worker_id).await
        } else if state.mlx.has_worker(&req.worker_id) {
            state.mlx.unload(&req.worker_id).await
        } else {
            state.invram.unload_worker(&req.worker_id).await
        }
    })
    .await
    {
        Ok(res) => res,
        Err(join_err) => Err(SwitchboardError::Internal(format!(
            "unload task failed: {join_err}"
        ))),
    };

    match result {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => error_response(err),
    }
}

async fn agent_probe(
    State(state): State<AgentState>,
    Json(req): Json<ProbeRequest>,
) -> Response {
    let result = if state.ollama.has_worker(&req.worker_id) {
        state.ollama.probe_worker(req).await
    } else if state.llama_cpp.has_worker(&req.worker_id) {
        state.llama_cpp.probe_worker(req).await
    } else if state.vllm.has_worker(&req.worker_id) {
        state.vllm.probe_worker(req).await
    } else if state.mlx.has_worker(&req.worker_id) {
        state.mlx.probe_worker(req).await
    } else {
        state.invram.probe_worker(req).await
    };

    match result {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => error_response(err),
    }
}

/// Authenticated single-port remote worker proxy (`ORD-011`, `ORD-036`).
///
/// Strictly allow-lists:
/// - `GET`: `v1/models`
/// - `POST`: `v1/chat/completions`, `v1/decision`, `v1/embeddings`, `v1/audio/speech`, `v1/audio/transcriptions`
///
/// Any other path, query string, traversal token, or method returns `403 Forbidden`
/// JSON (`ApiErrorResponse`). Resolves ONLY registered `worker_id`s (`404` if missing;
/// zero arbitrary URL / SSRF). Streams SSE, binary audio, and JSON cleanly with
/// `pool_max_idle_per_host(0)`.
async fn agent_worker_proxy(
    State(state): State<AgentState>,
    AxumPath((worker_id, raw_path)): AxumPath<(String, String)>,
    request: Request,
) -> Response {
    let method = request.method().clone();

    // Reject query smuggling or encoded traversal in the raw URI.
    if request.uri().query().is_some() {
        return proxy_forbidden_response(
            "query parameters are forbidden on the single-port worker proxy",
        );
    }

    let raw_uri_path = request.uri().path();
    let lower_uri = raw_uri_path.to_ascii_lowercase();
    if raw_uri_path.contains("..")
        || raw_uri_path.contains('\\')
        || lower_uri.contains("%2e")
        || lower_uri.contains("%2f")
        || lower_uri.contains("%5c")
    {
        return proxy_forbidden_response("path traversal sequences are forbidden on worker proxy");
    }

    let Some(allowed_path) = match_allowed_proxy_path(&method, &raw_path) else {
        return proxy_forbidden_response(&format!(
            "proxy path `{raw_path}` is not allow-listed for HTTP {method}"
        ));
    };

    let Some(base_url) = state.resolve_worker_base_url(&worker_id) else {
        return error_response(SwitchboardError::NotFound(format!(
            "worker `{worker_id}` not found"
        )));
    };

    let upstream_url = format!("{base_url}/{allowed_path}");
    let headers = request.headers().clone();

    let mut req_builder = match method {
        Method::GET => state.proxy_client.get(&upstream_url),
        Method::POST => state.proxy_client.post(&upstream_url),
        _ => {
            return proxy_forbidden_response(&format!(
                "HTTP method `{method}` is not allow-listed on worker proxy"
            ));
        }
    };

    if let Some(ct) = headers.get(CONTENT_TYPE) {
        req_builder = req_builder.header(CONTENT_TYPE, ct);
    }
    if let Some(accept) = headers.get(ACCEPT) {
        req_builder = req_builder.header(ACCEPT, accept);
    }

    if method == Method::POST {
        let body_bytes = match to_bytes(request.into_body(), PROXY_MAX_REQUEST_BODY_BYTES).await {
            Ok(b) => b,
            Err(err) => {
                return error_response(SwitchboardError::InvalidFlag {
                    flag: "body".to_string(),
                    reason: format!("failed to read request body for worker proxy: {err}"),
                });
            }
        };
        req_builder = req_builder.body(body_bytes);
    }

    let upstream_resp = match req_builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return error_response(SwitchboardError::Upstream(format!(
                "worker `{worker_id}` proxy request failed: {err}"
            )));
        }
    };

    let status = upstream_resp.status();
    let mut response_builder = Response::builder().status(status);
    if let Some(ct) = upstream_resp.headers().get(CONTENT_TYPE) {
        response_builder = response_builder.header(CONTENT_TYPE, ct);
    }
    if let Some(cc) = upstream_resp.headers().get(CACHE_CONTROL) {
        response_builder = response_builder.header(CACHE_CONTROL, cc);
    }
    if let Some(cd) = upstream_resp.headers().get(CONTENT_DISPOSITION) {
        response_builder = response_builder.header(CONTENT_DISPOSITION, cd);
    }

    let body = Body::from_stream(upstream_resp.bytes_stream());
    response_builder.body(body).unwrap_or_else(|err| {
        error_response(SwitchboardError::Internal(format!(
            "failed to build worker proxy response: {err}"
        )))
    })
}

/// Match `(method, path)` strictly against the `ORD-011` / `ORD-036` static allow-list.
#[must_use]
fn match_allowed_proxy_path(method: &Method, raw_path: &str) -> Option<&'static str> {
    let trimmed = raw_path.strip_prefix('/').unwrap_or(raw_path);
    match *method {
        Method::GET => match trimmed {
            "v1/models" => Some("v1/models"),
            _ => None,
        },
        Method::POST => match trimmed {
            "v1/chat/completions" => Some("v1/chat/completions"),
            "v1/decision" => Some("v1/decision"),
            "v1/embeddings" => Some("v1/embeddings"),
            "v1/audio/speech" => Some("v1/audio/speech"),
            "v1/audio/transcriptions" => Some("v1/audio/transcriptions"),
            _ => None,
        },
        _ => None,
    }
}

fn proxy_forbidden_response(message: &str) -> Response {
    let payload = ApiErrorResponse::new("forbidden", "forbidden", message);
    (StatusCode::FORBIDDEN, Json(payload)).into_response()
}

fn error_response(err: SwitchboardError) -> Response {
    let status = err.status_code();
    let payload: ApiErrorResponse = err.to_api_error();
    (status, Json(payload)).into_response()
}

fn preflight_red_response(preflight: VramPreflightResponse) -> Response {
    let body = json!({
        "error": {
            "code": "preflight_rejected",
            "type": "preflight_rejected",
            "message": preflight.message,
        },
        "conflicting_worker_ids": preflight.conflicting_worker_ids,
        "preflight": preflight,
    });
    (StatusCode::UNPROCESSABLE_ENTITY, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use http::header::{AUTHORIZATION, CONTENT_TYPE};
    use http::{Method, Request as HttpRequest};
    use http_body_util::BodyExt;
    use switchboard_core::agent_api::GpuTelemetry;
    use switchboard_core::constants::{AGENT_DEFAULT_HOST, AGENT_DEFAULT_PORT};
    use switchboard_core::invram_flags::{EngramMode, EngramSelection};
    use switchboard_core::provider::ProviderKind;
    use tempfile::TempDir;
    use tower::ServiceExt;

    fn test_config(
        host: &str,
        bearer_token: Option<String>,
        model_dirs: Vec<PathBuf>,
        engram_dirs: Vec<PathBuf>,
    ) -> AgentServerConfig {
        AgentServerConfig {
            host: host.to_string(),
            port: AGENT_DEFAULT_PORT,
            bearer_token,
            token_file: None,
            model_dirs,
            engram_dirs,
            invram_bin: None,
        }
    }

    fn unreachable_local_url() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("ephemeral bind");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);
        format!("http://127.0.0.1:{port}")
    }

    fn router_with_mock_gpu(
        config: AgentServerConfig,
        gpus: Vec<GpuTelemetry>,
    ) -> Router {
        router_with_telemetry(config, move || gpus.clone())
    }

    fn router_with_telemetry(
        config: AgentServerConfig,
        collect: impl Fn() -> Vec<GpuTelemetry> + Send + Sync + 'static,
    ) -> Router {
        let auth = Arc::new(AgentAuth::from_config(&config).expect("auth"));
        let guards = AgentPathGuards::new(
            config.model_dirs.clone(),
            config.engram_dirs.clone(),
            config.invram_bin.as_deref(),
        );
        let invram = Arc::new(
            InvramNativeProvider::with_gpu_telemetry(
                guards.clone(),
                config.invram_bin.clone(),
                Arc::new(collect),
            )
            .expect("provider"),
        );
        let dead = unreachable_local_url();
        let ollama = Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama"));
        let llama_cpp = Arc::new(
            LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                .expect("llama_cpp"),
        );
        let vllm = Arc::new(VllmProvider::with_base_url(dead.clone()).expect("vllm"));
        let mlx = Arc::new(MlxProvider::with_base_url(dead).expect("mlx"));
        let proxy_client = providers::build_non_pooling_client().expect("proxy client");

        build_router_with_state(AgentState {
            node_id: "test-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram,
            ollama,
            llama_cpp,
            vllm,
            mlx,
            proxy_client,
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router")
    }

    #[tokio::test]
    async fn health_is_unauthenticated_and_reflects_auth_policy() {
        let loopback_app = build_agent_router(test_config(
            AGENT_DEFAULT_HOST,
            None,
            Vec::new(),
            Vec::new(),
        ))
        .expect("build router");
        let resp = loopback_app
            .oneshot(
                HttpRequest::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("health response");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let health: AgentHealthResponse = serde_json::from_slice(&bytes).expect("health json");
        assert_eq!(health.status, "ok");
        assert_eq!(health.version, SWITCHBOARD_VERSION);
        assert!(!health.auth_required);
        assert_eq!(health.worker_count, 0);

        let token_app = build_agent_router(test_config(
            "0.0.0.0",
            Some("test-secret-token".to_string()),
            Vec::new(),
            Vec::new(),
        ))
        .expect("build router");
        let resp = token_app
            .oneshot(
                HttpRequest::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("health response");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let health: AgentHealthResponse = serde_json::from_slice(&bytes).expect("health json");
        assert!(health.auth_required);
    }

    #[tokio::test]
    async fn non_loopback_agent_enforces_bearer_401_on_all_agent_routes() {
        let token = "super-secret-32-byte-token-value".to_string();
        let app = build_agent_router(test_config(
            "0.0.0.0",
            Some(token.clone()),
            Vec::new(),
            Vec::new(),
        ))
        .expect("build router");

        // Missing token -> 401 Unauthorized on /agent/status, /agent/inventory, /agent/models, /agent/runtime, and proxy.
        for path in [
            "/agent/status",
            "/agent/inventory",
            "/agent/models",
            "/agent/runtime",
            "/agent/workers/w-1/proxy/v1/models",
        ] {
            let resp = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .uri(path)
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "path {path}");
            let bytes = resp.into_body().collect().await.expect("body").to_bytes();
            let err: ApiErrorResponse = serde_json::from_slice(&bytes).expect("api error");
            assert_eq!(err.error.code, "unauthorized");
        }

        // Wrong token -> 401 Unauthorized.
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/status")
                    .header(AUTHORIZATION, "Bearer wrong-token")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Valid Bearer token -> 200 OK AgentStatusResponse.
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/status")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let status: AgentStatusResponse = serde_json::from_slice(&bytes).expect("status json");
        assert_eq!(status.version, SWITCHBOARD_VERSION);
        assert!(status.host.cpu_cores >= 1);
    }

    #[tokio::test]
    async fn deploy_and_preflight_enforce_path_guard_403_and_red_preflight_422() {
        let allowed_models = TempDir::new().expect("models dir");
        let allowed_engrams = TempDir::new().expect("engrams dir");
        let outside = TempDir::new().expect("outside dir");

        let good_model = allowed_models.path().join("coder.g8d");
        std::fs::write(&good_model, vec![0u8; 4096]).expect("write good model");
        let outside_model = outside.path().join("secret.g8d");
        std::fs::write(&outside_model, vec![0u8; 1024]).expect("write outside model");
        let outside_engram = outside.path().join("evil.bin");
        std::fs::write(&outside_engram, vec![0u8; 1024]).expect("write outside engram");

        let tiny_gpu = GpuTelemetry {
            index: 0,
            name: "Mock Small GPU".to_string(),
            total_vram_mib: 512,
            used_vram_mib: 400,
            free_vram_mib: 112,
            temperature_c: Some(45),
            power_watts: Some(25.0),
            util_pct: Some(10),
            is_unified_memory: false,
        };

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![allowed_models.path().to_path_buf()],
                vec![allowed_engrams.path().to_path_buf()],
            ),
            vec![tiny_gpu],
        );

        // 1. Outside model path -> 403 Forbidden.
        let bad_model_deploy = DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: outside_model.display().to_string(),
            model_name: "escape".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: false,
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&bad_model_deploy).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 2. Outside engram path on switch-engram -> 403 Forbidden.
        let bad_engram_switch = SwitchEngramRequest {
            worker_id: "w-missing".to_string(),
            engram: EngramSelection::File {
                path: outside_engram,
                mode: EngramMode::Ram,
            },
            drain_timeout_secs: Some(1),
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/switch-engram")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&bad_engram_switch).expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 3. Contained model on tiny GPU -> 422 Unprocessable Entity with conflicting_worker_ids & 0 MiB Engram VRAM.
        let red_deploy = DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: good_model.display().to_string(),
            model_name: "coder".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: false,
        };
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&red_deploy).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let val: serde_json::Value = serde_json::from_slice(&bytes).expect("422 json");
        assert_eq!(val["error"]["code"], "preflight_rejected");
        assert!(val["conflicting_worker_ids"].is_array());
        assert_eq!(val["preflight"]["engram_gpu_vram_mib"], 0);
    }

    // Record the exact live sample used by each request. On unified memory
    // even the request itself can change free memory between independent reads.
    #[tokio::test]
    async fn qa_ord031_live_host_gpu_telemetry_preflight_invariant() {
        let gpus = platform::collect_gpu_telemetry();
        if cfg!(target_os = "linux")
            && (Path::new("/proc/driver/nvidia/version").exists()
                || Path::new("/dev/nvidiactl").exists())
        {
            assert!(!gpus.is_empty(), "NVIDIA host returned no GPU telemetry");
        } else if gpus.is_empty() {
            return;
        }

        let models = TempDir::new().unwrap();
        let g8d = models.path().join("live-check-1024mib.g8d");
        let gguf = models.path().join("live-check-1024mib.gguf");
        let header = serde_json::to_vec(&json!({
            "format_version": 1,
            "tensors": {
                "layers.0.weight": { "nbytes": 1_073_741_824u64 },
                "embed_tokens.weight": { "nbytes": 67_108_864u64 }
            }
        }))
        .unwrap();
        let mut pack = b"G8D1".to_vec();
        pack.extend_from_slice(&1u32.to_le_bytes());
        pack.extend_from_slice(&(header.len() as u64).to_le_bytes());
        pack.extend_from_slice(&header);
        fs::write(&g8d, pack).unwrap();
        fs::File::create(&gguf).unwrap().set_len(1 << 30).unwrap();

        let sample = Arc::new(Mutex::new(None));
        let recorded = Arc::clone(&sample);
        let app = router_with_telemetry(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![models.path().to_owned()],
                vec![],
            ),
            move || {
                let live = platform::collect_gpu_telemetry();
                *recorded.lock() = Some(live.clone());
                live
            },
        );
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = format!("http://{}/agent/preflight", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        for initial in gpus {
            assert!(initial.total_vram_mib >= initial.used_vram_mib + initial.free_vram_mib);
            for model in [&g8d, &gguf] {
                let resp = client
                    .post(&url)
                    .json(&VramPreflightRequest {
                        gpu_index: initial.index,
                        gpu_indices: vec![],
                        model_path: model.display().to_string(),
                        max_seq_len: 4_096,
                        engram: EngramSelection::None,
                    })
                    .send()
                    .await
                    .expect("live preflight");
                assert_eq!(resp.status(), StatusCode::OK);
                let pf: VramPreflightResponse = resp.json().await.unwrap();
                let gpu = sample
                    .lock()
                    .take()
                    .expect("preflight did not sample live telemetry")
                    .into_iter()
                    .find(|gpu| gpu.index == initial.index)
                    .expect("GPU disappeared during preflight");
                assert!(gpu.total_vram_mib >= gpu.used_vram_mib + gpu.free_vram_mib);
                assert_eq!(pf.gpu_index, gpu.index);
                assert_eq!(pf.gpu_total_mib, gpu.total_vram_mib);
                assert_eq!(
                    pf.gpu_total_mib - pf.currently_used_mib,
                    gpu.free_vram_mib,
                    "free memory mismatch for {} on {}",
                    model.display(),
                    gpu.name
                );
                assert_eq!(
                    pf.projected_free_mib,
                    gpu.free_vram_mib as i64
                        - (pf.estimated_weights_mib + pf.estimated_kv_mib) as i64
                );
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn inventory_preflight_green_and_not_found_endpoints_work() {
        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");

        let model_file = models.path().join("demo.g8d");
        std::fs::write(&model_file, vec![0u8; 4096]).expect("write model");
        let engram_file = engrams.path().join("engram_coding.bin");
        std::fs::write(&engram_file, vec![0u8; 2048]).expect("write engram");

        let big_gpu = GpuTelemetry {
            index: 0,
            name: "Mock 24G GPU".to_string(),
            total_vram_mib: 24576,
            used_vram_mib: 1024,
            free_vram_mib: 23552,
            temperature_c: Some(42),
            power_watts: Some(35.0),
            util_pct: Some(5),
            is_unified_memory: false,
        };

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![models.path().to_path_buf()],
                vec![engrams.path().to_path_buf()],
            ),
            vec![big_gpu],
        );

        // GET /agent/inventory
        let inv_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/inventory")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("inv resp");
        assert_eq!(inv_resp.status(), StatusCode::OK);
        let inv_bytes = inv_resp.into_body().collect().await.expect("body").to_bytes();
        let inv: AgentInventoryResponse = serde_json::from_slice(&inv_bytes).expect("inv json");
        assert_eq!(inv.models.len(), 1);
        assert_eq!(inv.engrams.len(), 1);

        // POST /agent/preflight with RAM Engram -> Green + 0 MiB GPU Engram VRAM
        let preflight_req = VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: model_file.display().to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::File {
                path: engram_file,
                mode: EngramMode::Ram,
            },
        };
        let pf_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&preflight_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("pf resp");
        assert_eq!(pf_resp.status(), StatusCode::OK);
        let pf_bytes = pf_resp.into_body().collect().await.expect("body").to_bytes();
        let pf: VramPreflightResponse = serde_json::from_slice(&pf_bytes).expect("pf json");
        assert_eq!(pf.level, switchboard_core::agent_api::PreflightLevel::Green);
        assert_eq!(pf.engram_gpu_vram_mib, 0);

        // POST /agent/unload unknown worker -> 404
        let unload_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/unload")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&UnloadRequest {
                            worker_id: "w-nonexistent".to_string(),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("unload resp");
        assert_eq!(unload_resp.status(), StatusCode::NOT_FOUND);

        // POST /agent/probe unknown worker -> 404
        let probe_resp = app
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/probe")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&ProbeRequest {
                            worker_id: "w-nonexistent".to_string(),
                            prompt: Some("hello".to_string()),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("probe resp");
        assert_eq!(probe_resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn worker_proxy_enforces_401_auth_403_allow_list_404_unknown_and_streams_sse_and_audio() {
        // Spin up a mock inference server representing a registered vLLM worker.
        let mock_worker = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "proxy-demo-model" }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
                    (
                        StatusCode::OK,
                        [(CONTENT_TYPE, "text/event-stream")],
                        sse,
                    )
                }),
            )
            .route(
                "/v1/audio/speech",
                post(|| async {
                    (
                        StatusCode::OK,
                        [(CONTENT_TYPE, "audio/mpeg")],
                        vec![0xFFu8, 0xFB, 0x90, 0x64],
                    )
                }),
            )
            .route(
                "/v1/audio/transcriptions",
                post(|headers: HeaderMap, body: axum::body::Bytes| async move {
                    let ct = headers
                        .get(CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Json(json!({
                        "text": "hello world",
                        "content_type": ct,
                        "bytes": body.len()
                    }))
                }),
            )
            .route(
                "/v1/embeddings",
                post(|| async {
                    Json(json!({
                        "data": [{ "embedding": [0.1, 0.2] }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_worker).await;
        });

        let token = "proxy-secret-token-32-bytes-long".to_string();
        let cfg = test_config("0.0.0.0", Some(token.clone()), Vec::new(), Vec::new());
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let invram = Arc::new(InvramNativeProvider::new(guards.clone(), None).expect("invram"));
        let dead = unreachable_local_url();
        let ollama = Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama"));
        let llama_cpp = Arc::new(
            LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                .expect("llama_cpp"),
        );
        let vllm = Arc::new(
            VllmProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port())).expect("vllm"),
        );
        let mlx = Arc::new(MlxProvider::with_base_url(dead).expect("mlx"));
        let proxy_client = providers::build_non_pooling_client().expect("proxy client");

        let app = build_router_with_state(AgentState {
            node_id: "remote-gpu".to_string(),
            started_at: Instant::now(),
            auth,
            invram,
            ollama,
            llama_cpp,
            vllm,
            mlx,
            proxy_client,
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // 1. Deploy vLLM worker through /agent/deploy with Bearer token.
        let deploy_req = DeployRequest {
            provider: ProviderKind::Vllm,
            model_path: "proxy-demo-model".to_string(),
            model_name: "proxy-demo-model".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let deploy_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&deploy_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("deploy resp");
        assert_eq!(deploy_resp.status(), StatusCode::OK);
        let deployed: DeployResponse = serde_json::from_slice(
            &deploy_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("deploy json");
        let wid = deployed.worker.worker_id;

        // 2. Missing Bearer token on proxy -> 401 Unauthorized.
        let unauth = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::GET)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/models"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("unauth");
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 3. Disallowed paths / traversal / admin / query smuggling / wrong method -> 403 Forbidden.
        let forbidden_cases = [
            (Method::GET, format!("/agent/workers/{wid}/proxy/v1/admin/engram")),
            (Method::POST, format!("/agent/workers/{wid}/proxy/v1/admin/engram")),
            (Method::GET, format!("/agent/workers/{wid}/proxy/health")),
            (Method::POST, format!("/agent/workers/{wid}/proxy/v1/models")),
            (Method::GET, format!("/agent/workers/{wid}/proxy/v1/chat/completions")),
            (Method::GET, format!("/agent/workers/{wid}/proxy/v1/models?extra=1")),
            (Method::POST, format!("/agent/workers/{wid}/proxy/v1/../v1/models")),
            (Method::GET, format!("/agent/workers/{wid}/proxy/v1/%2e%2e/secret")),
            (Method::POST, format!("/agent/workers/{wid}/proxy/v1/completions")),
        ];
        for (method, uri) in forbidden_cases {
            let resp = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .method(method.clone())
                        .uri(&uri)
                        .header(AUTHORIZATION, format!("Bearer {token}"))
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for {method} {uri}"
            );
            let bytes = resp.into_body().collect().await.expect("body").to_bytes();
            let err: ApiErrorResponse = serde_json::from_slice(&bytes).expect("api error");
            assert_eq!(err.error.code, "forbidden");
        }

        // 4. Unknown worker_id with allow-listed path -> 404 Not Found (zero SSRF).
        let missing = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::GET)
                    .uri("/agent/workers/w-does-not-exist/proxy/v1/models")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("missing");
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        // 5. Valid GET v1/models -> 200 OK.
        let models_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::GET)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/models"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("models");
        assert_eq!(models_resp.status(), StatusCode::OK);

        // 6. Valid POST v1/chat/completions SSE -> 200 OK preserving text/event-stream.
        let sse_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/chat/completions"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .header(ACCEPT, "text/event-stream")
                    .body(Body::from(r#"{"model":"proxy-demo-model","messages":[],"stream":true}"#))
                    .expect("req"),
            )
            .await
            .expect("sse");
        assert_eq!(sse_resp.status(), StatusCode::OK);
        assert!(sse_resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("text/event-stream"));
        let sse_body = sse_resp.into_body().collect().await.expect("body").to_bytes();
        assert!(String::from_utf8_lossy(&sse_body).contains("[DONE]"));

        // 7. Valid POST v1/audio/speech -> 200 OK preserving binary audio/mpeg bytes.
        let audio_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/audio/speech"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"input":"hi"}"#))
                    .expect("req"),
            )
            .await
            .expect("audio");
        assert_eq!(audio_resp.status(), StatusCode::OK);
        assert_eq!(
            audio_resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("audio/mpeg")
        );
        let audio_bytes = audio_resp.into_body().collect().await.expect("body").to_bytes();
        assert_eq!(&audio_bytes[..], &[0xFFu8, 0xFB, 0x90, 0x64]);

        // 8. Valid POST v1/audio/transcriptions -> 200 OK preserving multipart Content-Type.
        let boundary = "----SwitchboardBoundary";
        let multipart_ct = format!("multipart/form-data; boundary={boundary}");
        let stt_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/audio/transcriptions"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, &multipart_ct)
                    .body(Body::from(format!("--{boundary}--\r\n")))
                    .expect("req"),
            )
            .await
            .expect("stt");
        assert_eq!(stt_resp.status(), StatusCode::OK);
        let stt_val: serde_json::Value = serde_json::from_slice(
            &stt_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("stt json");
        assert_eq!(stt_val["text"], "hello world");
        assert_eq!(stt_val["content_type"], multipart_ct);

        // 9. Valid POST v1/embeddings -> 200 OK.
        let emb_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/embeddings"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"input":"hello"}"#))
                    .expect("req"),
            )
            .await
            .expect("emb");
        assert_eq!(emb_resp.status(), StatusCode::OK);

        server_handle.abort();
    }

    #[tokio::test]
    async fn multi_provider_router_dispatches_inventory_deploy_sse_status_probe_engram_and_unload() {
        let mock_server = Router::new()
            .route(
                "/api/tags",
                get(|| async {
                    Json(json!({
                        "models": [{ "name": "deepseek-r1:8b", "size": 5_000_000_000u64 }]
                    }))
                }),
            )
            .route(
                "/api/generate",
                post(|| async { Json(json!({ "done": true })) }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "mlx-qwen-4bit" }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "content": "multi-provider ok" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_server).await;
        });
        let base_url = format!("http://127.0.0.1:{}", addr.port());

        let cfg = test_config(AGENT_DEFAULT_HOST, None, Vec::new(), Vec::new());
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let invram = Arc::new(InvramNativeProvider::new(guards.clone(), None).expect("invram"));
        let ollama = Arc::new(OllamaProvider::with_base_url(base_url.clone()).expect("ollama"));
        let llama_cpp = Arc::new(
            LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                .expect("llama_cpp"),
        );
        let dead = unreachable_local_url();
        let vllm = Arc::new(VllmProvider::with_base_url(dead).expect("vllm"));
        let mlx = Arc::new(MlxProvider::with_base_url(base_url).expect("mlx"));
        let proxy_client = providers::build_non_pooling_client().expect("proxy client");

        let app = build_router_with_state(AgentState {
            node_id: "multi-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram,
            ollama,
            llama_cpp,
            vllm,
            mlx,
            proxy_client,
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // Inventory aggregates models and available_providers across Ollama + MLX.
        let inv_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/inventory")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("inv");
        assert_eq!(inv_resp.status(), StatusCode::OK);
        let inv: AgentInventoryResponse = serde_json::from_slice(
            &inv_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("inv json");
        assert!(inv.available_providers.contains(&ProviderKind::Ollama));
        assert!(inv.available_providers.contains(&ProviderKind::Mlx));
        assert!(inv.models.iter().any(|m| m.name == "deepseek-r1:8b"));
        assert!(inv.models.iter().any(|m| m.name == "mlx-qwen-4bit"));

        // Deploy Ollama via JSON.
        let ollama_deploy = DeployRequest {
            provider: ProviderKind::Ollama,
            model_path: "deepseek-r1:8b".to_string(),
            model_name: "deepseek-r1:8b".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let d1 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&ollama_deploy).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("d1");
        assert_eq!(d1.status(), StatusCode::OK);
        let w1: DeployResponse = serde_json::from_slice(
            &d1.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("d1 json");
        assert_eq!(w1.worker.provider, ProviderKind::Ollama);

        // Deploy MLX via SSE stream (`Accept: text/event-stream`).
        let mlx_deploy = DeployRequest {
            provider: ProviderKind::Mlx,
            model_path: "mlx-qwen-4bit".to_string(),
            model_name: "mlx-qwen-4bit".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let d2 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .header(ACCEPT, "text/event-stream")
                    .body(Body::from(serde_json::to_vec(&mlx_deploy).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("d2");
        assert_eq!(d2.status(), StatusCode::OK);
        let sse_bytes = d2.into_body().collect().await.expect("body").to_bytes();
        let sse_text = String::from_utf8_lossy(&sse_bytes);
        assert!(sse_text.contains("\"phase\":\"healthy\""));
        assert!(sse_text.contains("mlx-qwen-4bit"));

        // Status lists both external workers; health reports worker_count == 2.
        let status_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/status")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("status");
        let status: AgentStatusResponse = serde_json::from_slice(
            &status_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("status json");
        assert_eq!(status.workers.len(), 2);

        // Switch Engram on Ollama worker -> 409 Conflict.
        let sw = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/switch-engram")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&SwitchEngramRequest {
                            worker_id: w1.worker.worker_id.clone(),
                            engram: EngramSelection::None,
                            drain_timeout_secs: None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("sw");
        assert_eq!(sw.status(), StatusCode::CONFLICT);

        // Probe Ollama worker -> 200 OK.
        let pr = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/probe")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&ProbeRequest {
                            worker_id: w1.worker.worker_id.clone(),
                            prompt: Some("ping".to_string()),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("pr");
        assert_eq!(pr.status(), StatusCode::OK);

        // Unload Ollama worker -> 200 OK.
        let un = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/unload")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&UnloadRequest {
                            worker_id: w1.worker.worker_id,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("un");
        assert_eq!(un.status(), StatusCode::OK);

        handle.abort();
    }

    #[tokio::test]
    async fn universal_preflight_handles_urls_ollama_tags_local_packs_and_blocks_escapes_403() {
        let allowed_models = TempDir::new().expect("allowed models");
        let outside = TempDir::new().expect("outside");

        let good_gguf = allowed_models.path().join("local-q4.gguf");
        std::fs::write(&good_gguf, vec![0u8; 4096]).expect("write gguf");

        let st_dir = allowed_models.path().join("hf-qwen");
        std::fs::create_dir_all(&st_dir).expect("st dir");
        std::fs::write(st_dir.join("config.json"), b"{}").expect("config");
        std::fs::write(st_dir.join("model.safetensors"), vec![0u8; 8192]).expect("st");

        let outside_g8d = outside.path().join("secret.g8d");
        std::fs::write(&outside_g8d, vec![0u8; 1024]).expect("outside g8d");

        // Spin up a mock Ollama server exposing `qwen2.5-coder:7b` (~4.5 GB).
        let mock_ollama = Router::new().route(
            "/api/tags",
            get(|| async {
                Json(json!({
                    "models": [{ "name": "qwen2.5-coder:7b", "size": 4_500_000_000u64 }]
                }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_ollama).await;
        });

        let gpu = GpuTelemetry {
            index: 0,
            name: "Mock 12G GPU".to_string(),
            total_vram_mib: 12288,
            used_vram_mib: 512,
            free_vram_mib: 11776,
            temperature_c: Some(45),
            power_watts: Some(30.0),
            util_pct: Some(5),
            is_unified_memory: false,
        };

        let cfg = test_config(
            AGENT_DEFAULT_HOST,
            None,
            vec![allowed_models.path().to_path_buf()],
            Vec::new(),
        );
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(cfg.model_dirs.clone(), Vec::new(), None);
        let invram = Arc::new(
            InvramNativeProvider::with_gpu_telemetry(
                guards.clone(),
                None,
                Arc::new(move || vec![gpu.clone()]),
            )
            .expect("invram"),
        );
        let ollama = Arc::new(
            OllamaProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port()))
                .expect("ollama"),
        );
        let llama_cpp = Arc::new(
            LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                .expect("llama_cpp"),
        );
        let dead = unreachable_local_url();
        let vllm = Arc::new(VllmProvider::with_base_url(dead.clone()).expect("vllm"));
        let mlx = Arc::new(MlxProvider::with_base_url(dead).expect("mlx"));
        let proxy_client = providers::build_non_pooling_client().expect("proxy client");

        let app = build_router_with_state(AgentState {
            node_id: "preflight-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram,
            ollama,
            llama_cpp,
            vllm,
            mlx,
            proxy_client,
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // 1. Running server URL -> 200 OK Green (0 extra VRAM).
        let url_req = VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: "http://127.0.0.1:1234".to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::None,
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&url_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("url resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let pf: VramPreflightResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("url pf");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert_eq!(pf.estimated_weights_mib, 0);
        assert_eq!(pf.estimated_kv_mib, 0);
        assert_eq!(pf.engram_gpu_vram_mib, 0);

        // 2. Invalid URL with embedded credentials -> 400 Bad Request.
        let bad_url_req = VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: "http://user:pass@127.0.0.1:1234".to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::None,
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&bad_url_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("bad url resp");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // 3. Matched Ollama tag -> 200 OK with real stacked VRAM estimate.
        let ollama_req = VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: "qwen2.5-coder:7b".to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::None,
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&ollama_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("ollama resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let pf: VramPreflightResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("ollama pf");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert!(pf.estimated_weights_mib > 4000);
        assert_eq!(pf.engram_gpu_vram_mib, 0);

        // 4. Clean external repo ID -> 200 OK informational Green.
        let repo_req = VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: "mlx-community/Qwen2.5-7B-4bit".to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::None,
        };
        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&repo_req).expect("json")))
                    .expect("req"),
            )
            .await
            .expect("repo resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let pf: VramPreflightResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("repo pf");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert_eq!(pf.estimated_weights_mib, 0);

        // 5. Allow-listed .gguf file & Safetensors dir -> 200 OK stacked preflight.
        for allowed_path in [
            good_gguf.display().to_string(),
            st_dir.display().to_string(),
        ] {
            let local_req = VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: allowed_path,
                max_seq_len: 32768,
                engram: EngramSelection::None,
            };
            let resp = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .method(Method::POST)
                        .uri("/agent/preflight")
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(serde_json::to_vec(&local_req).expect("json")))
                        .expect("req"),
                )
                .await
                .expect("local resp");
            assert_eq!(resp.status(), StatusCode::OK);
            let pf: VramPreflightResponse = serde_json::from_slice(
                &resp.into_body().collect().await.expect("body").to_bytes(),
            )
            .expect("local pf");
            assert_eq!(pf.level, PreflightLevel::Green);
            assert!(pf.estimated_weights_mib >= 256);
        }

        // 6. Escaped / outside filesystem paths -> 403 Forbidden (`PathTraversal`).
        for escaped in [
            outside_g8d.display().to_string(),
            "/outside/secret.g8d".to_string(),
            "../secret.gguf".to_string(),
        ] {
            let bad_req = VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: escaped.clone(),
                max_seq_len: 32768,
                engram: EngramSelection::None,
            };
            let resp = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .method(Method::POST)
                        .uri("/agent/preflight")
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(serde_json::to_vec(&bad_req).expect("json")))
                        .expect("req"),
                )
                .await
                .expect("escaped resp");
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for `{escaped}`"
            );
        }

        handle.abort();
    }

    #[test]
    fn module_registries_and_platform_metadata_are_populated() {
        let info = platform::active_backend_info();
        assert!(!info.os.is_empty());
        assert!(!info.arch.is_empty());
        assert_eq!(providers::SUPPORTED_PROVIDERS.len(), 5);
        assert_eq!(transports::SUPPORTED_TRANSPORTS.len(), 4);
    }

    struct MockWorkerHarness {
        recorded_argvs: Arc<parking_lot::Mutex<Vec<Vec<String>>>>,
        server_handles: Arc<parking_lot::Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    }

    impl MockWorkerHarness {
        fn new() -> Self {
            Self {
                recorded_argvs: Arc::new(parking_lot::Mutex::new(Vec::new())),
                server_handles: Arc::new(parking_lot::Mutex::new(Vec::new())),
            }
        }

        fn spawner(&self) -> crate::providers::invram_native::SpawnOverrideFn {
            let recorded = Arc::clone(&self.recorded_argvs);
            let handles = Arc::clone(&self.server_handles);
            Arc::new(move |_program: &Path, args: &[String]| {
                recorded.lock().push(args.to_vec());

                let port = args
                    .windows(2)
                    .find(|w| w[0] == "--port")
                    .and_then(|w| w[1].parse::<u16>().ok())
                    .ok_or_else(|| {
                        SwitchboardError::Internal("mock spawner missing --port".to_string())
                    })?;
                let has_mtp = args.iter().any(|a| a == "--mtp");
                let has_engram = args
                    .windows(2)
                    .find(|w| w[0] == "--engram")
                    .is_some_and(|w| !w[1].eq_ignore_ascii_case("none"));
                let max_seq_len = args
                    .windows(2)
                    .find(|w| w[0] == "--max-seq-len")
                    .and_then(|w| w[1].parse::<u32>().ok())
                    .unwrap_or(32768);
                let vram_kv_mib = crate::inventory::estimate_kv_cache_mib(max_seq_len, None) as f64;

                let std_listener = std::net::TcpListener::bind(("127.0.0.1", port))?;
                std_listener.set_nonblocking(true)?;
                let listener = TcpListener::from_std(std_listener)?;
                let health_router = Router::new().route(
                    "/health",
                    get(move || async move {
                        Json(json!({
                            "status": "ok",
                            "engine": "mock-invram-native",
                            "version": "0.3.0",
                            "python": false,
                            "has_mtp": has_mtp,
                            "has_engram": has_engram,
                            "vram_weights_mib": 256.0,
                            "vram_kv_mib": vram_kv_mib,
                            "uva_host_mib": 0.0,
                            "queue_depth": 0,
                            "max_seq_len": max_seq_len
                        }))
                    }),
                );
                let handle = tokio::spawn(async move {
                    let _ = axum::serve(listener, health_router).await;
                });
                handles.lock().push(handle);

                #[cfg(unix)]
                let (dummy_prog, dummy_args) = (Path::new("/bin/sleep"), vec!["30".to_string()]);
                #[cfg(windows)]
                let (dummy_prog, dummy_args) = (
                    Path::new("cmd.exe"),
                    vec!["/C".to_string(), "ping -n 30 127.0.0.1 >nul".to_string()],
                );
                platform::spawn_supervised(dummy_prog, &dummy_args)
            })
        }

        fn argvs(&self) -> Vec<Vec<String>> {
            self.recorded_argvs.lock().clone()
        }

        fn abort_all(&self) {
            for h in self.server_handles.lock().drain(..) {
                h.abort();
            }
        }
    }

    impl Drop for MockWorkerHarness {
        fn drop(&mut self) {
            self.abort_all();
        }
    }

    #[tokio::test]
    async fn agent_models_alias_matches_inventory_response() {
        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");

        std::fs::write(models.path().join("alpha.g8d"), vec![0u8; 4096]).expect("write model");
        std::fs::write(engrams.path().join("engram_coding.bin"), vec![1u8; 2048])
            .expect("write engram");

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![models.path().to_path_buf()],
                vec![engrams.path().to_path_buf()],
            ),
            vec![],
        );

        let inv_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/inventory")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("inv");
        assert_eq!(inv_resp.status(), StatusCode::OK);
        let inv: AgentInventoryResponse = serde_json::from_slice(
            &inv_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("inv json");

        let models_resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/models")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("models");
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_inv: AgentInventoryResponse = serde_json::from_slice(
            &models_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("models json");

        assert_eq!(models_inv, inv);
        assert_eq!(models_inv.models.len(), 1);
        assert_eq!(models_inv.engrams.len(), 1);
    }

    #[tokio::test]
    async fn agent_load_accepts_shorthand_aliases_resolves_engram_and_blocks_traversal_403() {
        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");
        let outside = TempDir::new().expect("outside dir");
        let bin_dir = TempDir::new().expect("bin dir");

        let model_a = models.path().join("demo-coder.g8d");
        std::fs::write(&model_a, vec![0u8; 4096]).expect("write model a");
        let model_b = models.path().join("demo-fast.g8d");
        std::fs::write(&model_b, vec![0u8; 4096]).expect("write model b");
        let coding_engram = engrams.path().join("engram_coding.bin");
        std::fs::write(&coding_engram, vec![1u8; 2048]).expect("write engram");
        let outside_model = outside.path().join("escape.g8d");
        std::fs::write(&outside_model, vec![0u8; 1024]).expect("write outside model");
        let outside_engram = outside.path().join("evil.bin");
        std::fs::write(&outside_engram, vec![0u8; 1024]).expect("write outside engram");
        let mock_bin = bin_dir.path().join("invram-run");
        std::fs::write(&mock_bin, b"mock").expect("write mock bin");

        let harness = MockWorkerHarness::new();
        let gpu = GpuTelemetry {
            index: 0,
            name: "Mock 24G GPU".to_string(),
            total_vram_mib: 24_576,
            used_vram_mib: 512,
            free_vram_mib: 24_064,
            temperature_c: Some(40),
            power_watts: Some(30.0),
            util_pct: Some(5),
            is_unified_memory: false,
        };

        let cfg = AgentServerConfig {
            host: AGENT_DEFAULT_HOST.to_string(),
            port: AGENT_DEFAULT_PORT,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![models.path().to_path_buf()],
            engram_dirs: vec![engrams.path().to_path_buf()],
            invram_bin: Some(mock_bin),
        };
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(
            cfg.model_dirs.clone(),
            cfg.engram_dirs.clone(),
            cfg.invram_bin.as_deref(),
        );
        let invram = Arc::new(
            InvramNativeProvider::with_test_hooks(
                guards.clone(),
                cfg.invram_bin.clone(),
                Arc::new(move || vec![gpu.clone()]),
                harness.spawner(),
            )
            .expect("invram"),
        );
        let dead = unreachable_local_url();
        let app = build_router_with_state(AgentState {
            node_id: "load-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram: Arc::clone(&invram),
            ollama: Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama")),
            llama_cpp: Arc::new(
                LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                    .expect("llama_cpp"),
            ),
            vllm: Arc::new(VllmProvider::with_base_url(dead.clone()).expect("vllm")),
            mlx: Arc::new(MlxProvider::with_base_url(dead).expect("mlx")),
            proxy_client: providers::build_non_pooling_client().expect("proxy client"),
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // 1. Shorthand aliases: model, gpu, engram="coding", engram_mode="nvme", kv_len=65536, mtp="off".
        let load_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": model_a.display().to_string(),
                            "gpu": 0,
                            "slot": "coder",
                            "engram": "coding",
                            "engram_mode": "nvme",
                            "kv_len": 65536,
                            "mtp": "off"
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("load resp");
        assert_eq!(load_resp.status(), StatusCode::OK);
        let deployed: DeployResponse = serde_json::from_slice(
            &load_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("deploy json");
        assert_eq!(deployed.worker.model_name, "demo-coder");
        assert_eq!(deployed.worker.slot, Some(SlotAlias::Coder));
        assert_eq!(deployed.worker.max_seq_len, 65_536);
        assert!(!deployed.worker.mtp_enabled);
        assert_eq!(deployed.worker.engram_gpu_vram_mib, 0);
        assert_eq!(
            deployed.worker.engram,
            EngramSelection::File {
                path: fs::canonicalize(&coding_engram).expect("canon engram"),
                mode: EngramMode::Nvme,
            }
        );

        let argvs = harness.argvs();
        assert_eq!(argvs.len(), 1);
        assert!(argvs[0].iter().any(|a| a == "--no-mtp"));
        assert!(argvs[0].windows(2).any(|w| w == ["--engram-mode", "nvme"]));
        assert!(argvs[0].windows(2).any(|w| w == ["--max-seq-len", "65536"]));

        // 2. Second /agent/load on same GPU succeeds by default (`allow_multi_model` defaults to `true`).
        let co_pack = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": model_b.display().to_string(),
                            "engram": "off",
                            "mtp": "on"
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("co_pack");
        assert_eq!(co_pack.status(), StatusCode::OK);
        let deployed_b: DeployResponse = serde_json::from_slice(
            &co_pack.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("deploy b");
        assert_eq!(deployed_b.worker.model_name, "demo-fast");
        assert_eq!(deployed_b.worker.max_seq_len, 32_768);
        assert!(deployed_b.worker.mtp_enabled);
        assert_eq!(deployed_b.worker.engram, EngramSelection::None);
        let argvs_after_b = harness.argvs();
        assert_eq!(argvs_after_b.len(), 2);
        assert!(argvs_after_b[1]
            .windows(2)
            .any(|w| w == ["--max-seq-len", "auto"]));

        // 3. Missing shorthand engram `"prose"` -> 404 Not Found.
        let missing_prose = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": model_a.display().to_string(),
                            "engram": "prose"
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("missing prose");
        assert_eq!(missing_prose.status(), StatusCode::NOT_FOUND);

        // 4. Traversal on model_path or engram path -> 403 Forbidden.
        let bad_model = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": outside_model.display().to_string()
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("bad model");
        assert_eq!(bad_model.status(), StatusCode::FORBIDDEN);

        let bad_engram = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": model_a.display().to_string(),
                            "engram": outside_engram.display().to_string()
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("bad engram");
        assert_eq!(bad_engram.status(), StatusCode::FORBIDDEN);

        // Clean up spawned mock children.
        let _ = invram.unload_worker(&deployed.worker.worker_id).await;
        let _ = invram.unload_worker(&deployed_b.worker.worker_id).await;
        harness.abort_all();
    }

    #[tokio::test]
    async fn agent_reconfigure_supports_mock_respawn_and_enforces_422_red_delta_guard() {
        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");
        let outside = TempDir::new().expect("outside dir");
        let bin_dir = TempDir::new().expect("bin dir");

        let model_file = models.path().join("qwen-coder.g8d");
        std::fs::write(&model_file, vec![0u8; 4096]).expect("write model");
        let coding_engram = engrams.path().join("engram_coding.bin");
        std::fs::write(&coding_engram, vec![1u8; 2048]).expect("write engram");
        let outside_engram = outside.path().join("evil.bin");
        std::fs::write(&outside_engram, vec![0u8; 1024]).expect("write outside engram");
        let mock_bin = bin_dir.path().join("invram-run");
        std::fs::write(&mock_bin, b"mock").expect("write mock bin");

        // Dynamic GPU state so we can simulate tight VRAM triggering Red delta guard.
        let gpu_state = Arc::new(parking_lot::Mutex::new(GpuTelemetry {
            index: 0,
            name: "Mock Dynamic GPU".to_string(),
            total_vram_mib: 2048,
            used_vram_mib: 512,
            free_vram_mib: 1536,
            temperature_c: Some(45),
            power_watts: Some(35.0),
            util_pct: Some(10),
            is_unified_memory: false,
        }));
        let gpu_state_reader = Arc::clone(&gpu_state);

        // Mock external vLLM server so we can verify 400 InvalidFlag on non-.g8d workers.
        let mock_vllm = Router::new().route(
            "/v1/models",
            get(|| async { Json(json!({ "data": [{ "id": "ext-vllm-model" }] })) }),
        );
        let vllm_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let vllm_addr = vllm_listener.local_addr().expect("addr");
        let vllm_handle = tokio::spawn(async move {
            let _ = axum::serve(vllm_listener, mock_vllm).await;
        });

        let harness = MockWorkerHarness::new();
        let cfg = AgentServerConfig {
            host: AGENT_DEFAULT_HOST.to_string(),
            port: AGENT_DEFAULT_PORT,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![models.path().to_path_buf()],
            engram_dirs: vec![engrams.path().to_path_buf()],
            invram_bin: Some(mock_bin),
        };
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(
            cfg.model_dirs.clone(),
            cfg.engram_dirs.clone(),
            cfg.invram_bin.as_deref(),
        );
        let invram = Arc::new(
            InvramNativeProvider::with_test_hooks(
                guards.clone(),
                cfg.invram_bin.clone(),
                Arc::new(move || vec![gpu_state_reader.lock().clone()]),
                harness.spawner(),
            )
            .expect("invram"),
        );
        let dead = unreachable_local_url();
        let vllm = Arc::new(
            VllmProvider::with_base_url(format!("http://127.0.0.1:{}", vllm_addr.port()))
                .expect("vllm"),
        );
        let app = build_router_with_state(AgentState {
            node_id: "reconfig-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram: Arc::clone(&invram),
            ollama: Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama")),
            llama_cpp: Arc::new(
                LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                    .expect("llama_cpp"),
            ),
            vllm,
            mlx: Arc::new(MlxProvider::with_base_url(dead).expect("mlx")),
            proxy_client: providers::build_non_pooling_client().expect("proxy client"),
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // Deploy initial .g8d worker (4K KV, MTP off, thinking enabled, slot=Coder).
        let deploy_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::InvramNative,
                            model_path: model_file.display().to_string(),
                            model_name: "qwen-coder".to_string(),
                            gpu_index: 0,
                            gpu_indices: Vec::new(),
                            slot: Some(SlotAlias::Coder),
                            engram: EngramSelection::None,
                            max_seq_len: 4096,
                            mtp: false,
                            mtp_k: None,
                            mtp_vocab_limit: None,
                            no_think: false,
                            cubin_dir: None,
                            allow_multi_model: true,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("deploy");
        assert_eq!(deploy_resp.status(), StatusCode::OK);
        let initial: DeployResponse = serde_json::from_slice(
            &deploy_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("deploy json");
        let wid = initial.worker.worker_id.clone();
        let orig_pid = initial.worker.pid;
        assert_eq!(initial.worker.max_seq_len, 4096);
        assert!(!initial.worker.mtp_enabled);
        assert!(initial.worker.thinking_enabled);

        // 1. Unknown worker_id -> 404 Not Found.
        let r_404 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({ "worker_id": "w-missing", "mtp": true }))
                            .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_404");
        assert_eq!(r_404.status(), StatusCode::NOT_FOUND);

        // 2. External vLLM worker -> 400 InvalidFlag.
        let ext_deploy = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::Vllm,
                            model_path: "ext-vllm-model".to_string(),
                            model_name: "ext-vllm-model".to_string(),
                            gpu_index: 0,
                            gpu_indices: Vec::new(),
                            slot: None,
                            engram: EngramSelection::None,
                            max_seq_len: 32_768,
                            mtp: false,
                            mtp_k: None,
                            mtp_vocab_limit: None,
                            no_think: false,
                            cubin_dir: None,
                            allow_multi_model: true,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("ext deploy");
        let ext_w: DeployResponse = serde_json::from_slice(
            &ext_deploy
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("ext json");
        let r_400_ext = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": ext_w.worker.worker_id,
                            "mtp": true
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_400_ext");
        assert_eq!(r_400_ext.status(), StatusCode::BAD_REQUEST);

        // 3. Escaped engram -> 403 PathTraversal; invalid max_seq_len -> 400 InvalidFlag.
        let r_403 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": wid,
                            "engram": {
                                "kind": "file",
                                "path": outside_engram.display().to_string(),
                                "mode": "ram"
                            }
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_403");
        assert_eq!(r_403.status(), StatusCode::FORBIDDEN);

        let r_400_seq = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": wid,
                            "max_seq_len": 512
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_400_seq");
        assert_eq!(r_400_seq.status(), StatusCode::BAD_REQUEST);

        // 4. Red delta VRAM preflight -> 422 without stopping the running worker!
        // Worker currently uses 256 + 32 = 288 MiB. Set GPU used=1740 / total=2048:
        // adjusted_used = 1740 - 288 = 1452; candidate (1M KV = 192 MiB) -> 1452 + 256 + 192 = 1900 -> free 148 < 256 (Red!).
        {
            let mut g = gpu_state.lock();
            g.used_vram_mib = 1740;
            g.free_vram_mib = 308;
        }
        let r_422 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": wid,
                            "max_seq_len": 1_048_576,
                            "drain_timeout_secs": 1
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_422");
        assert_eq!(r_422.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let red_body: serde_json::Value = serde_json::from_slice(
            &r_422.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("422 json");
        assert_eq!(red_body["error"]["code"], "preflight_rejected");
        assert_eq!(red_body["preflight"]["level"], "red");
        // Verify original worker was NOT stopped or mutated.
        assert_eq!(harness.argvs().len(), 1);
        let live_after_red = invram.list_workers_with_live_health().await;
        assert_eq!(live_after_red.len(), 1);
        assert_eq!(live_after_red[0].state, WorkerState::Healthy);
        assert_eq!(live_after_red[0].max_seq_len, 4096);
        assert_eq!(live_after_red[0].pid, orig_pid);

        // 5. Relax GPU headroom -> live reconfigure respawns preserving exact worker_id and slot!
        {
            let mut g = gpu_state.lock();
            g.used_vram_mib = 512;
            g.free_vram_mib = 1536;
        }
        let r_200 = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": wid,
                            "max_seq_len": 65_536,
                            "mtp": true,
                            "no_think": true,
                            "drain_timeout_secs": 1
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_200");
        assert_eq!(r_200.status(), StatusCode::OK);
        let updated: DeployResponse = serde_json::from_slice(
            &r_200.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("reconfig json");
        assert_eq!(updated.worker.worker_id, wid);
        assert_eq!(updated.worker.slot, Some(SlotAlias::Coder));
        assert_eq!(updated.worker.state, WorkerState::Healthy);
        assert_eq!(updated.worker.max_seq_len, 65_536);
        assert!(updated.worker.mtp_enabled);
        assert!(!updated.worker.thinking_enabled);
        assert_eq!(updated.worker.engram_gpu_vram_mib, 0);

        let argvs = harness.argvs();
        assert_eq!(argvs.len(), 2);
        assert!(argvs[1].windows(2).any(|w| w == ["--max-seq-len", "65536"]));
        assert!(argvs[1].iter().any(|a| a == "--mtp"));
        assert!(argvs[1].iter().any(|a| a == "--no-think"));

        // 6. Engram-only reconfigure delegates cleanly to switch_engram_live preserving worker_id/slot.
        let r_engram = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/reconfigure")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "worker_id": wid,
                            "engram": {
                                "kind": "file",
                                "path": coding_engram.display().to_string(),
                                "mode": "ram"
                            },
                            "drain_timeout_secs": 1
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_engram");
        assert_eq!(r_engram.status(), StatusCode::OK);
        let engram_updated: DeployResponse = serde_json::from_slice(
            &r_engram
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("engram json");
        assert_eq!(engram_updated.worker.worker_id, wid);
        assert_eq!(engram_updated.worker.slot, Some(SlotAlias::Coder));
        assert_eq!(
            engram_updated.worker.engram,
            EngramSelection::File {
                path: fs::canonicalize(&coding_engram).expect("canon engram"),
                mode: EngramMode::Ram,
            }
        );

        let _ = invram.unload_worker(&wid).await;
        vllm_handle.abort();
        harness.abort_all();
    }

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &std::ffi::OsStr) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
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

    #[tokio::test]
    async fn agent_runtime_rejects_outside_dir_403_and_hot_pairs_allowed_binary_200() {
        let allowed_runtime_dir = TempDir::new().expect("allowed runtime dir");
        let outside_dir = TempDir::new().expect("outside dir");

        let _env_guard = EnvVarGuard::set(
            "SWITCHBOARD_RUNTIME_INSTALL_DIR",
            allowed_runtime_dir.path().as_os_str(),
        );

        let outside_bin = outside_dir.path().join("invram-run");
        std::fs::write(&outside_bin, b"evil").expect("write outside bin");

        let allowed_bin = allowed_runtime_dir.path().join("invram-run");
        let allowed_cubin = allowed_runtime_dir.path().join("cubin");
        std::fs::create_dir_all(&allowed_cubin).expect("create cubin dir");
        let guards_check = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        assert_eq!(
            guards_check
                .resolve_cubin_dir(allowed_cubin.to_str())
                .expect("cubin dir inside runtime install dir should pass"),
            Some(std::fs::canonicalize(&allowed_cubin).expect("canon cubin"))
        );
        assert!(matches!(
            guards_check.resolve_cubin_dir(outside_dir.path().to_str()),
            Err(SwitchboardError::PathTraversal { .. })
        ));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&allowed_bin, "#!/bin/sh\necho \"invram-run 0.3.0-test\"\n")
                .expect("write allowed script");
            std::fs::set_permissions(&allowed_bin, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        #[cfg(not(unix))]
        {
            std::fs::write(&allowed_bin, b"mock-bin").expect("write allowed bin");
        }

        let app = build_agent_router(test_config(
            AGENT_DEFAULT_HOST,
            None,
            Vec::new(),
            Vec::new(),
        ))
        .expect("router");

        // 1. Outside dir -> 403 Forbidden (`path_traversal`).
        let r_outside = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/runtime")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&RegisterRuntimeRequest {
                            binary_path: outside_bin.display().to_string(),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_outside");
        assert_eq!(r_outside.status(), StatusCode::FORBIDDEN);

        // 2. Directory itself -> 403 Forbidden.
        let r_dir = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/runtime")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&RegisterRuntimeRequest {
                            binary_path: allowed_runtime_dir.path().display().to_string(),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_dir");
        assert_eq!(r_dir.status(), StatusCode::FORBIDDEN);

        // 3. Symlink inside allowed dir escaping outside -> 403 Forbidden.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let escape_link = allowed_runtime_dir.path().join("invram-escape");
            symlink(&outside_bin, &escape_link).expect("symlink");
            let r_link = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .method(Method::POST)
                        .uri("/agent/runtime")
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&RegisterRuntimeRequest {
                                binary_path: escape_link.display().to_string(),
                            })
                            .expect("json"),
                        ))
                        .expect("req"),
                )
                .await
                .expect("r_link");
            assert_eq!(r_link.status(), StatusCode::FORBIDDEN);
        }

        // 4. Allowed regular file -> 200 OK hot-pairs configured_bin and returns updated runtime status.
        let r_ok = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/runtime")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&RegisterRuntimeRequest {
                            binary_path: allowed_bin.display().to_string(),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("r_ok");
        if cfg!(not(unix)) {
            // The non-Unix fixture contains plain bytes, not a runnable engine.
            assert_eq!(r_ok.status(), StatusCode::BAD_REQUEST);
            return;
        }
        assert_eq!(r_ok.status(), StatusCode::OK);
        let status: AgentRuntimeStatusResponse = serde_json::from_slice(
            &r_ok.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("runtime json");
        let expected_canon = fs::canonicalize(&allowed_bin)
            .expect("canon")
            .display()
            .to_string();
        assert!(status.installed);
        assert_eq!(status.binary_path.as_deref(), Some(expected_canon.as_str()));
        assert_eq!(status.sha256, None);
        let saved = TempDir::new().unwrap();
        save_paired_runtime(saved.path(), Path::new(&expected_canon)).unwrap();
        assert_eq!(
            paired_runtime(saved.path()),
            Some(PathBuf::from(&expected_canon))
        );
        // A previously accepted path can be removed or cease to be allowed.
        save_paired_runtime(saved.path(), &outside_bin).unwrap();
        assert_eq!(paired_runtime(saved.path()), None);
        fs::write(saved.path().join("runtime.json"), b"broken").unwrap();
        assert_eq!(paired_runtime(saved.path()), None);
        #[cfg(unix)]
        assert_eq!(status.version.as_deref(), Some("invram-run 0.3.0-test"));

        // 5. Subsequent GET /agent/runtime reflects the hot-paired binary.
        let r_get = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/runtime")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("r_get");
        assert_eq!(r_get.status(), StatusCode::OK);
        let get_status: AgentRuntimeStatusResponse = serde_json::from_slice(
            &r_get.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("get runtime json");
        assert_eq!(get_status, status);
    }

    #[tokio::test]
    async fn magnitude_subpath_preflight_deploy_probe_and_proxy_preserve_inference_prefix() {
        let mock_magnitude = Router::new()
            .route(
                "/inference/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "magnitude-coder-32b" }]
                    }))
                }),
            )
            .route(
                "/inference/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "id": "chatcmpl-mag-1",
                        "choices": [{ "message": { "content": "hello from magnitude inference" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_magnitude).await;
        });

        let expected_base = format!("http://127.0.0.1:{port}/inference");
        let raw_with_v1 = format!("http://127.0.0.1:{port}/inference/v1/");

        let cfg = test_config(AGENT_DEFAULT_HOST, None, Vec::new(), Vec::new());
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let invram = Arc::new(InvramNativeProvider::new(guards.clone(), None).expect("invram"));
        let dead = unreachable_local_url();
        let app = build_router_with_state(AgentState {
            node_id: "magnitude-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram: Arc::clone(&invram),
            ollama: Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama")),
            llama_cpp: Arc::new(
                LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                    .expect("llama_cpp"),
            ),
            vllm: Arc::new(VllmProvider::with_base_url(raw_with_v1.clone()).expect("vllm")),
            mlx: Arc::new(MlxProvider::with_base_url(dead).expect("mlx")),
            proxy_client: providers::build_non_pooling_client().expect("proxy client"),
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // 1. POST /agent/preflight accepts sub-path + trailing /v1 URL -> 200 OK Green (0 extra VRAM).
        let pf_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&VramPreflightRequest {
                            gpu_index: 0,
                            gpu_indices: Vec::new(),
                            model_path: raw_with_v1.clone(),
                            max_seq_len: 32_768,
                            engram: EngramSelection::None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("pf resp");
        assert_eq!(pf_resp.status(), StatusCode::OK);
        let pf: VramPreflightResponse = serde_json::from_slice(
            &pf_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("pf json");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert_eq!(pf.estimated_weights_mib, 0);
        assert_eq!(pf.estimated_kv_mib, 0);

        // 2. Deploy via /agent/deploy with trailing `/v1/` stores clean `/inference` base URL.
        let deploy_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::Vllm,
                            model_path: raw_with_v1,
                            model_name: String::new(),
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
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("deploy");
        assert_eq!(deploy_resp.status(), StatusCode::OK);
        let deployed: DeployResponse = serde_json::from_slice(
            &deploy_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("deploy json");
        let wid = deployed.worker.worker_id.clone();
        assert_eq!(deployed.worker.model_name, "magnitude-coder-32b");
        assert_eq!(deployed.worker.model_path, expected_base);

        // 3. POST /agent/probe hits `/inference/v1/models` and `/inference/v1/chat/completions`.
        let probe_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/probe")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&ProbeRequest {
                            worker_id: wid.clone(),
                            prompt: Some("ping".to_string()),
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("probe");
        assert_eq!(probe_resp.status(), StatusCode::OK);
        let probe_json: serde_json::Value = serde_json::from_slice(
            &probe_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("probe json");
        assert_eq!(probe_json["healthy"], true);
        assert_eq!(probe_json["sample_output"], "hello from magnitude inference");

        // 4. Proxy `/agent/workers/:id/proxy/v1/chat/completions` -> `/inference/v1/chat/completions`.
        let proxy_resp = app
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/chat/completions"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"magnitude-coder-32b","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .expect("req"),
            )
            .await
            .expect("proxy");
        assert_eq!(proxy_resp.status(), StatusCode::OK);
        let proxy_json: serde_json::Value = serde_json::from_slice(
            &proxy_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("proxy json");
        assert_eq!(
            proxy_json["choices"][0]["message"]["content"],
            "hello from magnitude inference"
        );

        server_handle.abort();
    }

    #[tokio::test]
    async fn pooled_preflight_load_gpus_alias_and_runtime_supports_multi_gpu() {
        let allowed_models = TempDir::new().expect("models dir");
        let gguf = allowed_models.path().join("big-70b.gguf");
        std::fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");

        let gpus = vec![
            GpuTelemetry {
                index: 0,
                name: "Mock RTX A".to_string(),
                total_vram_mib: 8192,
                used_vram_mib: 512,
                free_vram_mib: 7680,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
            GpuTelemetry {
                index: 1,
                name: "Mock RTX B".to_string(),
                total_vram_mib: 8192,
                used_vram_mib: 512,
                free_vram_mib: 7680,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
        ];

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![allowed_models.path().to_path_buf()],
                Vec::new(),
            ),
            gpus,
        );

        // 1. Pooled GGUF preflight across [0, 1] sums both GPUs (16384 MiB total) -> Green.
        let pf_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&VramPreflightRequest {
                            gpu_index: 0,
                            gpu_indices: vec![0, 1],
                            model_path: gguf.display().to_string(),
                            max_seq_len: 32_768,
                            engram: EngramSelection::None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("preflight");
        assert_eq!(pf_resp.status(), StatusCode::OK);
        let pf: VramPreflightResponse = serde_json::from_slice(
            &pf_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("pf json");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert_eq!(pf.gpu_index, 0);
        assert_eq!(pf.gpu_indices, vec![0, 1]);
        assert_eq!(pf.gpu_total_mib, 16384);
        assert_eq!(pf.engram_gpu_vram_mib, 0);

        // 2. Missing GPU index in pooled preflight -> 404 NotFound.
        let missing_gpu = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&VramPreflightRequest {
                            gpu_index: 0,
                            gpu_indices: vec![0, 7],
                            model_path: gguf.display().to_string(),
                            max_seq_len: 32_768,
                            engram: EngramSelection::None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("missing gpu");
        assert_eq!(missing_gpu.status(), StatusCode::NOT_FOUND);

        // 3. > 16 GPUs rejected with 400 InvalidFlag.
        let too_many: Vec<u32> = (0..17).collect();
        let bad_count = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&VramPreflightRequest {
                            gpu_index: 0,
                            gpu_indices: too_many,
                            model_path: gguf.display().to_string(),
                            max_seq_len: 32_768,
                            engram: EngramSelection::None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("bad count");
        assert_eq!(bad_count.status(), StatusCode::BAD_REQUEST);

        // 4. POST /agent/load accepts `"gpus": [0, 1]` alias and rejects > 16 GPUs with 400.
        let bad_load = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "provider": "llama_cpp",
                            "model": gguf.display().to_string(),
                            "gpus": (0..17).collect::<Vec<u32>>()
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("bad load");
        assert_eq!(bad_load.status(), StatusCode::BAD_REQUEST);

        // 5. GET /agent/runtime includes `supports_multi_gpu` boolean.
        let rt_resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/runtime")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("runtime");
        assert_eq!(rt_resp.status(), StatusCode::OK);
        let rt_json: serde_json::Value = serde_json::from_slice(
            &rt_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("rt json");
        assert!(rt_json["supports_multi_gpu"].is_boolean());
    }

    #[test]
    fn agent_load_request_defaults_auto_for_invram_and_32k_for_external() {
        let cfg = test_config(AGENT_DEFAULT_HOST, None, Vec::new(), Vec::new());
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let invram = Arc::new(InvramNativeProvider::new(guards.clone(), None).expect("invram"));
        let dead = unreachable_local_url();
        let state = AgentState {
            node_id: "load-default-test".to_string(),
            started_at: Instant::now(),
            auth,
            invram: Arc::clone(&invram),
            ollama: Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama")),
            llama_cpp: Arc::new(
                LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                    .expect("llama_cpp"),
            ),
            vllm: Arc::new(VllmProvider::with_base_url(dead.clone()).expect("vllm")),
            mlx: Arc::new(MlxProvider::with_base_url(dead).expect("mlx")),
            proxy_client: providers::build_non_pooling_client().expect("proxy client"),
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        };

        // Omitted max_seq_len -> 0 (auto) for InvramNative.
        let req_invram: AgentLoadRequest =
            serde_json::from_str(r#"{"model":"/models/demo.g8d"}"#).expect("invram req");
        let deploy_invram = resolve_agent_load_request(&state, req_invram).expect("resolve invram");
        assert_eq!(deploy_invram.max_seq_len, MAX_SEQ_LEN_AUTO);

        // Explicit `"kv_len": "auto"` -> 0.
        let req_kv_auto: AgentLoadRequest =
            serde_json::from_str(r#"{"model":"/models/demo.g8d","kv_len":"AUTO"}"#)
                .expect("kv_len auto");
        let deploy_kv_auto = resolve_agent_load_request(&state, req_kv_auto).expect("resolve auto");
        assert_eq!(deploy_kv_auto.max_seq_len, MAX_SEQ_LEN_AUTO);

        // Omitted max_seq_len -> 32_768 for external providers.
        let req_ext: AgentLoadRequest =
            serde_json::from_str(r#"{"provider":"ollama","model":"qwen2.5:7b"}"#).expect("ext req");
        let deploy_ext = resolve_agent_load_request(&state, req_ext).expect("resolve ext");
        assert_eq!(deploy_ext.max_seq_len, 32_768);
    }

    #[tokio::test]
    async fn discover_model_dirs_and_dynamic_model_dirs_endpoint_work_end_to_end() {
        let base = tempfile::Builder::new()
            .prefix("sb-mdisc-")
            .tempdir()
            .expect("tempdir");

        let safe_root = base.path().join("safe_home");
        let outside_unsafe = base.path().join("outside_unsafe");
        let scan_root = safe_root.join("models");
        let export_dir = safe_root.join("exports").join("pack_a");
        let shared_models_dir = safe_root.join("Shared").join("Models");
        let restricted_dir = safe_root.join(".ssh");

        fs::create_dir_all(&scan_root).expect("scan_root");
        fs::create_dir_all(&export_dir).expect("export_dir");
        fs::create_dir_all(&shared_models_dir).expect("shared_models_dir");
        fs::create_dir_all(&outside_unsafe).expect("outside_unsafe");
        fs::create_dir_all(&restricted_dir).expect("restricted_dir");

        fs::write(export_dir.join("target_weights.g8d"), vec![0u8; 512]).expect("export g8d");
        fs::write(shared_models_dir.join("shared_pack.g8d"), vec![0u8; 512]).expect("shared g8d");
        fs::write(outside_unsafe.join("escaped.g8d"), vec![0u8; 512]).expect("outside g8d");
        fs::write(restricted_dir.join("blocked.g8d"), vec![0u8; 512]).expect("blocked g8d");

        let nested_gguf_dir = scan_root.join("ggufs");
        fs::create_dir_all(&nested_gguf_dir).expect("ggufs");
        fs::write(nested_gguf_dir.join("qwen.gguf"), vec![0u8; 1024]).expect("gguf");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(
                export_dir.join("target_weights.g8d"),
                scan_root.join("linked_pack.g8d"),
            )
            .expect("safe symlink");
            symlink(
                outside_unsafe.join("escaped.g8d"),
                scan_root.join("unsafe_link.g8d"),
            )
            .expect("unsafe symlink");
            symlink(
                restricted_dir.join("blocked.g8d"),
                scan_root.join("restricted_link.g8d"),
            )
            .expect("restricted symlink");
        }

        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        discover_model_dirs_in_roots(
            std::slice::from_ref(&safe_root),
            std::slice::from_ref(&safe_root),
            &guards,
        );

        let roots = guards.model_roots();
        assert!(roots.contains(&fs::canonicalize(&nested_gguf_dir).unwrap()));
        assert!(roots.contains(&fs::canonicalize(&shared_models_dir).unwrap()));
        assert!(!roots.contains(&fs::canonicalize(&outside_unsafe).unwrap()));
        assert!(!roots.contains(&fs::canonicalize(&restricted_dir).unwrap()));
        #[cfg(unix)]
        {
            assert!(
                roots.contains(&fs::canonicalize(&export_dir).unwrap()),
                "canonical parent of safe symlinked .g8d must be added"
            );
        }

        // Dynamic /agent/model-dirs endpoints enforce auth + validation + live inventory update.
        let token = "token-model-dirs-32-bytes-secret-123".to_string();
        let app = build_agent_router(test_config(
            "0.0.0.0",
            Some(token.clone()),
            Vec::new(),
            Vec::new(),
        ))
        .expect("router");

        // Unauthenticated -> 401
        let unauth = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/model-dirs")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Forbidden system root -> 403
        let bad_sys = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/model-dirs")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"path":"/etc"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_sys.status(), StatusCode::FORBIDDEN);

        // Valid folder -> 200 OK and discovers GGUF immediately.
        let custom_dir = base.path().join("custom_drop");
        fs::create_dir_all(&custom_dir).expect("custom_drop");
        fs::write(custom_dir.join("coder.g8d"), vec![0u8; 1024]).expect("coder.g8d");
        fs::write(custom_dir.join("helper.gguf"), vec![0u8; 1024]).expect("helper.gguf");

        let ok_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/model-dirs")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({ "path": custom_dir.display().to_string() }))
                            .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let body_bytes = ok_resp.into_body().collect().await.unwrap().to_bytes();
        let added_resp: AddModelDirResponse = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(
            added_resp.added,
            fs::canonicalize(&custom_dir).unwrap().display().to_string()
        );
        assert_eq!(added_resp.discovered_models, 2);
    }

    #[tokio::test]
    async fn external_kv_cache_preflight_grows_monotonically_with_seq_len_and_weights() {
        // Verify deterministic integer math anchors across model tiers and context lengths.
        assert_eq!(estimate_external_kv_cache_mib(2048, 4096), 113);
        assert_eq!(estimate_external_kv_cache_mib(2048, 32_768), 910);
        assert_eq!(estimate_external_kv_cache_mib(4500, 32_768), 1455);
        assert_eq!(estimate_external_kv_cache_mib(16_384, 4096), 512);
        assert_eq!(estimate_external_kv_cache_mib(16_384, 16_384), 2048);
        assert_eq!(estimate_external_kv_cache_mib(16_384, 32_768), 4096);
        assert_eq!(estimate_external_kv_cache_mib(16_384, 65_536), 8192);
        assert_eq!(estimate_external_kv_cache_mib(16_384, 262_144), 32_768);
        assert!(estimate_external_kv_cache_mib(256, 512) >= 64);

        let seq_tiers = [1024u32, 4096, 8192, 16_384, 32_768, 65_536, 131_072, 262_144, 1_048_576];
        let weight_tiers = [512u64, 1024, 2048, 4500, 8192, 16_384, 32_768, 65_536, 98_304];

        // Monotonicity wrt `effective_seq_len` for each weight tier (strictly growing from 4K upward).
        for &w in &weight_tiers {
            let mut prev = 0u64;
            for &seq in &seq_tiers {
                let kv = estimate_external_kv_cache_mib(w, seq);
                assert!(
                    kv >= prev,
                    "KV estimate must be non-decreasing wrt seq_len (w={w}, seq={seq}, kv={kv}, prev={prev})"
                );
                if seq > 4096 {
                    assert!(
                        kv > prev,
                        "KV estimate must strictly grow with seq_len above 4K (w={w}, seq={seq}, kv={kv}, prev={prev})"
                    );
                }
                prev = kv;
            }
        }

        // Monotonicity wrt `estimated_weights_mib` for each seq_len (strictly growing across 1024..=65536 @ >=4K).
        for &seq in &seq_tiers {
            let mut prev = 0u64;
            for &w in &weight_tiers {
                let kv = estimate_external_kv_cache_mib(w, seq);
                assert!(
                    kv >= prev,
                    "KV estimate must be non-decreasing wrt weights (w={w}, seq={seq}, kv={kv}, prev={prev})"
                );
                if seq >= 4096 && (2048..=65_536).contains(&w) {
                    assert!(
                        kv > prev,
                        "KV estimate must strictly grow with weights inside 1..64 GiB @ >=4K (w={w}, seq={seq}, kv={kv}, prev={prev})"
                    );
                }
                prev = kv;
            }
        }

        // End-to-end `/agent/preflight` check on an allow-listed `.gguf` file.
        let allowed_models = TempDir::new().expect("models dir");
        let gguf = allowed_models.path().join("coder-demo.gguf");
        fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![allowed_models.path().to_path_buf()],
                Vec::new(),
            ),
            vec![GpuTelemetry {
                index: 0,
                name: "Mock RTX".to_string(),
                total_vram_mib: 12_288,
                used_vram_mib: 512,
                free_vram_mib: 11_776,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            }],
        );

        let mut prev_pf_kv = 0u64;
        for seq in [4096u32, 16_384, 32_768, 65_536] {
            let resp = app
                .clone()
                .oneshot(
                    HttpRequest::builder()
                        .method(Method::POST)
                        .uri("/agent/preflight")
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&VramPreflightRequest {
                                gpu_index: 0,
                                gpu_indices: Vec::new(),
                                model_path: gguf.display().to_string(),
                                max_seq_len: seq,
                                engram: EngramSelection::None,
                            })
                            .expect("json"),
                        ))
                        .expect("req"),
                )
                .await
                .expect("preflight");
            assert_eq!(resp.status(), StatusCode::OK);
            let pf: VramPreflightResponse = serde_json::from_slice(
                &resp.into_body().collect().await.expect("body").to_bytes(),
            )
            .expect("pf json");
            assert_eq!(
                pf.estimated_kv_mib,
                estimate_external_kv_cache_mib(pf.estimated_weights_mib, seq)
            );
            assert!(pf.estimated_kv_mib > prev_pf_kv);
            prev_pf_kv = pf.estimated_kv_mib;
        }
    }

    #[tokio::test]
    async fn ord031_universal_preflight_anchors_to_free_vram_across_8_12_24gb_tiers() {
        let allowed_models = TempDir::new().expect("models dir");
        let gguf = allowed_models.path().join("coder-small.gguf");
        fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");

        // Write synthetic 11,943 MiB .g8d header (`needed = 11943 + 32 = 11975` @ auto KV)
        // to verify exact `-80 MiB` (`projected_total = 12368`) on 12 GB card with `used=4, free=11895`.
        let g8d_11943 = allowed_models.path().join("tight11943.g8d");
        {
            let nbytes = 11_943u64 * 1024 * 1024;
            let hdr = format!(r#"{{"tensors":{{"blk.0.weight":{{"nbytes":{nbytes}}}}}}}"#);
            let hb = hdr.as_bytes();
            let mut buf = Vec::with_capacity(16 + hb.len());
            buf.extend_from_slice(b"G8D1");
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            buf.extend_from_slice(hb);
            fs::write(&g8d_11943, buf).expect("write g8d");
        }

        let gpus = vec![
            GpuTelemetry {
                index: 0,
                name: "Mock 8GB Tier".to_string(),
                total_vram_mib: 8_192,
                used_vram_mib: 6,
                free_vram_mib: 7_840,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
            GpuTelemetry {
                index: 1,
                name: "Mock 12GB Tier".to_string(),
                total_vram_mib: 12_288,
                used_vram_mib: 4,
                free_vram_mib: 11_895,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
            GpuTelemetry {
                index: 2,
                name: "Mock 24GB Tier".to_string(),
                total_vram_mib: 24_576,
                used_vram_mib: 12,
                free_vram_mib: 24_120,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
        ];

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![allowed_models.path().to_path_buf()],
                Vec::new(),
            ),
            gpus.clone(),
        );

        // Exact math check via `/agent/preflight` on 12 GB GPU 1:
        // total=12288, used=4, free=11895, weights=11943, kv=32 -> projected_total=12368, projected_free=-80.
        let resp_12g = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/preflight")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&VramPreflightRequest {
                            gpu_index: 1,
                            gpu_indices: Vec::new(),
                            model_path: g8d_11943.display().to_string(),
                            max_seq_len: MAX_SEQ_LEN_AUTO,
                            engram: EngramSelection::None,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("preflight 12g");
        assert_eq!(resp_12g.status(), StatusCode::OK);
        let pf_12g: VramPreflightResponse = serde_json::from_slice(
            &resp_12g.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("pf 12g");
        assert_eq!(pf_12g.currently_used_mib, 393);
        assert_eq!(pf_12g.projected_total_mib, 12_368);
        assert_eq!(pf_12g.projected_free_mib, -80);

        // Across all 3 tiers (8 GB, 12 GB, 24 GB) and Cases A/B/C, `projected_free_mib`
        // MUST anchor strictly to `free_vram_mib - (weights + kv)` and never exceed `free_vram_mib`.
        for gpu in &gpus {
            for target in [
                "http://127.0.0.1:8000".to_string(),
                gguf.display().to_string(),
                "custom-engine-tag".to_string(),
            ] {
                let resp = app
                    .clone()
                    .oneshot(
                        HttpRequest::builder()
                            .method(Method::POST)
                            .uri("/agent/preflight")
                            .header(CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                serde_json::to_vec(&VramPreflightRequest {
                                    gpu_index: gpu.index,
                                    gpu_indices: Vec::new(),
                                    model_path: target.clone(),
                                    max_seq_len: 4096,
                                    engram: EngramSelection::None,
                                })
                                .expect("json"),
                            ))
                            .expect("req"),
                    )
                    .await
                    .expect("preflight tier");
                assert_eq!(resp.status(), StatusCode::OK);
                let pf: VramPreflightResponse = serde_json::from_slice(
                    &resp.into_body().collect().await.expect("body").to_bytes(),
                )
                .expect("pf json");
                let needed = (pf.estimated_weights_mib + pf.estimated_kv_mib) as i64;
                assert_eq!(
                    pf.currently_used_mib,
                    gpu.total_vram_mib - gpu.free_vram_mib,
                    "tier {} ({target}) must include driver-reserved VRAM in currently_used_mib",
                    gpu.name
                );
                assert_eq!(
                    pf.projected_free_mib,
                    (gpu.free_vram_mib as i64) - needed,
                    "tier {} ({target}) projected_free_mib must equal free_vram_mib - needed",
                    gpu.name
                );
                assert!(pf.projected_free_mib <= gpu.free_vram_mib as i64);
            }
        }
    }

    #[tokio::test]
    async fn ord035_agent_inventory_marks_incompatible_g8d_supports_engram_false() {
        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");

        let legacy_g8d = models.path().join("legacy-v02.g8d");
        std::fs::write(&legacy_g8d, b"G8D\0\x02\x00\x00\x00legacy_payload")
            .expect("write legacy g8d");

        let valid_g8d = models.path().join("valid-v035.g8d");
        let hdr_json = r#"{"format_version":1,"tensors":{"__codebook__/vq1_g4d_256":{"nbytes":2048},"__codebook__/vq1_g8d_256":{"nbytes":4096},"blk.0.weight":{"nbytes":268435456}}}"#;
        let mut buf = Vec::with_capacity(16 + hdr_json.len());
        buf.extend_from_slice(b"G8D1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr_json.as_bytes());
        std::fs::write(&valid_g8d, buf).expect("write valid g8d");

        let app = router_with_mock_gpu(
            test_config(
                AGENT_DEFAULT_HOST,
                None,
                vec![models.path().to_path_buf()],
                vec![engrams.path().to_path_buf()],
            ),
            vec![],
        );

        let inv_resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/agent/inventory")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("inventory");
        assert_eq!(inv_resp.status(), StatusCode::OK);
        let inv: AgentInventoryResponse = serde_json::from_slice(
            &inv_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("inventory json");

        let legacy_entry = inv
            .models
            .iter()
            .find(|m| m.name == "legacy-v02")
            .expect("legacy-v02 present");
        assert_eq!(legacy_entry.provider, ProviderKind::InvramNative);
        assert!(
            !legacy_entry.supports_engram,
            "incompatible G8D\\0 pack must set supports_engram=false in inventory"
        );

        let valid_entry = inv
            .models
            .iter()
            .find(|m| m.name == "valid-v035")
            .expect("valid-v035 present");
        assert_eq!(valid_entry.provider, ProviderKind::InvramNative);
        assert!(
            valid_entry.supports_engram,
            "compatible G8D1 pack must retain supports_engram=true in inventory"
        );
    }

    #[tokio::test]
    async fn ord036_engram_mode_auto_and_worker_proxy_v1_decision() {
        assert_eq!(
            parse_optional_engram_mode(Some("auto")).expect("auto"),
            EngramMode::Auto
        );
        assert_eq!(
            parse_optional_engram_mode(Some(" AUTO ")).expect("AUTO"),
            EngramMode::Auto
        );
        let bad_err = parse_optional_engram_mode(Some("disk")).expect_err("invalid mode");
        assert!(
            bad_err
                .to_string()
                .contains("expected `ram`, `nvme`, or `auto`"),
            "unexpected error text: {bad_err}"
        );

        let models = TempDir::new().expect("models dir");
        let engrams = TempDir::new().expect("engrams dir");
        let bin_dir = TempDir::new().expect("bin dir");

        let model_file = models.path().join("auto-engram-demo.g8d");
        std::fs::write(&model_file, vec![0u8; 4096]).expect("write model");
        let coding_engram = engrams.path().join("engram_coding.bin");
        std::fs::write(&coding_engram, vec![1u8; 2048]).expect("write engram");
        let mock_bin = bin_dir.path().join("invram-run");
        std::fs::write(&mock_bin, b"mock").expect("write mock bin");

        // Mock upstream worker serving `/v1/models` and Mid-Layer `POST /v1/decision`.
        let mock_decision_worker = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({ "data": [{ "id": "decision-worker" }] })) }),
            )
            .route(
                "/v1/decision",
                post(|Json(payload): Json<serde_json::Value>| async move {
                    let threshold = payload
                        .get("threshold")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.85);
                    Json(json!({
                        "confidence": 0.92,
                        "escalate": 0.92 < threshold,
                        "temperature_cal": 1.0,
                        "stop_reached": 1,
                        "tap_depth_pct": 33,
                        "coding_engram_recommended": true
                    }))
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_decision_worker).await;
        });

        let harness = MockWorkerHarness::new();
        let gpu = GpuTelemetry {
            index: 0,
            name: "Mock 24G GPU".to_string(),
            total_vram_mib: 24_576,
            used_vram_mib: 512,
            free_vram_mib: 24_064,
            temperature_c: Some(40),
            power_watts: Some(30.0),
            util_pct: Some(5),
            is_unified_memory: false,
        };
        let token = "ord036-proxy-token-32-bytes-long".to_string();
        let cfg = AgentServerConfig {
            host: "0.0.0.0".to_string(),
            port: AGENT_DEFAULT_PORT,
            bearer_token: Some(token.clone()),
            token_file: None,
            model_dirs: vec![models.path().to_path_buf()],
            engram_dirs: vec![engrams.path().to_path_buf()],
            invram_bin: Some(mock_bin),
        };
        let auth = Arc::new(AgentAuth::from_config(&cfg).expect("auth"));
        let guards = AgentPathGuards::new(
            cfg.model_dirs.clone(),
            cfg.engram_dirs.clone(),
            cfg.invram_bin.as_deref(),
        );
        let invram = Arc::new(
            InvramNativeProvider::with_test_hooks(
                guards.clone(),
                cfg.invram_bin.clone(),
                Arc::new(move || vec![gpu.clone()]),
                harness.spawner(),
            )
            .expect("invram"),
        );
        let dead = unreachable_local_url();
        let app = build_router_with_state(AgentState {
            node_id: "ord036-node".to_string(),
            started_at: Instant::now(),
            auth,
            invram: Arc::clone(&invram),
            ollama: Arc::new(OllamaProvider::with_base_url(dead.clone()).expect("ollama")),
            llama_cpp: Arc::new(
                LlamaCppProvider::with_options(guards, invram.port_pool(), None, None)
                    .expect("llama_cpp"),
            ),
            vllm: Arc::new(
                VllmProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port()))
                    .expect("vllm"),
            ),
            mlx: Arc::new(MlxProvider::with_base_url(dead).expect("mlx")),
            proxy_client: providers::build_non_pooling_client().expect("proxy client"),
            auto_discover_live: false,
            last_auto_discovery: Arc::new(Mutex::new(None)),
        })
        .expect("router");

        // 1. `/agent/load` with `"engram_mode": "auto"` emits `["--engram-mode", "auto"]` and `0 MiB` Engram GPU VRAM.
        let load_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/load")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": model_file.display().to_string(),
                            "engram": "coding",
                            "engram_mode": "auto"
                        }))
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("load auto engram");
        assert_eq!(load_resp.status(), StatusCode::OK);
        let loaded: DeployResponse = serde_json::from_slice(
            &load_resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("deploy json");
        assert_eq!(loaded.worker.engram_gpu_vram_mib, 0);
        assert_eq!(
            loaded.worker.engram,
            EngramSelection::File {
                path: fs::canonicalize(&coding_engram).expect("canon engram"),
                mode: EngramMode::Auto,
            }
        );
        let argvs = harness.argvs();
        assert_eq!(argvs.len(), 1);
        assert!(argvs[0].windows(2).any(|w| w == ["--engram-mode", "auto"]));

        // 2. Attach worker for proxy testing and verify `POST /v1/decision` -> 200 OK while `GET /v1/decision` -> 403 Forbidden.
        let attach_resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::Vllm,
                            model_path: "decision-worker".to_string(),
                            model_name: "decision-worker".to_string(),
                            gpu_index: 0,
                            gpu_indices: Vec::new(),
                            slot: None,
                            engram: EngramSelection::None,
                            max_seq_len: 32_768,
                            mtp: false,
                            mtp_k: None,
                            mtp_vocab_limit: None,
                            no_think: false,
                            cubin_dir: None,
                            allow_multi_model: true,
                        })
                        .expect("json"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("attach");
        assert_eq!(attach_resp.status(), StatusCode::OK);
        let attached: DeployResponse = serde_json::from_slice(
            &attach_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("attach json");
        let wid = attached.worker.worker_id;

        let post_decision = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::POST)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/decision"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"prompt_preview":"write a rust test","threshold":0.85}"#,
                    ))
                    .expect("req"),
            )
            .await
            .expect("post decision");
        assert_eq!(post_decision.status(), StatusCode::OK);
        let decision_json: serde_json::Value = serde_json::from_slice(
            &post_decision
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("decision json");
        assert_eq!(decision_json["stop_reached"], 1);
        assert_eq!(decision_json["escalate"], false);
        assert_eq!(decision_json["coding_engram_recommended"], true);

        let get_decision = app
            .oneshot(
                HttpRequest::builder()
                    .method(Method::GET)
                    .uri(format!("/agent/workers/{wid}/proxy/v1/decision"))
                    .header(AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("get decision");
        assert_eq!(get_decision.status(), StatusCode::FORBIDDEN);
        let forbidden_err: ApiErrorResponse = serde_json::from_slice(
            &get_decision
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("forbidden json");
        assert_eq!(forbidden_err.error.code, "forbidden");

        let _ = invram.unload_worker(&loaded.worker.worker_id).await;
        harness.abort_all();
        server_handle.abort();
    }
}
