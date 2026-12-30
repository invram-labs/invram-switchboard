//! Gateway worker/slot registry, multi-node Node Agent bridge, zero-drop
//! `Arc<WorkerTarget>` in-flight tracking, Smart-Switch resolution,
//! bounded Grace Queue, idle-sleep auto-wake, and SSH tunnel lifecycle
//! (`REQ-10`, `REQ-17`..`REQ-24`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::future::join_all;
use parking_lot::{Mutex, RwLock};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use switchboard_agent::transports::lan::validate_lan_endpoint_url;
use switchboard_agent::transports::ssh::SshTunnelManager;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, AgentStatusResponse, DeployRequest,
    DeployResponse, UnloadRequest, WorkerInfo, WorkerState,
};
use switchboard_core::constants::{
    AGENT_DEFAULT_PORT, MAX_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP2_DEPTH_PCT,
    MIN_CASCADE_STOP1_DEPTH_PCT, MIN_CASCADE_STOP2_DEPTH_PCT, ROUTING_FEED_CAPACITY,
    SWITCHBOARD_VERSION,
};
use switchboard_core::openai::{
    ChatCompletionRequest, ChatContent, ChatContentPart, ChatMessage, ToolDefinition,
};
use switchboard_core::provider::{ProviderCapabilities, ProviderKind};
use switchboard_core::routing::{
    ConfidenceThreshold, PresetSlotSpec, RouteDecision, RoutingFeedEntry, RoutingMode, SlotAlias,
    SlotBinding, SmartRoutingConfig, WorkstationPreset,
};
use switchboard_core::transport::{NodeDescriptor, TransportKind};
use switchboard_core::ui_api::{
    AddNodeRequest, FailoverAlert, FleetSnapshotResponse, GatewayHealthResponse, NodeFleetEntry,
    NodeLogsResponse, RoutingStateResponse,
};
use switchboard_core::{ApiErrorResponse, SwitchboardError};
use tokio::sync::{watch, Notify};
use uuid::Uuid;

use crate::presets::{
    bound_ui_chat_messages, env_override_profiles_path, is_valid_ui_mode, load_persisted_profiles,
    ordered_prefix_slot_names, prewarm_slot_prefixes, save_persisted_profiles,
    trim_slot_prefixes_map, LiveWorkerSnapshot, ModelGenerationSettings, ModelSettingsResponse,
    PausedSessionSnapshot, PersistedProfilesState, ProfilesStateResponse, SaveProfileRequest,
    SlotContextPrefix, StoredProfile, UiChatMessage, UpdateModelSettingsRequest,
    MAX_MODEL_GENERATION_SETTINGS, MAX_MODEL_NAME_CHARS, MAX_PROFILES,
};
use crate::smart_router::{
    evaluate_route, ExternalCascadeMeta, RequestSignals, RoutingContext, SmartResolveOutcome,
};
use crate::GatewayServerConfig;

/// Maximum concurrent requests allowed to wait in the bounded Grace Queue.
pub const MAX_GRACE_QUEUE_WAITERS: usize = 128;

/// Maximum permitted Grace Queue timeout in seconds (prevents `Instant` overflow).
pub const MAX_GRACE_QUEUE_TIMEOUT_SECS: u64 = 3600;

/// Maximum number of `old_worker_id -> new_worker_id` wake aliases retained.
const MAX_WOKEN_WORKER_ALIASES: usize = 256;

/// Maximum number of per-node gateway event log lines retained in memory.
const NODE_EVENT_LOG_CAPACITY: usize = 200;

/// Maximum number of external client activity events retained in memory (`ORD-033`).
pub const CLIENT_ACTIVITY_CAPACITY: usize = 64;

/// Metadata-only record of an external client request observed on `/v1/*` (`ORD-033`, `ORD-034`).
///
/// Stores strictly fixed client-hint labels (`None` or one of the known client tags);
/// never stores raw header strings, IP addresses, API keys, or prompt text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalClientActivityEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub endpoint: String,
    pub protocol: String,
    pub client_hint: Option<String>,
    #[serde(default)]
    pub http_status: u16,
    #[serde(default)]
    pub is_chat_completion: bool,
    #[serde(default)]
    pub no_worker_available: bool,
}

/// Snapshot returned by `GET /api/client-activity` (`ORD-033`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientActivityResponse {
    pub latest_seq: u64,
    pub total_external_requests: u64,
    pub builtin_chat_requests: u64,
    pub events: Vec<ExternalClientActivityEvent>,
}

/// Immutable routing snapshot for an active inference worker.
///
/// Active HTTP and SSE requests hold an `Arc<WorkerTarget>` snapshot +
/// [`InFlightGuard`] so mid-session slot re-bindings never disturb streams
/// already in progress (`REQ-10`).
#[derive(Debug)]
pub struct WorkerTarget {
    pub worker_id: String,
    pub node_id: String,
    /// For `"local"` workers: `http://<host>:<port>`.
    /// For remote workers (`Lan`/`Tailscale`/`SshTunnel`):
    /// `<node.agent_base_url>/agent/workers/<worker_id>/proxy`.
    pub base_url: String,
    /// Optional Bearer token required when proxying through a remote Node Agent.
    pub bearer_token: Option<String>,
    pub model_name: String,
    pub slot: Option<SlotAlias>,
    pub max_seq_len: u32,
    pub capabilities: ProviderCapabilities,
    pub in_flight: Arc<AtomicU32>,
}

impl WorkerTarget {
    /// Current count of active in-flight requests/streams on this worker.
    #[must_use]
    pub fn in_flight_count(&self) -> u32 {
        self.in_flight.load(Ordering::Acquire)
    }
}

/// RAII guard tracking an in-flight request or open SSE stream on a worker.
#[derive(Debug)]
pub struct InFlightGuard {
    target: Arc<WorkerTarget>,
}

impl InFlightGuard {
    /// Acquire an in-flight lease on `target`.
    #[must_use]
    pub fn new(target: Arc<WorkerTarget>) -> Self {
        target.in_flight.fetch_add(1, Ordering::AcqRel);
        Self { target }
    }

    /// Borrow the pinned [`WorkerTarget`] snapshot.
    #[must_use]
    pub fn target(&self) -> &Arc<WorkerTarget> {
        &self.target
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.target.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Resolved target + in-flight guard + routing decision + feed entry ID.
#[derive(Debug)]
pub struct ResolvedRoute {
    pub target: Arc<WorkerTarget>,
    pub guard: InFlightGuard,
    pub decision: RouteDecision,
    pub feed_id: String,
}

/// Bounded Grace Queue coordinating callers waiting on an active-slot Engram
/// switch, model reload, or idle-sleep auto-wake (`REQ-10`, `REQ-19`).
#[derive(Debug)]
pub struct GraceQueue {
    reloading: Mutex<ReloadingSet>,
    generation_tx: watch::Sender<u64>,
    waiters: AtomicUsize,
}

#[derive(Debug, Default)]
struct ReloadingSet {
    slots: HashMap<SlotAlias, usize>,
    workers: BTreeMap<String, usize>,
    generation: u64,
}

impl Default for GraceQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl GraceQueue {
    /// Construct an empty bounded Grace Queue.
    #[must_use]
    pub fn new() -> Self {
        let (generation_tx, _rx) = watch::channel(0u64);
        Self {
            reloading: Mutex::new(ReloadingSet::default()),
            generation_tx,
            waiters: AtomicUsize::new(0),
        }
    }

    /// Mark a set of slots and/or a worker ID as reloading until the returned
    /// [`ReloadGuard`] is dropped.
    pub fn begin_reload(
        self: &Arc<Self>,
        slots: Vec<SlotAlias>,
        worker_id: Option<String>,
    ) -> ReloadGuard {
        let mut guard = self.reloading.lock();
        for slot in &slots {
            *guard.slots.entry(*slot).or_insert(0) += 1;
        }
        if let Some(ref wid) = worker_id {
            *guard.workers.entry(wid.clone()).or_insert(0) += 1;
        }
        guard.generation = guard.generation.wrapping_add(1);
        let gen = guard.generation;
        drop(guard);
        let _ = self.generation_tx.send(gen);

        ReloadGuard {
            queue: Arc::clone(self),
            slots,
            worker_id,
        }
    }

    /// Notify all waiting callers (e.g., after an `/agent/status` refresh clears
    /// a remote `SwitchingEngram` / `Booting` state).
    pub fn notify_all(&self) {
        let mut guard = self.reloading.lock();
        guard.generation = guard.generation.wrapping_add(1);
        let gen = guard.generation;
        drop(guard);
        let _ = self.generation_tx.send(gen);
    }

    /// Returns `true` if `slot` or `worker_id` is currently marked reloading.
    #[must_use]
    pub fn is_reloading(&self, slot: Option<SlotAlias>, worker_id: Option<&str>) -> bool {
        let guard = self.reloading.lock();
        if let Some(s) = slot {
            if guard.slots.get(&s).copied().unwrap_or(0) > 0 {
                return true;
            }
        }
        if let Some(wid) = worker_id {
            if guard.workers.get(wid).copied().unwrap_or(0) > 0 {
                return true;
            }
        }
        false
    }

    /// Subscribe to reload state transitions without lost wakeups.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.generation_tx.subscribe()
    }

    /// Acquire a bounded waiter permit (at most [`MAX_GRACE_QUEUE_WAITERS`]).
    pub fn try_acquire_waiter(self: &Arc<Self>) -> Option<WaiterGuard> {
        loop {
            let current = self.waiters.load(Ordering::Acquire);
            if current >= MAX_GRACE_QUEUE_WAITERS {
                return None;
            }
            if self
                .waiters
                .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(WaiterGuard {
                    queue: Arc::clone(self),
                });
            }
        }
    }

    /// Current number of requests parked in the Grace Queue.
    #[must_use]
    pub fn active_waiters(&self) -> usize {
        self.waiters.load(Ordering::Acquire)
    }
}

/// RAII handle that clears reloading markers and wakes all waiting callers on drop.
#[derive(Debug)]
pub struct ReloadGuard {
    queue: Arc<GraceQueue>,
    slots: Vec<SlotAlias>,
    worker_id: Option<String>,
}

impl Drop for ReloadGuard {
    fn drop(&mut self) {
        let mut guard = self.queue.reloading.lock();
        for slot in &self.slots {
            if let Some(count) = guard.slots.get_mut(slot) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    guard.slots.remove(slot);
                }
            }
        }
        if let Some(ref wid) = self.worker_id {
            if let Some(count) = guard.workers.get_mut(wid) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    guard.workers.remove(wid);
                }
            }
        }
        guard.generation = guard.generation.wrapping_add(1);
        let gen = guard.generation;
        drop(guard);
        let _ = self.queue.generation_tx.send(gen);
    }
}

/// RAII guard decrementing the bounded Grace Queue waiter count on drop.
#[derive(Debug)]
pub struct WaiterGuard {
    queue: Arc<GraceQueue>,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        self.queue.waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Per-worker rolling latency/throughput metrics tracked by the Gateway.
#[derive(Debug, Clone, Default)]
pub struct WorkerRuntimeMetrics {
    pub ttft_ms: Option<f64>,
    pub tok_per_sec: Option<f64>,
    pub last_used_ms: u64,
}

/// Preserved wake specification for an idle-slept secondary worker (`REQ-19`).
#[derive(Debug, Clone)]
pub struct SleepingWorkerSpec {
    pub node_id: String,
    pub slot: SlotAlias,
    pub old_worker_id: String,
    pub deploy_req: DeployRequest,
}

/// Persisted zero-VRAM parked `.g8d` worker record (`ORD-015`).
///
/// Parking releases 100% GPU VRAM via `POST /agent/unload` while retaining the
/// card metadata and deploy spec for 1-click `Wake Model` or automatic wake on
/// incoming requests (never emits an unverified `--park` CLI flag to `invram-run`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParkedWorkerEntry {
    pub worker_id: String,
    pub node_id: String,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    pub model_name: String,
    pub model_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<SlotAlias>,
    pub deploy_req: DeployRequest,
    pub previous_vram_mib: f64,
    pub parked_at_ms: u64,
}

/// Connection record for a single Node Agent in the fleet.
#[derive(Debug, Clone)]
pub struct NodeConnection {
    pub descriptor: NodeDescriptor,
    pub bearer_token: Option<String>,
    pub online: bool,
    pub latency_ms: Option<u64>,
    pub last_heartbeat_ms: Option<u64>,
    pub status: Option<AgentStatusResponse>,
    pub last_error: Option<String>,
}

#[derive(Debug)]
struct RegistryInner {
    nodes: BTreeMap<String, NodeConnection>,
    node_logs: BTreeMap<String, VecDeque<String>>,
    node_mutation_gen: BTreeMap<String, u64>,
    workers: BTreeMap<String, Arc<WorkerTarget>>,
    worker_infos: BTreeMap<String, WorkerInfo>,
    worker_metrics: BTreeMap<String, WorkerRuntimeMetrics>,
    slots: HashMap<SlotAlias, SlotBinding>,
    sleeping_slots: HashMap<SlotAlias, SleepingWorkerSpec>,
    parked_workers: BTreeMap<String, ParkedWorkerEntry>,
    woken_worker_aliases: BTreeMap<String, String>,
    woken_worker_alias_order: VecDeque<String>,
    routing_config: SmartRoutingConfig,
    routing_feed: VecDeque<RoutingFeedEntry>,
    failover_alerts: Vec<FailoverAlert>,
    checkpoint_context_enabled: bool,
    ui_mode: String,
    enforce_active_model: bool,
    model_generation: BTreeMap<String, ModelGenerationSettings>,
    active_profile_id: Option<String>,
    is_paused: bool,
    paused_session: Option<PausedSessionSnapshot>,
    profiles: Vec<StoredProfile>,
    live_slot_prefixes: BTreeMap<String, SlotContextPrefix>,
    client_activity_seq: u64,
    total_external_requests: u64,
    builtin_chat_requests: u64,
    client_activity_events: VecDeque<ExternalClientActivityEvent>,
}

impl RegistryInner {
    fn bump_node_gen(&mut self, node_id: &str) {
        let entry = self
            .node_mutation_gen
            .entry(node_id.to_string())
            .or_insert(0);
        *entry = entry.wrapping_add(1);
    }

    fn record_woken_worker_alias(&mut self, old_worker_id: String, new_worker_id: String) {
        if old_worker_id.is_empty() || new_worker_id.is_empty() || old_worker_id == new_worker_id {
            return;
        }
        if !self.woken_worker_aliases.contains_key(&old_worker_id) {
            while self.woken_worker_aliases.len() >= MAX_WOKEN_WORKER_ALIASES {
                if let Some(oldest) = self.woken_worker_alias_order.pop_front() {
                    self.woken_worker_aliases.remove(&oldest);
                } else if let Some(first_key) = self.woken_worker_aliases.keys().next().cloned() {
                    self.woken_worker_aliases.remove(&first_key);
                } else {
                    break;
                }
            }
            self.woken_worker_alias_order
                .push_back(old_worker_id.clone());
        }
        self.woken_worker_aliases
            .insert(old_worker_id, new_worker_id);
    }
}

/// Shared runtime state held by the `:8088` Switchboard Gateway.
#[derive(Debug, Clone)]
pub struct GatewayState {
    pub config: Arc<GatewayServerConfig>,
    pub http: Client,
    inner: Arc<RwLock<RegistryInner>>,
    pub grace: Arc<GraceQueue>,
    pub(crate) pending_runtime: Arc<tokio::sync::Mutex<Option<crate::updates::PendingRuntime>>>,
    pub(crate) session_transition: Arc<tokio::sync::Mutex<()>>,
    pub ssh_tunnels: SshTunnelManager,
    profiles_path: Option<PathBuf>,
    replica_rr: Arc<AtomicU64>,
    shutdown_notify: Arc<Notify>,
}

impl GatewayState {
    /// Construct initial Gateway state seeded with the local Node Agent (`"local"`).
    ///
    /// Pure in-memory by default unless `SWITCHBOARD_PROFILES_PATH` is explicitly set
    /// so unit/integration tests remain completely isolated from `~/.config`.
    #[must_use]
    pub fn new(config: GatewayServerConfig) -> Self {
        Self::new_with_profiles_path(config, env_override_profiles_path())
    }

    /// Construct Gateway state with optional atomic disk persistence at `profiles_path`.
    #[must_use]
    pub fn new_with_profiles_path(
        config: GatewayServerConfig,
        profiles_path: Option<PathBuf>,
    ) -> Self {
        Self::new_with_profiles_and_shutdown(config, profiles_path, Arc::new(Notify::new()))
    }

    /// Construct Gateway state with optional disk persistence and a shared
    /// graceful shutdown notifier (`ORD-025`).
    #[must_use]
    pub fn new_with_profiles_and_shutdown(
        config: GatewayServerConfig,
        profiles_path: Option<PathBuf>,
        shutdown_notify: Arc<Notify>,
    ) -> Self {
        // `invram-run v0.3.0` responds with `Connection: close`; disabling idle
        // connection pooling avoids stale keep-alive retries against local workers.
        let http = Client::builder()
            .pool_max_idle_per_host(0)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| Client::new());

        let local_agent_url = config.local_agent_url.trim_end_matches('/').to_string();
        let local_node = NodeConnection {
            descriptor: NodeDescriptor {
                node_id: "local".to_string(),
                name: "Local Node".to_string(),
                transport: TransportKind::Local,
                agent_base_url: local_agent_url,
                has_bearer_token: config.local_agent_token.is_some(),
                ssh_tunnel: None,
                tailscale_dns: None,
            },
            bearer_token: config.local_agent_token.clone(),
            online: false,
            latency_ms: None,
            last_heartbeat_ms: None,
            status: None,
            last_error: None,
        };

        let mut nodes = BTreeMap::new();
        nodes.insert("local".to_string(), local_node);

        let routing_config = SmartRoutingConfig {
            grace_queue_timeout_secs: config
                .grace_queue_timeout_secs
                .min(MAX_GRACE_QUEUE_TIMEOUT_SECS),
            ..SmartRoutingConfig::default()
        };

        let persisted = profiles_path
            .as_deref()
            .map(load_persisted_profiles)
            .unwrap_or_default();
        // Pure in-memory `GatewayState::new` (no `profiles_path`) keeps
        // `enforce_active_model = false` for backwards-compatible multi-worker
        // unit/integration tests; real persisted `run_gateway` defaults to `true`.
        let enforce_active_model = if profiles_path.is_some() {
            persisted.enforce_active_model
        } else {
            false
        };

        let mut sleeping_slots = HashMap::new();
        for parked in persisted.parked_workers.values() {
            if let Some(slot) = parked.slot {
                sleeping_slots.insert(
                    slot,
                    SleepingWorkerSpec {
                        node_id: parked.node_id.clone(),
                        slot,
                        old_worker_id: parked.worker_id.clone(),
                        deploy_req: parked.deploy_req.clone(),
                    },
                );
            }
        }

        let inner = RegistryInner {
            nodes,
            node_logs: BTreeMap::new(),
            node_mutation_gen: BTreeMap::new(),
            workers: BTreeMap::new(),
            worker_infos: BTreeMap::new(),
            worker_metrics: BTreeMap::new(),
            slots: HashMap::new(),
            sleeping_slots,
            parked_workers: persisted.parked_workers,
            woken_worker_aliases: BTreeMap::new(),
            woken_worker_alias_order: VecDeque::new(),
            routing_config,
            routing_feed: VecDeque::with_capacity(ROUTING_FEED_CAPACITY),
            failover_alerts: Vec::new(),
            checkpoint_context_enabled: persisted.checkpoint_context_enabled,
            ui_mode: persisted.ui_mode,
            enforce_active_model,
            model_generation: persisted.model_generation,
            active_profile_id: persisted.active_profile_id,
            is_paused: persisted.is_paused,
            paused_session: persisted.paused_session,
            profiles: persisted.profiles,
            live_slot_prefixes: BTreeMap::new(),
            client_activity_seq: 0,
            total_external_requests: 0,
            builtin_chat_requests: 0,
            client_activity_events: VecDeque::with_capacity(CLIENT_ACTIVITY_CAPACITY),
        };

        Self {
            config: Arc::new(config),
            http,
            inner: Arc::new(RwLock::new(inner)),
            grace: Arc::new(GraceQueue::new()),
            pending_runtime: Arc::new(tokio::sync::Mutex::new(None)),
            session_transition: Arc::new(tokio::sync::Mutex::new(())),
            ssh_tunnels: SshTunnelManager::new(),
            profiles_path,
            replica_rr: Arc::new(AtomicU64::new(0)),
            shutdown_notify,
        }
    }

    /// Return the shared graceful shutdown notifier for this gateway instance (`ORD-025`).
    #[must_use]
    pub fn shutdown_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.shutdown_notify)
    }

    /// Trigger graceful shutdown for the gateway (and co-hosted agent in `switchboard up`).
    pub fn trigger_shutdown(&self) {
        self.shutdown_notify.notify_waiters();
    }

    /// Build a `reqwest::RequestBuilder` targeting a node's Agent endpoint,
    /// attaching `Authorization: Bearer <token>` when configured.
    pub fn agent_request(
        &self,
        node_id: &str,
        method: reqwest::Method,
        path: &str,
    ) -> Result<reqwest::RequestBuilder, SwitchboardError> {
        let (base_url, token) = {
            let guard = self.inner.read();
            let node = guard
                .nodes
                .get(node_id)
                .ok_or_else(|| SwitchboardError::NotFound(format!("unknown node `{node_id}`")))?;
            (
                node.descriptor.agent_base_url.clone(),
                node.bearer_token.clone(),
            )
        };

        let url = format!("{base_url}{path}");
        let mut req = self.http.request(method, url);
        if let Some(tok) = token {
            req = req.bearer_auth(tok);
        }
        Ok(req)
    }

    /// Build a `POST` request targeting a worker's `/v1/...` endpoint.
    ///
    /// - For `"local"` workers: targets `http://<host>:<port><v1_path>` directly.
    /// - For remote workers (`Lan`/`Tailscale`/`SshTunnel`): targets
    ///   `<agent_base_url>/agent/workers/<worker_id>/proxy<v1_path>` with
    ///   `Authorization: Bearer <token>` (`ORD-011`).
    pub fn worker_post(&self, target: &WorkerTarget, v1_path: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{}", target.base_url, v1_path);
        let mut req = self.http.post(url);
        if let Some(ref tok) = target.bearer_token {
            req = req.bearer_auth(tok);
        }
        req
    }

    /// Register or upsert a remote compute node (`Lan`, `Tailscale`, or `SshTunnel`),
    /// reusing matching existing non-`local` node IDs in place and pruning duplicate
    /// offline entries for the same URL, SSH target, host, or name (`REQ-23`, `REQ-24`, `ORD-028`).
    pub fn add_node(&self, req: AddNodeRequest) -> Result<NodeFleetEntry, SwitchboardError> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err(SwitchboardError::InvalidFlag {
                flag: "name".to_string(),
                reason: "node name must not be empty".to_string(),
            });
        }

        if req.transport == TransportKind::Local {
            return Err(SwitchboardError::InvalidFlag {
                flag: "transport".to_string(),
                reason: "the built-in `local` node cannot be added via /api/nodes".to_string(),
            });
        }

        let bearer_token = req
            .bearer_token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        if let Some(ref tok) = bearer_token {
            if tok.chars().any(|c| c.is_control()) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "bearer_token".to_string(),
                    reason: "bearer_token must not contain control characters".to_string(),
                });
            }
        }

        enum ValidatedIncoming {
            Direct {
                normalized_url: String,
                tailscale_dns: Option<String>,
                host_lower: Option<String>,
            },
            Ssh {
                spec: switchboard_core::transport::SshTunnelSpec,
                host_lower: String,
            },
        }

        let incoming = match req.transport {
            TransportKind::Lan => {
                let raw = req
                    .endpoint_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SwitchboardError::InvalidFlag {
                        flag: "endpoint_url".to_string(),
                        reason: "LAN node requires `endpoint_url`".to_string(),
                    })?;
                let normalized = validate_lan_endpoint_url(raw)?;
                let host_lower = extract_normalized_url_host(&normalized);
                ValidatedIncoming::Direct {
                    normalized_url: normalized,
                    tailscale_dns: None,
                    host_lower,
                }
            }
            TransportKind::Tailscale => {
                let ts_host = req
                    .tailscale_host
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let raw_url = if let Some(url) = req
                    .endpoint_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    url.to_string()
                } else if let Some(ref host) = ts_host {
                    let clean_host = host.trim_end_matches('.');
                    if clean_host.contains("://") {
                        clean_host.to_string()
                    } else if clean_host.contains(':') && !clean_host.starts_with('[') {
                        format!("http://[{clean_host}]:{AGENT_DEFAULT_PORT}")
                    } else {
                        format!("http://{clean_host}:{AGENT_DEFAULT_PORT}")
                    }
                } else {
                    return Err(SwitchboardError::InvalidFlag {
                        flag: "tailscale_host".to_string(),
                        reason: "Tailscale node requires `tailscale_host` or `endpoint_url`"
                            .to_string(),
                    });
                };
                let normalized = validate_lan_endpoint_url(&raw_url)?;
                let host_lower = ts_host
                    .as_deref()
                    .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
                    .or_else(|| extract_normalized_url_host(&normalized));
                ValidatedIncoming::Direct {
                    normalized_url: normalized,
                    tailscale_dns: ts_host,
                    host_lower,
                }
            }
            TransportKind::SshTunnel => {
                let spec = req.ssh_tunnel.ok_or_else(|| SwitchboardError::InvalidFlag {
                    flag: "ssh_tunnel".to_string(),
                    reason: "SSH tunnel node requires `ssh_tunnel` specification".to_string(),
                })?;
                // Pre-validate spec & explicit local_port BEFORE touching existing nodes/tunnels.
                if spec.local_port != 0 {
                    switchboard_agent::transports::validate_ssh_local_port(spec.local_port)?;
                }
                let mut check_spec = spec.clone();
                if check_spec.local_port == 0 {
                    check_spec.local_port = switchboard_agent::transports::SSH_LOCAL_PORT_MIN;
                }
                check_spec.validate()?;
                let _ = check_spec.to_ssh_args()?;
                let host_lower = spec.host.trim_end_matches('.').to_ascii_lowercase();
                ValidatedIncoming::Ssh { spec, host_lower }
            }
            TransportKind::Local => unreachable!(),
        };

        let name_lower = name.to_ascii_lowercase();
        let incoming_host_lower: Option<&str> = match &incoming {
            ValidatedIncoming::Direct { host_lower, .. } => host_lower.as_deref(),
            ValidatedIncoming::Ssh { host_lower, .. } => Some(host_lower.as_str()),
        };

        // Match existing non-`local` nodes for in-place upsert & duplicate offline pruning.
        let (reused_primary_id, extra_offline_ids) = {
            let guard = self.inner.read();
            let mut exact_online = Vec::new();
            let mut exact_offline = Vec::new();
            let mut offline_identity = Vec::new();

            for (nid, conn) in &guard.nodes {
                if nid == "local" {
                    continue;
                }
                let is_exact = match &incoming {
                    ValidatedIncoming::Direct { normalized_url, .. } => {
                        conn.descriptor.transport != TransportKind::SshTunnel
                            && conn
                                .descriptor
                                .agent_base_url
                                .trim_end_matches('/')
                                .eq_ignore_ascii_case(normalized_url.trim_end_matches('/'))
                    }
                    ValidatedIncoming::Ssh { spec, host_lower } => {
                        conn.descriptor.ssh_tunnel.as_ref().is_some_and(|ex| {
                            ex.user == spec.user
                                && ex.host.trim_end_matches('.').eq_ignore_ascii_case(host_lower)
                                && ex.ssh_port == spec.ssh_port
                                && ex.remote_port == spec.remote_port
                        })
                    }
                };

                if is_exact {
                    if conn.online {
                        exact_online.push(nid.clone());
                    } else {
                        exact_offline.push(nid.clone());
                    }
                    continue;
                }

                if !conn.online
                    && offline_node_matches_identity(conn, &name_lower, incoming_host_lower)
                {
                    offline_identity.push(nid.clone());
                }
            }

            let primary = exact_online
                .first()
                .or_else(|| exact_offline.first())
                .or_else(|| offline_identity.first())
                .cloned();

            let mut extras = Vec::new();
            if let Some(ref prim) = primary {
                for cand in exact_offline.into_iter().chain(offline_identity) {
                    if &cand != prim && !extras.contains(&cand) {
                        extras.push(cand);
                    }
                }
            }
            (primary, extras)
        };

        let is_upsert = reused_primary_id.is_some();
        let node_id = reused_primary_id.unwrap_or_else(|| make_node_id(&name));

        // If we are NOT using an explicit port already owned by another active tunnel,
        // stop old SSH tunnels on the reused primary node & duplicate offline nodes first.
        // (When an explicit `local_port` collides with an UNRELATED node's tunnel,
        // `start_tunnel` will still reject it with `Conflict`.)
        let explicit_port_conflicts_other = match &incoming {
            ValidatedIncoming::Ssh { spec, .. } if spec.local_port != 0 => {
                let guard = self.inner.read();
                guard.nodes.iter().any(|(nid, conn)| {
                    nid != &node_id
                        && !extra_offline_ids.contains(nid)
                        && conn
                            .descriptor
                            .ssh_tunnel
                            .as_ref()
                            .is_some_and(|ex| ex.local_port == spec.local_port)
                })
            }
            _ => false,
        };
        if explicit_port_conflicts_other {
            if let ValidatedIncoming::Ssh { spec, .. } = &incoming {
                return Err(SwitchboardError::Conflict(format!(
                    "SSH tunnel local port {} is already reserved by another tunnel",
                    spec.local_port
                )));
            }
        }

        if is_upsert {
            self.ssh_tunnels.stop_tunnel(&node_id);
        }
        for dup_id in &extra_offline_ids {
            self.ssh_tunnels.stop_tunnel(dup_id);
        }

        let (agent_base_url, ssh_tunnel, tailscale_dns) = match incoming {
            ValidatedIncoming::Direct {
                normalized_url,
                tailscale_dns,
                ..
            } => (normalized_url, None, tailscale_dns),
            ValidatedIncoming::Ssh { spec, .. } => {
                let resolved = self.ssh_tunnels.start_tunnel(node_id.clone(), spec)?;
                let base_url = format!("http://127.0.0.1:{}", resolved.local_port);
                (base_url, Some(resolved), None)
            }
        };

        let descriptor = NodeDescriptor {
            node_id: node_id.clone(),
            name,
            transport: req.transport,
            agent_base_url,
            has_bearer_token: bearer_token.is_some(),
            ssh_tunnel,
            tailscale_dns,
        };

        let conn = NodeConnection {
            descriptor: descriptor.clone(),
            bearer_token,
            online: false,
            latency_ms: None,
            last_heartbeat_ms: None,
            status: None,
            last_error: None,
        };

        let entry = NodeFleetEntry {
            descriptor,
            online: false,
            latency_ms: None,
            last_heartbeat_ms: None,
            status: None,
            last_error: None,
        };

        let mut guard = self.inner.write();
        for dup_id in &extra_offline_ids {
            prune_node_from_registry_locked(&mut guard, dup_id);
        }
        guard.bump_node_gen(&node_id);
        guard.failover_alerts.retain(|a| a.node_id != node_id);
        guard.nodes.insert(node_id.clone(), conn);
        ensure_default_slot_locked(&mut guard);
        let verb = if is_upsert { "upserted" } else { "registered" };
        push_node_log_locked(
            &mut guard.node_logs,
            &node_id,
            format!(
                "{verb} {:?} node `{}` ({})",
                entry.descriptor.transport, entry.descriptor.name, entry.descriptor.agent_base_url
            ),
        );

        Ok(entry)
    }

    /// Remove a registered remote node, stopping any managed SSH tunnel and
    /// pruning its workers, slots, and failover alerts.
    pub fn remove_node(&self, node_id: &str) -> Result<(), SwitchboardError> {
        if node_id == "local" {
            return Err(SwitchboardError::InvalidFlag {
                flag: "node_id".to_string(),
                reason: "the built-in `local` node cannot be deleted".to_string(),
            });
        }

        self.ssh_tunnels.stop_tunnel(node_id);

        let mut guard = self.inner.write();
        if guard.nodes.remove(node_id).is_none() {
            return Err(SwitchboardError::NotFound(format!(
                "unknown node `{node_id}`"
            )));
        }

        let removed_workers: Vec<String> = guard
            .workers
            .iter()
            .filter(|(_, w)| w.node_id == node_id)
            .map(|(wid, _)| wid.clone())
            .collect();
        for wid in &removed_workers {
            guard.workers.remove(wid);
            guard.worker_infos.remove(wid);
            guard.worker_metrics.remove(wid);
        }
        guard
            .slots
            .retain(|_, b| b.node_id != node_id && !removed_workers.contains(&b.worker_id));
        guard
            .sleeping_slots
            .retain(|_, spec| spec.node_id != node_id);
        guard.parked_workers.retain(|_, p| p.node_id != node_id);
        guard.node_mutation_gen.remove(node_id);
        guard.failover_alerts.retain(|a| a.node_id != node_id);
        guard.node_logs.remove(node_id);
        ensure_default_slot_locked(&mut guard);
        drop(guard);

        self.grace.notify_all();
        Ok(())
    }

    /// Return all registered nodes as [`NodeFleetEntry`] snapshots.
    #[must_use]
    pub fn list_nodes(&self) -> Vec<NodeFleetEntry> {
        let guard = self.inner.read();
        guard
            .nodes
            .values()
            .map(node_conn_to_fleet_entry)
            .collect()
    }

    /// Return a single node snapshot if registered.
    #[must_use]
    pub fn get_node_entry(&self, node_id: &str) -> Option<NodeFleetEntry> {
        let guard = self.inner.read();
        guard.nodes.get(node_id).map(node_conn_to_fleet_entry)
    }

    /// Return all registered node IDs.
    #[must_use]
    pub fn registered_node_ids(&self) -> Vec<String> {
        self.inner.read().nodes.keys().cloned().collect()
    }

    /// Collect combined gateway event logs and SSH tunnel ring-buffer logs for `node_id`.
    pub fn node_logs(&self, node_id: &str) -> Result<NodeLogsResponse, SwitchboardError> {
        let mut lines = {
            let guard = self.inner.read();
            if !guard.nodes.contains_key(node_id) {
                return Err(SwitchboardError::NotFound(format!(
                    "unknown node `{node_id}`"
                )));
            }
            guard
                .node_logs
                .get(node_id)
                .map(|q| q.iter().cloned().collect::<Vec<_>>())
                .unwrap_or_default()
        };

        let ssh_lines = self.ssh_tunnels.get_logs(node_id);
        lines.extend(ssh_lines);

        Ok(NodeLogsResponse {
            node_id: node_id.to_string(),
            lines,
        })
    }

    /// Concurrently poll `GET /agent/status` across all registered nodes.
    pub async fn sync_all_nodes(&self) {
        let node_ids = self.registered_node_ids();
        let futs = node_ids.into_iter().map(|nid| async move {
            let _ = self.sync_node(&nid).await;
        });
        join_all(futs).await;
    }

    /// Poll `GET /agent/status` on `node_id` and reconcile live workers & slots.
    pub async fn sync_node(&self, node_id: &str) -> Result<AgentStatusResponse, SwitchboardError> {
        let gen_before = self
            .inner
            .read()
            .node_mutation_gen
            .get(node_id)
            .copied()
            .unwrap_or(0);
        let req = self.agent_request(node_id, reqwest::Method::GET, "/agent/status")?;
        let started = Instant::now();
        let resp = match req.timeout(Duration::from_secs(2)).send().await {
            Ok(resp) => resp,
            Err(err) => {
                let msg = format!("failed to reach node `{node_id}` agent: {err}");
                self.mark_node_offline(node_id, msg.clone());
                return Err(SwitchboardError::Upstream(msg));
            }
        };

        let status_code = resp.status();
        if !status_code.is_success() {
            let body = resp.text().await.unwrap_or_default();
            let msg = format!("node `{node_id}` agent returned HTTP {status_code}: {body}");
            self.mark_node_offline(node_id, msg.clone());
            return Err(SwitchboardError::Upstream(msg));
        }

        let agent_status: AgentStatusResponse = resp.json().await.map_err(|err| {
            let msg = format!("invalid /agent/status JSON from node `{node_id}`: {err}");
            self.mark_node_offline(node_id, msg.clone());
            SwitchboardError::Upstream(msg)
        })?;
        let latency_ms = started.elapsed().as_millis() as u64;
        self.apply_agent_status_with_gen(node_id, agent_status.clone(), latency_ms, Some(gen_before));
        Ok(agent_status)
    }

    /// Mark a node offline and record a deduplicated [`FailoverAlert`] when
    /// the node previously came online or owns workers/slots.
    pub fn mark_node_offline(&self, node_id: &str, reason: impl Into<String>) {
        let reason_str = reason.into();
        let mut guard = self.inner.write();
        let (was_online, node_name, has_workers_or_slots) = match guard.nodes.get_mut(node_id) {
            Some(node) => {
                let prev = node.online;
                node.online = false;
                node.last_error = Some(reason_str.clone());
                let name = node.descriptor.name.clone();
                let owned = guard.workers.values().any(|w| w.node_id == node_id)
                    || guard.slots.values().any(|b| b.node_id == node_id);
                (prev, name, owned)
            }
            None => return,
        };

        push_node_log_locked(
            &mut guard.node_logs,
            node_id,
            format!("heartbeat offline: {reason_str}"),
        );

        if was_online || has_workers_or_slots {
            upsert_failover_alert_locked(
                &mut guard.failover_alerts,
                node_id,
                format!("Node `{node_name}` (`{node_id}`) unreachable: {reason_str}"),
                None,
            );
        }
    }

    /// Reconcile an [`AgentStatusResponse`] snapshot into the local registry
    /// and clear any prior failover alerts for `node_id` on recovery.
    pub fn apply_agent_status(
        &self,
        node_id: &str,
        agent_status: AgentStatusResponse,
        latency_ms: u64,
    ) {
        self.apply_agent_status_with_gen(node_id, agent_status, latency_ms, None);
    }

    fn apply_agent_status_with_gen(
        &self,
        node_id: &str,
        agent_status: AgentStatusResponse,
        latency_ms: u64,
        gen_before: Option<u64>,
    ) {
        let now_ms = unix_timestamp_ms();
        let mut guard = self.inner.write();

        if !guard.nodes.contains_key(node_id) {
            return;
        }

        let was_offline_with_err = guard
            .nodes
            .get(node_id)
            .is_some_and(|n| !n.online && n.last_error.is_some());

        if let Some(node) = guard.nodes.get_mut(node_id) {
            node.online = true;
            node.latency_ms = Some(latency_ms);
            node.last_heartbeat_ms = Some(now_ms);
            node.status = Some(agent_status.clone());
            node.last_error = None;
        }

        // Clear failover alerts for this node upon healthy heartbeat recovery.
        guard.failover_alerts.retain(|a| a.node_id != node_id);
        if was_offline_with_err {
            push_node_log_locked(
                &mut guard.node_logs,
                node_id,
                format!("heartbeat recovered (latency={latency_ms}ms)"),
            );
        }

        let current_gen = guard.node_mutation_gen.get(node_id).copied().unwrap_or(0);
        if gen_before.is_some_and(|g| g != current_gen)
            || (guard.is_paused && guard.workers.is_empty() && agent_status.workers.is_empty())
        {
            return;
        }

        let seen_ids: HashSet<String> = agent_status
            .workers
            .iter()
            .map(|w| w.worker_id.clone())
            .collect();

        // Remove workers for this node that no longer exist on the agent
        // (unless currently in a local ReloadGuard transition).
        let stale_ids: Vec<String> = guard
            .workers
            .iter()
            .filter(|(wid, target)| {
                target.node_id == node_id
                    && !seen_ids.contains(*wid)
                    && !self.grace.is_reloading(None, Some(wid))
            })
            .map(|(wid, _)| wid.clone())
            .collect();

        for wid in &stale_ids {
            guard.workers.remove(wid);
            guard.worker_infos.remove(wid);
            guard.worker_metrics.remove(wid);
            // Retain slot bindings that are intentionally idle-sleeping so auto-wake works.
            let sleeping_set: HashSet<SlotAlias> = guard.sleeping_slots.keys().copied().collect();
            guard
                .slots
                .retain(|slot, b| b.worker_id != *wid || sleeping_set.contains(slot));
        }

        for worker in &agent_status.workers {
            if guard.parked_workers.contains_key(&worker.worker_id)
                || self.grace.is_reloading(None, Some(&worker.worker_id))
            {
                continue;
            }
            upsert_worker_locked(&mut guard, node_id, worker, false, &self.grace);
        }

        ensure_default_slot_locked(&mut guard);
        let has_live_workers = !guard.workers.is_empty()
            && guard
                .worker_infos
                .values()
                .any(|w| !matches!(w.state, WorkerState::Failed | WorkerState::Unloading));
        let persisted_snap = if has_live_workers && guard.is_paused {
            guard.is_paused = false;
            guard.active_profile_id = None;
            Some(build_persisted_state_locked(&guard))
        } else {
            None
        };
        drop(guard);

        if let Some(ref snap) = persisted_snap {
            self.persist_profiles_snapshot(snap);
        }
        self.grace.notify_all();
    }

    /// Register or update a single worker immediately (e.g., after deploy or
    /// switch-engram), optionally binding its requested slot atomically.
    pub fn register_worker(&self, node_id: &str, worker: &WorkerInfo, force_bind_slot: bool) {
        let mut guard = self.inner.write();
        if worker.state == WorkerState::Healthy {
            if let Some(node) = guard.nodes.get_mut(node_id) {
                if node.last_error.is_none() {
                    node.online = true;
                }
            }
        }
        if let Some(slot) = worker.slot {
            guard.sleeping_slots.remove(&slot);
        }
        upsert_worker_locked(&mut guard, node_id, worker, force_bind_slot, &self.grace);
        ensure_default_slot_locked(&mut guard);
        let persisted_snap =
            if !matches!(worker.state, WorkerState::Failed | WorkerState::Unloading)
                && guard.is_paused
            {
                guard.is_paused = false;
                guard.active_profile_id = None;
                Some(build_persisted_state_locked(&guard))
            } else {
                None
            };
        drop(guard);
        if let Some(ref snap) = persisted_snap {
            self.persist_profiles_snapshot(snap);
        }
        self.grace.notify_all();
    }

    /// Re-bind `slots` to `worker` while preserving existing `fallback_chain` and `mode_override`.
    pub fn rebind_worker_slots(&self, node_id: &str, worker: &WorkerInfo, slots: &[SlotAlias]) {
        let mut guard = self.inner.write();
        for slot in slots {
            let preserved_fallback = guard
                .slots
                .get(slot)
                .map(|b| b.fallback_chain.clone())
                .unwrap_or_default();
            let preserved_mode = guard.slots.get(slot).and_then(|b| b.mode_override);
            guard.sleeping_slots.remove(slot);
            guard.slots.insert(
                *slot,
                SlotBinding {
                    slot: *slot,
                    node_id: node_id.to_string(),
                    worker_id: worker.worker_id.clone(),
                    model_name: worker.model_name.clone(),
                    fallback_chain: preserved_fallback,
                    mode_override: preserved_mode,
                },
            );
        }
        ensure_default_slot_locked(&mut guard);
        drop(guard);
        self.grace.notify_all();
    }

    /// Remove a worker after unload and clear any non-sleeping slot bindings pointing to it.
    pub fn remove_worker(&self, worker_id: &str) {
        let mut guard = self.inner.write();
        if let Some(target) = guard.workers.remove(worker_id) {
            guard.bump_node_gen(&target.node_id);
        }
        guard.worker_infos.remove(worker_id);
        guard.worker_metrics.remove(worker_id);
        guard.slots.retain(|_, b| b.worker_id != worker_id);
        guard
            .sleeping_slots
            .retain(|_, spec| spec.old_worker_id != worker_id);
        ensure_default_slot_locked(&mut guard);
        drop(guard);
        self.grace.notify_all();
    }

    /// Look up live worker metadata, target, owning node ID, and bound slots.
    #[must_use]
    pub fn worker_info_and_target(
        &self,
        worker_id: &str,
    ) -> Option<(String, WorkerInfo, Arc<WorkerTarget>, Vec<SlotAlias>)> {
        let guard = self.inner.read();
        let target = guard.workers.get(worker_id)?.clone();
        let info = guard.worker_infos.get(worker_id)?.clone();
        let slots = guard
            .slots
            .iter()
            .filter(|(_, binding)| binding.worker_id == worker_id)
            .map(|(slot, _)| *slot)
            .collect();
        Some((target.node_id.clone(), info, target, slots))
    }

    /// Return known GPU indices reported by `node_id`'s latest `/agent/status`.
    #[must_use]
    pub fn node_gpu_indices(&self, node_id: &str) -> Vec<u32> {
        let guard = self.inner.read();
        guard
            .nodes
            .get(node_id)
            .and_then(|n| n.status.as_ref())
            .map(|st| st.gpus.iter().map(|g| g.index).collect())
            .unwrap_or_default()
    }

    /// Return all currently parked `.g8d` worker entries (`GET /api/workers/parked`).
    #[must_use]
    pub fn list_parked_workers(&self) -> Vec<ParkedWorkerEntry> {
        self.inner
            .read()
            .parked_workers
            .values()
            .cloned()
            .collect()
    }

    /// Record a parked `.g8d` worker after `POST /agent/unload` has freed 100% GPU VRAM.
    pub fn park_worker_record(&self, entry: ParkedWorkerEntry, bound_slots: &[SlotAlias]) {
        let snapshot = {
            let mut guard = self.inner.write();
            let wid = entry.worker_id.clone();
            guard.bump_node_gen(&entry.node_id);
            guard.workers.remove(&wid);
            guard.worker_infos.remove(&wid);
            guard.worker_metrics.remove(&wid);

            let mut slots_to_sleep: Vec<SlotAlias> = bound_slots.to_vec();
            if let Some(s) = entry.slot {
                if !slots_to_sleep.contains(&s) {
                    slots_to_sleep.push(s);
                }
            }
            for slot in slots_to_sleep {
                let mut slot_deploy_req = entry.deploy_req.clone();
                slot_deploy_req.slot = Some(slot);
                guard.sleeping_slots.insert(
                    slot,
                    SleepingWorkerSpec {
                        node_id: entry.node_id.clone(),
                        slot,
                        old_worker_id: wid.clone(),
                        deploy_req: slot_deploy_req,
                    },
                );
            }
            guard.parked_workers.insert(wid, entry);
            build_persisted_state_locked(&guard)
        };
        self.persist_profiles_snapshot(&snapshot);
        self.grace.notify_all();
    }

    /// Remove a parked worker entry and any associated sleeping slots (`DELETE /api/workers/parked/:id`).
    pub fn remove_parked_worker(&self, worker_id: &str) -> bool {
        let (removed, snapshot) = {
            let mut guard = self.inner.write();
            let existed = guard.parked_workers.remove(worker_id).is_some();
            if existed {
                guard
                    .sleeping_slots
                    .retain(|_, spec| spec.old_worker_id != worker_id);
                guard.slots.retain(|_, b| b.worker_id != worker_id);
                ensure_default_slot_locked(&mut guard);
            }
            (existed, existed.then(|| build_persisted_state_locked(&guard)))
        };
        if let Some(snap) = snapshot {
            self.persist_profiles_snapshot(&snap);
            self.grace.notify_all();
        }
        removed
    }

    /// Look up which node owns `worker_id` (defaulting to `"local"`).
    #[must_use]
    pub fn node_for_worker(&self, worker_id: &str) -> String {
        let guard = self.inner.read();
        guard
            .workers
            .get(worker_id)
            .map(|w| w.node_id.clone())
            .unwrap_or_else(|| "local".to_string())
    }

    /// Return all slots currently bound to `worker_id`.
    #[must_use]
    pub fn slots_for_worker(&self, worker_id: &str) -> Vec<SlotAlias> {
        let guard = self.inner.read();
        guard
            .slots
            .iter()
            .filter(|(_, binding)| binding.worker_id == worker_id)
            .map(|(slot, _)| *slot)
            .collect()
    }

    /// Atomically update routing configuration and/or bind a slot (`REQ-10`, `ORD-023`).
    pub fn update_routing(
        &self,
        mut new_config: Option<SmartRoutingConfig>,
        bind_slot: Option<SlotBinding>,
    ) -> Result<RoutingStateResponse, SwitchboardError> {
        if let Some(ref mut cfg) = new_config {
            cfg.grace_queue_timeout_secs = cfg
                .grace_queue_timeout_secs
                .min(MAX_GRACE_QUEUE_TIMEOUT_SECS);
            cfg.cascade_max_latency_ms = cfg.cascade_max_latency_ms.clamp(1, 250);
            cfg.cascade_stop1_depth_pct = cfg
                .cascade_stop1_depth_pct
                .clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
            cfg.cascade_stop2_depth_pct = cfg.cascade_stop2_depth_pct.clamp(
                (cfg.cascade_stop1_depth_pct + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
                MAX_CASCADE_STOP2_DEPTH_PCT,
            );
            if let Some(ref raw_url) = cfg.cascade_classifier_url {
                let trimmed = raw_url.trim();
                if trimmed.is_empty() {
                    cfg.cascade_classifier_url = None;
                } else {
                    cfg.cascade_classifier_url = Some(validate_cascade_classifier_url(trimmed)?);
                }
            }
        }
        let mut guard = self.inner.write();
        if let Some(cfg) = new_config {
            guard.routing_config = cfg;
        }
        if let Some(mut binding) = bind_slot {
            let target = guard.workers.get(&binding.worker_id).cloned().ok_or_else(|| {
                SwitchboardError::NotFound(format!(
                    "cannot bind slot `{}`: worker `{}` is not registered",
                    binding.slot, binding.worker_id
                ))
            })?;
            if binding.node_id.is_empty() {
                binding.node_id = target.node_id.clone();
            }
            if binding.model_name.is_empty() {
                binding.model_name = target.model_name.clone();
            }
            guard.sleeping_slots.remove(&binding.slot);
            guard.slots.insert(binding.slot, binding);
        }
        Ok(build_routing_state_locked(&guard))
    }

    /// Snapshot current routing config, slot bindings, and last-50 feed.
    #[must_use]
    pub fn routing_state(&self) -> RoutingStateResponse {
        let guard = self.inner.read();
        build_routing_state_locked(&guard)
    }

    /// Snapshot current Gateway health metrics.
    #[must_use]
    pub fn health_snapshot(&self) -> GatewayHealthResponse {
        let guard = self.inner.read();
        let online_nodes = guard.nodes.values().filter(|n| n.online).count();
        let active_workers = guard
            .worker_infos
            .values()
            .filter(|w| w.state == WorkerState::Healthy)
            .count();

        GatewayHealthResponse {
            status: "ok".to_string(),
            version: SWITCHBOARD_VERSION.to_string(),
            pure_native_rust: true,
            python: false,
            local_agent_url: self.config.local_agent_url.clone(),
            online_nodes,
            active_workers,
        }
    }

    /// Snapshot complete fleet overview for `GET /api/fleet`.
    #[must_use]
    pub fn fleet_snapshot(&self) -> FleetSnapshotResponse {
        let guard = self.inner.read();
        let nodes = guard
            .nodes
            .values()
            .map(node_conn_to_fleet_entry)
            .collect();
        let slots = ordered_slots_locked(&guard);

        FleetSnapshotResponse {
            nodes,
            slots,
            failover_alerts: guard.failover_alerts.clone(),
            routing_config: guard.routing_config.clone(),
            presets: guard.profiles.iter().map(|p| p.preset.clone()).collect(),
        }
    }

    /// Snapshot all bound slots and healthy workers for `GET /v1/models`.
    #[must_use]
    pub fn list_models_snapshot(&self) -> (Vec<SlotBinding>, Vec<WorkerInfo>) {
        let guard = self.inner.read();
        let slots = ordered_slots_locked(&guard);
        let workers = guard
            .worker_infos
            .values()
            .filter(|w| w.state == WorkerState::Healthy)
            .cloned()
            .collect();
        (slots, workers)
    }

    /// Returns `true` if no workers are currently cached in the registry.
    #[must_use]
    pub fn has_no_workers(&self) -> bool {
        self.inner.read().workers.is_empty()
    }

    /// Resolve a target worker with default (empty) signals.
    pub async fn resolve_target(
        &self,
        requested_model: &str,
        endpoint: &str,
        forced_slot: Option<SlotAlias>,
    ) -> Result<(Arc<WorkerTarget>, InFlightGuard, RouteDecision), SwitchboardError> {
        let resolved = self
            .resolve_target_with_signals(
                requested_model,
                endpoint,
                forced_slot,
                &RequestSignals::default(),
            )
            .await?;
        Ok((resolved.target, resolved.guard, resolved.decision))
    }

    /// Resolve a target worker using deterministic `0 ms` Smart-Switch rules,
    /// honoring atomic slot bindings, bounded Grace Queue during reloads,
    /// optional `<5 ms` external calibrated cascade classifier probes, and
    /// automatic wake-on-demand for idle-slept secondary slots (`REQ-10`, `REQ-17`..`REQ-19`, `ORD-023`).
    pub async fn resolve_target_with_signals(
        &self,
        requested_model: &str,
        endpoint: &str,
        forced_slot: Option<SlotAlias>,
        signals: &RequestSignals,
    ) -> Result<ResolvedRoute, SwitchboardError> {
        let (timeout_secs, cascade_probe) = {
            let guard = self.inner.read();
            let cfg = &guard.routing_config;
            let probe = if cfg.enable_calibrated_cascade
                && cfg.global_mode == RoutingMode::Smart
                && forced_slot.is_none()
            {
                cfg.cascade_classifier_url.clone().map(|url| {
                    let stop1 = cfg
                        .cascade_stop1_depth_pct
                        .clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
                    let stop2 = cfg.cascade_stop2_depth_pct.clamp(
                        (stop1 + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
                        MAX_CASCADE_STOP2_DEPTH_PCT,
                    );
                    (
                        url,
                        cfg.cascade_max_latency_ms.clamp(1, 250),
                        cfg.cascade_confidence_threshold,
                        cfg.cascade_two_stop_enabled,
                        stop1,
                        stop2,
                    )
                })
            } else {
                None
            };
            (
                cfg.grace_queue_timeout_secs
                    .min(MAX_GRACE_QUEUE_TIMEOUT_SECS),
                probe,
            )
        };

        let mut effective_signals = signals.clone();
        if let Some((classifier_url, max_ms, threshold, two_stop_enabled, stop1_pct, stop2_pct)) =
            cascade_probe
        {
            if let Some((ext_score, ext_us, ext_meta)) = self
                .query_external_cascade_classifier(
                    &classifier_url,
                    Duration::from_millis(u64::from(max_ms)),
                    requested_model,
                    &effective_signals,
                    threshold,
                    two_stop_enabled,
                    stop1_pct,
                    stop2_pct,
                )
                .await
            {
                effective_signals.external_cascade_score = Some((ext_score, ext_us));
                effective_signals.external_cascade_meta = Some(ext_meta);
            } else {
                effective_signals.external_cascade_failed = true;
            }
        }

        let total_timeout = Duration::from_secs(timeout_secs);
        let started = Instant::now();
        let mut did_initial_sync = false;
        let mut waiter_guard: Option<WaiterGuard> = None;

        loop {
            let mut rx = self.grace.subscribe();
            let replica_rr_seed = self.replica_rr.fetch_add(1, Ordering::Relaxed);
            let resolution = {
                let guard = self.inner.read();
                let node_online: BTreeMap<String, bool> = guard
                    .nodes
                    .iter()
                    .map(|(k, v)| (k.clone(), v.online))
                    .collect();
                let sleeping_summary: HashMap<SlotAlias, String> = guard
                    .sleeping_slots
                    .iter()
                    .map(|(slot, spec)| (*slot, spec.old_worker_id.clone()))
                    .collect();
                let ctx = RoutingContext {
                    workers: &guard.workers,
                    worker_infos: &guard.worker_infos,
                    slots: &guard.slots,
                    node_online: &node_online,
                    routing_config: &guard.routing_config,
                    grace: &self.grace,
                    sleeping_slots: &sleeping_summary,
                    parked_workers: &guard.parked_workers,
                    woken_worker_aliases: &guard.woken_worker_aliases,
                    replica_rr_seed,
                    enforce_active_model: guard.enforce_active_model,
                };
                evaluate_route(&ctx, requested_model, forced_slot, &effective_signals)
            };

            match resolution {
                SmartResolveOutcome::Ready {
                    target,
                    decision,
                    failover_alert,
                } => {
                    let in_flight = InFlightGuard::new(Arc::clone(&target));
                    if let Some((failed_node_id, fallback_wid)) = failover_alert {
                        let mut guard = self.inner.write();
                        upsert_failover_alert_locked(
                            &mut guard.failover_alerts,
                            &failed_node_id,
                            format!(
                                "Node `{failed_node_id}` offline; traffic failed over to `{fallback_wid}`"
                            ),
                            Some(fallback_wid),
                        );
                    }
                    let feed_id =
                        self.record_routing_decision(&target.worker_id, endpoint, &decision, "routed");
                    return Ok(ResolvedRoute {
                        target,
                        guard: in_flight,
                        decision,
                        feed_id,
                    });
                }
                SmartResolveOutcome::Sleeping { slot } => {
                    self.wake_sleeping_slot(slot).await?;
                }
                SmartResolveOutcome::Parked { worker_id } => {
                    self.wake_parked_worker_for_routing(&worker_id).await?;
                }
                SmartResolveOutcome::Reloading {
                    slot_label,
                    node_id,
                } => {
                    if waiter_guard.is_none() {
                        match self.grace.try_acquire_waiter() {
                            Some(wg) => waiter_guard = Some(wg),
                            None => {
                                return Err(SwitchboardError::GraceQueueTimeout {
                                    timeout_secs,
                                    slot: slot_label,
                                });
                            }
                        }
                    }

                    let elapsed = started.elapsed();
                    if elapsed >= total_timeout {
                        return Err(SwitchboardError::GraceQueueTimeout {
                            timeout_secs,
                            slot: slot_label,
                        });
                    }
                    let remaining = total_timeout.saturating_sub(elapsed);
                    let wait_slice = remaining.min(Duration::from_millis(250));

                    match tokio::time::timeout(wait_slice, rx.changed()).await {
                        Ok(Ok(())) => {}
                        Ok(Err(_)) => {
                            return Err(SwitchboardError::GraceQueueTimeout {
                                timeout_secs,
                                slot: slot_label,
                            });
                        }
                        Err(_) => {
                            if let Some(ref nid) = node_id {
                                let _ = self.sync_node(nid).await;
                            }
                        }
                    }
                }
                SmartResolveOutcome::Missing(reason) => {
                    if !did_initial_sync {
                        did_initial_sync = true;
                        let had_any_online = self.sync_node("local").await.is_ok();
                        if had_any_online {
                            continue;
                        }
                    }
                    return Err(SwitchboardError::NotFound(reason));
                }
            }
        }
    }

    /// Probe an optional external HTTP neural cascade classifier endpoint (`ORD-023` + `ORD-024` + `ORD-031`).
    ///
    /// Sends the single-pass `two_stop` contract in one `POST`, strictly bounded to
    /// `budget`, and fails open (`None`) on any timeout, connection error, non-2xx
    /// HTTP status, body read timeout, or malformed JSON while emitting an explicit
    /// `tracing::warn!` with the URL and failure reason so fallback is never silent.
    #[allow(clippy::too_many_arguments)]
    async fn query_external_cascade_classifier(
        &self,
        url: &str,
        budget: Duration,
        requested_model: &str,
        signals: &RequestSignals,
        threshold: ConfidenceThreshold,
        two_stop_enabled: bool,
        stop1_pct: u8,
        stop2_pct: u8,
    ) -> Option<(ConfidenceThreshold, u64, ExternalCascadeMeta)> {
        let started = Instant::now();
        let body = build_external_cascade_payload(
            requested_model,
            signals,
            threshold,
            two_stop_enabled,
            stop1_pct,
            stop2_pct,
        );

        let send_fut = self.http.post(url).timeout(budget).json(&body).send();
        let resp = match tokio::time::timeout(budget, send_fut).await {
            Ok(Ok(r)) if r.status().is_success() => r,
            Ok(Ok(r)) => {
                tracing::warn!(
                    classifier_url = %url,
                    status = %r.status(),
                    "external cascade classifier returned non-2xx HTTP status; falling back to built-in heuristic scorer"
                );
                return None;
            }
            Ok(Err(err)) => {
                tracing::warn!(
                    classifier_url = %url,
                    error = %err,
                    "external cascade classifier connection/request failed; falling back to built-in heuristic scorer"
                );
                return None;
            }
            Err(_) => {
                tracing::warn!(
                    classifier_url = %url,
                    budget_ms = budget.as_millis() as u64,
                    "external cascade classifier timed out; falling back to built-in heuristic scorer"
                );
                return None;
            }
        };

        let remaining = budget.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            tracing::warn!(
                classifier_url = %url,
                budget_ms = budget.as_millis() as u64,
                "external cascade classifier exhausted latency budget before reading body; falling back to built-in heuristic scorer"
            );
            return None;
        }
        let val: serde_json::Value = match tokio::time::timeout(remaining, resp.json()).await {
            Ok(Ok(v)) => v,
            Ok(Err(err)) => {
                tracing::warn!(
                    classifier_url = %url,
                    error = %err,
                    "external cascade classifier returned malformed JSON; falling back to built-in heuristic scorer"
                );
                return None;
            }
            Err(_) => {
                tracing::warn!(
                    classifier_url = %url,
                    budget_ms = budget.as_millis() as u64,
                    "external cascade classifier timed out reading JSON body; falling back to built-in heuristic scorer"
                );
                return None;
            }
        };

        let Some((confidence, meta)) = parse_external_cascade_response(
            &val,
            threshold,
            two_stop_enabled,
            stop1_pct,
            stop2_pct,
        ) else {
            tracing::warn!(
                classifier_url = %url,
                "external cascade classifier response lacked valid confidence/escalate fields; falling back to built-in heuristic scorer"
            );
            return None;
        };
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        Some((confidence, elapsed_us, meta))
    }

    async fn wake_sleeping_slot(&self, slot: SlotAlias) -> Result<(), SwitchboardError> {
        // If this sleeping slot corresponds to a parked `.g8d` worker, wake it via
        // the unified parked-worker wake pipeline so `parked_workers` & KV pre-warm stay synced.
        let parked_worker_id = {
            let guard = self.inner.read();
            guard
                .sleeping_slots
                .get(&slot)
                .filter(|spec| guard.parked_workers.contains_key(&spec.old_worker_id))
                .map(|spec| spec.old_worker_id.clone())
        };
        if let Some(wid) = parked_worker_id {
            return self.wake_parked_worker_for_routing(&wid).await;
        }

        // Atomically claim the wake spec and acquire ReloadGuard so concurrent
        // callers park in the Grace Queue instead of double-deploying.
        let (spec, reload_guard) = {
            let mut guard = self.inner.write();
            let Some(spec) = guard.sleeping_slots.remove(&slot) else {
                // Another caller already claimed wake; return and loop into Reloading/Ready.
                return Ok(());
            };
            let rg = self.grace.begin_reload(vec![slot], None);
            (spec, rg)
        };

        let req = match self.agent_request(&spec.node_id, reqwest::Method::POST, "/agent/deploy") {
            Ok(r) => r.json(&spec.deploy_req),
            Err(err) => {
                self.inner.write().sleeping_slots.insert(slot, spec);
                drop(reload_guard);
                return Err(err);
            }
        };

        let resp = match req.send().await {
            Ok(resp) if resp.status().is_success() => resp,
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                self.inner.write().sleeping_slots.insert(slot, spec);
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "auto-wake deploy for slot `{slot}` returned HTTP {status}: {body}"
                )));
            }
            Err(err) => {
                self.inner.write().sleeping_slots.insert(slot, spec);
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "auto-wake deploy for slot `{slot}` failed: {err}"
                )));
            }
        };

        let deploy_resp: DeployResponse = match resp.json().await {
            Ok(parsed) => parsed,
            Err(err) => {
                self.inner.write().sleeping_slots.insert(slot, spec);
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "invalid auto-wake deploy JSON for slot `{slot}`: {err}"
                )));
            }
        };

        let persisted_snap = {
            let mut guard = self.inner.write();
            guard.record_woken_worker_alias(
                spec.old_worker_id.clone(),
                deploy_resp.worker.worker_id.clone(),
            );
            if deploy_resp.worker.state == WorkerState::Healthy {
                if let Some(node) = guard.nodes.get_mut(&spec.node_id) {
                    if node.last_error.is_none() {
                        node.online = true;
                    }
                }
            }
            if let Some(s) = deploy_resp.worker.slot {
                guard.sleeping_slots.remove(&s);
            }
            upsert_worker_locked(&mut guard, &spec.node_id, &deploy_resp.worker, true, &self.grace);
            ensure_default_slot_locked(&mut guard);
            if !matches!(
                deploy_resp.worker.state,
                WorkerState::Failed | WorkerState::Unloading
            ) && guard.is_paused
            {
                guard.is_paused = false;
                guard.active_profile_id = None;
                Some(build_persisted_state_locked(&guard))
            } else {
                None
            }
        };
        if let Some(ref snap) = persisted_snap {
            self.persist_profiles_snapshot(snap);
        }
        self.grace.notify_all();
        drop(reload_guard);
        Ok(())
    }

    /// Wake a parked `.g8d` worker on demand (`POST /api/workers/:worker_id/wake`
    /// or transparent request auto-wake), holding a `GraceQueue` `ReloadGuard`
    /// during deploy and firing silent `max_tokens: 1` KV prefix pre-warm when
    /// `checkpoint_context_enabled` has a prefix for its slot (`ORD-015`).
    pub async fn wake_parked_worker(&self, worker_id: &str) -> Result<DeployResponse, SwitchboardError> {
        // Hold exclusive write lock across `is_reloading` -> `begin_reload` so
        // concurrent wake requests cannot race and double-deploy duplicate GPU workers.
        let (entry, reload_slots, reload_guard) = {
            let guard = self.inner.write();
            let entry = guard
                .parked_workers
                .get(worker_id)
                .cloned()
                .ok_or_else(|| {
                    SwitchboardError::NotFound(format!("parked worker `{worker_id}` not found"))
                })?;

            let mut slots: Vec<SlotAlias> = guard
                .sleeping_slots
                .iter()
                .filter(|(_, spec)| spec.old_worker_id == worker_id)
                .map(|(s, _)| *s)
                .collect();
            if let Some(s) = entry.slot {
                if !slots.contains(&s) {
                    slots.push(s);
                }
            }
            if self.grace.is_reloading(entry.slot, Some(worker_id)) {
                return Err(SwitchboardError::Conflict(format!(
                    "parked worker `{worker_id}` is already waking"
                )));
            }
            let rg = self
                .grace
                .begin_reload(slots.clone(), Some(worker_id.to_string()));
            (entry, slots, rg)
        };

        self.finish_wake_parked_worker(entry, reload_slots, reload_guard)
            .await
    }

    async fn wake_parked_worker_for_routing(&self, worker_id: &str) -> Result<(), SwitchboardError> {
        // Serialize claim + `begin_reload` under `self.inner.write()` (matching
        // `wake_sleeping_slot`) so strictly one caller deploys while concurrent
        // callers loop cleanly into `SmartResolveOutcome::Reloading` in GraceQueue.
        let claim = {
            let guard = self.inner.write();
            let Some(entry) = guard.parked_workers.get(worker_id).cloned() else {
                return Ok(());
            };
            if self.grace.is_reloading(entry.slot, Some(worker_id)) {
                // Another task already claimed wake; return so caller loops into Reloading.
                return Ok(());
            }
            let mut slots: Vec<SlotAlias> = guard
                .sleeping_slots
                .iter()
                .filter(|(_, spec)| spec.old_worker_id == worker_id)
                .map(|(s, _)| *s)
                .collect();
            if let Some(s) = entry.slot {
                if !slots.contains(&s) {
                    slots.push(s);
                }
            }
            let rg = self
                .grace
                .begin_reload(slots.clone(), Some(worker_id.to_string()));
            Some((entry, slots, rg))
        };

        if let Some((entry, reload_slots, reload_guard)) = claim {
            let _ = self
                .finish_wake_parked_worker(entry, reload_slots, reload_guard)
                .await?;
        }
        Ok(())
    }

    async fn finish_wake_parked_worker(
        &self,
        entry: ParkedWorkerEntry,
        reload_slots: Vec<SlotAlias>,
        reload_guard: ReloadGuard,
    ) -> Result<DeployResponse, SwitchboardError> {
        let mut wake_deploy_req = entry.deploy_req.clone();
        let effective_gpus = if !wake_deploy_req.gpu_indices.is_empty() {
            effective_gpu_indices(wake_deploy_req.gpu_index, &wake_deploy_req.gpu_indices)
        } else {
            effective_gpu_indices(entry.gpu_index, &entry.gpu_indices)
        };
        wake_deploy_req.gpu_index = effective_gpus[0];
        wake_deploy_req.gpu_indices = compact_gpu_indices_field(&effective_gpus);

        let req = match self.agent_request(&entry.node_id, reqwest::Method::POST, "/agent/deploy") {
            Ok(r) => r.json(&wake_deploy_req),
            Err(err) => {
                drop(reload_guard);
                return Err(err);
            }
        };

        let resp = match req.send().await {
            Ok(resp) if resp.status().is_success() => resp,
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "wake deploy for parked worker `{}` returned HTTP {status}: {body}",
                    entry.worker_id
                )));
            }
            Err(err) => {
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "wake deploy for parked worker `{}` failed: {err}",
                    entry.worker_id
                )));
            }
        };

        let mut deploy_resp: DeployResponse = match resp.json().await {
            Ok(parsed) => parsed,
            Err(err) => {
                drop(reload_guard);
                return Err(SwitchboardError::Upstream(format!(
                    "invalid wake deploy JSON for parked worker `{}`: {err}",
                    entry.worker_id
                )));
            }
        };

        if deploy_resp.worker.slot.is_none() {
            deploy_resp.worker.slot = entry.slot;
        }

        // Register worker, restore all bound slots, remove from parked_workers & sleeping_slots,
        // and collect any checkpointed slot prefixes for silent KV pre-warm.
        let (prewarm_prefixes, snapshot) = {
            let mut guard = self.inner.write();
            if deploy_resp.worker.state == WorkerState::Healthy {
                if let Some(node) = guard.nodes.get_mut(&entry.node_id) {
                    if node.last_error.is_none() {
                        node.online = true;
                    }
                }
            }
            if !matches!(
                deploy_resp.worker.state,
                WorkerState::Failed | WorkerState::Unloading
            ) && guard.is_paused
            {
                guard.is_paused = false;
                guard.active_profile_id = None;
            }
            guard.parked_workers.remove(&entry.worker_id);
            guard.record_woken_worker_alias(
                entry.worker_id.clone(),
                deploy_resp.worker.worker_id.clone(),
            );
            guard
                .sleeping_slots
                .retain(|s, spec| spec.old_worker_id != entry.worker_id && !reload_slots.contains(s));
            upsert_worker_locked(
                &mut guard,
                &entry.node_id,
                &deploy_resp.worker,
                true,
                &self.grace,
            );

            for slot in &reload_slots {
                let preserved_fallback = guard
                    .slots
                    .get(slot)
                    .map(|b| b.fallback_chain.clone())
                    .unwrap_or_default();
                let preserved_mode = guard.slots.get(slot).and_then(|b| b.mode_override);
                guard.slots.insert(
                    *slot,
                    SlotBinding {
                        slot: *slot,
                        node_id: entry.node_id.clone(),
                        worker_id: deploy_resp.worker.worker_id.clone(),
                        model_name: deploy_resp.worker.model_name.clone(),
                        fallback_chain: preserved_fallback,
                        mode_override: preserved_mode,
                    },
                );
            }
            ensure_default_slot_locked(&mut guard);

            let mut matching_prefixes: BTreeMap<String, SlotContextPrefix> = BTreeMap::new();
            if guard.checkpoint_context_enabled {
                let mut candidate_slots = reload_slots.clone();
                if let Some(s) = deploy_resp.worker.slot {
                    if !candidate_slots.contains(&s) {
                        candidate_slots.push(s);
                    }
                }
                for slot in candidate_slots {
                    let key = slot.as_str();
                    if let Some(prefix) = guard.live_slot_prefixes.get(key) {
                        matching_prefixes.insert(key.to_string(), prefix.clone());
                    } else if let Some(ref aid) = guard.active_profile_id {
                        if let Some(profile) = guard.profiles.iter().find(|p| p.preset.id == *aid) {
                            if let Some(prefix) = profile.slot_prefixes.get(key) {
                                matching_prefixes.insert(key.to_string(), prefix.clone());
                            }
                        }
                    }
                }
            }

            (matching_prefixes, build_persisted_state_locked(&guard))
        };

        self.persist_profiles_snapshot(&snapshot);
        drop(reload_guard);

        if !prewarm_prefixes.is_empty() {
            let _ = prewarm_slot_prefixes(self, &prewarm_prefixes).await;
        }

        Ok(deploy_resp)
    }

    /// Update rolling per-worker `ttft_ms`/`tok_per_sec` and finalize the
    /// matching [`RoutingFeedEntry`] latency & status (`REQ-17`, `REQ-19`).
    pub fn record_request_completion(
        &self,
        worker_id: &str,
        feed_id: &str,
        latency_ms: u64,
        ttft_ms: Option<f64>,
        tok_per_sec: Option<f64>,
        status: &str,
    ) {
        let now_ms = unix_timestamp_ms();
        let mut guard = self.inner.write();

        if let Some(entry) = guard
            .routing_feed
            .iter_mut()
            .rev()
            .find(|e| e.id == feed_id)
        {
            entry.latency_ms = Some(latency_ms);
            entry.status = status.to_string();
        }

        let metrics = guard
            .worker_metrics
            .entry(worker_id.to_string())
            .or_default();
        metrics.last_used_ms = now_ms;
        if let Some(sample_ttft) = ttft_ms {
            metrics.ttft_ms = Some(match metrics.ttft_ms {
                Some(prev) => prev * 0.7 + sample_ttft * 0.3,
                None => sample_ttft,
            });
        }
        if let Some(sample_tps) = tok_per_sec {
            if sample_tps.is_finite() && sample_tps > 0.0 {
                metrics.tok_per_sec = Some(match metrics.tok_per_sec {
                    Some(prev) => prev * 0.7 + sample_tps * 0.3,
                    None => sample_tps,
                });
            }
        }
        let updated_ttft = metrics.ttft_ms;
        let updated_tps = metrics.tok_per_sec;

        if let Some(info) = guard.worker_infos.get_mut(worker_id) {
            if updated_ttft.is_some() {
                info.ttft_ms = updated_ttft;
            }
            if updated_tps.is_some() {
                info.tok_per_sec = updated_tps;
            }
        }
    }

    /// Override `last_used_ms` for a worker (useful in deterministic idle-sleep tests).
    pub fn set_worker_last_used_ms(&self, worker_id: &str, ts_ms: u64) {
        let mut guard = self.inner.write();
        guard
            .worker_metrics
            .entry(worker_id.to_string())
            .or_default()
            .last_used_ms = ts_ms;
    }

    /// Check `routing_config.idle_sleep_minutes` and sleep any idle secondary
    /// (non-`default`) workers, retaining their `SlotBinding` and wake spec (`REQ-19`).
    pub async fn check_idle_sleep(&self) -> Vec<String> {
        let minutes = {
            let guard = self.inner.read();
            guard.routing_config.idle_sleep_minutes
        };
        let Some(mins) = minutes.filter(|&m| m >= 1) else {
            return Vec::new();
        };
        let threshold_ms = u64::from(mins).saturating_mul(60_000);
        self.check_idle_sleep_with_threshold_ms(threshold_ms).await
    }

    /// Sleep idle secondary workers that have had zero requests for at least
    /// `threshold_ms`, unloading them from their node agents while keeping their
    /// slot bindings & wake specs intact.
    pub async fn check_idle_sleep_with_threshold_ms(&self, threshold_ms: u64) -> Vec<String> {
        let now_ms = unix_timestamp_ms();
        let candidates: Vec<(String, String, Vec<SlotAlias>, WorkerInfo)> = {
            let guard = self.inner.read();
            let default_wid = guard
                .slots
                .get(&SlotAlias::Default)
                .map(|b| b.worker_id.clone());

            guard
                .worker_infos
                .values()
                .filter_map(|info| {
                    if info.state != WorkerState::Healthy {
                        return None;
                    }
                    if default_wid.as_deref() == Some(info.worker_id.as_str()) {
                        return None;
                    }
                    let target = guard.workers.get(&info.worker_id)?;
                    if target.in_flight_count() > 0 {
                        return None;
                    }
                    if self.grace.is_reloading(None, Some(&info.worker_id)) {
                        return None;
                    }

                    let bound_slots: Vec<SlotAlias> = guard
                        .slots
                        .iter()
                        .filter(|(_, b)| b.worker_id == info.worker_id)
                        .map(|(s, _)| *s)
                        .collect();
                    if bound_slots.is_empty() || bound_slots.contains(&SlotAlias::Default) {
                        return None;
                    }

                    let last_used = guard
                        .worker_metrics
                        .get(&info.worker_id)
                        .map(|m| m.last_used_ms)
                        .filter(|&ts| ts > 0)
                        .unwrap_or(info.started_at_ms);

                    if now_ms.saturating_sub(last_used) >= threshold_ms {
                        Some((
                            target.node_id.clone(),
                            info.worker_id.clone(),
                            bound_slots,
                            info.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        };

        let mut slept = Vec::new();
        for (node_id, worker_id, bound_slots, info) in candidates {
            let reload_guard = {
                let guard = self.inner.read();
                let Some(target) = guard.workers.get(&worker_id) else {
                    continue;
                };
                if target.in_flight_count() > 0 || self.grace.is_reloading(None, Some(&worker_id)) {
                    continue;
                }
                let still_bound: Vec<SlotAlias> = guard
                    .slots
                    .iter()
                    .filter(|(_, b)| b.worker_id == worker_id)
                    .map(|(s, _)| *s)
                    .collect();
                if still_bound.is_empty() || still_bound.contains(&SlotAlias::Default) {
                    continue;
                }
                self.grace
                    .begin_reload(bound_slots.clone(), Some(worker_id.clone()))
            };

            let req = match self.agent_request(&node_id, reqwest::Method::POST, "/agent/unload") {
                Ok(r) => r.json(&UnloadRequest {
                    worker_id: worker_id.clone(),
                }),
                Err(_) => {
                    drop(reload_guard);
                    continue;
                }
            };

            let Ok(resp) = req.send().await else {
                drop(reload_guard);
                continue;
            };
            if !resp.status().is_success() {
                drop(reload_guard);
                continue;
            }

            {
                let mut guard = self.inner.write();
                guard.bump_node_gen(&node_id);
                guard.workers.remove(&worker_id);
                guard.worker_infos.remove(&worker_id);
                guard.worker_metrics.remove(&worker_id);

                for slot in &bound_slots {
                    // Only sleep slots that are still bound to this worker.
                    let still_owns_slot = guard
                        .slots
                        .get(slot)
                        .is_some_and(|b| b.worker_id == worker_id);
                    if !still_owns_slot {
                        continue;
                    }
                    let effective_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                    let deploy_req = DeployRequest {
                        provider: info.provider,
                        model_path: info.model_path.clone(),
                        model_name: info.model_name.clone(),
                        gpu_index: effective_gpus[0],
                        gpu_indices: compact_gpu_indices_field(&effective_gpus),
                        slot: Some(*slot),
                        engram: info.engram.clone(),
                        max_seq_len: info.max_seq_len,
                        mtp: info.mtp_enabled,
                        mtp_k: None,
                        mtp_vocab_limit: None,
                        no_think: !info.thinking_enabled,
                        cubin_dir: None,
                        allow_multi_model: true,
                    };
                    guard.sleeping_slots.insert(
                        *slot,
                        SleepingWorkerSpec {
                            node_id: node_id.clone(),
                            slot: *slot,
                            old_worker_id: worker_id.clone(),
                            deploy_req,
                        },
                    );
                }
                push_node_log_locked(
                    &mut guard.node_logs,
                    &node_id,
                    format!(
                        "idle sleep unloaded secondary worker `{worker_id}` (retained wake spec for {:?})",
                        bound_slots
                    ),
                );
            }
            drop(reload_guard);
            slept.push(worker_id);
        }

        slept
    }

    // === Workstation Presets & Named Hot-Swap Profiles (`REQ-20`, `ORD-014`) ===

    /// List all saved workstation presets (backwards-compatible projection).
    #[must_use]
    pub fn list_presets(&self) -> Vec<WorkstationPreset> {
        self.inner
            .read()
            .profiles
            .iter()
            .map(|p| p.preset.clone())
            .collect()
    }

    /// Fetch a single workstation preset by ID.
    #[must_use]
    pub fn get_preset(&self, preset_id: &str) -> Option<WorkstationPreset> {
        self.inner
            .read()
            .profiles
            .iter()
            .find(|p| p.preset.id == preset_id)
            .map(|p| p.preset.clone())
    }

    /// Fetch a full stored profile (preset + checkpoint metadata) by ID.
    #[must_use]
    pub fn get_stored_profile(&self, profile_id: &str) -> Option<StoredProfile> {
        self.inner
            .read()
            .profiles
            .iter()
            .find(|p| p.preset.id == profile_id)
            .cloned()
    }

    /// Create or replace a workstation preset by ID (preserving any existing checkpoint).
    pub fn upsert_preset(&self, preset: WorkstationPreset) -> WorkstationPreset {
        let now_ms = unix_timestamp_ms();
        let snapshot = {
            let mut guard = self.inner.write();
            if let Some(existing) = guard
                .profiles
                .iter_mut()
                .find(|p| p.preset.id == preset.id)
            {
                existing.preset = preset.clone();
                existing.last_used_ms = now_ms;
            } else {
                if guard.profiles.len() >= MAX_PROFILES {
                    guard.profiles.remove(0);
                }
                guard
                    .profiles
                    .push(StoredProfile::from_preset(preset.clone(), now_ms));
            }
            build_persisted_state_locked(&guard)
        };
        self.persist_profiles_snapshot(&snapshot);
        preset
    }

    /// Delete a preset/profile by ID, returning `true` if it existed.
    pub fn delete_preset(&self, preset_id: &str) -> bool {
        let (deleted, snapshot) = {
            let mut guard = self.inner.write();
            let before = guard.profiles.len();
            guard.profiles.retain(|p| p.preset.id != preset_id);
            let removed = guard.profiles.len() < before;
            if removed && guard.active_profile_id.as_deref() == Some(preset_id) {
                guard.active_profile_id = None;
            }
            if removed
                && guard
                    .paused_session
                    .as_ref()
                    .and_then(|s| s.profile_id.as_deref())
                    == Some(preset_id)
            {
                guard.paused_session = None;
                guard.is_paused = false;
            }
            (removed, removed.then(|| build_persisted_state_locked(&guard)))
        };
        if let Some(snap) = snapshot {
            self.persist_profiles_snapshot(&snap);
        }
        deleted
    }

    /// Mark an existing profile as active (used by legacy `/api/presets/:id/activate`).
    pub fn mark_profile_active(&self, profile_id: &str) {
        let now_ms = unix_timestamp_ms();
        let snapshot = {
            let mut guard = self.inner.write();
            if let Some(p) = guard
                .profiles
                .iter_mut()
                .find(|p| p.preset.id == profile_id)
            {
                p.last_used_ms = now_ms;
                guard.active_profile_id = Some(profile_id.to_string());
                guard.is_paused = false;
                guard.paused_session = None;
            }
            build_persisted_state_locked(&guard)
        };
        self.persist_profiles_snapshot(&snapshot);
    }

    /// Return the current [`ProfilesStateResponse`] for `GET /api/profiles`.
    #[must_use]
    pub fn profiles_state(&self) -> ProfilesStateResponse {
        let guard = self.inner.read();
        build_profiles_state_locked(&guard)
    }

    /// Record a bounded live conversation prefix for `slot` when
    /// `checkpoint_context_enabled` is `true` (`ORD-014`).
    pub fn record_slot_context_prefix(
        &self,
        slot: SlotAlias,
        messages: Vec<ChatMessage>,
        tools: Option<Vec<ToolDefinition>>,
    ) {
        let enabled = self.inner.read().checkpoint_context_enabled;
        if !enabled {
            return;
        }
        let now_ms = unix_timestamp_ms();
        let Some(prefix) = SlotContextPrefix::bounded(messages, tools, now_ms) else {
            return;
        };
        let mut guard = self.inner.write();
        if !guard.checkpoint_context_enabled {
            return;
        }
        guard
            .live_slot_prefixes
            .insert(slot.as_str().to_string(), prefix);
        trim_slot_prefixes_map(&mut guard.live_slot_prefixes);
    }

    /// Toggle sticky `checkpoint_context_enabled`, `ui_mode`, and/or
    /// `enforce_active_model` (`POST /api/profiles/settings`).
    ///
    /// When `checkpoint_context_enabled` is toggled `false`, immediately wipes
    /// all in-memory & saved slot prefixes and UI chat transcripts and atomically
    /// rewrites the disk state file.
    pub fn update_profile_settings(
        &self,
        checkpoint_context_enabled: Option<bool>,
        ui_mode: Option<String>,
        enforce_active_model: Option<bool>,
    ) -> Result<ProfilesStateResponse, SwitchboardError> {
        if let Some(ref mode) = ui_mode {
            if !is_valid_ui_mode(mode) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "ui_mode".to_string(),
                    reason: format!("invalid ui_mode `{mode}`: expected \"friendly\" or \"dev\""),
                });
            }
        }

        let (response, snapshot) = {
            let mut guard = self.inner.write();
            if let Some(enabled) = checkpoint_context_enabled {
                guard.checkpoint_context_enabled = enabled;
                if !enabled {
                    guard.live_slot_prefixes.clear();
                    for profile in &mut guard.profiles {
                        profile.wipe_checkpoint();
                    }
                    if let Some(ref mut paused) = guard.paused_session {
                        paused.wipe_checkpoint();
                    }
                }
            }
            if let Some(mode) = ui_mode {
                guard.ui_mode = mode;
            }
            if let Some(enforce) = enforce_active_model {
                guard.enforce_active_model = enforce;
            }
            (
                build_profiles_state_locked(&guard),
                build_persisted_state_locked(&guard),
            )
        };
        self.persist_profiles_snapshot(&snapshot);
        Ok(response)
    }

    /// Backwards-compatible helper toggling only `checkpoint_context_enabled`.
    pub fn set_checkpoint_context_enabled(&self, enabled: bool) -> ProfilesStateResponse {
        self.update_profile_settings(Some(enabled), None, None)
            .unwrap_or_else(|_| self.profiles_state())
    }

    /// Snapshot `enforce_active_model` and all per-model generation settings (`GET /api/models/settings`).
    #[must_use]
    pub fn model_settings_state(&self) -> ModelSettingsResponse {
        let guard = self.inner.read();
        ModelSettingsResponse {
            enforce_active_model: guard.enforce_active_model,
            models: guard.model_generation.clone(),
        }
    }

    /// Upsert or delete per-model generation settings (`POST /api/models/settings`, `ORD-018`).
    pub fn update_model_settings(
        &self,
        req: UpdateModelSettingsRequest,
    ) -> Result<ModelSettingsResponse, SwitchboardError> {
        let model_name = req.model_name.trim().to_string();
        if model_name.is_empty() || model_name.chars().count() > MAX_MODEL_NAME_CHARS {
            return Err(SwitchboardError::InvalidFlag {
                flag: "model_name".to_string(),
                reason: format!(
                    "model_name must be non-empty and at most {MAX_MODEL_NAME_CHARS} characters"
                ),
            });
        }

        let validated = match req.settings {
            Some(s) => Some(s.validate_and_normalize()?),
            None => None,
        };

        let (response, snapshot) = {
            let mut guard = self.inner.write();
            match validated {
                Some(settings) => {
                    if !guard.model_generation.contains_key(&model_name)
                        && guard.model_generation.len() >= MAX_MODEL_GENERATION_SETTINGS
                    {
                        return Err(SwitchboardError::InvalidFlag {
                            flag: "model_name".to_string(),
                            reason: format!(
                                "maximum of {MAX_MODEL_GENERATION_SETTINGS} per-model settings entries reached"
                            ),
                        });
                    }
                    guard.model_generation.insert(model_name, settings);
                }
                None => {
                    guard.model_generation.remove(&model_name);
                }
            }
            let resp = ModelSettingsResponse {
                enforce_active_model: guard.enforce_active_model,
                models: guard.model_generation.clone(),
            };
            let snap = build_persisted_state_locked(&guard);
            (resp, snap)
        };

        self.persist_profiles_snapshot(&snapshot);
        Ok(response)
    }

    /// Enforce universal per-model generation settings and provider-specific
    /// thinking / context defaults on proxied OpenAI and Anthropic requests (`ORD-018`).
    pub fn apply_enforced_generation_settings(
        &self,
        worker_id: &str,
        model_name: &str,
        req: &mut ChatCompletionRequest,
    ) {
        let (worker_meta, gen_settings) = {
            let guard = self.inner.read();
            let meta = guard
                .worker_infos
                .get(worker_id)
                .map(|w| (w.provider, w.max_seq_len, w.thinking_enabled));
            let gen = guard.model_generation.get(model_name).cloned();
            (meta, gen)
        };

        let provider = worker_meta.map(|(p, _, _)| p);
        let worker_max_seq_len = worker_meta.map(|(_, ctx, _)| ctx);
        let worker_thinking = worker_meta.map(|(_, _, th)| th);
        let active_gen = gen_settings.as_ref().filter(|g| g.enforce);

        // 1. Thinking enforcement across Ollama & OpenAI-compat backends.
        let effective_thinking = active_gen
            .and_then(|g| g.thinking_enabled)
            .or(worker_thinking);
        if effective_thinking == Some(false) {
            match provider {
                Some(ProviderKind::Ollama) => {
                    req.extra
                        .insert("think".to_string(), serde_json::json!(false));
                }
                Some(ProviderKind::Vllm | ProviderKind::LlamaCpp | ProviderKind::Mlx) => {
                    req.enable_thinking = Some(false);
                    merge_json_object_field(
                        &mut req.extra,
                        "chat_template_kwargs",
                        "enable_thinking",
                        serde_json::json!(false),
                        true,
                    );
                }
                _ => {}
            }
        } else if active_gen.is_some_and(|g| g.thinking_enabled == Some(true)) {
            match provider {
                Some(ProviderKind::Ollama) => {
                    req.extra
                        .insert("think".to_string(), serde_json::json!(true));
                }
                Some(ProviderKind::Vllm | ProviderKind::LlamaCpp | ProviderKind::Mlx) => {
                    req.enable_thinking = Some(true);
                    merge_json_object_field(
                        &mut req.extra,
                        "chat_template_kwargs",
                        "enable_thinking",
                        serde_json::json!(true),
                        true,
                    );
                }
                _ => {}
            }
        }

        // 2. Ollama `num_ctx` enforcement (`options.num_ctx`).
        if provider == Some(ProviderKind::Ollama) {
            let enforced_ctx = active_gen.and_then(|g| g.num_ctx);
            let effective_ctx = enforced_ctx.or(worker_max_seq_len).filter(|&n| n > 0);
            if let Some(ctx_val) = effective_ctx {
                merge_json_object_field(
                    &mut req.extra,
                    "options",
                    "num_ctx",
                    serde_json::json!(ctx_val),
                    enforced_ctx.is_some(),
                );
            }
        }

        // 3. Sampling & System Prompt enforcement when `enforce == true`.
        if let Some(g) = active_gen {
            if let Some(t) = g.temperature {
                req.temperature = Some(t);
            }
            if let Some(tp) = g.top_p {
                req.top_p = Some(tp);
            }
            if let Some(mt) = g.max_tokens {
                req.max_tokens = Some(mt);
            }
            if let Some(sys) = g
                .system_prompt
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let first_is_system = req
                    .messages
                    .first()
                    .is_some_and(|m| m.role.eq_ignore_ascii_case("system"));
                if first_is_system {
                    if let Some(first) = req.messages.first_mut() {
                        match &mut first.content {
                            Some(ChatContent::Text(existing)) => {
                                if !existing.trim_start().starts_with(sys) {
                                    if existing.is_empty() {
                                        *existing = sys.to_string();
                                    } else {
                                        *existing = format!("{sys}\n\n{existing}");
                                    }
                                }
                            }
                            Some(ChatContent::MultiPart(parts)) => {
                                let already_starts = matches!(
                                    parts.first(),
                                    Some(ChatContentPart::Text { text }) if text.trim_start().starts_with(sys)
                                );
                                if !already_starts {
                                    parts.insert(
                                        0,
                                        ChatContentPart::Text {
                                            text: sys.to_string(),
                                        },
                                    );
                                }
                            }
                            None => {
                                first.content = Some(ChatContent::Text(sys.to_string()));
                            }
                        }
                    }
                } else {
                    req.messages.insert(
                        0,
                        ChatMessage {
                            role: "system".to_string(),
                            content: Some(ChatContent::Text(sys.to_string())),
                            name: None,
                            reasoning_content: None,
                            tool_calls: None,
                            tool_call_id: None,
                        },
                    );
                }
            }
        }
    }

    /// Create or update a named profile (`POST /api/profiles`).
    pub fn save_named_profile(
        &self,
        req: SaveProfileRequest,
    ) -> Result<ProfilesStateResponse, SwitchboardError> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err(SwitchboardError::InvalidFlag {
                flag: "name".to_string(),
                reason: "profile name must not be empty".to_string(),
            });
        }

        let id = if req.id.trim().is_empty() {
            format!("profile-{}", Uuid::new_v4().simple())
        } else {
            req.id.trim().to_string()
        };

        let now_ms = unix_timestamp_ms();
        let capture_live = !req.empty_free_gpu && req.slots.is_empty() && req.capture_live.unwrap_or(true);
        let include_routing = req.include_routing.unwrap_or(true);

        let (response, snapshot) = {
            let mut guard = self.inner.write();
            let slots = if req.empty_free_gpu {
                Vec::new()
            } else if !req.slots.is_empty() {
                req.slots
            } else if req.capture_live.unwrap_or(true) {
                capture_live_preset_slots_locked(&guard)
            } else {
                Vec::new()
            };

            let routing_config = if include_routing {
                Some(guard.routing_config.clone())
            } else {
                None
            };

            let preset = WorkstationPreset {
                id: id.clone(),
                name,
                description: req.description,
                slots,
                routing_config,
            };

            let checkpoint_enabled = guard.checkpoint_context_enabled;
            let live_prefixes = if checkpoint_enabled && (capture_live || req.capture_live == Some(true)) {
                guard.live_slot_prefixes.clone()
            } else {
                BTreeMap::new()
            };
            let bounded_chat = if checkpoint_enabled {
                req.chat_messages.map(bound_ui_chat_messages)
            } else {
                None
            };

            if let Some(existing) = guard.profiles.iter_mut().find(|p| p.preset.id == id) {
                existing.preset = preset;
                existing.last_used_ms = now_ms;
                if checkpoint_enabled {
                    if !live_prefixes.is_empty() {
                        existing.slot_prefixes = live_prefixes;
                        trim_slot_prefixes_map(&mut existing.slot_prefixes);
                        existing.checkpoint_updated_ms = Some(now_ms);
                    }
                    if let Some(chat) = bounded_chat {
                        existing.chat_messages = chat;
                        if !existing.chat_messages.is_empty() {
                            existing.checkpoint_updated_ms = Some(now_ms);
                        }
                    }
                } else {
                    existing.wipe_checkpoint();
                }
            } else {
                if guard.profiles.len() >= MAX_PROFILES {
                    return Err(SwitchboardError::Conflict(format!(
                        "maximum of {MAX_PROFILES} saved profiles reached; delete an unused profile first"
                    )));
                }
                let mut stored = StoredProfile::from_preset(preset, now_ms);
                if checkpoint_enabled {
                    if !live_prefixes.is_empty() {
                        stored.slot_prefixes = live_prefixes;
                        trim_slot_prefixes_map(&mut stored.slot_prefixes);
                        stored.checkpoint_updated_ms = Some(now_ms);
                    }
                    if let Some(chat) = bounded_chat {
                        stored.chat_messages = chat;
                        if !stored.chat_messages.is_empty() {
                            stored.checkpoint_updated_ms = Some(now_ms);
                        }
                    }
                }
                guard.profiles.push(stored);
            }

            // When saving the live running stack (and not paused), mark it active
            // so subsequent profile swaps or pauses autosave it seamlessly.
            if capture_live && !guard.is_paused {
                guard.active_profile_id = Some(id);
            }

            (
                build_profiles_state_locked(&guard),
                build_persisted_state_locked(&guard),
            )
        };

        self.persist_profiles_snapshot(&snapshot);
        Ok(response)
    }

    /// Autosave the outgoing active profile (live slots + context prefixes + UI chat)
    /// right before hot-swapping to `incoming_profile_id`.
    pub fn autosave_outgoing_profile(
        &self,
        incoming_profile_id: &str,
        outgoing_chat: Option<Vec<UiChatMessage>>,
    ) {
        let now_ms = unix_timestamp_ms();
        let snapshot = {
            let mut guard = self.inner.write();
            let Some(out_id) = guard.active_profile_id.clone() else {
                return;
            };
            if out_id == incoming_profile_id || guard.is_paused {
                return;
            }
            let live_slots = capture_live_preset_slots_locked(&guard);
            let live_routing = guard.routing_config.clone();
            let live_prefixes = guard.live_slot_prefixes.clone();
            let checkpoint_enabled = guard.checkpoint_context_enabled;

            if let Some(outgoing) = guard.profiles.iter_mut().find(|p| p.preset.id == out_id) {
                if !live_slots.is_empty() {
                    outgoing.preset.slots = live_slots;
                }
                outgoing.preset.routing_config = Some(live_routing);
                outgoing.last_used_ms = now_ms;
                if checkpoint_enabled {
                    if !live_prefixes.is_empty() {
                        outgoing.slot_prefixes = live_prefixes;
                        trim_slot_prefixes_map(&mut outgoing.slot_prefixes);
                        outgoing.checkpoint_updated_ms = Some(now_ms);
                    }
                    if let Some(chat) = outgoing_chat {
                        outgoing.chat_messages = bound_ui_chat_messages(chat);
                        if !outgoing.chat_messages.is_empty() {
                            outgoing.checkpoint_updated_ms = Some(now_ms);
                        }
                    }
                } else {
                    outgoing.wipe_checkpoint();
                }
            }
            build_persisted_state_locked(&guard)
        };
        self.persist_profiles_snapshot(&snapshot);
    }

    /// Mark `profile_id` active after diff activation, clear any paused state,
    /// restore target's `slot_prefixes` into active live memory, and persist.
    pub fn finalize_profile_activation(
        &self,
        profile_id: &str,
    ) -> (bool, BTreeMap<String, SlotContextPrefix>, Vec<UiChatMessage>) {
        let now_ms = unix_timestamp_ms();
        let (enabled, prefixes, chat, snapshot) = {
            let mut guard = self.inner.write();
            guard.active_profile_id = Some(profile_id.to_string());
            guard.is_paused = false;
            guard.paused_session = None;
            let enabled = guard.checkpoint_context_enabled;
            let (prefixes, chat) = if let Some(target) =
                guard.profiles.iter_mut().find(|p| p.preset.id == profile_id)
            {
                target.last_used_ms = now_ms;
                if enabled {
                    (target.slot_prefixes.clone(), target.chat_messages.clone())
                } else {
                    target.wipe_checkpoint();
                    (BTreeMap::new(), Vec::new())
                }
            } else {
                (BTreeMap::new(), Vec::new())
            };

            if enabled {
                guard.live_slot_prefixes = prefixes.clone();
            } else {
                guard.live_slot_prefixes.clear();
            }

            let snap = build_persisted_state_locked(&guard);
            (enabled, prefixes, chat, snap)
        };
        self.persist_profiles_snapshot(&snapshot);
        (enabled, prefixes, chat)
    }

    /// Clear sleeping slots displaced by a profile activation (`empty_free_gpu`
    /// clears all sleeping slots when `keep_slots` is empty).
    pub fn clear_displaced_sleeping_slots(&self, keep_slots: &HashSet<SlotAlias>) {
        let mut guard = self.inner.write();
        let displaced_nodes: Vec<String> = guard
            .sleeping_slots
            .iter()
            .filter(|(slot, _)| !keep_slots.contains(slot))
            .map(|(_, spec)| spec.node_id.clone())
            .collect();
        guard
            .sleeping_slots
            .retain(|slot, _| keep_slots.contains(slot));
        for node_id in displaced_nodes {
            guard.bump_node_gen(&node_id);
        }
        let workers_live: HashSet<String> = guard.workers.keys().cloned().collect();
        guard
            .slots
            .retain(|slot, b| workers_live.contains(&b.worker_id) || keep_slots.contains(slot));
        ensure_default_slot_locked(&mut guard);
        drop(guard);
        self.grace.notify_all();
    }

    /// Snapshot live workers + context checkpoint prior to unloading all workers for Pause.
    pub fn prepare_pause_snapshot(
        &self,
        requested_name: Option<String>,
        chat_messages: Option<Vec<UiChatMessage>>,
    ) -> (String, bool, Vec<String>, Vec<String>) {
        let now_ms = unix_timestamp_ms();
        let (paused_name, checkpoint_saved, checkpointed_slots, worker_ids, snapshot) = {
            let mut guard = self.inner.write();
            if let Some(ref existing) = guard.paused_session {
                if existing.unload_pending || (guard.is_paused && guard.workers.is_empty()) {
                    let checkpointed_slots = ordered_prefix_slot_names(&existing.slot_prefixes);
                    let checkpoint_saved = guard.checkpoint_context_enabled
                        && (!existing.slot_prefixes.is_empty()
                            || !existing.chat_messages.is_empty());
                    return (
                        existing.name.clone(),
                        checkpoint_saved,
                        checkpointed_slots,
                        guard.workers.keys().cloned().collect(),
                    );
                }
            }
            let live_slots = capture_live_preset_slots_locked(&guard);
            let live_routing = guard.routing_config.clone();
            let checkpoint_enabled = guard.checkpoint_context_enabled;
            let live_prefixes = if checkpoint_enabled {
                guard.live_slot_prefixes.clone()
            } else {
                BTreeMap::new()
            };
            let bounded_chat = if checkpoint_enabled {
                chat_messages.map(bound_ui_chat_messages)
            } else {
                None
            };

            let active_id = guard.active_profile_id.clone();
            let explicit_name = requested_name
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let (profile_id, name, snapshot_slots, snapshot_prefixes, snapshot_chat) =
                if let Some(ref aid) = active_id {
                    if let Some(active) = guard.profiles.iter_mut().find(|p| p.preset.id == *aid) {
                        if !live_slots.is_empty() {
                            active.preset.slots = live_slots.clone();
                        }
                        active.preset.routing_config = Some(live_routing.clone());
                        active.last_used_ms = now_ms;
                        if checkpoint_enabled {
                            if !live_prefixes.is_empty() {
                                active.slot_prefixes = live_prefixes.clone();
                                trim_slot_prefixes_map(&mut active.slot_prefixes);
                                active.checkpoint_updated_ms = Some(now_ms);
                            }
                            if let Some(ref chat) = bounded_chat {
                                active.chat_messages = chat.clone();
                                if !active.chat_messages.is_empty() {
                                    active.checkpoint_updated_ms = Some(now_ms);
                                }
                            }
                            let final_slots = if !live_slots.is_empty() {
                                live_slots
                            } else {
                                active.preset.slots.clone()
                            };
                            (
                                Some(aid.clone()),
                                explicit_name.unwrap_or_else(|| active.preset.name.clone()),
                                final_slots,
                                active.slot_prefixes.clone(),
                                active.chat_messages.clone(),
                            )
                        } else {
                            active.wipe_checkpoint();
                            let final_slots = if !live_slots.is_empty() {
                                live_slots
                            } else {
                                active.preset.slots.clone()
                            };
                            (
                                Some(aid.clone()),
                                explicit_name.unwrap_or_else(|| active.preset.name.clone()),
                                final_slots,
                                BTreeMap::new(),
                                Vec::new(),
                            )
                        }
                    } else {
                        let name = explicit_name.unwrap_or_else(|| "Paused Session".to_string());
                        (
                            None,
                            name,
                            live_slots,
                            live_prefixes,
                            bounded_chat.unwrap_or_default(),
                        )
                    }
                } else {
                    let name = explicit_name.unwrap_or_else(|| "Paused Session".to_string());
                    (
                        None,
                        name,
                        live_slots,
                        live_prefixes,
                        bounded_chat.unwrap_or_default(),
                    )
                };

            let checkpointed_slots = ordered_prefix_slot_names(&snapshot_prefixes);
            let checkpoint_saved =
                checkpoint_enabled && (!snapshot_prefixes.is_empty() || !snapshot_chat.is_empty());

            guard.paused_session = Some(PausedSessionSnapshot {
                unload_pending: true,
                profile_id,
                name: name.clone(),
                slots: snapshot_slots,
                routing_config: Some(live_routing),
                slot_prefixes: snapshot_prefixes,
                chat_messages: snapshot_chat,
                checkpoint_updated_ms: checkpoint_saved.then_some(now_ms),
            });
            guard.live_slot_prefixes.clear();

            let mut worker_ids: Vec<String> = guard.workers.keys().cloned().collect();
            worker_ids.sort();
            let sleeping_nodes: Vec<String> = guard
                .sleeping_slots
                .values()
                .map(|s| s.node_id.clone())
                .collect();
            guard.sleeping_slots.clear();
            let worker_nodes: Vec<String> = guard
                .workers
                .values()
                .map(|w| w.node_id.clone())
                .collect();
            for nid in sleeping_nodes.into_iter().chain(worker_nodes) {
                guard.bump_node_gen(&nid);
            }
            let snap = build_persisted_state_locked(&guard);
            (name, checkpoint_saved, checkpointed_slots, worker_ids, snap)
        };
        self.persist_profiles_snapshot(&snapshot);
        (paused_name, checkpoint_saved, checkpointed_slots, worker_ids)
    }

    /// Mark session paused after parallel worker unloads complete and persist.
    pub fn finalize_pause_state(&self) -> ProfilesStateResponse {
        self.finish_pause_attempt(true)
    }

    pub(crate) fn finish_pause_attempt(&self, confirmed: bool) -> ProfilesStateResponse {
        let (resp, snapshot) = {
            let mut guard = self.inner.write();
            let complete = confirmed && guard.workers.is_empty();
            guard.is_paused = complete;
            if let Some(ref mut snapshot) = guard.paused_session {
                snapshot.unload_pending = !complete;
            }
            let node_ids: Vec<String> = guard.nodes.keys().cloned().collect();
            for nid in node_ids {
                guard.bump_node_gen(&nid);
            }
            (
                build_profiles_state_locked(&guard),
                build_persisted_state_locked(&guard),
            )
        };
        self.persist_profiles_snapshot(&snapshot);
        resp
    }

    /// Fetch the saved paused session snapshot (retained across ad-hoc fresh
    /// loads so `POST /api/profiles/resume` can still restore the prior setup).
    #[must_use]
    pub fn paused_session_snapshot(&self) -> Option<PausedSessionSnapshot> {
        self.inner.read().paused_session.clone()
    }

    /// Clear paused state after resume re-deployment, restore checkpointed
    /// prefixes into live memory, and persist.
    pub fn finalize_resume_state(
        &self,
        resumed: &PausedSessionSnapshot,
    ) -> (bool, BTreeMap<String, SlotContextPrefix>, Vec<UiChatMessage>) {
        let now_ms = unix_timestamp_ms();
        let (enabled, prefixes, chat, snapshot) = {
            let mut guard = self.inner.write();
            guard.is_paused = false;
            guard.paused_session = None;
            if let Some(ref pid) = resumed.profile_id {
                if let Some(p) = guard.profiles.iter_mut().find(|p| p.preset.id == *pid) {
                    p.last_used_ms = now_ms;
                    guard.active_profile_id = Some(pid.clone());
                }
            }

            let enabled = guard.checkpoint_context_enabled;
            let (prefixes, chat) = if enabled {
                (resumed.slot_prefixes.clone(), resumed.chat_messages.clone())
            } else {
                (BTreeMap::new(), Vec::new())
            };

            if enabled {
                guard.live_slot_prefixes = prefixes.clone();
            } else {
                guard.live_slot_prefixes.clear();
            }

            let snap = build_persisted_state_locked(&guard);
            (enabled, prefixes, chat, snap)
        };
        self.persist_profiles_snapshot(&snapshot);
        (enabled, prefixes, chat)
    }

    /// Resolve a healthy live [`WorkerTarget`] bound to `slot` (falling back
    /// from `smart` -> `default`) for silent GPU KV prefix pre-warming.
    #[must_use]
    pub fn worker_target_for_slot(&self, slot: SlotAlias) -> Option<Arc<WorkerTarget>> {
        let guard = self.inner.read();
        let lookup = |s: SlotAlias| -> Option<Arc<WorkerTarget>> {
            let binding = guard.slots.get(&s)?;
            let target = guard.workers.get(&binding.worker_id)?;
            let healthy = guard
                .worker_infos
                .get(&target.worker_id)
                .is_none_or(|info| info.state == WorkerState::Healthy);
            healthy.then(|| Arc::clone(target))
        };

        lookup(slot).or_else(|| {
            if slot == SlotAlias::Smart {
                lookup(SlotAlias::Default)
            } else {
                None
            }
        })
    }

    fn persist_profiles_snapshot(&self, snapshot: &PersistedProfilesState) {
        if let Some(ref path) = self.profiles_path {
            if let Err(err) = save_persisted_profiles(path, snapshot) {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to persist profiles state"
                );
            }
        }
    }

    /// Snapshot live workers paired with their owning `node_id` for preset diffing.
    #[must_use]
    pub fn live_worker_snapshots(&self) -> Vec<LiveWorkerSnapshot> {
        let guard = self.inner.read();
        guard
            .worker_infos
            .values()
            .filter_map(|info| {
                let target = guard.workers.get(&info.worker_id)?;
                Some(LiveWorkerSnapshot {
                    node_id: target.node_id.clone(),
                    worker: info.clone(),
                })
            })
            .collect()
    }

    /// Capture currently deployed fleet workers as [`PresetSlotSpec`] entries.
    #[must_use]
    pub fn capture_live_preset_slots(&self) -> Vec<PresetSlotSpec> {
        let guard = self.inner.read();
        capture_live_preset_slots_locked(&guard)
    }

    fn record_routing_decision(
        &self,
        worker_id: &str,
        endpoint: &str,
        decision: &RouteDecision,
        status: &str,
    ) -> String {
        let now_ms = unix_timestamp_ms();
        let id = Uuid::new_v4().to_string();
        let entry = RoutingFeedEntry {
            id: id.clone(),
            timestamp_ms: now_ms,
            endpoint: endpoint.to_string(),
            decision: decision.clone(),
            latency_ms: None,
            status: status.to_string(),
        };

        let mut guard = self.inner.write();
        if guard.routing_feed.len() >= ROUTING_FEED_CAPACITY {
            guard.routing_feed.pop_front();
        }
        guard.routing_feed.push_back(entry);
        guard
            .worker_metrics
            .entry(worker_id.to_string())
            .or_default()
            .last_used_ms = now_ms;
        id
    }

    /// Record an incoming `/v1/*` request's headers and post-routing outcome for honest
    /// external-vs-builtin app connection verification (`ORD-033`, `ORD-034`).
    ///
    /// - Requests carrying a non-empty `x-switchboard-internal` header increment
    ///   `builtin_chat_requests` and are excluded from external activity events.
    /// - External requests increment `total_external_requests`, receive a monotonic
    ///   `seq`, classify a fixed optional `client_hint` (`None` or a known client tag,
    ///   never raw headers, API keys, or prompt text), and append to the bounded
    ///   64-entry ring along with `http_status`, `is_chat_completion`, and
    ///   `no_worker_available`.
    pub fn record_client_request_outcome(
        &self,
        endpoint: &str,
        protocol: &str,
        headers: &axum::http::HeaderMap,
        http_status: u16,
        is_chat_completion: bool,
        no_worker_available: bool,
    ) {
        let is_internal = headers
            .get("x-switchboard-internal")
            .is_some_and(|v| !v.as_bytes().iter().all(u8::is_ascii_whitespace));
        if is_internal {
            let mut guard = self.inner.write();
            guard.builtin_chat_requests = guard.builtin_chat_requests.saturating_add(1);
            return;
        }

        let client_hint = classify_external_client_hint(headers).map(str::to_string);
        let now_ms = unix_timestamp_ms();
        let mut guard = self.inner.write();
        guard.total_external_requests = guard.total_external_requests.saturating_add(1);
        guard.client_activity_seq = guard.client_activity_seq.saturating_add(1);
        let seq = guard.client_activity_seq;
        if guard.client_activity_events.len() >= CLIENT_ACTIVITY_CAPACITY {
            guard.client_activity_events.pop_front();
        }
        guard
            .client_activity_events
            .push_back(ExternalClientActivityEvent {
                seq,
                timestamp_ms: now_ms,
                endpoint: endpoint.to_string(),
                protocol: protocol.to_string(),
                client_hint,
                http_status,
                is_chat_completion,
                no_worker_available,
            });
    }

    /// Backwards-compatible helper delegating to [`Self::record_client_request_outcome`].
    pub fn record_client_request_headers(
        &self,
        endpoint: &str,
        protocol: &str,
        headers: &axum::http::HeaderMap,
    ) {
        let no_worker_available = self.has_no_workers();
        self.record_client_request_outcome(
            endpoint,
            protocol,
            headers,
            200,
            matches!(endpoint, "/v1/chat/completions" | "/v1/messages"),
            no_worker_available,
        );
    }

    /// Snapshot current external vs. built-in client request activity (`GET /api/client-activity`).
    #[must_use]
    pub fn client_activity(&self) -> ClientActivityResponse {
        let guard = self.inner.read();
        ClientActivityResponse {
            latest_seq: guard.client_activity_seq,
            total_external_requests: guard.total_external_requests,
            builtin_chat_requests: guard.builtin_chat_requests,
            events: guard.client_activity_events.iter().cloned().collect(),
        }
    }
}

fn classify_local_guide_api_token(raw: &str) -> Option<&'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    let token = match lower.strip_prefix("bearer") {
        Some(rest) if rest.is_empty() || rest.starts_with(|c: char| c.is_ascii_whitespace()) => {
            rest.trim()
        }
        _ => lower.as_str(),
    };
    let token = token.trim_matches('"').trim();
    match token {
        "switchboard-claude" | "switchboard-claude-code" => Some("claude-code"),
        "switchboard-openwebui" | "switchboard-open-webui" => Some("open-webui"),
        "switchboard-cursor" => Some("cursor"),
        "switchboard-continue" => Some("continue"),
        "switchboard-magnitude" => Some("magnitude"),
        "switchboard-lobechat" | "switchboard-sillytavern" | "switchboard-msty" => Some("lobechat"),
        _ => None,
    }
}

fn classify_external_client_hint(headers: &axum::http::HeaderMap) -> Option<&'static str> {
    for hdr_name in ["authorization", "x-api-key"] {
        for val in headers.get_all(hdr_name) {
            if let Ok(raw) = val.to_str() {
                if let Some(hint) = classify_local_guide_api_token(raw) {
                    return Some(hint);
                }
            }
        }
    }

    for hdr_name in [
        "x-title",
        "x-client-name",
        "anthropic-client",
        "http-referer",
        "referer",
        "origin",
        "user-agent",
    ] {
        for val in headers.get_all(hdr_name) {
            let Ok(raw) = val.to_str() else {
                continue;
            };
            let lower = raw.to_ascii_lowercase();
            if lower.contains("claude-code")
                || lower.contains("claude_code")
                || lower.contains("claude code")
                || lower.contains("claude-cli")
            {
                return Some("claude-code");
            }
            if lower.contains("open-webui")
                || lower.contains("openwebui")
                || lower.contains("open_webui")
                || lower.contains("open webui")
            {
                return Some("open-webui");
            }
            if lower.contains("lobechat")
                || lower.contains("lobe-chat")
                || lower.contains("lobe_chat")
                || lower.contains("anythingllm")
                || lower.contains("page-assist")
                || lower.contains("page assist")
            {
                return Some("lobechat");
            }
            if lower.contains("sillytavern")
                || lower.contains("silly-tavern")
                || lower.contains("silly_tavern")
            {
                return Some("sillytavern");
            }
            if lower.contains("msty") {
                return Some("msty");
            }
            if lower.contains("magnitude") {
                return Some("magnitude");
            }
            if lower.contains("cursor") {
                return Some("cursor");
            }
            if lower.contains("continue") {
                return Some("continue");
            }
        }
    }
    None
}

fn extract_normalized_url_host(url: &str) -> Option<String> {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.trim_end_matches('.').to_ascii_lowercase()))
        .filter(|h| !h.is_empty())
}

fn offline_node_matches_identity(
    conn: &NodeConnection,
    incoming_name_lower: &str,
    incoming_host_lower: Option<&str>,
) -> bool {
    let mut existing_tokens: Vec<String> = Vec::with_capacity(4);
    let ex_name = conn.descriptor.name.trim().to_ascii_lowercase();
    if !ex_name.is_empty() {
        existing_tokens.push(ex_name);
    }
    if conn.descriptor.transport != TransportKind::SshTunnel {
        if let Some(url_host) = extract_normalized_url_host(&conn.descriptor.agent_base_url) {
            existing_tokens.push(url_host);
        }
    }
    if let Some(ref ssh) = conn.descriptor.ssh_tunnel {
        let ssh_h = ssh.host.trim().trim_end_matches('.').to_ascii_lowercase();
        if !ssh_h.is_empty() {
            existing_tokens.push(ssh_h);
        }
    }
    if let Some(ref dns) = conn.descriptor.tailscale_dns {
        let dns_clean = dns.trim().trim_end_matches('.').to_ascii_lowercase();
        if !dns_clean.is_empty() {
            existing_tokens.push(dns_clean);
        }
    }

    existing_tokens.iter().any(|tok| {
        tok == incoming_name_lower || incoming_host_lower.is_some_and(|inh| tok == inh)
    })
}

fn prune_node_from_registry_locked(guard: &mut RegistryInner, node_id: &str) {
    if guard.nodes.remove(node_id).is_none() {
        return;
    }
    let removed_workers: Vec<String> = guard
        .workers
        .iter()
        .filter(|(_, w)| w.node_id == node_id)
        .map(|(wid, _)| wid.clone())
        .collect();
    for wid in &removed_workers {
        guard.workers.remove(wid);
        guard.worker_infos.remove(wid);
        guard.worker_metrics.remove(wid);
    }
    guard
        .slots
        .retain(|_, b| b.node_id != node_id && !removed_workers.contains(&b.worker_id));
    guard
        .sleeping_slots
        .retain(|_, spec| spec.node_id != node_id);
    guard.parked_workers.retain(|_, p| p.node_id != node_id);
    guard.node_mutation_gen.remove(node_id);
    guard.failover_alerts.retain(|a| a.node_id != node_id);
    guard.node_logs.remove(node_id);
}

fn make_node_id(name: &str) -> String {
    let slug: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .chars()
        .take(20)
        .collect();
    let suffix = &Uuid::new_v4().simple().to_string()[..8];
    if slug.is_empty() || slug == "local" {
        format!("node-{suffix}")
    } else {
        format!("{slug}-{suffix}")
    }
}

fn node_conn_to_fleet_entry(n: &NodeConnection) -> NodeFleetEntry {
    NodeFleetEntry {
        descriptor: n.descriptor.clone(),
        online: n.online,
        latency_ms: n.latency_ms,
        last_heartbeat_ms: n.last_heartbeat_ms,
        status: n.status.clone(),
        last_error: n.last_error.clone(),
    }
}

fn push_node_log_locked(
    logs: &mut BTreeMap<String, VecDeque<String>>,
    node_id: &str,
    line: String,
) {
    let ring = logs
        .entry(node_id.to_string())
        .or_insert_with(|| VecDeque::with_capacity(NODE_EVENT_LOG_CAPACITY));
    while ring.len() >= NODE_EVENT_LOG_CAPACITY {
        ring.pop_front();
    }
    ring.push_back(line);
}

fn upsert_failover_alert_locked(
    alerts: &mut Vec<FailoverAlert>,
    node_id: &str,
    message: String,
    fallback_target: Option<String>,
) {
    let now_ms = unix_timestamp_ms();
    if let Some(existing) = alerts.iter_mut().find(|a| a.node_id == node_id) {
        existing.message = message;
        existing.timestamp_ms = now_ms;
        if fallback_target.is_some() {
            existing.fallback_target = fallback_target;
        }
        return;
    }
    alerts.push(FailoverAlert {
        id: Uuid::new_v4().to_string(),
        node_id: node_id.to_string(),
        severity: "warning".to_string(),
        message,
        timestamp_ms: now_ms,
        fallback_target,
    });
}

fn upsert_worker_locked(
    guard: &mut RegistryInner,
    node_id: &str,
    worker: &WorkerInfo,
    force_bind_slot: bool,
    grace: &GraceQueue,
) {
    let (base_url, bearer_token) = if node_id == "local" {
        (worker_base_url(worker), None)
    } else if let Some(node) = guard.nodes.get(node_id) {
        let proxy_base = format!(
            "{}/agent/workers/{}/proxy",
            node.descriptor.agent_base_url.trim_end_matches('/'),
            worker.worker_id
        );
        (proxy_base, node.bearer_token.clone())
    } else {
        (worker_base_url(worker), None)
    };

    let effective_slot = worker
        .slot
        .or_else(|| guard.workers.get(&worker.worker_id).and_then(|w| w.slot));
    let effective_max_seq = worker.max_seq_len.max(worker.capabilities.max_seq_len);
    let preserve_existing = guard.workers.get(&worker.worker_id).is_some_and(|existing| {
        existing.node_id == node_id
            && existing.base_url == base_url
            && existing.bearer_token == bearer_token
            && existing.model_name == worker.model_name
            && existing.slot == effective_slot
            && existing.max_seq_len == effective_max_seq
            && existing.capabilities == worker.capabilities
    });

    if !preserve_existing {
        let in_flight = guard
            .workers
            .get(&worker.worker_id)
            .map(|w| Arc::clone(&w.in_flight))
            .unwrap_or_else(|| Arc::new(AtomicU32::new(0)));
        let target = Arc::new(WorkerTarget {
            worker_id: worker.worker_id.clone(),
            node_id: node_id.to_string(),
            base_url,
            bearer_token,
            model_name: worker.model_name.clone(),
            slot: effective_slot,
            max_seq_len: effective_max_seq,
            capabilities: worker.capabilities,
            in_flight,
        });
        guard.workers.insert(worker.worker_id.clone(), target);
    }

    let mut info = worker.clone();
    info.slot = effective_slot;
    if let Some(target) = guard.workers.get(&worker.worker_id) {
        info.in_flight = target.in_flight_count();
    }
    let metrics = guard
        .worker_metrics
        .entry(worker.worker_id.clone())
        .or_insert_with(|| WorkerRuntimeMetrics {
            ttft_ms: worker.ttft_ms,
            tok_per_sec: worker.tok_per_sec,
            last_used_ms: unix_timestamp_ms(),
        });
    if info.ttft_ms.is_none() {
        info.ttft_ms = metrics.ttft_ms;
    }
    if info.tok_per_sec.is_none() {
        info.tok_per_sec = metrics.tok_per_sec;
    }

    guard.worker_infos.insert(worker.worker_id.clone(), info);

    if let Some(slot) = effective_slot {
        let should_bind = force_bind_slot
            || (worker.state == WorkerState::Healthy
                && !guard.sleeping_slots.contains_key(&slot)
                && !grace.is_reloading(Some(slot), None)
                && !guard.parked_workers.values().any(|p| p.slot == Some(slot))
                && match guard.slots.get(&slot) {
                    None => true,
                    Some(existing) => {
                        !guard.workers.contains_key(&existing.worker_id)
                            || guard
                                .worker_infos
                                .get(&existing.worker_id)
                                .is_some_and(|info| {
                                    !matches!(
                                        info.state,
                                        WorkerState::Healthy
                                            | WorkerState::Booting
                                            | WorkerState::SwitchingEngram
                                            | WorkerState::Draining
                                    )
                                })
                    }
                });
        if should_bind {
            let preserved_fallback = guard
                .slots
                .get(&slot)
                .map(|b| b.fallback_chain.clone())
                .unwrap_or_default();
            let preserved_mode = guard.slots.get(&slot).and_then(|b| b.mode_override);
            guard.slots.insert(
                slot,
                SlotBinding {
                    slot,
                    node_id: node_id.to_string(),
                    worker_id: worker.worker_id.clone(),
                    model_name: worker.model_name.clone(),
                    fallback_chain: preserved_fallback,
                    mode_override: preserved_mode,
                },
            );
        }
    }
}

fn ensure_default_slot_locked(guard: &mut RegistryInner) {
    if guard.sleeping_slots.contains_key(&SlotAlias::Default)
        || guard
            .parked_workers
            .values()
            .any(|p| p.slot == Some(SlotAlias::Default))
    {
        return;
    }
    let needs_default = match guard.slots.get(&SlotAlias::Default) {
        None => true,
        Some(existing) => !guard.workers.contains_key(&existing.worker_id),
    };
    if !needs_default {
        return;
    }

    if let Some(worker) = guard
        .worker_infos
        .values()
        .find(|w| w.state == WorkerState::Healthy)
    {
        if let Some(target) = guard.workers.get(&worker.worker_id) {
            guard.slots.insert(
                SlotAlias::Default,
                SlotBinding {
                    slot: SlotAlias::Default,
                    node_id: target.node_id.clone(),
                    worker_id: worker.worker_id.clone(),
                    model_name: worker.model_name.clone(),
                    fallback_chain: Vec::new(),
                    mode_override: None,
                },
            );
        }
    }
}

fn ordered_slots_locked(guard: &RegistryInner) -> Vec<SlotBinding> {
    SlotAlias::ALL
        .iter()
        .filter_map(|slot| guard.slots.get(slot).cloned())
        .collect()
}

fn build_routing_state_locked(guard: &RegistryInner) -> RoutingStateResponse {
    RoutingStateResponse {
        config: guard.routing_config.clone(),
        slots: ordered_slots_locked(guard),
        feed: guard.routing_feed.iter().cloned().collect(),
    }
}

fn build_profiles_state_locked(guard: &RegistryInner) -> ProfilesStateResponse {
    let active_profile_name = guard.active_profile_id.as_deref().and_then(|aid| {
        guard
            .profiles
            .iter()
            .find(|p| p.preset.id == aid)
            .map(|p| p.preset.name.clone())
    });
    let paused_profile_name = guard.paused_session.as_ref().map(|s| s.name.clone());
    let paused_has_checkpoint = guard.checkpoint_context_enabled
        && guard
            .paused_session
            .as_ref()
            .is_some_and(PausedSessionSnapshot::has_checkpoint);

    ProfilesStateResponse {
        checkpoint_context_enabled: guard.checkpoint_context_enabled,
        ui_mode: guard.ui_mode.clone(),
        enforce_active_model: guard.enforce_active_model,
        model_generation: guard.model_generation.clone(),
        active_profile_id: guard.active_profile_id.clone(),
        active_profile_name,
        is_paused: guard.is_paused,
        paused_profile_name,
        paused_has_checkpoint,
        pause_incomplete: guard.paused_session.as_ref().is_some_and(|s| s.unload_pending),
        profiles: guard.profiles.iter().map(StoredProfile::to_summary).collect(),
    }
}

fn build_persisted_state_locked(guard: &RegistryInner) -> PersistedProfilesState {
    PersistedProfilesState {
        checkpoint_context_enabled: guard.checkpoint_context_enabled,
        ui_mode: guard.ui_mode.clone(),
        enforce_active_model: guard.enforce_active_model,
        model_generation: guard.model_generation.clone(),
        active_profile_id: guard.active_profile_id.clone(),
        is_paused: guard.is_paused,
        paused_session: guard.paused_session.clone(),
        profiles: guard.profiles.clone(),
        parked_workers: guard.parked_workers.clone(),
    }
}

fn merge_json_object_field(
    extra: &mut BTreeMap<String, serde_json::Value>,
    parent_key: &str,
    field_key: &str,
    value: serde_json::Value,
    overwrite: bool,
) {
    match extra.get_mut(parent_key) {
        Some(serde_json::Value::Object(map)) => {
            if overwrite || !map.contains_key(field_key) {
                map.insert(field_key.to_string(), value);
            }
        }
        None => {
            let mut map = serde_json::Map::new();
            map.insert(field_key.to_string(), value);
            extra.insert(parent_key.to_string(), serde_json::Value::Object(map));
        }
        Some(_) => {}
    }
}

fn capture_live_preset_slots_locked(guard: &RegistryInner) -> Vec<PresetSlotSpec> {
    let mut specs = Vec::new();
    for info in guard.worker_infos.values() {
        if info.state != WorkerState::Healthy {
            continue;
        }
        let Some(target) = guard.workers.get(&info.worker_id) else {
            continue;
        };

        // Deterministically prefer the worker's declared slot (if still bound to it),
        // then the first non-default bound slot in canonical SlotAlias::ALL order,
        // then Default.
        let slot = info
            .slot
            .filter(|s| {
                guard
                    .slots
                    .get(s)
                    .is_some_and(|b| b.worker_id == info.worker_id)
            })
            .or_else(|| {
                SlotAlias::ALL
                    .iter()
                    .copied()
                    .find(|s| {
                        *s != SlotAlias::Default
                            && guard
                                .slots
                                .get(s)
                                .is_some_and(|b| b.worker_id == info.worker_id)
                    })
            })
            .or_else(|| {
                guard
                    .slots
                    .get(&SlotAlias::Default)
                    .filter(|b| b.worker_id == info.worker_id)
                    .map(|_| SlotAlias::Default)
            })
            .or(info.slot)
            .unwrap_or(SlotAlias::Default);

        let effective_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
        specs.push(PresetSlotSpec {
            slot,
            node_id: target.node_id.clone(),
            gpu_index: effective_gpus[0],
            gpu_indices: compact_gpu_indices_field(&effective_gpus),
            provider: info.provider,
            model_path: info.model_path.clone(),
            model_name: info.model_name.clone(),
            engram: info.engram.clone(),
            max_seq_len: info.max_seq_len,
            mtp: info.mtp_enabled,
            no_think: !info.thinking_enabled,
        });
    }

    // Fold any idle-sleeping secondary slots not already captured from live workers.
    for (slot, spec) in &guard.sleeping_slots {
        if specs.iter().any(|s| s.slot == *slot) {
            continue;
        }
        let req = &spec.deploy_req;
        let effective_gpus = effective_gpu_indices(req.gpu_index, &req.gpu_indices);
        specs.push(PresetSlotSpec {
            slot: *slot,
            node_id: spec.node_id.clone(),
            gpu_index: effective_gpus[0],
            gpu_indices: compact_gpu_indices_field(&effective_gpus),
            provider: req.provider,
            model_path: req.model_path.clone(),
            model_name: req.model_name.clone(),
            engram: req.engram.clone(),
            max_seq_len: req.max_seq_len,
            mtp: req.mtp,
            no_think: req.no_think,
        });
    }

    specs
}

/// Normalize an `http://` or `https://` worker `model_path` while preserving
/// arbitrary sub-paths (e.g. `http://127.0.0.1:10100/inference/v1/` ->
/// `http://127.0.0.1:10100/inference`), stripping only trailing slashes and an
/// optional trailing `/v1` path segment (`ORD-016`).
#[must_use]
pub(crate) fn normalize_worker_http_url(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    if raw.is_empty()
        || raw.chars().any(|c| c.is_whitespace() || c.is_control())
        || raw.contains("..")
        || raw.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
    {
        return None;
    }

    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return None;
    }

    let parsed = reqwest::Url::parse(raw).ok()?;
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.host_str().is_none()
    {
        return None;
    }

    let scheme_end = raw.find("://")?;
    let after_scheme = scheme_end + 3;
    match raw[after_scheme..].find('/') {
        None => Some(raw.to_string()),
        Some(rel_slash) => {
            let path_start = after_scheme + rel_slash;
            let authority = &raw[..path_start];
            let mut path = raw[path_start..].trim_end_matches('/');
            if path.eq_ignore_ascii_case("/v1") {
                path = "";
            } else if path.len() > 3 && path.as_bytes()[path.len() - 3..].eq_ignore_ascii_case(b"/v1")
            {
                path = path[..path.len() - 3].trim_end_matches('/');
            }
            if path.is_empty() {
                Some(authority.to_string())
            } else {
                Some(format!("{authority}{path}"))
            }
        }
    }
}

fn worker_base_url(worker: &WorkerInfo) -> String {
    if let Some(normalized) = normalize_worker_http_url(&worker.model_path) {
        return normalized;
    }
    if worker.host.contains(':') && !worker.host.starts_with('[') {
        format!("http://[{}]:{}", worker.host, worker.port)
    } else {
        format!("http://{}:{}", worker.host, worker.port)
    }
}

/// Validate an optional external HTTP cascade classifier URL (`ORD-023` + `ORD-031`).
///
/// Permits strictly `http://` URLs with a host and no whitespace, control
/// characters, or embedded credentials (`user:pass@`). Rejects `https://`
/// explicitly because Switchboard's zero-OpenSSL runtime compiles without TLS.
pub fn validate_cascade_classifier_url(raw: &str) -> Result<String, SwitchboardError> {
    if raw.chars().any(char::is_control) {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "cascade_classifier_url must not contain control characters".to_string(),
        });
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "cascade_classifier_url must not be empty".to_string(),
        });
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "cascade_classifier_url must not contain whitespace".to_string(),
        });
    }
    let parsed = reqwest::Url::parse(trimmed).map_err(|err| SwitchboardError::InvalidFlag {
        flag: "cascade_classifier_url".to_string(),
        reason: format!("invalid cascade_classifier_url `{trimmed}`: {err}"),
    })?;
    if parsed.scheme() == "https" {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "HTTPS cascade_classifier_url is not supported directly by Switchboard's zero-OpenSSL runtime; use an http:// endpoint (loopback, Tailscale, SSH tunnel, or local TLS proxy)".to_string(),
        });
    }
    if parsed.scheme() != "http" {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: format!(
                "unsupported cascade_classifier_url scheme `{}`; expected `http`",
                parsed.scheme()
            ),
        });
    }
    if parsed.host_str().is_none() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "cascade_classifier_url must include a host".to_string(),
        });
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "cascade_classifier_url".to_string(),
            reason: "cascade_classifier_url must not contain embedded credentials".to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// Build the single-pass `POST` JSON payload sent to an optional external
/// calibrated cascade classifier (`ORD-023` + `ORD-024`).
#[must_use]
pub(crate) fn build_external_cascade_payload(
    requested_model: &str,
    signals: &RequestSignals,
    threshold: ConfidenceThreshold,
    two_stop_enabled: bool,
    stop1_pct: u8,
    stop2_pct: u8,
) -> serde_json::Value {
    let clamped_stop1 = stop1_pct.clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
    let clamped_stop2 = stop2_pct.clamp(
        (clamped_stop1 + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
        MAX_CASCADE_STOP2_DEPTH_PCT,
    );
    serde_json::json!({
        "requested_model": requested_model,
        "has_tools": signals.has_tools,
        "tool_count": signals.tool_count,
        "has_json_schema": signals.has_json_schema,
        "has_json_object": signals.has_json_object,
        "max_schema_depth": signals.max_schema_depth,
        "estimated_tokens": signals.estimated_tokens,
        "turn_count": signals.turn_count,
        "prompt_preview": signals.prompt_preview,
        "threshold": threshold.as_f64(),
        "two_stop": {
            "enabled": two_stop_enabled,
            "stop1_depth_pct": clamped_stop1,
            "stop1_layer_range": [4, 12],
            "stop2_depth_pct": clamped_stop2,
            "stop2_layer_range": [12, 18],
            "max_depth_pct": MAX_CASCADE_STOP2_DEPTH_PCT,
            "early_exit_if_confident": true,
            "min_calibration_temp": 1.0
        }
    })
}

fn extract_external_cascade_raw_prob(val: &serde_json::Value) -> Option<f64> {
    for key in ["confidence", "p", "score"] {
        if let Some(raw) = val.get(key) {
            if let Some(num) = raw.as_f64() {
                if !num.is_finite() {
                    return None;
                }
                if (0.0..=1.0).contains(&num) {
                    return Some(num);
                }
                if (1.0..=100.0).contains(&num) {
                    return Some(num / 100.0);
                }
                return None;
            }
            if let Some(s) = raw.as_str() {
                return s
                    .parse::<ConfidenceThreshold>()
                    .ok()
                    .map(ConfidenceThreshold::as_f64);
            }
        }
    }
    if let Some(escalate) = val.get("escalate").and_then(serde_json::Value::as_bool) {
        return Some(if escalate { 0.40 } else { 0.92 });
    }
    None
}

/// Parse an external two-stop cascade classifier JSON response (`ORD-024`),
/// enforcing the `T_cal >= 1.0` calibration floor and `<= 67%` Stop 2 ceiling.
#[must_use]
pub(crate) fn parse_external_cascade_response(
    val: &serde_json::Value,
    threshold: ConfidenceThreshold,
    two_stop_enabled: bool,
    stop1_pct: u8,
    stop2_pct: u8,
) -> Option<(ConfidenceThreshold, ExternalCascadeMeta)> {
    let raw_p = extract_external_cascade_raw_prob(val)?;

    let mut temp_floor_clamped = false;
    let calibrated_p = match val
        .get("temperature_cal")
        .or_else(|| val.get("t_cal"))
        .and_then(serde_json::Value::as_f64)
    {
        Some(t_cal) if t_cal.is_finite() && t_cal > 0.0 && t_cal < 1.0 => {
            temp_floor_clamped = true;
            let t = t_cal.max(0.05);
            let p_clamped = raw_p.clamp(0.001, 0.999);
            let logit = (p_clamped / (1.0 - p_clamped)).ln() * t;
            1.0 / (1.0 + (-logit).exp())
        }
        _ => raw_p,
    };

    let confidence = ConfidenceThreshold::from_milli_clamped((calibrated_p * 1000.0).round() as u16);

    let parsed_stop = val
        .get("stop_reached")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| match v {
            1 => Some(1u8),
            2 => Some(2u8),
            _ => None,
        });
    let parsed_depth = val
        .get("tap_depth_pct")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| {
            if (1..=100).contains(&v) {
                Some(v as u8)
            } else {
                None
            }
        });
    let tap_layer = val
        .get("tap_layer")
        .or_else(|| val.get("layer"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| {
            if (1..=512).contains(&v) {
                Some(v as u16)
            } else {
                None
            }
        });
    let coding_engram_recommended = val
        .get("coding_engram_recommended")
        .or_else(|| val.get("coding_engram"))
        .and_then(serde_json::Value::as_bool);

    let clamped_stop1 = stop1_pct.clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
    let clamped_stop2 = stop2_pct.clamp(
        (clamped_stop1 + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
        MAX_CASCADE_STOP2_DEPTH_PCT,
    );

    let (stop_reached, tap_depth_pct) = if two_stop_enabled {
        let stop = parsed_stop.unwrap_or(if confidence >= threshold { 1 } else { 2 });
        let depth = parsed_depth
            .map(|d| d.min(MAX_CASCADE_STOP2_DEPTH_PCT))
            .unwrap_or(if stop == 1 {
                clamped_stop1
            } else {
                clamped_stop2
            });
        (Some(stop), Some(depth))
    } else {
        (parsed_stop, parsed_depth)
    };

    Some((
        confidence,
        ExternalCascadeMeta {
            stop_reached,
            tap_depth_pct,
            tap_layer,
            coding_engram_recommended,
            temp_floor_clamped,
        },
    ))
}

pub fn gateway_error_response(err: SwitchboardError) -> Response {
    let status = match &err {
        SwitchboardError::GraceQueueTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
        SwitchboardError::PreflightRejected(_) => StatusCode::UNPROCESSABLE_ENTITY,
        other => other.status_code(),
    };
    (status, Json(err.to_api_error())).into_response()
}

/// Helper to build a typed JSON error response for an arbitrary HTTP status.
pub fn json_error_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (status, Json(ApiErrorResponse::new(code, code, message))).into_response()
}

/// Current Unix epoch time in milliseconds.
#[must_use]
pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Current Unix epoch time in seconds.
#[must_use]
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod ord031_tests {
    use super::*;
    use switchboard_core::invram_flags::EngramSelection;

    #[test]
    fn ord031_validate_cascade_classifier_url_enforces_http_only_zero_openssl() {
        assert_eq!(
            validate_cascade_classifier_url("  http://127.0.0.1:9090/score  ").expect("http ok"),
            "http://127.0.0.1:9090/score"
        );

        for https_url in [
            "https://127.0.0.1:9090/score",
            "HTTPS://classifier.internal:8443/v1/score",
        ] {
            let err =
                validate_cascade_classifier_url(https_url).expect_err("https must be rejected");
            match err {
                SwitchboardError::InvalidFlag { flag, reason } => {
                    assert_eq!(flag, "cascade_classifier_url");
                    assert!(
                        reason.contains("zero-OpenSSL") && reason.contains("http://"),
                        "unexpected https rejection reason: {reason}"
                    );
                }
                other => panic!("expected InvalidFlag, got {other:?}"),
            }
        }

        for bad_scheme in ["ftp://127.0.0.1/score", "ws://127.0.0.1:9090/score"] {
            let err = validate_cascade_classifier_url(bad_scheme)
                .expect_err("non-http scheme must be rejected");
            match err {
                SwitchboardError::InvalidFlag { flag, reason } => {
                    assert_eq!(flag, "cascade_classifier_url");
                    assert!(
                        reason.contains("expected `http`") && !reason.contains("or `https`"),
                        "unexpected scheme rejection reason: {reason}"
                    );
                }
                other => panic!("expected InvalidFlag, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn ord031_unreachable_or_malformed_external_classifier_records_fallback_provenance() {
        use axum::routing::post;
        use axum::Router;
        use tokio::net::TcpListener;

        let bad_cls = Router::new()
            .route(
                "/err500",
                post(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
            )
            .route("/badjson", post(|| async { (StatusCode::OK, "not-json") }))
            .route(
                "/missingfields",
                post(|| async { (StatusCode::OK, r#"{"hello":"world"}"#) }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, bad_cls).await;
        });

        let dead_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind dead");
        let dead_port = dead_listener.local_addr().expect("addr").port();
        drop(dead_listener);

        let state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            local_agent_url: "http://127.0.0.1:9".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });
        let w = WorkerInfo {
            worker_id: "w-fast".to_string(),
            provider: ProviderKind::InvramNative,
            model_name: "fast-demo".to_string(),
            model_path: "/models/fast.g8d".to_string(),
            slot: Some(SlotAlias::Default),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 18100,
            pid: None,
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len: 32_768,
            mtp_enabled: true,
            thinking_enabled: true,
            capabilities: ProviderCapabilities {
                supports_vision: false,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: true,
                max_seq_len: 32_768,
            },
            vram_weights_mib: 4096.0,
            vram_kv_mib: 32.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: None,
            ttft_ms: None,
            started_at_ms: 0,
            last_error: None,
        };
        state.register_worker("local", &w, true);
        state.rebind_worker_slots("local", &w, &[SlotAlias::Default, SlotAlias::Fast]);

        let sig = RequestSignals {
            estimated_tokens: 16,
            prompt_preview: "Say hello".to_string(),
            turn_count: 1,
            ..RequestSignals::default()
        };

        for bad_url in [
            format!("http://127.0.0.1:{dead_port}/unreachable"),
            format!("http://127.0.0.1:{port}/err500"),
            format!("http://127.0.0.1:{port}/badjson"),
            format!("http://127.0.0.1:{port}/missingfields"),
        ] {
            state
                .update_routing(
                    Some(SmartRoutingConfig {
                        enable_calibrated_cascade: true,
                        cascade_max_latency_ms: 50,
                        cascade_classifier_url: Some(bad_url.clone()),
                        ..SmartRoutingConfig::default()
                    }),
                    None,
                )
                .expect("valid http url");

            let resolved = state
                .resolve_target_with_signals("smart", "/v1/chat/completions", None, &sig)
                .await
                .expect("must fail open cleanly");
            assert_eq!(resolved.target.worker_id, "w-fast");
            assert!(
                resolved
                    .decision
                    .reason
                    .contains("built-in heuristic fallback (external classifier unavailable)"),
                "expected explicit fallback provenance for {bad_url}, got: {}",
                resolved.decision.reason
            );
            let feed_last = state
                .routing_state()
                .feed
                .into_iter()
                .last()
                .expect("feed entry");
            assert!(
                feed_last
                    .decision
                    .reason
                    .contains("built-in heuristic fallback (external classifier unavailable)")
            );
        }

        srv.abort();
    }

    fn sample_healthy_worker(worker_id: &str, model_name: &str, port: u16) -> WorkerInfo {
        let max_seq_len = 4096;
        WorkerInfo {
            worker_id: worker_id.to_string(),
            provider: ProviderKind::InvramNative,
            model_name: model_name.to_string(),
            model_path: format!("/models/{model_name}.g8d"),
            slot: Some(SlotAlias::Default),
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
                supports_vision: false,
                supports_tools: true,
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

    #[tokio::test]
    async fn fresh_load_after_pause_clears_global_paused_status() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sw-gw-ord033-{}",
            Uuid::new_v4().simple()
        ));
        let profiles_path = tmp_dir.join("profiles_state.json");
        let cfg = GatewayServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            local_agent_url: "http://127.0.0.1:1".into(),
            local_agent_token: None,
            grace_queue_timeout_secs: 1,
            ui_html: "",
        };

        let state = GatewayState::new_with_profiles_path(cfg.clone(), Some(profiles_path.clone()));
        let first = sample_healthy_worker("worker-a", "Model-A", 18100);
        state.register_worker("local", &first, true);
        let (_, _, _, ids) = state.prepare_pause_snapshot(Some("Prior setup".into()), None);
        assert_eq!(ids, vec![first.worker_id.clone()]);
        let failed = state.finish_pause_attempt(false);
        assert!(!failed.is_paused && failed.pause_incomplete);
        let (name, _, _, retry_ids) = state.prepare_pause_snapshot(Some("Retry".into()), None);
        assert_eq!(name, "Prior setup");
        assert_eq!(retry_ids, ids);
        state.remove_worker(&first.worker_id);
        state.finalize_pause_state();
        assert!(state.has_no_workers());
        assert!(state.profiles_state().is_paused);
        assert_eq!(
            state.profiles_state().paused_profile_name.as_deref(),
            Some("Prior setup")
        );
        assert!(state.paused_session_snapshot().is_some());

        // The local agent is unreachable. A failed resume must remain retryable,
        // including after a gateway restart, without claiming a restored session.
        let result = crate::presets::resume_profile_inner(&state).await;
        assert!(matches!(result, Err(SwitchboardError::Upstream(_))));
        assert!(state.profiles_state().is_paused);
        let retry = GatewayState::new_with_profiles_path(cfg.clone(), Some(profiles_path.clone()));
        assert_eq!(retry.paused_session_snapshot().unwrap().slots.len(), 1);

        // Ad-hoc fresh load clears global `is_paused` while retaining `paused_session`
        // (`paused_profile_name == Some("Prior setup")`), AND persists across reload!
        let second = sample_healthy_worker("worker-b", "Model-B", 18101);
        state.register_worker("local", &second, true);
        assert!(!state.has_no_workers());
        assert!(
            !state.profiles_state().is_paused,
            "a healthy worker is live but the gateway still reports a global pause"
        );
        assert_eq!(
            state.profiles_state().paused_profile_name.as_deref(),
            Some("Prior setup"),
            "saved prior setup name must remain available for explicit restore"
        );
        assert!(
            state.paused_session_snapshot().is_some(),
            "paused_session_snapshot must remain accessible for POST /api/profiles/resume"
        );

        let reloaded = GatewayState::new_with_profiles_path(cfg, Some(profiles_path));
        assert!(
            !reloaded.profiles_state().is_paused,
            "reloaded profiles_state.json must preserve is_paused == false after fresh load"
        );
        assert_eq!(
            reloaded.profiles_state().paused_profile_name.as_deref(),
            Some("Prior setup"),
            "reloaded profiles_state.json must preserve paused_profile_name"
        );
        let snap = reloaded
            .paused_session_snapshot()
            .expect("reloaded paused_session_snapshot");
        let _ = reloaded.finalize_resume_state(&snap);
        assert!(!reloaded.profiles_state().is_paused);
        assert_eq!(reloaded.profiles_state().paused_profile_name, None);
        assert!(reloaded.paused_session_snapshot().is_none());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn client_activity_excludes_builtin_chat_and_classifies_safe_external_hints() {
        use axum::http::{HeaderMap, HeaderValue};

        let state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            local_agent_url: "http://127.0.0.1:1".into(),
            local_agent_token: None,
            grace_queue_timeout_secs: 1,
            ui_html: "",
        });

        let mut internal_headers = HeaderMap::new();
        internal_headers.insert(
            "x-switchboard-internal",
            HeaderValue::from_static("builtin-chat"),
        );
        internal_headers.insert("user-agent", HeaderValue::from_static("Cursor/9.9"));
        state.record_client_request_outcome(
            "/v1/chat/completions",
            "openai",
            &internal_headers,
            200,
            true,
            false,
        );

        let act0 = state.client_activity();
        assert_eq!(act0.builtin_chat_requests, 1);
        assert_eq!(act0.total_external_requests, 0);
        assert_eq!(act0.latest_seq, 0);
        assert!(act0.events.is_empty());

        // 1. Authorization: Bearer switchboard-cursor + generic UA -> cursor, 404 no_worker_available
        let mut cursor_headers = HeaderMap::new();
        cursor_headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer switchboard-cursor"),
        );
        cursor_headers.insert(
            "user-agent",
            HeaderValue::from_static("Mozilla/5.0 secret-token-must-not-leak"),
        );
        state.record_client_request_outcome(
            "/v1/chat/completions",
            "openai",
            &cursor_headers,
            404,
            true,
            true,
        );

        // 2. x-api-key: switchboard-claude -> claude-code, 200 chat completion
        let mut claude_headers = HeaderMap::new();
        claude_headers.insert(
            "x-api-key",
            HeaderValue::from_static("switchboard-claude"),
        );
        claude_headers.insert("user-agent", HeaderValue::from_static("axios/1.7.0"));
        state.record_client_request_outcome(
            "/v1/messages",
            "anthropic",
            &claude_headers,
            200,
            true,
            false,
        );

        // 3. X-Title: Open WebUI with generic Bearer switchboard (must fall through token check to X-Title)
        let mut owui_headers = HeaderMap::new();
        owui_headers.insert("authorization", HeaderValue::from_static("Bearer switchboard"));
        owui_headers.insert("x-title", HeaderValue::from_static("Open WebUI"));
        state.record_client_request_outcome(
            "/v1/models",
            "openai",
            &owui_headers,
            200,
            false,
            true,
        );

        // 4. Generic Bearer switchboard / invram-local + User-Agent: Local QA -> None
        let mut anon_headers = HeaderMap::new();
        anon_headers.insert("authorization", HeaderValue::from_static("Bearer switchboard"));
        anon_headers.insert("x-api-key", HeaderValue::from_static("invram-local"));
        anon_headers.insert("user-agent", HeaderValue::from_static("Local QA"));
        state.record_client_request_outcome(
            "/v1/chat/completions",
            "openai",
            &anon_headers,
            200,
            true,
            false,
        );

        let act = state.client_activity();
        assert_eq!(act.builtin_chat_requests, 1);
        assert_eq!(act.total_external_requests, 4);
        assert_eq!(act.latest_seq, 4);
        assert_eq!(act.events.len(), 4);

        assert_eq!(act.events[0].seq, 1);
        assert_eq!(act.events[0].protocol, "openai");
        assert_eq!(act.events[0].client_hint.as_deref(), Some("cursor"));
        assert_eq!(act.events[0].http_status, 404);
        assert!(act.events[0].is_chat_completion);
        assert!(act.events[0].no_worker_available);

        assert_eq!(act.events[1].seq, 2);
        assert_eq!(act.events[1].protocol, "anthropic");
        assert_eq!(act.events[1].client_hint.as_deref(), Some("claude-code"));
        assert_eq!(act.events[1].http_status, 200);
        assert!(act.events[1].is_chat_completion);
        assert!(!act.events[1].no_worker_available);

        assert_eq!(act.events[2].seq, 3);
        assert_eq!(act.events[2].endpoint, "/v1/models");
        assert_eq!(act.events[2].client_hint.as_deref(), Some("open-webui"));
        assert_eq!(act.events[2].http_status, 200);
        assert!(!act.events[2].is_chat_completion);
        assert!(act.events[2].no_worker_available);

        assert_eq!(act.events[3].seq, 4);
        assert_eq!(act.events[3].client_hint, None);
        assert_eq!(act.events[3].http_status, 200);
        assert!(act.events[3].is_chat_completion);
        assert!(!act.events[3].no_worker_available);

        // Zero raw key/header leakage in serialized activity payload.
        let serialized = serde_json::to_string(&act).expect("serialize client_activity");
        assert!(!serialized.contains("secret-token-must-not-leak"));
        assert!(!serialized.contains("switchboard-cursor"));
        assert!(!serialized.contains("switchboard-claude"));
        assert!(!serialized.contains("invram-local"));
        assert!(!serialized.contains("Local QA"));
        assert!(!serialized.contains("Open WebUI"));

        // Serde backwards-compatibility for pre-ORD-034 JSON payloads.
        let legacy: ExternalClientActivityEvent = serde_json::from_str(
            r#"{"seq":1,"timestamp_ms":100,"endpoint":"/v1/models","protocol":"openai","client_hint":null}"#,
        )
        .expect("deserialize legacy event");
        assert_eq!(legacy.http_status, 0);
        assert!(!legacy.is_chat_completion);
        assert!(!legacy.no_worker_available);

        // Ring buffer is strictly bounded to CLIENT_ACTIVITY_CAPACITY (64).
        for _ in 0..70 {
            state.record_client_request_headers("/v1/models", "openai", &HeaderMap::new());
        }
        let act_bounded = state.client_activity();
        assert_eq!(act_bounded.total_external_requests, 74);
        assert_eq!(act_bounded.latest_seq, 74);
        assert_eq!(act_bounded.events.len(), CLIENT_ACTIVITY_CAPACITY);
        assert_eq!(act_bounded.events.last().map(|e| e.seq), Some(74));
    }
}
