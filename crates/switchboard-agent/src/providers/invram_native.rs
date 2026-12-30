//! First-class managed `invram-run v0.3.0+` inference provider (`REQ-13`, `REQ-14`).
//!
//! Responsibilities:
//! - Strict canonical `PathGuard` containment on model, Engram, and cubin paths
//! - Stacked VRAM preflight accounting (`engram_gpu_vram_mib: 0`)
//! - Managed loopback port allocation strictly inside `127.0.0.1:18100..=18199`
//! - Exact `InvramRunConfig::to_serve_args()` CLI flag emission (+ optional
//!   operator `SWITCHBOARD_INVRAM_MAX_LAYERS=<N>` scaling override)
//! - OS-native zero-orphan child supervision and stderr boot-phase streaming
//! - Live `Switch Engram` (drain -> `/v1/admin/engram` probe -> clean respawn
//!   preserving `worker_id` & `slot`)
//! - Surgical single-worker `Unload` measuring `released_vram_mib` without
//!   disturbing sibling packed workers on the same GPU

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures_util::future::join_all;
use parking_lot::{Mutex, RwLock};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, normalize_gpu_indices, DeployBootEvent,
    DeployRequest, DiscoveredModel, GpuTelemetry, PreflightLevel, ProbeRequest, ProbeResponse,
    SwitchEngramRequest, UnloadResponse, VramPreflightRequest, VramPreflightResponse, WorkerInfo,
    WorkerState,
};
use switchboard_core::constants::{DEFAULT_MTP_K, DEFAULT_MTP_VOCAB_LIMIT, MAX_SEQ_LEN_AUTO};
use switchboard_core::invram_flags::{EngramSelection, InvramHealthStats, InvramRunConfig};
use switchboard_core::provider::{ModelProvider, ProviderCapabilities, ProviderKind};
use switchboard_core::SwitchboardError;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc::UnboundedSender;
use uuid::Uuid;

use crate::inventory::{
    estimate_kv_cache_mib, estimate_model_weights_mib, read_max_layers_override, scan_inventory,
};
use crate::platform::{self, SupervisedChild};
use crate::port_pool::{ManagedPortPool, PortLease};
use crate::security::{resolve_invram_binary, AgentPathGuards};

const WORKER_STATUS_POLL_TIMEOUT: Duration = Duration::from_millis(400);
const WORKER_HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const WORKER_COMPLETION_PROBE_TIMEOUT: Duration = Duration::from_secs(30);
const WORKER_ADMIN_ENGRAM_TIMEOUT: Duration = Duration::from_secs(2);
const WORKER_UNLOAD_GRACE: Duration = Duration::from_secs(3);
const DEFAULT_BOOT_TIMEOUT_SECS: u64 = 180;
const MAX_BOOT_TIMEOUT_SECS: u64 = 3600;
const MAX_DRAIN_TIMEOUT_SECS: u64 = 300;
const STDERR_TAIL_LIMIT: usize = 32;
const MULTI_GPU_HELP_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MULTI_GPU_HELP_MAX_BYTES: u64 = 256 * 1024;
const MAX_SHARDED_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_COMPAT_G8D1_HEADER_BYTES: u64 = 33_554_432;
const SHARDED_MANIFEST_FILENAMES: &[&str] = &[
    "deepseek_v4_manifest.json",
    "sharded_manifest.json",
    "index.json",
];

type GpuTelemetryFn = Arc<dyn Fn() -> Vec<GpuTelemetry> + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MultiGpuProbeCacheEntry {
    canonical_path: PathBuf,
    file_len: u64,
    modified_time: Option<SystemTime>,
    supported: bool,
}

#[cfg(test)]
pub(crate) type SpawnOverrideFn =
    Arc<dyn Fn(&Path, &[String]) -> Result<SupervisedChild, SwitchboardError> + Send + Sync>;

/// Request payload for live `.g8d` worker reconfiguration (`POST /agent/reconfigure`, `ORD-015`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconfigureWorkerRequest {
    pub worker_id: String,
    #[serde(default)]
    pub engram: Option<EngramSelection>,
    #[serde(
        default,
        deserialize_with = "switchboard_core::invram_flags::deserialize_opt_max_seq_len_or_auto"
    )]
    pub max_seq_len: Option<u32>,
    #[serde(default)]
    pub mtp: Option<bool>,
    #[serde(default)]
    pub no_think: Option<bool>,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,
}

/// Deployment error distinguishing HTTP `422` Red VRAM preflight rejections
/// (which carry structured `conflicting_worker_ids`) from standard errors.
#[derive(Debug)]
pub enum DeployError {
    PreflightRed(Box<VramPreflightResponse>),
    Other(SwitchboardError),
}

impl From<SwitchboardError> for DeployError {
    fn from(err: SwitchboardError) -> Self {
        Self::Other(err)
    }
}

/// Validated, preflight-checked deployment plan ready to spawn a supervised worker.
#[derive(Debug, Clone)]
pub struct PreparedDeploy {
    pub worker_id: String,
    pub binary_path: PathBuf,
    pub canonical_model_path: PathBuf,
    pub canonical_engram: EngramSelection,
    pub canonical_cubin_dir: Option<PathBuf>,
    pub request: DeployRequest,
    pub preflight: VramPreflightResponse,
    pub max_layers_override: Option<u32>,
}

struct ManagedWorker {
    info: RwLock<WorkerInfo>,
    launch_config: RwLock<InvramRunConfig>,
    port_lease: Mutex<Option<PortLease>>,
    child: tokio::sync::Mutex<Option<SupervisedChild>>,
    stderr_tail: Arc<Mutex<Vec<String>>>,
}

struct ChildKillOnDrop<'a> {
    workers: Option<&'a RwLock<HashMap<String, Arc<ManagedWorker>>>>,
    worker_id: String,
    managed: Arc<ManagedWorker>,
    armed: bool,
}

impl Drop for ChildKillOnDrop<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(workers) = self.workers {
            workers.write().remove(&self.worker_id);
        } else {
            let mut info = self.managed.info.write();
            if info.state != WorkerState::Unloading {
                info.state = WorkerState::Failed;
            }
        }
        if let Ok(mut child_guard) = self.managed.child.try_lock() {
            // Dropping `SupervisedChild` triggers synchronous OS-native kill.
            let _ = child_guard.take();
        }
    }
}

/// First-class managed `invram-run v0.3.0+` provider owned by the Node Agent.
pub struct InvramNativeProvider {
    guards: AgentPathGuards,
    configured_bin: RwLock<Option<PathBuf>>,
    port_pool: Arc<ManagedPortPool>,
    http_client: Client,
    workers: RwLock<HashMap<String, Arc<ManagedWorker>>>,
    gpu_telemetry: GpuTelemetryFn,
    multi_gpu_probe_cache: Mutex<Option<MultiGpuProbeCacheEntry>>,
    #[cfg(test)]
    spawn_override: Option<SpawnOverrideFn>,
}

impl InvramNativeProvider {
    /// Construct a production `InvramNativeProvider` backed by live 3-OS GPU telemetry.
    pub fn new(
        guards: AgentPathGuards,
        configured_bin: Option<PathBuf>,
    ) -> Result<Self, SwitchboardError> {
        Self::with_gpu_telemetry(
            guards,
            configured_bin,
            Arc::new(platform::collect_gpu_telemetry),
        )
    }

    /// Construct an `InvramNativeProvider` with a custom GPU telemetry provider (useful in tests).
    pub fn with_gpu_telemetry(
        guards: AgentPathGuards,
        configured_bin: Option<PathBuf>,
        gpu_telemetry: GpuTelemetryFn,
    ) -> Result<Self, SwitchboardError> {
        // `invram-run v0.3.0` responds with `Connection: close`; disabling idle
        // connection pooling prevents stale-socket retry errors.
        let http_client = Client::builder()
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|err| {
                SwitchboardError::Internal(format!("failed to build HTTP client: {err}"))
            })?;

        Ok(Self {
            guards,
            configured_bin: RwLock::new(configured_bin),
            port_pool: Arc::new(ManagedPortPool::new()),
            http_client,
            workers: RwLock::new(HashMap::new()),
            gpu_telemetry,
            multi_gpu_probe_cache: Mutex::new(None),
            #[cfg(test)]
            spawn_override: None,
        })
    }

    /// Construct an `InvramNativeProvider` with both custom GPU telemetry and a
    /// mock child spawner (test-only).
    #[cfg(test)]
    pub(crate) fn with_test_hooks(
        guards: AgentPathGuards,
        configured_bin: Option<PathBuf>,
        gpu_telemetry: GpuTelemetryFn,
        spawn_override: SpawnOverrideFn,
    ) -> Result<Self, SwitchboardError> {
        let mut provider = Self::with_gpu_telemetry(guards, configured_bin, gpu_telemetry)?;
        provider.spawn_override = Some(spawn_override);
        Ok(provider)
    }

    fn spawn_worker_process(
        &self,
        binary_path: &Path,
        args: &[String],
    ) -> Result<SupervisedChild, SwitchboardError> {
        #[cfg(test)]
        if let Some(ref hook) = self.spawn_override {
            return hook(binary_path, args);
        }
        platform::spawn_supervised(binary_path, args)
    }

    /// Access the path guards used by this provider.
    #[must_use]
    pub fn guards(&self) -> &AgentPathGuards {
        &self.guards
    }

    /// Configured explicit `invram-run` path, if any.
    #[must_use]
    pub fn configured_bin(&self) -> Option<PathBuf> {
        self.configured_bin.read().clone()
    }

    /// Hot-update the configured `invram-run` path at runtime (`POST /agent/runtime`).
    pub fn set_configured_bin(&self, bin: Option<PathBuf>) {
        *self.configured_bin.write() = bin;
        *self.multi_gpu_probe_cache.lock() = None;
    }

    /// Probe whether the resolved `invram-run` binary supports multi-GPU `--devices`
    /// (`invram-run v0.3.3+`).
    ///
    /// Runs `<invram-run> --help` with a strict 2-second timeout and caches the
    /// result keyed by `(canonical_path, file_len, modified_time)`.
    #[must_use]
    pub fn supports_multi_gpu_devices(&self) -> bool {
        let configured = self.configured_bin();
        let Ok(bin_path) = resolve_invram_binary(configured.as_deref()) else {
            return false;
        };
        let canonical_path = std::fs::canonicalize(&bin_path).unwrap_or(bin_path);
        let Ok(meta) = std::fs::metadata(&canonical_path) else {
            return false;
        };
        let file_len = meta.len();
        let modified_time = meta.modified().ok();

        {
            let guard = self.multi_gpu_probe_cache.lock();
            if let Some(entry) = guard.as_ref() {
                if entry.canonical_path == canonical_path
                    && entry.file_len == file_len
                    && entry.modified_time == modified_time
                {
                    return entry.supported;
                }
            }
        }

        let supported = probe_invram_help_supports_devices(&canonical_path);
        *self.multi_gpu_probe_cache.lock() = Some(MultiGpuProbeCacheEntry {
            canonical_path,
            file_len,
            modified_time,
            supported,
        });
        supported
    }

    /// Collect live GPU telemetry via the configured OS backend.
    #[must_use]
    pub fn collect_gpus(&self) -> Vec<GpuTelemetry> {
        (self.gpu_telemetry)()
    }

    /// Current number of tracked active workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.read().len()
    }

    /// Access the shared managed loopback port pool (`18100..=18199`).
    #[must_use]
    pub fn port_pool(&self) -> Arc<ManagedPortPool> {
        Arc::clone(&self.port_pool)
    }

    /// Resolve the local HTTP base URL for a tracked `invram-run` worker, if present.
    #[must_use]
    pub fn worker_base_url(&self, worker_id: &str) -> Option<String> {
        let workers = self.workers.read();
        let managed = workers.get(worker_id)?;
        let info = managed.info.read();
        Some(format!("http://{}:{}", info.host, info.port))
    }

    /// Evaluate stacked VRAM preflight for `req` after strict `PathGuard` validation.
    pub fn preflight(
        &self,
        req: &VramPreflightRequest,
    ) -> Result<VramPreflightResponse, SwitchboardError> {
        let gpu_indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
        let canonical_model = self.guards.resolve_model(Path::new(&req.model_path))?;
        let _canonical_engram = self.guards.resolve_engram(&req.engram)?;
        let max_layers = read_max_layers_override();
        self.evaluate_preflight_for_canonical(
            &gpu_indices,
            &canonical_model,
            req.max_seq_len,
            max_layers,
        )
    }

    /// Validate paths, multi-model policy, CLI flags, binary resolution, and VRAM
    /// preflight synchronously before spawning or opening an SSE boot stream.
    pub fn prepare_deploy(&self, mut req: DeployRequest) -> Result<PreparedDeploy, DeployError> {
        if req.provider != ProviderKind::InvramNative {
            return Err(DeployError::Other(SwitchboardError::NotImplemented(
                format!(
                    "provider `{}` is scheduled for Phase 2",
                    req.provider.as_str()
                ),
            )));
        }

        let gpu_indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
        req.gpu_index = gpu_indices[0];
        req.gpu_indices = compact_gpu_indices_field(&gpu_indices);

        let canonical_model = self.guards.resolve_model(Path::new(&req.model_path))?;
        let canonical_engram = self.guards.resolve_engram(&req.engram)?;
        let canonical_cubin_dir = self.guards.resolve_cubin_dir(req.cubin_dir.as_deref())?;

        if gpu_indices.len() > 1 && !self.supports_multi_gpu_devices() {
            return Err(DeployError::Other(SwitchboardError::InvalidFlag {
                flag: "gpu_indices".to_string(),
                reason: "Installed invram-run currently loads .g8d packs on a single GPU (--device N); single-workstation multi-GPU .g8d pooling (--devices 0,1) arrives in invram-run v0.3.3+, or use GGUF / Ollama / vLLM to pool across multiple GPUs today.".to_string(),
            }));
        }

        if !req.allow_multi_model {
            let workers = self.workers.read();
            for existing in workers.values() {
                let info = existing.info.read();
                if matches!(info.state, WorkerState::Failed | WorkerState::Unloading) {
                    continue;
                }
                let existing_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                if let Some(&overlap) = gpu_indices.iter().find(|idx| existing_gpus.contains(idx)) {
                    return Err(DeployError::Other(SwitchboardError::Conflict(format!(
                        "GPU {overlap} is already occupied by worker `{}` (set allow_multi_model=true to co-pack)",
                        info.worker_id
                    ))));
                }
                if req.slot.is_some() && info.slot == req.slot {
                    return Err(DeployError::Other(SwitchboardError::Conflict(format!(
                        "slot `{}` is already bound to worker `{}`",
                        req.slot.map(|s| s.as_str()).unwrap_or(""),
                        info.worker_id
                    ))));
                }
            }
        }

        let max_layers = read_max_layers_override();
        let mut preflight = self.evaluate_preflight_for_canonical(
            &gpu_indices,
            &canonical_model,
            req.max_seq_len,
            max_layers,
        )?;
        if !crate::inventory::is_g8d_model_path(&canonical_model) && !canonical_model.is_dir() {
            if let Err(compat_msg) = check_invram_runner_pack_compatibility(&canonical_model) {
                preflight.level = PreflightLevel::Red;
                preflight.message = compat_msg;
            }
        }
        if preflight.level == PreflightLevel::Red {
            return Err(DeployError::PreflightRed(Box::new(preflight)));
        }

        // Validate flag contract early using a placeholder managed port so bad
        // flags (e.g. out-of-range max_seq_len or bad model_name) fail with 400
        // before spawning anything.
        let dry_run_cfg = build_invram_run_config(
            &canonical_model,
            &canonical_engram,
            canonical_cubin_dir.as_deref(),
            &req,
            switchboard_core::constants::MANAGED_WORKER_PORT_MIN,
        );
        dry_run_cfg.validate()?;

        let configured = self.configured_bin();
        let binary_path = resolve_invram_binary(configured.as_deref())?;
        let worker_id = format!("w-{}", Uuid::new_v4().simple());

        Ok(PreparedDeploy {
            worker_id,
            binary_path,
            canonical_model_path: canonical_model,
            canonical_engram,
            canonical_cubin_dir,
            request: req,
            preflight,
            max_layers_override: max_layers,
        })
    }

    /// Execute a [`PreparedDeploy`], emitting [`DeployBootEvent`] frames to `events`
    /// if provided, and waiting until the worker reports `/health` `ok`.
    pub async fn execute_prepared_deploy(
        &self,
        prepared: PreparedDeploy,
        events: Option<UnboundedSender<DeployBootEvent>>,
    ) -> Result<WorkerInfo, SwitchboardError> {
        let emit = |ev: DeployBootEvent| {
            if let Some(tx) = &events {
                let _ = tx.send(ev);
            }
        };

        emit(DeployBootEvent::PreflightOk {
            gpu_index: prepared.preflight.gpu_index,
            free_vram_mib: prepared.preflight.gpu_total_mib
                .saturating_sub(prepared.preflight.currently_used_mib),
            estimated_total_mib: prepared.preflight.projected_total_mib,
            engram_gpu_vram_mib: 0,
        });

        let port_lease = match PortLease::allocate_lease(&self.port_pool) {
            Ok(l) => l,
            Err(err) => {
                emit(DeployBootEvent::Failed {
                    worker_id: Some(prepared.worker_id.clone()),
                    error: err.to_string(),
                });
                return Err(err);
            }
        };
        let port = port_lease.port();

        let run_cfg = build_invram_run_config(
            &prepared.canonical_model_path,
            &prepared.canonical_engram,
            prepared.canonical_cubin_dir.as_deref(),
            &prepared.request,
            port,
        );
        let args = match build_serve_argv(&run_cfg, prepared.max_layers_override) {
            Ok(a) => a,
            Err(err) => {
                emit(DeployBootEvent::Failed {
                    worker_id: Some(prepared.worker_id.clone()),
                    error: err.to_string(),
                });
                return Err(err);
            }
        };

        let mut child = match self.spawn_worker_process(&prepared.binary_path, &args) {
            Ok(c) => c,
            Err(err) => {
                emit(DeployBootEvent::Failed {
                    worker_id: Some(prepared.worker_id.clone()),
                    error: err.to_string(),
                });
                return Err(err);
            }
        };

        let pid = child.pid();
        let stderr = child.take_stderr();
        let stderr_tail = Arc::new(Mutex::new(Vec::new()));

        let model_lower = prepared.request.model_name.to_ascii_lowercase();
        let supports_vision = model_lower.contains("vision")
            || model_lower.contains("-vl")
            || model_lower.contains("_vl");

        let normalized_gpus =
            effective_gpu_indices(prepared.request.gpu_index, &prepared.request.gpu_indices);

        let initial_info = WorkerInfo {
            worker_id: prepared.worker_id.clone(),
            provider: ProviderKind::InvramNative,
            model_name: prepared.request.model_name.clone(),
            model_path: prepared.canonical_model_path.display().to_string(),
            slot: prepared.request.slot,
            gpu_index: normalized_gpus[0],
            gpu_indices: compact_gpu_indices_field(&normalized_gpus),
            host: "127.0.0.1".to_string(),
            port,
            pid,
            state: WorkerState::Booting,
            engram: prepared.canonical_engram.clone(),
            engram_gpu_vram_mib: 0,
            max_seq_len: prepared.request.max_seq_len,
            mtp_enabled: prepared.request.mtp,
            thinking_enabled: !prepared.request.no_think,
            capabilities: ProviderCapabilities {
                supports_vision,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: prepared.request.mtp,
                max_seq_len: prepared.request.max_seq_len,
            },
            vram_weights_mib: prepared.preflight.estimated_weights_mib as f64,
            vram_kv_mib: prepared.preflight.estimated_kv_mib as f64,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: None,
            ttft_ms: None,
            started_at_ms: unix_time_ms(),
            last_error: None,
        };

        let managed = Arc::new(ManagedWorker {
            info: RwLock::new(initial_info),
            launch_config: RwLock::new(run_cfg),
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(Some(child)),
            stderr_tail: Arc::clone(&stderr_tail),
        });

        self.workers
            .write()
            .insert(prepared.worker_id.clone(), Arc::clone(&managed));

        let mut child_drop_guard = ChildKillOnDrop {
            workers: Some(&self.workers),
            worker_id: prepared.worker_id.clone(),
            managed: Arc::clone(&managed),
            armed: true,
        };

        emit(DeployBootEvent::SpawningWorker {
            worker_id: prepared.worker_id.clone(),
            port,
            pid,
        });

        if let Some(stderr_pipe) = stderr {
            spawn_stderr_stream_task(
                prepared.worker_id.clone(),
                stderr_pipe,
                Arc::clone(&stderr_tail),
                events.clone(),
            );
        }

        match self.wait_until_healthy(&managed, port).await {
            Ok(stats) => {
                *managed.port_lease.lock() = Some(port_lease);
                child_drop_guard.armed = false;
                let final_info = {
                    let mut info = managed.info.write();
                    apply_health_stats(&mut info, &stats);
                    info.state = WorkerState::Healthy;
                    info.engram_gpu_vram_mib = 0;
                    info.last_error = None;
                    info.clone()
                };
                emit(DeployBootEvent::Healthy {
                    worker: Box::new(final_info.clone()),
                });
                Ok(final_info)
            }
            Err(err) => {
                // Cleanly reap failed worker and release its managed port lease once.
                child_drop_guard.armed = false;
                self.workers.write().remove(&prepared.worker_id);
                if let Some(mut c) = managed.child.lock().await.take() {
                    c.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
                }
                drop(port_lease);
                emit(DeployBootEvent::Failed {
                    worker_id: Some(prepared.worker_id),
                    error: err.to_string(),
                });
                Err(err)
            }
        }
    }

    /// Live-switch the mounted Engram cartridge on an existing worker:
    /// 1. `PathGuard` check on new Engram selection
    /// 2. Mark `WorkerState::SwitchingEngram` & drain in-flight generations
    /// 3. Forward-compatible `POST /v1/admin/engram` probe
    /// 4. On `404`/error, cleanly terminate and respawn supervised `invram-run`
    ///    with the new `--engram`/`--engram-mode` preserving `worker_id` & `slot`
    pub async fn switch_engram_live(
        &self,
        req: SwitchEngramRequest,
    ) -> Result<WorkerInfo, SwitchboardError> {
        let canonical_engram = self.guards.resolve_engram(&req.engram)?;
        let managed = self.get_worker(&req.worker_id)?;

        // Mark SwitchingEngram so Gateway grace queue holds incoming traffic.
        let (old_port, prev_state) = {
            let mut info = managed.info.write();
            let prev = info.state;
            info.state = WorkerState::SwitchingEngram;
            (info.port, prev)
        };

        // Drain active generations up to drain_timeout_secs (default 15s, clamped to 300s).
        let drain_secs = req.drain_timeout_secs.unwrap_or(15).min(MAX_DRAIN_TIMEOUT_SECS);
        self.drain_worker(&managed, old_port, Duration::from_secs(drain_secs))
            .await;

        // Forward-compatible live admin endpoint probe (`POST /v1/admin/engram`).
        let admin_url = format!("http://127.0.0.1:{old_port}/v1/admin/engram");
        let admin_res = self
            .http_client
            .post(&admin_url)
            .timeout(WORKER_ADMIN_ENGRAM_TIMEOUT)
            .json(&json!({ "engram": canonical_engram }))
            .send()
            .await;

        if let Ok(resp) = admin_res {
            if resp.status().is_success() {
                let stats = self
                    .poll_worker_health(old_port, WORKER_HEALTH_PROBE_TIMEOUT)
                    .await
                    .ok();
                managed.launch_config.write().engram = canonical_engram.clone();
                let updated = {
                    let mut info = managed.info.write();
                    info.engram = canonical_engram;
                    info.engram_gpu_vram_mib = 0;
                    if let Some(s) = stats {
                        apply_health_stats(&mut info, &s);
                    }
                    info.state = WorkerState::Healthy;
                    info.last_error = None;
                    info.clone()
                };
                return Ok(updated);
            }
        }

        // Fallback (standard `invram-run v0.3.0` path): cleanly stop & respawn
        // supervised child with the new `--engram` / `--engram-mode`, preserving
        // `worker_id` and `slot`.
        let configured = self.configured_bin();
        let binary_path = match resolve_invram_binary(configured.as_deref()) {
            Ok(b) => b,
            Err(err) => {
                managed.info.write().state = prev_state;
                return Err(err);
            }
        };

        // Hold per-worker child mutex across stop + respawn so concurrent
        // operations on the same worker serialize cleanly without touching
        // sibling workers on the same GPU.
        let mut child_guard = managed.child.lock().await;
        if let Some(mut old_child) = child_guard.take() {
            old_child.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
        }
        // Release old port lease and leave `None` so subsequent unload on failure never double-releases.
        drop(managed.port_lease.lock().take());

        let new_lease = match PortLease::allocate_lease(&self.port_pool) {
            Ok(l) => l,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(err);
            }
        };
        let new_port = new_lease.port();

        let new_cfg = {
            let mut cfg = managed.launch_config.read().clone();
            cfg.port = new_port;
            cfg.engram = canonical_engram.clone();
            cfg
        };
        let max_layers = read_max_layers_override();
        let args = match build_serve_argv(&new_cfg, max_layers) {
            Ok(a) => a,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(err);
            }
        };

        let mut new_child = match self.spawn_worker_process(&binary_path, &args) {
            Ok(c) => c,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(err);
            }
        };

        let new_pid = new_child.pid();
        managed.stderr_tail.lock().clear();
        if let Some(stderr_pipe) = new_child.take_stderr() {
            spawn_stderr_stream_task(
                req.worker_id.clone(),
                stderr_pipe,
                Arc::clone(&managed.stderr_tail),
                None,
            );
        }
        *child_guard = Some(new_child);
        drop(child_guard);

        let mut child_drop_guard = ChildKillOnDrop {
            workers: None,
            worker_id: req.worker_id.clone(),
            managed: Arc::clone(&managed),
            armed: true,
        };

        {
            *managed.launch_config.write() = new_cfg;
            let mut info = managed.info.write();
            info.port = new_port;
            info.pid = new_pid;
            info.engram = canonical_engram;
            info.engram_gpu_vram_mib = 0;
        }

        match self.wait_until_healthy(&managed, new_port).await {
            Ok(stats) => {
                *managed.port_lease.lock() = Some(new_lease);
                child_drop_guard.armed = false;
                let updated = {
                    let mut info = managed.info.write();
                    apply_health_stats(&mut info, &stats);
                    info.state = WorkerState::Healthy;
                    info.engram_gpu_vram_mib = 0;
                    info.last_error = None;
                    info.clone()
                };
                Ok(updated)
            }
            Err(err) => {
                child_drop_guard.armed = false;
                if let Some(mut c) = managed.child.lock().await.take() {
                    c.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
                }
                drop(new_lease);
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                Err(err)
            }
        }
    }

    /// Live-reconfigure a running `.g8d` worker (`engram`, `max_seq_len`, `mtp`,
    /// and/or `no_think`) while preserving exact `worker_id` and `slot` (`ORD-015`).
    ///
    /// Performs `PathGuard` validation, `InvramRunConfig::validate()`, and delta
    /// stacked VRAM preflight (subtracting this worker's own current VRAM) BEFORE
    /// stopping the running child process so invalid or Red requests never disturb
    /// the live worker.
    pub async fn reconfigure_worker(
        &self,
        req: ReconfigureWorkerRequest,
    ) -> Result<WorkerInfo, DeployError> {
        let managed = self.get_worker(&req.worker_id)?;

        let (current_cfg, current_info) = {
            let cfg = managed.launch_config.read().clone();
            let info = managed.info.read().clone();
            (cfg, info)
        };

        let new_engram = match &req.engram {
            Some(selection) => self.guards.resolve_engram(selection)?,
            None => current_cfg.engram.clone(),
        };

        let mut candidate_cfg = current_cfg.clone();
        candidate_cfg.engram = new_engram.clone();
        if let Some(max_seq_len) = req.max_seq_len {
            candidate_cfg.max_seq_len = max_seq_len;
        }
        if let Some(mtp) = req.mtp {
            candidate_cfg.mtp = mtp;
        }
        if let Some(no_think) = req.no_think {
            candidate_cfg.no_think = no_think;
        }

        // Validate candidate flags BEFORE touching the running worker.
        candidate_cfg.validate()?;

        // Delta stacked VRAM preflight: subtract this worker's own current VRAM
        // from currently_used_mib before evaluating the candidate footprint.
        let max_layers = read_max_layers_override();
        let worker_current_vram_mib =
            (current_info.vram_weights_mib + current_info.vram_kv_mib)
                .max(0.0)
                .round() as u64;
        let worker_gpus =
            effective_gpu_indices(current_info.gpu_index, &current_info.gpu_indices);
        let preflight = self.evaluate_reconfigure_preflight(
            &req.worker_id,
            &worker_gpus,
            &candidate_cfg.model,
            candidate_cfg.max_seq_len,
            worker_current_vram_mib,
            max_layers,
        )?;
        if preflight.level == PreflightLevel::Red {
            return Err(DeployError::PreflightRed(Box::new(preflight)));
        }

        let engram_changed = candidate_cfg.engram != current_cfg.engram;
        let other_changed = candidate_cfg.max_seq_len != current_cfg.max_seq_len
            || candidate_cfg.mtp != current_cfg.mtp
            || candidate_cfg.no_think != current_cfg.no_think;

        if !engram_changed && !other_changed {
            return Ok(current_info);
        }

        // If ONLY engram changed, delegate cleanly to `switch_engram_live`.
        if engram_changed && !other_changed {
            return self
                .switch_engram_live(SwitchEngramRequest {
                    worker_id: req.worker_id,
                    engram: new_engram,
                    drain_timeout_secs: req.drain_timeout_secs,
                })
                .await
                .map_err(DeployError::Other);
        }

        // Resolve binary BEFORE stopping the live child.
        let configured = self.configured_bin();
        let binary_path = resolve_invram_binary(configured.as_deref())?;

        // Mark Draining and drain active generations up to drain_timeout_secs (default 5s, clamped to 300s).
        let old_port = {
            let mut info = managed.info.write();
            info.state = WorkerState::Draining;
            info.port
        };
        let drain_secs = req.drain_timeout_secs.unwrap_or(5).min(MAX_DRAIN_TIMEOUT_SECS);
        self.drain_worker(&managed, old_port, Duration::from_secs(drain_secs))
            .await;

        let mut child_guard = managed.child.lock().await;
        if let Some(mut old_child) = child_guard.take() {
            old_child.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
        }
        // Release old port lease and leave `None` so subsequent unload on failure never double-releases.
        drop(managed.port_lease.lock().take());

        let new_lease = match PortLease::allocate_lease(&self.port_pool) {
            Ok(l) => l,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(DeployError::Other(err));
            }
        };
        let new_port = new_lease.port();

        candidate_cfg.port = new_port;
        let args = match build_serve_argv(&candidate_cfg, max_layers) {
            Ok(a) => a,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(DeployError::Other(err));
            }
        };

        let mut new_child = match self.spawn_worker_process(&binary_path, &args) {
            Ok(c) => c,
            Err(err) => {
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                return Err(DeployError::Other(err));
            }
        };

        let new_pid = new_child.pid();
        managed.stderr_tail.lock().clear();
        if let Some(stderr_pipe) = new_child.take_stderr() {
            spawn_stderr_stream_task(
                req.worker_id.clone(),
                stderr_pipe,
                Arc::clone(&managed.stderr_tail),
                None,
            );
        }
        *child_guard = Some(new_child);
        drop(child_guard);

        let mut child_drop_guard = ChildKillOnDrop {
            workers: None,
            worker_id: req.worker_id.clone(),
            managed: Arc::clone(&managed),
            armed: true,
        };

        {
            *managed.launch_config.write() = candidate_cfg.clone();
            let mut info = managed.info.write();
            info.port = new_port;
            info.pid = new_pid;
            info.engram = candidate_cfg.engram;
            info.engram_gpu_vram_mib = 0;
            info.max_seq_len = candidate_cfg.max_seq_len;
            info.mtp_enabled = candidate_cfg.mtp;
            info.thinking_enabled = !candidate_cfg.no_think;
            info.capabilities.supports_mtp = candidate_cfg.mtp;
            info.capabilities.max_seq_len = candidate_cfg.max_seq_len;
            info.vram_weights_mib = preflight.estimated_weights_mib as f64;
            info.vram_kv_mib = preflight.estimated_kv_mib as f64;
        }

        match self.wait_until_healthy(&managed, new_port).await {
            Ok(stats) => {
                *managed.port_lease.lock() = Some(new_lease);
                child_drop_guard.armed = false;
                let updated = {
                    let mut info = managed.info.write();
                    apply_health_stats(&mut info, &stats);
                    info.state = WorkerState::Healthy;
                    info.engram_gpu_vram_mib = 0;
                    info.last_error = None;
                    info.clone()
                };
                Ok(updated)
            }
            Err(err) => {
                child_drop_guard.armed = false;
                if let Some(mut c) = managed.child.lock().await.take() {
                    c.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
                }
                drop(new_lease);
                let mut info = managed.info.write();
                info.state = WorkerState::Failed;
                info.last_error = Some(err.to_string());
                Err(DeployError::Other(err))
            }
        }
    }

    /// Surgically terminate and unload ONLY `worker_id`, leaving sibling packed
    /// workers on the same GPU completely untouched, and report `released_vram_mib`.
    pub async fn unload_worker(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError> {
        let managed = self
            .workers
            .write()
            .remove(worker_id)
            .ok_or_else(|| SwitchboardError::NotFound(format!("worker `{worker_id}` not found")))?;

        let gpu_indices = {
            let mut info = managed.info.write();
            info.state = WorkerState::Unloading;
            effective_gpu_indices(info.gpu_index, &info.gpu_indices)
        };

        let vram_before = self.gpus_used_mib(&gpu_indices);

        if let Some(mut child) = managed.child.lock().await.take() {
            child.terminate_gracefully(WORKER_UNLOAD_GRACE).await;
        }
        let _ = managed.port_lease.lock().take();

        // Brief settle delay so CUDA driver updates VRAM accounting cleanly.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let vram_after = self.gpus_used_mib(&gpu_indices);
        let released_vram_mib =
            vram_before.and_then(|before| vram_after.map(|after| before.saturating_sub(after)));

        Ok(UnloadResponse {
            worker_id: worker_id.to_string(),
            unloaded: true,
            released_vram_mib,
        })
    }

    /// Probe a running worker's `/health` endpoint and optionally run a short
    /// `max_completion_tokens: 16` completion check when `req.prompt` is provided.
    pub async fn probe_worker(&self, req: ProbeRequest) -> Result<ProbeResponse, SwitchboardError> {
        let managed = self.get_worker(&req.worker_id)?;
        let (port, model_name) = {
            let info = managed.info.read();
            (info.port, info.model_name.clone())
        };

        let started = Instant::now();
        let health_res = self
            .poll_worker_health(port, WORKER_HEALTH_PROBE_TIMEOUT)
            .await;

        let (healthy, health_stats) = match health_res {
            Ok(stats) => {
                let is_ok = stats.status.is_empty() || stats.status.eq_ignore_ascii_case("ok");
                {
                    let mut info = managed.info.write();
                    apply_health_stats(&mut info, &stats);
                    if is_ok && info.state == WorkerState::Booting {
                        info.state = WorkerState::Healthy;
                    }
                }
                (is_ok, Some(stats))
            }
            Err(_) => (false, None),
        };

        let mut sample_output = None;
        if healthy {
            if let Some(prompt) = req.prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
                let body = json!({
                    "model": model_name,
                    "messages": [{ "role": "user", "content": prompt }],
                    "max_completion_tokens": 16,
                    "max_tokens": 16,
                    "stream": false
                });
                if let Ok(resp) = self
                    .http_client
                    .post(&url)
                    .timeout(WORKER_COMPLETION_PROBE_TIMEOUT)
                    .json(&body)
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(val) = resp.json::<serde_json::Value>().await {
                            sample_output = val["choices"][0]["message"]["content"]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    val["choices"][0]["message"]["reasoning_content"]
                                        .as_str()
                                        .filter(|s| !s.is_empty())
                                })
                                .map(ToOwned::to_owned);
                        }
                    }
                }
            }
        }

        Ok(ProbeResponse {
            worker_id: req.worker_id,
            healthy,
            latency_ms: started.elapsed().as_millis() as u64,
            health_stats,
            sample_output,
        })
    }

    /// Return all tracked workers, refreshing live `/health` metrics concurrently
    /// with a strict `400 ms` timeout per worker.
    pub async fn list_workers_with_live_health(&self) -> Vec<WorkerInfo> {
        let entries: Vec<Arc<ManagedWorker>> = self.workers.read().values().cloned().collect();

        let futures = entries.into_iter().map(|managed| {
            let client = self.http_client.clone();
            async move {
                let (port, current_state) = {
                    let info = managed.info.read();
                    (info.port, info.state)
                };

                // Detect unexpected child exit immediately.
                let exited = {
                    let mut child_guard = managed.child.lock().await;
                    match child_guard.as_mut() {
                        Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                        None => false,
                    }
                };

                if exited
                    && !matches!(
                        current_state,
                        WorkerState::Draining | WorkerState::SwitchingEngram | WorkerState::Unloading
                    )
                {
                    let mut info = managed.info.write();
                    info.state = WorkerState::Failed;
                    if info.last_error.is_none() {
                        info.last_error = Some("worker process exited unexpectedly".to_string());
                    }
                    info.engram_gpu_vram_mib = 0;
                    return info.clone();
                }

                if !matches!(
                    current_state,
                    WorkerState::Draining | WorkerState::SwitchingEngram | WorkerState::Unloading
                ) {
                    if let Ok(stats) =
                        poll_worker_health_with_client(&client, port, WORKER_STATUS_POLL_TIMEOUT)
                            .await
                    {
                        let mut info = managed.info.write();
                        apply_health_stats(&mut info, &stats);
                        if stats.status.is_empty() || stats.status.eq_ignore_ascii_case("ok") {
                            info.state = WorkerState::Healthy;
                        }
                        info.engram_gpu_vram_mib = 0;
                        return info.clone();
                    }
                }

                let mut info = managed.info.read().clone();
                info.engram_gpu_vram_mib = 0;
                info
            }
        });

        let mut workers = join_all(futures).await;
        workers.sort_by_key(|a| a.started_at_ms);
        workers
    }

    fn get_worker(&self, worker_id: &str) -> Result<Arc<ManagedWorker>, SwitchboardError> {
        self.workers
            .read()
            .get(worker_id)
            .cloned()
            .ok_or_else(|| SwitchboardError::NotFound(format!("worker `{worker_id}` not found")))
    }

    fn gpus_used_mib(&self, gpu_indices: &[u32]) -> Option<u64> {
        let gpus = (self.gpu_telemetry)();
        let mut found_any = false;
        let mut total_used = 0u64;
        for &idx in gpu_indices {
            if let Some(g) = gpus.iter().find(|g| g.index == idx) {
                found_any = true;
                total_used = total_used.saturating_add(g.used_vram_mib);
            }
        }
        found_any.then_some(total_used)
    }

    fn evaluate_preflight_for_canonical(
        &self,
        gpu_indices: &[u32],
        canonical_model: &Path,
        max_seq_len: u32,
        max_layers_override: Option<u32>,
    ) -> Result<VramPreflightResponse, SwitchboardError> {
        let gpus = (self.gpu_telemetry)();
        let mut matched_gpus = Vec::with_capacity(gpu_indices.len());
        for &idx in gpu_indices {
            let gpu = gpus
                .iter()
                .find(|g| g.index == idx)
                .cloned()
                .ok_or_else(|| {
                    SwitchboardError::NotFound(format!("GPU index {idx} not found on this node"))
                })?;
            matched_gpus.push(gpu);
        }

        let conflicting_worker_ids: Vec<String> = self
            .workers
            .read()
            .values()
            .filter_map(|w| {
                let info = w.info.read();
                let worker_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                (gpu_indices.iter().any(|idx| worker_gpus.contains(idx))
                    && !matches!(info.state, WorkerState::Failed | WorkerState::Unloading))
                .then(|| info.worker_id.clone())
            })
            .collect();

        let estimated_weights_mib =
            estimate_model_weights_mib(canonical_model, max_layers_override);
        let estimated_kv_mib = estimate_kv_cache_mib(max_seq_len, max_layers_override);

        if crate::inventory::is_g8d_model_path(canonical_model)
            || canonical_model.is_dir()
            || is_invram_sharded_manifest_file(canonical_model)
        {
            if let Err(compat_msg) = check_invram_runner_pack_compatibility(canonical_model) {
                let gpu_total_mib: u64 = matched_gpus
                    .iter()
                    .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
                let currently_used_mib: u64 = matched_gpus
                    .iter()
                    .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
                let projected_total_mib = currently_used_mib
                    .saturating_add(estimated_weights_mib)
                    .saturating_add(estimated_kv_mib);
                let projected_free_mib = (gpu_total_mib as i64) - (projected_total_mib as i64);
                return Ok(VramPreflightResponse {
                    level: PreflightLevel::Red,
                    gpu_index: gpu_indices[0],
                    gpu_indices: compact_gpu_indices_field(gpu_indices),
                    gpu_total_mib,
                    currently_used_mib,
                    estimated_weights_mib,
                    estimated_kv_mib,
                    engram_gpu_vram_mib: 0,
                    projected_total_mib,
                    projected_free_mib,
                    conflicting_worker_ids,
                    message: compat_msg,
                });
            }
        }

        if gpu_indices.len() > 1 && !self.supports_multi_gpu_devices() {
            let gpu_total_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
            let currently_used_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
            let projected_total_mib = currently_used_mib
                .saturating_add(estimated_weights_mib)
                .saturating_add(estimated_kv_mib);
            let projected_free_mib = (gpu_total_mib as i64) - (projected_total_mib as i64);
            return Ok(VramPreflightResponse {
                level: PreflightLevel::Red,
                gpu_index: gpu_indices[0],
                gpu_indices: gpu_indices.to_vec(),
                gpu_total_mib,
                currently_used_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                engram_gpu_vram_mib: 0,
                projected_total_mib,
                projected_free_mib,
                conflicting_worker_ids,
                message: "Installed invram-run currently loads .g8d packs on a single GPU (--device N). Uncheck multi-GPU pooling for .g8d (arriving in invram-run v0.3.3+), or use GGUF / Ollama / vLLM to pool across multiple GPUs on this workstation today.".to_string(),
            });
        }

        let mut resp = if gpu_indices.len() > 1 {
            let gpu_total_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
            let currently_used_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
            let min_per_gpu_free_mib = matched_gpus
                .iter()
                .map(|g| g.free_vram_mib)
                .min()
                .unwrap_or(0);
            VramPreflightResponse::evaluate_pooled(
                gpu_indices,
                gpu_total_mib,
                currently_used_mib,
                min_per_gpu_free_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            )
        } else {
            let gpu = &matched_gpus[0];
            VramPreflightResponse::evaluate(
                gpu_indices[0],
                gpu.total_vram_mib,
                effective_unavailable_vram_mib(gpu),
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            )
        };
        if gpu_indices.len() == 1 && resp.level == PreflightLevel::Red && resp.gpu_total_mib >= 6144
        {
            let max_elastic_spill_mib = (resp.gpu_total_mib / 4).min(3072);
            let tier_weight_ceiling_mib =
                resp.gpu_total_mib.saturating_add(resp.gpu_total_mib / 5);
            if resp.estimated_weights_mib <= tier_weight_ceiling_mib
                && resp.projected_total_mib
                    <= resp.gpu_total_mib.saturating_add(max_elastic_spill_mib)
            {
                resp.level = PreflightLevel::Amber;
                resp.message = if resp.projected_free_mib >= 0 {
                    format!(
                        "Tight VRAM fit on GPU {}: {} MiB margin (invram-run auto-manages headroom & host-RAM spill if needed; Engram GPU VRAM: 0 MiB)",
                        resp.gpu_index, resp.projected_free_mib
                    )
                } else {
                    format!(
                        "Fits on GPU {} via invram-run elastic host-RAM spill (~{} MiB overflow around background VRAM; Engram GPU VRAM: 0 MiB)",
                        resp.gpu_index,
                        resp.projected_free_mib.unsigned_abs()
                    )
                };
            }
        }
        if max_seq_len == MAX_SEQ_LEN_AUTO {
            resp.message
                .push_str(" [auto KV sizing (--max-seq-len auto)]");
        }
        if let Some(n) = max_layers_override.filter(|&n| n > 0) {
            resp.message
                .push_str(&format!(" [SWITCHBOARD_INVRAM_MAX_LAYERS={n} dev cap active]"));
        }
        Ok(resp)
    }

    fn evaluate_reconfigure_preflight(
        &self,
        worker_id: &str,
        gpu_indices: &[u32],
        canonical_model: &Path,
        max_seq_len: u32,
        worker_current_vram_mib: u64,
        max_layers_override: Option<u32>,
    ) -> Result<VramPreflightResponse, SwitchboardError> {
        let gpus = (self.gpu_telemetry)();
        let mut matched_gpus = Vec::with_capacity(gpu_indices.len());
        for &idx in gpu_indices {
            let gpu = gpus
                .iter()
                .find(|g| g.index == idx)
                .cloned()
                .ok_or_else(|| {
                    SwitchboardError::NotFound(format!("GPU index {idx} not found on this node"))
                })?;
            matched_gpus.push(gpu);
        }

        let conflicting_worker_ids: Vec<String> = self
            .workers
            .read()
            .values()
            .filter_map(|w| {
                let info = w.info.read();
                let worker_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                (gpu_indices.iter().any(|idx| worker_gpus.contains(idx))
                    && info.worker_id != worker_id
                    && !matches!(info.state, WorkerState::Failed | WorkerState::Unloading))
                .then(|| info.worker_id.clone())
            })
            .collect();

        let estimated_weights_mib =
            estimate_model_weights_mib(canonical_model, max_layers_override);
        let estimated_kv_mib = estimate_kv_cache_mib(max_seq_len, max_layers_override);

        let mut resp = if gpu_indices.len() > 1 {
            let gpu_total_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(g.total_vram_mib));
            let currently_used_mib: u64 = matched_gpus
                .iter()
                .fold(0u64, |acc, g| acc.saturating_add(effective_unavailable_vram_mib(g)));
            let adjusted_used_mib = currently_used_mib.saturating_sub(worker_current_vram_mib);
            let per_gpu_relief = worker_current_vram_mib / (gpu_indices.len() as u64);
            let min_per_gpu_free_mib = matched_gpus
                .iter()
                .map(|g| g.free_vram_mib.saturating_add(per_gpu_relief).min(g.total_vram_mib))
                .min()
                .unwrap_or(0);
            VramPreflightResponse::evaluate_pooled(
                gpu_indices,
                gpu_total_mib,
                adjusted_used_mib,
                min_per_gpu_free_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            )
        } else {
            let gpu = &matched_gpus[0];
            let adjusted_used_mib =
                effective_unavailable_vram_mib(gpu).saturating_sub(worker_current_vram_mib);
            VramPreflightResponse::evaluate(
                gpu_indices[0],
                gpu.total_vram_mib,
                adjusted_used_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            )
        };
        if gpu_indices.len() == 1 && resp.level == PreflightLevel::Red && resp.gpu_total_mib >= 6144
        {
            let max_elastic_spill_mib = (resp.gpu_total_mib / 4).min(3072);
            let tier_weight_ceiling_mib =
                resp.gpu_total_mib.saturating_add(resp.gpu_total_mib / 5);
            if resp.estimated_weights_mib <= tier_weight_ceiling_mib
                && resp.projected_total_mib
                    <= resp.gpu_total_mib.saturating_add(max_elastic_spill_mib)
            {
                resp.level = PreflightLevel::Amber;
                resp.message = if resp.projected_free_mib >= 0 {
                    format!(
                        "Tight VRAM fit on GPU {}: {} MiB margin (invram-run auto-manages headroom & host-RAM spill if needed; Engram GPU VRAM: 0 MiB)",
                        resp.gpu_index, resp.projected_free_mib
                    )
                } else {
                    format!(
                        "Fits on GPU {} via invram-run elastic host-RAM spill (~{} MiB overflow around background VRAM; Engram GPU VRAM: 0 MiB)",
                        resp.gpu_index,
                        resp.projected_free_mib.unsigned_abs()
                    )
                };
            }
        }
        if max_seq_len == MAX_SEQ_LEN_AUTO {
            resp.message
                .push_str(" [auto KV sizing (--max-seq-len auto)]");
        }
        if let Some(n) = max_layers_override.filter(|&n| n > 0) {
            resp.message
                .push_str(&format!(" [SWITCHBOARD_INVRAM_MAX_LAYERS={n} dev cap active]"));
        }
        Ok(resp)
    }

    async fn poll_worker_health(
        &self,
        port: u16,
        timeout: Duration,
    ) -> Result<InvramHealthStats, SwitchboardError> {
        poll_worker_health_with_client(&self.http_client, port, timeout).await
    }

    async fn wait_until_healthy(
        &self,
        managed: &Arc<ManagedWorker>,
        port: u16,
    ) -> Result<InvramHealthStats, SwitchboardError> {
        let boot_timeout_secs = std::env::var("SWITCHBOARD_BOOT_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(DEFAULT_BOOT_TIMEOUT_SECS)
            .min(MAX_BOOT_TIMEOUT_SECS);
        let timeout = Duration::from_secs(boot_timeout_secs);
        let started = Instant::now();

        while started.elapsed() < timeout {
            // Check whether child exited prematurely before serving /health.
            {
                let mut child_guard = managed.child.lock().await;
                if let Some(child) = child_guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        let tail = managed.stderr_tail.lock().join(" | ");
                        let detail = if tail.is_empty() {
                            format!("worker exited prematurely with status {status}")
                        } else {
                            format!("worker exited prematurely with status {status}: {tail}")
                        };
                        return Err(SwitchboardError::Upstream(detail));
                    }
                }
            }

            if let Ok(stats) = self
                .poll_worker_health(port, Duration::from_secs(1))
                .await
            {
                if stats.status.is_empty() || stats.status.eq_ignore_ascii_case("ok") {
                    return Ok(stats);
                }
            }

            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        Err(SwitchboardError::Upstream(format!(
            "worker on 127.0.0.1:{port} did not become healthy within {boot_timeout_secs}s"
        )))
    }

    async fn drain_worker(&self, managed: &Arc<ManagedWorker>, port: u16, timeout: Duration) {
        let started = Instant::now();
        while started.elapsed() < timeout {
            let local_in_flight = managed.info.read().in_flight;
            let remote_queue = self
                .poll_worker_health(port, WORKER_STATUS_POLL_TIMEOUT)
                .await
                .map(|s| s.queue_depth)
                .unwrap_or(0);
            if local_in_flight == 0 && remote_queue == 0 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

#[async_trait]
impl ModelProvider for InvramNativeProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::InvramNative
    }

    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
        let max_layers = read_max_layers_override();
        let configured = self.configured_bin();
        let mut models = scan_inventory(&self.guards, configured.as_deref(), max_layers).models;
        for m in &mut models {
            if m.provider == ProviderKind::InvramNative
                && check_invram_runner_pack_compatibility(Path::new(&m.path)).is_err()
            {
                m.supports_engram = false;
            }
        }
        Ok(models)
    }

    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        let prepared = self.prepare_deploy(req).map_err(|err| match err {
            DeployError::PreflightRed(pf) => SwitchboardError::PreflightRejected(pf.message),
            DeployError::Other(e) => e,
        })?;
        self.execute_prepared_deploy(prepared, None).await
    }

    async fn switch_engram(&self, req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError> {
        self.switch_engram_live(req).await
    }

    async fn unload(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError> {
        self.unload_worker(worker_id).await
    }

    async fn probe(&self, worker_id: &str) -> Result<ProbeResponse, SwitchboardError> {
        self.probe_worker(ProbeRequest {
            worker_id: worker_id.to_string(),
            prompt: None,
        })
        .await
    }

    async fn list_workers(&self) -> Result<Vec<WorkerInfo>, SwitchboardError> {
        Ok(self.list_workers_with_live_health().await)
    }
}

/// Compute unavailable VRAM on a GPU (`ORD-031`, `ORD-032`) unconditionally
/// anchored to `free_vram_mib` so driver-reserved carve-outs (`total - used - free`)
/// are never counted as allocatable free VRAM, including when `free_vram_mib == 0`.
#[must_use]
pub(crate) fn effective_unavailable_vram_mib(gpu: &GpuTelemetry) -> u64 {
    gpu.used_vram_mib
        .max(gpu.total_vram_mib.saturating_sub(gpu.free_vram_mib))
}

/// Probe `<bin_path> --help` with a strict 2-second timeout and check whether
/// stdout or stderr documents `--devices`. Never hangs on misbehaving binaries.
fn probe_invram_help_supports_devices(bin_path: &Path) -> bool {
    let mut child_opt = None;
    for attempt in 0..20 {
        let mut cmd = std::process::Command::new(bin_path);
        cmd.arg("--help")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as StdCommandExt;
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(child) => {
                child_opt = Some(child);
                break;
            }
            Err(err) if cfg!(unix) && err.raw_os_error() == Some(26) && attempt + 1 < 20 => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return false,
        }
    }
    let Some(mut child) = child_opt else {
        return false;
    };

    let stdout_handle = child.stdout.take().map(|out| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = out.take(MULTI_GPU_HELP_MAX_BYTES).read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|err| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = err.take(MULTI_GPU_HELP_MAX_BYTES).read_to_end(&mut buf);
            buf
        })
    });

    let started = Instant::now();
    let mut completed = false;
    while started.elapsed() < MULTI_GPU_HELP_PROBE_TIMEOUT {
        match child.try_wait() {
            Ok(Some(_)) => {
                completed = true;
                break;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(_) => break,
        }
    }

    if !completed {
        let _ = child.kill();
        let _ = child.wait();
    }

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !completed {
        return false;
    }

    let stdout_text = String::from_utf8_lossy(&stdout_bytes);
    let stderr_text = String::from_utf8_lossy(&stderr_bytes);
    stdout_text.contains("--devices") || stderr_text.contains("--devices")
}

/// Build the exact `InvramRunConfig` from a validated `DeployRequest`.
fn build_invram_run_config(
    canonical_model: &Path,
    canonical_engram: &EngramSelection,
    canonical_cubin_dir: Option<&Path>,
    req: &DeployRequest,
    port: u16,
) -> InvramRunConfig {
    let devices = compact_gpu_indices_field(&effective_gpu_indices(req.gpu_index, &req.gpu_indices));
    InvramRunConfig {
        model: canonical_model.to_path_buf(),
        device: req.gpu_index,
        devices,
        host: "127.0.0.1".to_string(),
        port,
        model_name: req.model_name.clone(),
        engram: canonical_engram.clone(),
        max_seq_len: req.max_seq_len,
        mtp: req.mtp,
        mtp_k: req.mtp_k.unwrap_or(DEFAULT_MTP_K),
        mtp_vocab_limit: req.mtp_vocab_limit.or(Some(DEFAULT_MTP_VOCAB_LIMIT)),
        no_think: req.no_think,
        cubin_dir: canonical_cubin_dir.map(Path::to_path_buf),
    }
}

/// Build `invram-run serve` argv strictly from `InvramRunConfig::to_serve_args()`,
/// appending `["--max-layers", "<N>"]` ONLY when `max_layers_override` is `Some(N)` (`N > 0`).
pub(crate) fn build_serve_argv(
    cfg: &InvramRunConfig,
    max_layers_override: Option<u32>,
) -> Result<Vec<String>, SwitchboardError> {
    let mut args = cfg.to_serve_args()?;
    if let Some(layers) = max_layers_override.filter(|&n| n > 0) {
        args.push("--max-layers".to_string());
        args.push(layers.to_string());
    }
    Ok(args)
}

async fn poll_worker_health_with_client(
    client: &Client,
    port: u16,
    timeout: Duration,
) -> Result<InvramHealthStats, SwitchboardError> {
    let url = format!("http://127.0.0.1:{port}/health");
    let resp = client
        .get(&url)
        .timeout(timeout)
        .send()
        .await
        .map_err(|err| SwitchboardError::Upstream(format!("health probe failed: {err}")))?;

    if !resp.status().is_success() {
        return Err(SwitchboardError::Upstream(format!(
            "worker /health returned HTTP {}",
            resp.status()
        )));
    }

    resp.json::<InvramHealthStats>()
        .await
        .map_err(|err| SwitchboardError::Upstream(format!("invalid /health JSON: {err}")))
}

fn apply_health_stats(info: &mut WorkerInfo, stats: &InvramHealthStats) {
    if stats.vram_weights_mib > 0.0 {
        info.vram_weights_mib = stats.vram_weights_mib;
    }
    if stats.vram_kv_mib > 0.0 {
        info.vram_kv_mib = stats.vram_kv_mib;
    }
    if stats.max_seq_len > 0 {
        info.max_seq_len = stats.max_seq_len;
        info.capabilities.max_seq_len = stats.max_seq_len;
    }
    info.uva_host_mib = stats.uva_host_mib;
    info.queue_depth = stats.queue_depth;
    info.engram_gpu_vram_mib = 0;
}

fn spawn_stderr_stream_task(
    worker_id: String,
    stderr: tokio::process::ChildStderr,
    tail: Arc<Mutex<Vec<String>>>,
    events: Option<UnboundedSender<DeployBootEvent>>,
) {
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            tracing::debug!(worker_id = %worker_id, line = %trimmed, "invram-run stderr");

            {
                let mut guard = tail.lock();
                if guard.len() >= STDERR_TAIL_LIMIT {
                    guard.remove(0);
                }
                guard.push(trimmed.clone());
            }

            if let Some(tx) = &events {
                let lower = trimmed.to_ascii_lowercase();
                if lower.contains("cuda graph")
                    || lower.contains("captur")
                    || lower.contains("graph")
                {
                    let _ = tx.send(DeployBootEvent::CapturingCudaGraph {
                        worker_id: worker_id.clone(),
                        message: trimmed,
                    });
                } else if lower.contains("load")
                    || lower.contains("weight")
                    || lower.contains("layer")
                    || lower.contains("engram")
                    || lower.contains("kv")
                    || lower.contains("model")
                {
                    let _ = tx.send(DeployBootEvent::LoadingWeights {
                        worker_id: worker_id.clone(),
                        message: trimmed,
                    });
                }
            }
        }
    });
}

fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn has_ext_ci(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn is_invram_sharded_manifest_file(path: &Path) -> bool {
    path.is_file()
        && path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| {
                SHARDED_MANIFEST_FILENAMES
                    .iter()
                    .any(|cand| name.eq_ignore_ascii_case(cand))
            })
}

fn dir_contains_legacy_python_loaders(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        if !p.is_file() {
            return false;
        }
        let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
        lower.ends_with(".py") && (lower.starts_with("encoding_") || lower.starts_with("modeling_"))
    })
}

/// Validate that `canonical_model` is a compatible `G8D1` `.g8d` pack (or sharded
/// `.g8d` manifest/directory) supported by native Zero-Python `invram-run v0.3.x` (`ORD-035`).
pub fn check_invram_runner_pack_compatibility(canonical_model: &Path) -> Result<(), String> {
    if canonical_model.is_file() {
        let file_name = canonical_model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        if SHARDED_MANIFEST_FILENAMES
            .iter()
            .any(|cand| file_name.eq_ignore_ascii_case(cand))
        {
            let dir_has_legacy_py = canonical_model
                .parent()
                .is_some_and(dir_contains_legacy_python_loaders);
            return validate_sharded_manifest_for_v03_runner(canonical_model, dir_has_legacy_py);
        }
        if has_ext_ci(canonical_model, "g8d") {
            return validate_single_g8d_file_for_v03_runner(canonical_model, false);
        }
        return Err(format!(
            "Incompatible model format (`{file_name}`): native invram-run v0.3.x requires a G8D1 .g8d pack. Select GGUF / llama.cpp, Ollama, or vLLM for non-.g8d models."
        ));
    }

    if canonical_model.is_dir() {
        let dir_name = canonical_model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let entries = std::fs::read_dir(canonical_model).map_err(|err| {
            format!("Corrupt or unreadable model directory `{dir_name}`: {err}")
        })?;

        let mut all_g8d_files = Vec::new();
        let mut has_safetensors = false;
        let mut has_gguf = false;
        let mut dir_has_legacy_py = false;

        for entry in entries.flatten() {
            let p = entry.path();
            let name_os = entry.file_name();
            let name_str = name_os.to_string_lossy();
            if name_str.starts_with('.') || !p.is_file() {
                continue;
            }
            let lower_name = name_str.to_ascii_lowercase();
            if lower_name.ends_with(".py")
                && (lower_name.starts_with("encoding_") || lower_name.starts_with("modeling_"))
            {
                dir_has_legacy_py = true;
            }
            if has_ext_ci(&p, "g8d") {
                all_g8d_files.push(p);
            } else if has_ext_ci(&p, "safetensors") {
                has_safetensors = true;
            } else if has_ext_ci(&p, "gguf") {
                has_gguf = true;
            }
        }

        for manifest_name in SHARDED_MANIFEST_FILENAMES {
            let candidate_manifest = canonical_model.join(manifest_name);
            if candidate_manifest.is_file() {
                return validate_sharded_manifest_for_v03_runner(
                    &candidate_manifest,
                    dir_has_legacy_py,
                );
            }
        }

        all_g8d_files.sort();
        let non_vision_g8d: Vec<PathBuf> = all_g8d_files
            .iter()
            .filter(|p| {
                !p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("vision"))
            })
            .cloned()
            .collect();
        let target_g8d_files = if non_vision_g8d.is_empty() {
            all_g8d_files
        } else {
            non_vision_g8d
        };

        if target_g8d_files.is_empty() {
            if has_safetensors {
                return Err(format!(
                    "Incompatible pre-v0.3.0 Safetensors directory (`{dir_name}` contains no G8D1 .g8d pack for native invram-run v0.3.x). Use vLLM / Ollama / GGUF, or download a compatible v0.3.x G8D1 pack from https://huggingface.co/InVRAM-Labs."
                ));
            }
            if has_gguf {
                return Err(format!(
                    "Incompatible format (`{dir_name}` contains GGUF weights, not a G8D1 .g8d pack) — switch Inference Engine to GGUF / llama.cpp or Ollama."
                ));
            }
            return Err(format!(
                "Incompatible directory (`{dir_name}` contains no G8D1 .g8d model file for native invram-run v0.3.x)."
            ));
        }

        for g8d_path in &target_g8d_files {
            validate_single_g8d_file_for_v03_runner(g8d_path, dir_has_legacy_py)?;
        }
        return Ok(());
    }

    let name = canonical_model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    Err(format!("Incompatible or missing model path (`{name}`)."))
}

fn validate_sharded_manifest_for_v03_runner(
    manifest_path: &Path,
    dir_has_legacy_py: bool,
) -> Result<(), String> {
    let manifest_name = manifest_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("manifest.json");
    let file = std::fs::File::open(manifest_path).map_err(|err| {
        format!("Corrupt or unreadable sharded manifest `{manifest_name}`: {err}")
    })?;
    let meta = file.metadata().map_err(|err| {
        format!("Corrupt or unreadable sharded manifest `{manifest_name}`: {err}")
    })?;
    if meta.len() == 0 || meta.len() > MAX_SHARDED_MANIFEST_BYTES {
        return Err(format!(
            "Incompatible or oversize sharded manifest (`{manifest_name}` must be 1 B..=16 MiB)."
        ));
    }

    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_SHARDED_MANIFEST_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| {
            format!("Corrupt or unreadable sharded manifest `{manifest_name}`: {err}")
        })?;
    if buf.is_empty() || (buf.len() as u64) > MAX_SHARDED_MANIFEST_BYTES {
        return Err(format!(
            "Incompatible or oversize sharded manifest (`{manifest_name}` exceeds 16 MiB)."
        ));
    }

    let parsed: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|_| format!("Corrupt JSON in sharded manifest `{manifest_name}`."))?;
    let Some(shards) = parsed.get("shards").and_then(serde_json::Value::as_array) else {
        return Err(format!(
            "Incompatible sharded manifest (`{manifest_name}` is missing a `shards` array for native invram-run v0.3.x)."
        ));
    };
    if shards.is_empty() {
        return Err(format!(
            "Incompatible sharded manifest (`{manifest_name}` contains an empty `shards` array)."
        ));
    }

    let parent_dir = manifest_path.parent().ok_or_else(|| {
        format!("Incompatible sharded manifest path `{manifest_name}`.")
    })?;
    let canonical_parent = std::fs::canonicalize(parent_dir).map_err(|err| {
        format!("Incompatible sharded manifest directory for `{manifest_name}`: {err}")
    })?;

    for entry in shards {
        let rel_raw = entry
            .as_str()
            .or_else(|| entry.get("file").and_then(serde_json::Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("Incompatible shard entry in `{manifest_name}`."))?;
        let rel_path = Path::new(rel_raw);
        if rel_path.is_absolute()
            || rel_path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(format!(
                "Incompatible sharded manifest (`{manifest_name}`): invalid shard path `{rel_raw}` (path traversal is forbidden)."
            ));
        }

        let candidate = canonical_parent.join(rel_path);
        let canonical_shard = std::fs::canonicalize(&candidate).map_err(|_| {
            format!(
                "Incomplete download: missing shard `{rel_raw}` referenced by `{manifest_name}`."
            )
        })?;
        if !canonical_shard.starts_with(&canonical_parent) || !canonical_shard.is_file() {
            return Err(format!(
                "Incompatible sharded manifest (`{manifest_name}`): shard `{rel_raw}` escapes pack directory or is not a regular file."
            ));
        }
        if !has_ext_ci(&canonical_shard, "g8d") {
            return Err(format!(
                "Incompatible shard format (`{rel_raw}` in `{manifest_name}`): native invram-run v0.3.x requires G8D1 .g8d shards."
            ));
        }
        validate_single_g8d_file_for_v03_runner(&canonical_shard, dir_has_legacy_py)?;
    }

    Ok(())
}

fn validate_single_g8d_file_for_v03_runner(
    path: &Path,
    dir_has_legacy_py: bool,
) -> Result<(), String> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.g8d");
    let mut file = std::fs::File::open(path)
        .map_err(|err| format!("Corrupt or unreadable model pack `{file_name}`: {err}"))?;
    let file_len = file
        .metadata()
        .map_err(|err| format!("Corrupt or unreadable model pack `{file_name}`: {err}"))?
        .len();

    let mut prefix_buf = [0u8; 64];
    let mut prefix_len = 0usize;
    while prefix_len < prefix_buf.len() {
        match file.read(&mut prefix_buf[prefix_len..]) {
            Ok(0) => break,
            Ok(n) => prefix_len += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(format!("Corrupt or unreadable header in `{file_name}`: {err}"));
            }
        }
    }
    let prefix = &prefix_buf[..prefix_len];

    if prefix.len() >= 4 && &prefix[0..4] == b"G8D\0" {
        return Err(format!(
            "Incompatible legacy pre-v0.3.0 .g8d pack (`{file_name}` uses G8D v0.2.x format). Native Zero-Python invram-run v0.3.x requires G8D1 packs — for an 8 GB GPU today, load a 4B-8B GGUF / Ollama model (or connect a running server), or download a compatible v0.3.x G8D1 pack from https://huggingface.co/InVRAM-Labs."
        ));
    }

    if prefix.starts_with(b"GGUF") {
        return Err(format!(
            "Incompatible format: `{file_name}` has GGUF magic bytes rather than a G8D1 .g8d pack. Rename it to `.gguf` and select GGUF / llama.cpp or Ollama."
        ));
    }
    if prefix.starts_with(b"version https://git-lfs") {
        return Err(format!(
            "Incomplete download: `{file_name}` is a Git LFS text pointer rather than downloaded model weights. Run `git lfs pull` or download the full v0.3.x G8D1 pack from https://huggingface.co/InVRAM-Labs."
        ));
    }
    let trimmed_prefix = prefix.trim_ascii_start();
    if prefix.starts_with(b"<!DO")
        || prefix.starts_with(b"<htm")
        || prefix.starts_with(b"<HTM")
        || prefix.starts_with(b"{\"error")
        || trimmed_prefix.starts_with(b"<!DO")
        || trimmed_prefix.starts_with(b"<htm")
        || trimmed_prefix.starts_with(b"<HTM")
        || trimmed_prefix.starts_with(b"{\"error")
    {
        return Err(format!(
            "Corrupt download: `{file_name}` contains an HTML/JSON error stub instead of a G8D1 .g8d pack. Re-download the model from https://huggingface.co/InVRAM-Labs."
        ));
    }

    if prefix.len() >= 4 && &prefix[0..4] == b"G8D1" {
        if prefix.len() < 16 {
            return Err(format!("Corrupt or truncated G8D1 header in `{file_name}`."));
        }
        let Ok(hdr_len_bytes) = prefix[8..16].try_into() else {
            return Err(format!("Corrupt or truncated G8D1 header in `{file_name}`."));
        };
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        if !(1..=MAX_COMPAT_G8D1_HEADER_BYTES).contains(&hdr_len)
            || file_len < 16u64.saturating_add(hdr_len)
        {
            return Err(format!("Corrupt or truncated G8D1 header in `{file_name}`."));
        }

        file.seek(SeekFrom::Start(16))
            .map_err(|_| format!("Corrupt or truncated G8D1 header in `{file_name}`."))?;
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_buf)
            .map_err(|_| format!("Corrupt or truncated G8D1 header in `{file_name}`."))?;

        let parsed: serde_json::Value = serde_json::from_slice(&hdr_buf)
            .map_err(|_| format!("Corrupt G8D1 JSON header in `{file_name}`."))?;
        let Some(tensors) = parsed.get("tensors").and_then(serde_json::Value::as_object) else {
            return Err(format!("Corrupt G8D1 JSON header in `{file_name}`."));
        };

        for key in tensors.keys() {
            if key.starts_with("__codebook__/vq1_")
                && !matches!(
                    key.as_str(),
                    "__codebook__/vq1_g2d_64"
                        | "__codebook__/vq1_g4d_256"
                        | "__codebook__/vq1_g4d_64"
                        | "__codebook__/vq1_g8d_256"
                )
            {
                return Err(format!(
                    "Incompatible legacy pre-v0.3.0 .g8d pack (`{file_name}` uses a legacy v0.2.x codebook unsupported by native invram-run v0.3.x). For an 8 GB GPU today, load a 4B-8B GGUF / Ollama model, or download a compatible v0.3.x G8D1 pack from https://huggingface.co/InVRAM-Labs."
                ));
            }
        }

        return Ok(());
    }

    if dir_has_legacy_py {
        return Err(format!(
            "Incompatible legacy pre-v0.3.0 .g8d pack (`{file_name}` is paired with legacy Python loaders and lacks a G8D1 header). Native Zero-Python invram-run v0.3.x requires G8D1 packs — for an 8 GB GPU today, load a 4B-8B GGUF / Ollama model, or download a compatible v0.3.x G8D1 pack from https://huggingface.co/InVRAM-Labs."
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchboard_core::invram_flags::EngramMode;

    #[test]
    fn serve_argv_emits_zero_extra_flags_by_default_and_max_layers_only_when_set() {
        let cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18100, "default");

        let default_args = build_serve_argv(&cfg, None).expect("default argv");
        assert!(!default_args.iter().any(|a| a == "--max-layers"));
        assert!(default_args.windows(2).any(|w| w == ["--engram", "none"]));
        assert!(!default_args.iter().any(|a| a == "--think"));

        let override_args = build_serve_argv(&cfg, Some(8)).expect("override argv");
        assert!(override_args.windows(2).any(|w| w == ["--max-layers", "8"]));
    }

    #[test]
    fn serve_argv_with_engram_file_emits_path_and_mode() {
        let mut cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18101, "coder");
        cfg.engram = EngramSelection::File {
            path: PathBuf::from("/engrams/coding.bin"),
            mode: EngramMode::Nvme,
        };
        let args = build_serve_argv(&cfg, None).expect("engram argv");
        assert!(args
            .windows(2)
            .any(|w| w == ["--engram", "/engrams/coding.bin"]));
        assert!(args.windows(2).any(|w| w == ["--engram-mode", "nvme"]));
    }

    fn dummy_worker_info(worker_id: &str, port: u16, state: WorkerState) -> WorkerInfo {
        WorkerInfo {
            worker_id: worker_id.to_string(),
            provider: ProviderKind::InvramNative,
            model_name: "demo".to_string(),
            model_path: "/models/demo.g8d".to_string(),
            slot: None,
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port,
            pid: None,
            state,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len: 4096,
            mtp_enabled: false,
            thinking_enabled: true,
            capabilities: ProviderCapabilities {
                supports_vision: false,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: false,
                max_seq_len: 4096,
            },
            vram_weights_mib: 0.0,
            vram_kv_mib: 0.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: None,
            ttft_ms: None,
            started_at_ms: 0,
            last_error: None,
        }
    }

    #[tokio::test]
    async fn switch_engram_survives_max_drain_timeout_without_overflow_panic() {
        use axum::routing::{get, post};
        use axum::{Json, Router};
        use tokio::net::TcpListener;

        let app = Router::new()
            .route(
                "/health",
                get(|| async { Json(json!({ "status": "ok", "queue_depth": 0 })) }),
            )
            .route(
                "/v1/admin/engram",
                post(|| async { Json(json!({ "ok": true })) }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(guards, None, Arc::new(Vec::new))
            .expect("provider");
        let managed = Arc::new(ManagedWorker {
            info: RwLock::new(dummy_worker_info("w-drain", port, WorkerState::Healthy)),
            launch_config: RwLock::new(InvramRunConfig::new(
                PathBuf::from("/models/demo.g8d"),
                0,
                port,
                "demo",
            )),
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(None),
            stderr_tail: Arc::new(Mutex::new(Vec::new())),
        });
        provider
            .workers
            .write()
            .insert("w-drain".to_string(), managed);

        let updated = provider
            .switch_engram_live(SwitchEngramRequest {
                worker_id: "w-drain".to_string(),
                engram: EngramSelection::None,
                drain_timeout_secs: Some(u64::MAX),
            })
            .await
            .expect("switch_engram_live must clamp u64::MAX without panicking");
        assert_eq!(updated.state, WorkerState::Healthy);

        server.abort();
    }

    #[tokio::test]
    async fn unload_failed_worker_without_port_lease_never_releases_siblings_port() {
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(guards, None, Arc::new(Vec::new))
            .expect("provider");
        let pool = provider.port_pool();

        // Sibling leases `shared_port` first so rotating `NEXT_PORT_CURSOR` and parallel
        // tests never race a released port; failed worker records `shared_port` with `port_lease: None`.
        let sibling_lease = PortLease::allocate_lease(&pool).expect("sibling lease");
        let shared_port = sibling_lease.port();
        assert_eq!(pool.reserved_count(), 1);

        let failed_worker = Arc::new(ManagedWorker {
            info: RwLock::new(dummy_worker_info("w-failed", shared_port, WorkerState::Failed)),
            launch_config: RwLock::new(InvramRunConfig::new(
                PathBuf::from("/models/demo.g8d"),
                0,
                shared_port,
                "demo",
            )),
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(None),
            stderr_tail: Arc::new(Mutex::new(Vec::new())),
        });
        provider
            .workers
            .write()
            .insert("w-failed".to_string(), failed_worker);

        // Unloading the failed worker must NOT release the sibling's port lease.
        let resp = provider.unload_worker("w-failed").await.expect("unload");
        assert!(resp.unloaded);
        assert_eq!(pool.reserved_count(), 1);
        assert!(pool.reserve_specific(shared_port).is_err());

        drop(sibling_lease);
        assert_eq!(pool.reserved_count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn supports_multi_gpu_devices_probes_help_caches_and_enforces_v033_guard() {
        use std::os::unix::fs::PermissionsExt;
        use tempfile::TempDir;

        let dir = TempDir::new().expect("tempdir");
        let model_file = dir.path().join("big.g8d");
        std::fs::write(&model_file, vec![0u8; 4096]).expect("write model");

        let old_bin = dir.path().join("invram-run-old");
        std::fs::write(&old_bin, "#!/bin/sh\necho 'usage: invram-run --device N'\n").expect("write");
        std::fs::set_permissions(&old_bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let new_bin = dir.path().join("invram-run-new");
        std::fs::write(
            &new_bin,
            "#!/bin/sh\necho 'usage: invram-run --device N --devices 0,1'\n",
        )
        .expect("write");
        std::fs::set_permissions(&new_bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let gpus = vec![
            GpuTelemetry {
                index: 0,
                name: "Mock GPU 0".to_string(),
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
                name: "Mock GPU 1".to_string(),
                total_vram_mib: 8192,
                used_vram_mib: 512,
                free_vram_mib: 7680,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
        ];
        let gpus_clone = gpus.clone();
        let guards = AgentPathGuards::new(vec![dir.path().to_path_buf()], Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(old_bin),
            Arc::new(move || gpus_clone.clone()),
        )
        .expect("provider");

        // Pre-v0.3.3 binary: capability is false, pooled preflight is Red with guidance,
        // and pooled prepare_deploy fails with 400 InvalidFlag (NOT 422).
        assert!(!provider.supports_multi_gpu_devices());
        let pf_old = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                model_path: model_file.display().to_string(),
                max_seq_len: 32768,
                engram: EngramSelection::None,
            })
            .expect("old preflight");
        assert_eq!(pf_old.level, PreflightLevel::Red);
        assert_eq!(pf_old.gpu_indices, vec![0, 1]);
        assert!(pf_old.message.contains("v0.3.3+"));

        let deploy_old = provider.prepare_deploy(DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_file.display().to_string(),
            model_name: "big".to_string(),
            gpu_index: 0,
            gpu_indices: vec![0, 1],
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        });
        assert!(matches!(
            deploy_old,
            Err(DeployError::Other(SwitchboardError::InvalidFlag { ref flag, .. }))
            if flag == "gpu_indices"
        ));

        // Hot-switch to v0.3.3+ binary supporting `--devices`:
        provider.set_configured_bin(Some(new_bin));
        assert!(provider.supports_multi_gpu_devices());
        let pf_new = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                model_path: model_file.display().to_string(),
                max_seq_len: 32768,
                engram: EngramSelection::None,
            })
            .expect("new preflight");
        assert_eq!(pf_new.level, PreflightLevel::Green);
        assert_eq!(pf_new.gpu_total_mib, 16384);
        assert_eq!(pf_new.gpu_indices, vec![0, 1]);

        let prepared = provider
            .prepare_deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_file.display().to_string(),
                model_name: "big".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 32768,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .expect("prepared multi-gpu deploy");
        let cfg = build_invram_run_config(
            &prepared.canonical_model_path,
            &prepared.canonical_engram,
            prepared.canonical_cubin_dir.as_deref(),
            &prepared.request,
            18110,
        );
        let argv = build_serve_argv(&cfg, None).expect("argv");
        assert!(argv.windows(2).any(|w| w == ["--devices", "0,1"]));
        assert!(!argv.iter().any(|a| a == "--device"));

        // Missing GPU index returns 404 NotFound.
        let missing = provider.preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: vec![0, 9],
            model_path: model_file.display().to_string(),
            max_seq_len: 32768,
            engram: EngramSelection::None,
        });
        assert!(matches!(missing, Err(SwitchboardError::NotFound(_))));
    }

    #[test]
    fn auto_max_seq_len_preflight_health_sync_and_reconfigure_serde() {
        use tempfile::TempDir;

        let dir = TempDir::new().expect("tempdir");
        let model_file = dir.path().join("demo.g8d");
        std::fs::write(&model_file, vec![0u8; 4096]).expect("write model");

        let gpus = vec![GpuTelemetry {
            index: 0,
            name: "Mock 12GB".to_string(),
            total_vram_mib: 12288,
            used_vram_mib: 512,
            free_vram_mib: 11776,
            temperature_c: None,
            power_watts: None,
            util_pct: None,
            is_unified_memory: false,
        }];
        let guards = AgentPathGuards::new(vec![dir.path().to_path_buf()], Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            None,
            Arc::new(move || gpus.clone()),
        )
        .expect("provider");

        // Auto KV preflight uses the 32 MiB floor and annotates message.
        let pf = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_file.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("auto preflight");
        assert_eq!(pf.level, PreflightLevel::Green);
        assert_eq!(pf.estimated_kv_mib, 32);
        assert!(pf.message.contains("[auto KV sizing (--max-seq-len auto)]"));

        // ReconfigureWorkerRequest deserializes `"auto"` as Some(0) and null/omitted as None.
        let reconf_auto: ReconfigureWorkerRequest =
            serde_json::from_str(r#"{"worker_id":"w-1","max_seq_len":"auto"}"#).expect("auto");
        assert_eq!(reconf_auto.max_seq_len, Some(0));
        let reconf_num: ReconfigureWorkerRequest =
            serde_json::from_str(r#"{"worker_id":"w-1","max_seq_len":"16384"}"#).expect("num");
        assert_eq!(reconf_num.max_seq_len, Some(16384));
        let reconf_none: ReconfigureWorkerRequest =
            serde_json::from_str(r#"{"worker_id":"w-1"}"#).expect("none");
        assert_eq!(reconf_none.max_seq_len, None);

        // apply_health_stats syncs live max_seq_len onto WorkerInfo without altering launch_config.
        let mut launch_cfg = InvramRunConfig::new(model_file, 0, 18100, "demo");
        launch_cfg.max_seq_len = MAX_SEQ_LEN_AUTO;
        let mut info = dummy_worker_info("w-auto", 18100, WorkerState::Booting);
        info.max_seq_len = MAX_SEQ_LEN_AUTO;
        info.capabilities.max_seq_len = MAX_SEQ_LEN_AUTO;

        let stats = InvramHealthStats {
            status: "ok".to_string(),
            max_seq_len: 16384,
            vram_weights_mib: 6144.0,
            vram_kv_mib: 64.0,
            ..InvramHealthStats::default()
        };
        apply_health_stats(&mut info, &stats);
        assert_eq!(info.max_seq_len, 16384);
        assert_eq!(info.capabilities.max_seq_len, 16384);
        assert_eq!(launch_cfg.max_seq_len, MAX_SEQ_LEN_AUTO);
        let argv = build_serve_argv(&launch_cfg, None).expect("argv");
        assert!(argv.windows(2).any(|w| w == ["--max-seq-len", "auto"]));
    }

    fn write_synthetic_g8d_header(path: &Path, gpu_mib: u64) {
        let nbytes = gpu_mib * 1024 * 1024;
        let hdr_json = format!(r#"{{"tensors":{{"blk.0.weight":{{"nbytes":{nbytes}}}}}}}"#);
        let hdr_bytes = hdr_json.as_bytes();
        let mut buf = Vec::with_capacity(16 + hdr_bytes.len());
        buf.extend_from_slice(b"G8D1");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr_bytes);
        std::fs::write(path, buf).expect("write synthetic g8d header");
    }

    #[test]
    fn tier_matched_g8d_elastic_host_ram_spill_allows_12gb_pack_and_rejects_oversize() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tempfile::TempDir;

        let dir = TempDir::new().expect("tempdir");
        let model_12g = dir.path().join("tier12g.g8d");
        let model_27g = dir.path().join("oversize27g.g8d");
        let mock_bin = dir.path().join("invram-run");
        write_synthetic_g8d_header(&model_12g, 11_821);
        write_synthetic_g8d_header(&model_27g, 26_700);
        std::fs::write(&mock_bin, b"mock-invram-run").expect("write mock bin");

        let used_mib = Arc::new(AtomicU64::new(382));
        let used_for_telemetry = Arc::clone(&used_mib);
        let guards = AgentPathGuards::new(vec![dir.path().to_path_buf()], Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin),
            Arc::new(move || {
                let u = used_for_telemetry.load(Ordering::Relaxed);
                vec![GpuTelemetry {
                    index: 0,
                    name: "Mock 12GB GPU".to_string(),
                    total_vram_mib: 12_288,
                    used_vram_mib: u,
                    free_vram_mib: 12_288u64.saturating_sub(u),
                    temperature_c: None,
                    power_watts: None,
                    util_pct: None,
                    is_unified_memory: false,
                }]
            }),
        )
        .expect("provider");

        // 1a. 11,821 MiB .g8d on 12,288 MiB GPU with 382 MiB used VRAM (tight >= 0 margin at 4K/auto AND spill at 32K) -> Amber & prepare_deploy succeeds!
        let pf_382_auto = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_12g.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("preflight 382 auto");
        assert_eq!(pf_382_auto.estimated_weights_mib, 11_821);
        assert_eq!(pf_382_auto.level, PreflightLevel::Amber);
        assert!(pf_382_auto.projected_free_mib >= 0);
        assert!(pf_382_auto.message.contains("Tight VRAM fit on GPU 0"));

        let pf_382_32k = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_12g.display().to_string(),
                max_seq_len: 32_768,
                engram: EngramSelection::None,
            })
            .expect("preflight 382 32k");
        assert_eq!(pf_382_32k.level, PreflightLevel::Amber);
        assert!(pf_382_32k.projected_free_mib < 0);
        assert!(
            pf_382_32k
                .message
                .contains("Fits on GPU 0 via invram-run elastic host-RAM spill")
        );

        let prep_382 = provider
            .prepare_deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_12g.display().to_string(),
                model_name: "tier12g".to_string(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 32_768,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .expect("prepare_deploy must succeed at 382 MiB used VRAM");
        assert_eq!(prep_382.preflight.level, PreflightLevel::Amber);

        // 1b. 11,821 MiB .g8d on 12,288 MiB GPU with 1,200 MiB used VRAM -> Amber & prepare_deploy succeeds!
        used_mib.store(1_200, Ordering::Relaxed);
        let pf_1200 = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_12g.display().to_string(),
                max_seq_len: 32_768,
                engram: EngramSelection::None,
            })
            .expect("preflight 1200 32k");
        assert_eq!(pf_1200.level, PreflightLevel::Amber);
        assert!(pf_1200.projected_free_mib < 0);
        assert!(
            pf_1200
                .message
                .contains("Fits on GPU 0 via invram-run elastic host-RAM spill")
        );

        let prep_1200 = provider
            .prepare_deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_12g.display().to_string(),
                model_name: "tier12g".to_string(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 32_768,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .expect("prepare_deploy must succeed at 1,200 MiB used VRAM");
        assert_eq!(prep_1200.preflight.level, PreflightLevel::Amber);

        // 2. Oversize 26,700 MiB .g8d on 12,288 MiB GPU -> still Red (422 PreflightRed)!
        used_mib.store(382, Ordering::Relaxed);
        let pf_oversize = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_27g.display().to_string(),
                max_seq_len: 32_768,
                engram: EngramSelection::None,
            })
            .expect("preflight oversize");
        assert_eq!(pf_oversize.estimated_weights_mib, 26_700);
        assert_eq!(pf_oversize.level, PreflightLevel::Red);

        let reject_oversize = provider.prepare_deploy(DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_27g.display().to_string(),
            model_name: "oversize27g".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32_768,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        });
        assert!(matches!(reject_oversize, Err(DeployError::PreflightRed(_))));
    }

    #[test]
    fn ord031_free_vram_anchored_estimator_and_single_gpu_only_elastic_spill() {
        use tempfile::TempDir;

        // 1. Verify `effective_unavailable_vram_mib` across 8 GB / 12 GB / 24 GB driver-carveout tiers
        //    plus `free_vram_mib == 0` full-exhaustion accounting (`ORD-032`).
        let mk_gpu = |index: u32, total: u64, used: u64, free: u64| GpuTelemetry {
            index,
            name: format!("Mock GPU {index}"),
            total_vram_mib: total,
            used_vram_mib: used,
            free_vram_mib: free,
            temperature_c: None,
            power_watts: None,
            util_pct: None,
            is_unified_memory: false,
        };

        let g_8g = mk_gpu(0, 8_192, 6, 7_840);
        let g_12g_a = mk_gpu(0, 12_288, 4, 11_895);
        let g_12g_b = mk_gpu(0, 12_288, 4, 11_906);
        let g_24g = mk_gpu(0, 24_576, 12, 24_120);
        let g_zero_free = mk_gpu(0, 12_288, 512, 0);
        let g_over_committed = mk_gpu(0, 2_048, 2_400, 0);

        assert_eq!(effective_unavailable_vram_mib(&g_8g), 352);
        assert_eq!(effective_unavailable_vram_mib(&g_12g_a), 393);
        assert_eq!(effective_unavailable_vram_mib(&g_12g_b), 382);
        assert_eq!(effective_unavailable_vram_mib(&g_24g), 456);
        assert_eq!(effective_unavailable_vram_mib(&g_zero_free), 12_288);
        assert_eq!(effective_unavailable_vram_mib(&g_over_committed), 2_400);

        // Exact math check #1: total=12288, used=4, free=11895, weights=11943, kv=32 -> projected_free_mib = -80 (NEVER +309!).
        let eval_neg80 = VramPreflightResponse::evaluate(
            0,
            g_12g_a.total_vram_mib,
            effective_unavailable_vram_mib(&g_12g_a),
            11_943,
            32,
            Vec::new(),
        );
        assert_eq!(eval_neg80.currently_used_mib, 393);
        assert_eq!(eval_neg80.projected_total_mib, 12_368);
        assert_eq!(eval_neg80.projected_free_mib, -80);
        assert_eq!(eval_neg80.level, PreflightLevel::Red);

        // Exact math check #2: total=12288, used=4, free=11906, 12GB .g8d (11821 + 32 = 11853)
        // -> effective_unavailable=382, projected_total=12235, projected_free=+53, single-GPU .g8d Amber & deployable!
        let dir = TempDir::new().expect("tempdir");
        let model_12g = dir.path().join("prime12g.g8d");
        let model_4g = dir.path().join("small4g.g8d");
        let model_23g = dir.path().join("pooled23g.g8d");
        write_synthetic_g8d_header(&model_12g, 11_821);
        write_synthetic_g8d_header(&model_4g, 4_000);
        write_synthetic_g8d_header(&model_23g, 23_800);

        let mock_bin = dir.path().join("invram-run");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(
                &mock_bin,
                "#!/bin/sh\necho 'usage: invram-run --device N --devices 0,1'\n",
            )
            .expect("write mock bin");
            std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        #[cfg(not(unix))]
        {
            std::fs::write(&mock_bin, b"mock").expect("write mock bin");
        }

        let gpu_snapshot = Arc::new(Mutex::new(vec![g_12g_b.clone()]));
        let gpu_reader = Arc::clone(&gpu_snapshot);
        let guards = AgentPathGuards::new(vec![dir.path().to_path_buf()], Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin),
            Arc::new(move || gpu_reader.lock().clone()),
        )
        .expect("provider");

        let pf_prime = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: model_12g.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("preflight prime 12g");
        assert_eq!(pf_prime.currently_used_mib, 382);
        assert_eq!(pf_prime.estimated_weights_mib, 11_821);
        assert_eq!(pf_prime.estimated_kv_mib, 32);
        assert_eq!(pf_prime.projected_total_mib, 12_235);
        assert_eq!(pf_prime.projected_free_mib, 53);
        assert_eq!(pf_prime.level, PreflightLevel::Amber);

        provider
            .prepare_deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_12g.display().to_string(),
                model_name: "prime12g".to_string(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: MAX_SEQ_LEN_AUTO,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .expect("single-GPU 12GB .g8d with +53 MiB free margin must be deployable");

        // 2. Single-GPU-only .g8d elastic spill guard (Codex High #2):
        //    Multi-GPU pooled deployments MUST stay Red (HTTP 422) whenever any selected GPU
        //    has < 256 MiB free (e.g. 128 MiB) or pooled projected_free_mib < 256 * n!
        #[cfg(unix)]
        {
            assert!(provider.supports_multi_gpu_devices());
            *gpu_snapshot.lock() = vec![
                mk_gpu(0, 12_288, 10, 11_896),
                mk_gpu(1, 12_288, 11_778, 128),
            ];
            let pf_pooled_tight_gpu = provider
                .preflight(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: vec![0, 1],
                    model_path: model_4g.display().to_string(),
                    max_seq_len: MAX_SEQ_LEN_AUTO,
                    engram: EngramSelection::None,
                })
                .expect("pooled tight per-gpu preflight");
            assert_eq!(
                pf_pooled_tight_gpu.level,
                PreflightLevel::Red,
                "multi-GPU pooling must never override min_per_gpu_free_mib < 256 via elastic spill"
            );
            assert!(matches!(
                provider.prepare_deploy(DeployRequest {
                    provider: ProviderKind::InvramNative,
                    model_path: model_4g.display().to_string(),
                    model_name: "small4g".to_string(),
                    gpu_index: 0,
                    gpu_indices: vec![0, 1],
                    slot: None,
                    engram: EngramSelection::None,
                    max_seq_len: MAX_SEQ_LEN_AUTO,
                    mtp: true,
                    mtp_k: None,
                    mtp_vocab_limit: None,
                    no_think: false,
                    cubin_dir: None,
                    allow_multi_model: true,
                }),
                Err(DeployError::PreflightRed(_))
            ));

            *gpu_snapshot.lock() = vec![
                mk_gpu(0, 12_288, 4, 11_906),
                mk_gpu(1, 12_288, 4, 11_906),
            ];
            let pf_pooled_over = provider
                .preflight(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: vec![0, 1],
                    model_path: model_23g.display().to_string(),
                    max_seq_len: MAX_SEQ_LEN_AUTO,
                    engram: EngramSelection::None,
                })
                .expect("pooled aggregate overflow preflight");
            assert_eq!(
                pf_pooled_over.level,
                PreflightLevel::Red,
                "multi-GPU pooling must never apply single-GPU host-RAM spill promotion"
            );
        }
    }

    #[test]
    fn zero_free_vram_mib_never_restores_driver_reserved_memory() {
        use tempfile::TempDir;

        let root = TempDir::new().expect("tempdir");
        let model = root.path().join("small.g8d");
        write_synthetic_g8d_header(&model, 256);

        let margin = |free: u64| {
            let guards = AgentPathGuards::new(vec![root.path().to_path_buf()], Vec::new(), None);
            let provider = InvramNativeProvider::with_gpu_telemetry(
                guards,
                None,
                Arc::new(move || {
                    vec![GpuTelemetry {
                        index: 0,
                        name: "8 GiB example".to_string(),
                        total_vram_mib: 8188,
                        used_vram_mib: 8188 - 389 - free,
                        free_vram_mib: free,
                        temperature_c: None,
                        power_watts: None,
                        util_pct: None,
                        is_unified_memory: false,
                    }]
                }),
            )
            .expect("provider");
            let pf = provider
                .preflight(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    model_path: model.display().to_string(),
                    max_seq_len: 4096,
                    engram: EngramSelection::None,
                })
                .expect("preflight");
            (
                pf.projected_free_mib,
                (pf.estimated_weights_mib + pf.estimated_kv_mib) as i64,
            )
        };

        let (one, needed) = margin(1);
        let (zero, same_needed) = margin(0);
        assert_eq!(needed, same_needed);
        assert_eq!(one, 1 - needed);
        assert_eq!(
            zero, -needed,
            "At 1 MiB free the margin was {one} MiB. At 0 MiB free it rose to {zero} MiB."
        );
        assert!(zero < one);
    }

    fn write_g8d1_header_with_json(path: &Path, hdr_json: &str) {
        let hdr_bytes = hdr_json.as_bytes();
        let mut buf = Vec::with_capacity(16 + hdr_bytes.len());
        buf.extend_from_slice(b"G8D1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr_bytes);
        std::fs::write(path, buf).expect("write G8D1 test file");
    }

    #[test]
    fn ord035_runner_pack_compatibility_gate_blocks_legacy_and_corrupt_packs_before_elastic_spill()
    {
        use std::io::Write;
        use tempfile::TempDir;

        let dir = TempDir::new().expect("tempdir");
        let mock_bin = dir.path().join("invram-run");
        std::fs::write(&mock_bin, b"mock-invram-run").expect("write mock bin");

        // Exact RTX 4060 8 GB repro (`8,188 MiB` total, `6 MiB` used, `7,793 MiB` free).
        let rtx4060 = GpuTelemetry {
            index: 0,
            name: "NVIDIA GeForce RTX 4060".to_string(),
            total_vram_mib: 8_188,
            used_vram_mib: 6,
            free_vram_mib: 7_793,
            temperature_c: Some(41),
            power_watts: Some(18.0),
            util_pct: Some(1),
            is_unified_memory: false,
        };

        // 1. Legacy `G8D\0` (`8,831 MiB` sparse file — exact repro of `Qwen4-35B-A3B-8GB-v1.2.g8d`)
        //    would fit inside `8,188 + 1,637 = 9,825 MiB` elastic spill ceiling if unchecked,
        //    but MUST return `PreflightLevel::Red` (`"Incompatible legacy pre-v0.3.0"`) & `PreflightRed`!
        let legacy_v02 = dir.path().join("Qwen4-35B-A3B-8GB-v1.2.g8d");
        {
            let mut f = std::fs::File::create(&legacy_v02).expect("create legacy g8d");
            f.write_all(b"G8D\0\x02\x00\x00\x00legacy_v02_header")
                .expect("write magic");
            f.set_len(8_831 * 1024 * 1024)
                .expect("sparse set_len 8831 MiB");
        }

        // 2. `G8D1` with unsupported `"__codebook__/vq1_legacy_test"` key -> `Red` & `PreflightRed`.
        let unsupported_codebook = dir.path().join("legacy-codebook.g8d");
        write_g8d1_header_with_json(
            &unsupported_codebook,
            r#"{"format_version":1,"tensors":{"__codebook__/vq1_legacy_test":{"nbytes":4096},"blk.0.weight":{"nbytes":536870912}}}"#,
        );

        // 3. Truncated `G8D1`, Git LFS pointer `.g8d`, misnamed `GGUF` `.g8d`, HTML error stub,
        //    direct `.gguf` file, `.safetensors`-only dir, and sharded manifest traversal.
        let truncated_short = dir.path().join("truncated-short.g8d");
        std::fs::write(&truncated_short, b"G8D1\x01\x00\x00\x00").expect("write short G8D1");

        let truncated_payload = dir.path().join("truncated-payload.g8d");
        {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"G8D1");
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&512u64.to_le_bytes());
            buf.extend_from_slice(b"{\"tensors\":{");
            std::fs::write(&truncated_payload, buf).expect("write truncated payload");
        }

        let lfs_pointer = dir.path().join("pointer.g8d");
        std::fs::write(
            &lfs_pointer,
            b"version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 9259999999\n",
        )
        .expect("write lfs pointer");

        let misnamed_gguf = dir.path().join("misnamed.g8d");
        std::fs::write(&misnamed_gguf, b"GGUF\x03\x00\x00\x00mock_gguf_payload")
            .expect("write misnamed gguf");

        let html_error_stub = dir.path().join("http_error.g8d");
        std::fs::write(
            &html_error_stub,
            b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>",
        )
        .expect("write html stub");

        let plain_gguf = dir.path().join("qwen-7b-q4_k_m.gguf");
        std::fs::write(&plain_gguf, b"GGUF\x03\x00\x00\x00valid_gguf").expect("write plain gguf");

        let safetensors_dir = dir.path().join("pre_v03_safetensors_repo");
        std::fs::create_dir_all(&safetensors_dir).expect("mkdir safetensors_dir");
        std::fs::write(
            safetensors_dir.join("config.json"),
            r#"{"model_type":"qwen2"}"#,
        )
        .expect("write config.json");
        std::fs::write(
            safetensors_dir.join("model.safetensors"),
            vec![0u8; 4096],
        )
        .expect("write model.safetensors");

        let legacy_py_dir = dir.path().join("legacy_py_pack");
        std::fs::create_dir_all(&legacy_py_dir).expect("mkdir legacy_py_dir");
        std::fs::write(legacy_py_dir.join("modeling_custom.py"), b"# legacy loader")
            .expect("write legacy py");
        std::fs::write(legacy_py_dir.join("weights.g8d"), vec![0u8; 4096])
            .expect("write non-g8d1 weights");

        let bad_manifest_dir = dir.path().join("bad_sharded");
        std::fs::create_dir_all(&bad_manifest_dir).expect("mkdir bad_manifest_dir");
        std::fs::write(
            bad_manifest_dir.join("sharded_manifest.json"),
            r#"{"shards":["../Qwen4-35B-A3B-8GB-v1.2.g8d"]}"#,
        )
        .expect("write traversal manifest");

        // 4. Valid `G8D1` with public `PPA #1` keys `"__codebook__/vq1_g4d_256"` & `"__codebook__/vq1_g8d_256"`
        //    (plus `"__codebook__/vq1_g2d_64"` & `"__codebook__/vq1_g4d_64"`), and valid sharded manifest.
        let valid_g8d1 = dir.path().join("valid-v035-8gb.g8d");
        let valid_nbytes = 4_096u64 * 1024 * 1024;
        write_g8d1_header_with_json(
            &valid_g8d1,
            &format!(
                r#"{{"format_version":1,"tensors":{{"__codebook__/vq1_g2d_64":{{"nbytes":512}},"__codebook__/vq1_g4d_256":{{"nbytes":2048}},"__codebook__/vq1_g4d_64":{{"nbytes":512}},"__codebook__/vq1_g8d_256":{{"nbytes":4096}},"blk.0.weight":{{"nbytes":{valid_nbytes}}}}}}}"#
            ),
        );

        let valid_sharded_dir = dir.path().join("valid_sharded");
        std::fs::create_dir_all(&valid_sharded_dir).expect("mkdir valid_sharded_dir");
        write_g8d1_header_with_json(
            &valid_sharded_dir.join("shard_00.g8d"),
            r#"{"format_version":1,"tensors":{"__codebook__/vq1_g4d_256":{"nbytes":2048},"__codebook__/vq1_g8d_256":{"nbytes":4096},"blk.0.weight":{"nbytes":268435456}}}"#,
        );
        std::fs::write(
            valid_sharded_dir.join("sharded_manifest.json"),
            r#"{"shards":[{"file":"shard_00.g8d"}]}"#,
        )
        .expect("write valid sharded manifest");

        let guards = AgentPathGuards::new(vec![dir.path().to_path_buf()], Vec::new(), None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin),
            Arc::new(move || vec![rtx4060.clone()]),
        )
        .expect("provider");

        let mk_deploy = |p: &Path| DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: p.display().to_string(),
            model_name: "compat-test".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: MAX_SEQ_LEN_AUTO,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };

        // Check 1: Legacy `G8D\0` 8,831 MiB on 8,188 MiB RTX 4060 -> Red & PreflightRed!
        let pf_v02 = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: legacy_v02.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("preflight legacy G8D\\0");
        assert_eq!(pf_v02.estimated_weights_mib, 8_831);
        assert_eq!(pf_v02.level, PreflightLevel::Red);
        assert!(
            pf_v02.message.contains("Incompatible legacy pre-v0.3.0"),
            "unexpected message: {}",
            pf_v02.message
        );
        match provider.prepare_deploy(mk_deploy(&legacy_v02)) {
            Err(DeployError::PreflightRed(red)) => {
                assert_eq!(red.level, PreflightLevel::Red);
                assert!(red.message.contains("Incompatible legacy pre-v0.3.0"));
            }
            other => panic!("expected PreflightRed for legacy G8D\\0, got {other:?}"),
        }

        // Check 2: `G8D1` with unsupported `__codebook__/vq1_legacy_test` -> Red & PreflightRed!
        let pf_cb = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: unsupported_codebook.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("preflight unsupported codebook");
        assert_eq!(pf_cb.level, PreflightLevel::Red);
        assert!(pf_cb.message.contains("Incompatible legacy pre-v0.3.0"));
        assert!(matches!(
            provider.prepare_deploy(mk_deploy(&unsupported_codebook)),
            Err(DeployError::PreflightRed(_))
        ));

        // Check 3: Truncated G8D1, LFS pointer, misnamed GGUF, HTML error stub, .safetensors dir,
        // legacy Python loader dir, and traversal manifest -> all Red & PreflightRed!
        for (bad_path, expected_substr) in [
            (&truncated_short, "Corrupt or truncated G8D1 header"),
            (&truncated_payload, "Corrupt or truncated G8D1 header"),
            (&lfs_pointer, "Incomplete download:"),
            (&misnamed_gguf, "Incompatible format:"),
            (&html_error_stub, "Corrupt download:"),
            (&safetensors_dir, "Incompatible pre-v0.3.0 Safetensors directory"),
            (&legacy_py_dir, "Incompatible legacy pre-v0.3.0"),
            (&bad_manifest_dir, "path traversal is forbidden"),
        ] {
            let pf_bad = provider
                .preflight(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    model_path: bad_path.display().to_string(),
                    max_seq_len: MAX_SEQ_LEN_AUTO,
                    engram: EngramSelection::None,
                })
                .expect("preflight bad pack");
            assert_eq!(
                pf_bad.level,
                PreflightLevel::Red,
                "expected Red for {}: {pf_bad:?}",
                bad_path.display()
            );
            assert!(
                pf_bad.message.contains(expected_substr),
                "expected `{expected_substr}` in `{}` for {}",
                pf_bad.message,
                bad_path.display()
            );
            assert!(matches!(
                provider.prepare_deploy(mk_deploy(bad_path)),
                Err(DeployError::PreflightRed(_))
            ));
        }

        // Passing a `.gguf` file directly to `provider: InvramNative` `prepare_deploy` -> PreflightRed (422).
        match provider.prepare_deploy(mk_deploy(&plain_gguf)) {
            Err(DeployError::PreflightRed(red)) => {
                assert_eq!(red.level, PreflightLevel::Red);
                assert!(red.message.contains("Incompatible model format"));
            }
            other => panic!("expected PreflightRed for .gguf on InvramNative, got {other:?}"),
        }

        // Check 4: Valid `G8D1` and valid sharded manifest pass cleanly!
        assert!(check_invram_runner_pack_compatibility(&valid_g8d1).is_ok());
        assert!(check_invram_runner_pack_compatibility(&valid_sharded_dir).is_ok());
        assert!(
            check_invram_runner_pack_compatibility(&valid_sharded_dir.join("sharded_manifest.json"))
                .is_ok()
        );

        let pf_valid = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: valid_g8d1.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("preflight valid G8D1");
        assert_eq!(pf_valid.level, PreflightLevel::Green);
        let prepared_valid = provider
            .prepare_deploy(mk_deploy(&valid_g8d1))
            .expect("valid G8D1 must prepare_deploy cleanly");
        assert_eq!(prepared_valid.preflight.level, PreflightLevel::Green);
    }
}
