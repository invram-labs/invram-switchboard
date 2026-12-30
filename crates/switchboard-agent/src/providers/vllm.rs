//! OpenAI-compatible Magnitude / `vLLM` / LM Studio / Jan / SGLang / LocalAI /
//! KoboldCpp / Exo attach provider (`REQ-22`, `ORD-013`, `ORD-016`).
//!
//! When `SWITCHBOARD_VLLM_URL` is explicitly set, probes that endpoint. When unset,
//! concurrently probes common loopback OpenAI-compatible runtime endpoints
//! (`:10100/inference` Magnitude, `:8000` vLLM, `:1234` LM Studio, `:1337` Jan,
//! `:30000` SGLang, `:5000` LocalAI/TabbyAPI, `:5001` KoboldCpp, `:52415` Exo)
//! with a `250ms` timeout and sets each discovered model's `path` to the
//! responding base URL (preserving sub-paths such as `/inference`) for 1-click attach.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures_util::future::join_all;
use parking_lot::{Mutex, RwLock};
use reqwest::Client;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, normalize_gpu_indices, DeployRequest,
    DiscoveredModel, GpuTelemetry, ProbeRequest, ProbeResponse, SwitchEngramRequest,
    UnloadResponse, WorkerInfo, WorkerState,
};
use switchboard_core::invram_flags::EngramSelection;
use switchboard_core::provider::{ModelProvider, ProviderCapabilities, ProviderKind};
use switchboard_core::SwitchboardError;
use uuid::Uuid;

use crate::inventory::compute_safetensors_dir_bytes;
use crate::platform::{self, SupervisedChild};
use crate::port_pool::{ManagedPortPool, PortLease};
use crate::providers::{
    build_non_pooling_client, looks_like_vision_model, parse_endpoint_url, query_openai_models,
    run_openai_probe_prompt, unix_time_ms, EXTERNAL_DISCOVERY_TIMEOUT, EXTERNAL_PROBE_TIMEOUT,
};
use crate::security::AgentPathGuards;

const DEFAULT_VLLM_URL: &str = "http://127.0.0.1:8000";
const VLLM_BOOT_TIMEOUT_SECS: u64 = 180;
const VLLM_UNLOAD_GRACE: Duration = Duration::from_secs(3);
const BYTES_PER_MIB: u64 = 1024 * 1024;
const MULTI_PORT_PROBE_URLS: &[&str] = &[
    "http://127.0.0.1:10100/inference", // Magnitude
    "http://127.0.0.1:8000",            // vLLM
    "http://127.0.0.1:1234",            // LM Studio
    "http://127.0.0.1:1337",            // Jan
    "http://127.0.0.1:30000",           // SGLang
    "http://127.0.0.1:5000",            // LocalAI / TabbyAPI
    "http://127.0.0.1:5001",            // KoboldCpp
    "http://127.0.0.1:52415",           // Exo
];
const MULTI_PORT_DISCOVERY_TIMEOUT: Duration = Duration::from_millis(250);

type GpuTelemetryFn = Arc<dyn Fn() -> Vec<GpuTelemetry> + Send + Sync>;

#[cfg(test)]
type VllmSpawnOverrideFn = Arc<
    dyn Fn(&Path, &[String], &[(String, String)]) -> Result<SupervisedChild, SwitchboardError>
        + Send
        + Sync,
>;

struct ManagedVllmRuntime {
    guards: AgentPathGuards,
    port_pool: Arc<ManagedPortPool>,
    configured_bin: Option<PathBuf>,
}

struct TrackedVllmWorker {
    info: RwLock<WorkerInfo>,
    base_url: String,
    is_managed: bool,
    port_lease: Mutex<Option<PortLease>>,
    child: tokio::sync::Mutex<Option<SupervisedChild>>,
}

struct VllmChildKillOnDrop<'a> {
    workers: &'a RwLock<HashMap<String, Arc<TrackedVllmWorker>>>,
    worker_id: String,
    entry: Arc<TrackedVllmWorker>,
    armed: bool,
}

impl Drop for VllmChildKillOnDrop<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.workers.write().remove(&self.worker_id);
        if let Ok(mut child_guard) = self.entry.child.try_lock() {
            let _ = child_guard.take();
        }
        let _ = self.entry.port_lease.lock().take();
    }
}

/// External & optional managed local `ModelProvider` adapter for OpenAI-compatible
/// `vLLM`, LM Studio, SGLang, and LocalAI/TabbyAPI endpoints.
pub struct VllmProvider {
    base_url: String,
    probe_urls: Vec<String>,
    explicit_endpoint: bool,
    discovery_timeout: Duration,
    managed: Option<ManagedVllmRuntime>,
    gpu_telemetry: GpuTelemetryFn,
    http_client: Client,
    workers: RwLock<HashMap<String, Arc<TrackedVllmWorker>>>,
    #[cfg(test)]
    spawn_override: Option<VllmSpawnOverrideFn>,
}

impl VllmProvider {
    /// Construct a `VllmProvider` from `SWITCHBOARD_VLLM_URL`.
    ///
    /// When `SWITCHBOARD_VLLM_URL` is unset or empty, automatically probes
    /// `:10100/inference`, `:8000`, `:1234`, `:1337`, `:30000`, `:5000`, `:5001`,
    /// and `:52415` concurrently with a `250ms` timeout, keeping `DEFAULT_VLLM_URL`
    /// (`http://127.0.0.1:8000`) as fallback `base_url`.
    pub fn from_env() -> Result<Self, SwitchboardError> {
        if let Some(raw) = std::env::var("SWITCHBOARD_VLLM_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            return Self::with_base_url(raw);
        }

        let probe_urls = MULTI_PORT_PROBE_URLS
            .iter()
            .map(|u| (*u).to_string())
            .collect();
        let mut provider = Self::with_probe_urls(probe_urls, MULTI_PORT_DISCOVERY_TIMEOUT)?;
        provider.base_url = DEFAULT_VLLM_URL.to_string();
        provider.explicit_endpoint = false;
        Ok(provider)
    }

    /// Construct a `VllmProvider` targeting a single explicit OpenAI-compatible URL.
    pub fn with_base_url(raw_url: String) -> Result<Self, SwitchboardError> {
        let (base_url, _, _) = parse_endpoint_url(&raw_url)?;
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            probe_urls: vec![base_url.clone()],
            base_url,
            explicit_endpoint: true,
            discovery_timeout: EXTERNAL_DISCOVERY_TIMEOUT,
            managed: None,
            gpu_telemetry: Arc::new(platform::collect_gpu_telemetry),
            http_client,
            workers: RwLock::new(HashMap::new()),
            #[cfg(test)]
            spawn_override: None,
        })
    }

    /// Construct a `VllmProvider` probing an explicit list of loopback OpenAI URLs.
    pub fn with_probe_urls(
        raw_urls: Vec<String>,
        discovery_timeout: Duration,
    ) -> Result<Self, SwitchboardError> {
        let mut normalized = Vec::with_capacity(raw_urls.len());
        for raw in raw_urls {
            let (norm, _, _) = parse_endpoint_url(&raw)?;
            normalized.push(norm);
        }
        let base_url = normalized
            .first()
            .cloned()
            .unwrap_or_else(|| DEFAULT_VLLM_URL.to_string());
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            base_url,
            probe_urls: normalized,
            explicit_endpoint: false,
            discovery_timeout,
            managed: None,
            gpu_telemetry: Arc::new(platform::collect_gpu_telemetry),
            http_client,
            workers: RwLock::new(HashMap::new()),
            #[cfg(test)]
            spawn_override: None,
        })
    }

    /// Enable managed local `vllm serve` spawning for allow-listed local model
    /// directories using `guards`, `port_pool` (`18100..=18199`), and optional
    /// explicit `vllm` executable path (`SWITCHBOARD_VLLM_BIN`).
    #[must_use]
    pub fn with_managed_runtime(
        mut self,
        guards: AgentPathGuards,
        port_pool: Arc<ManagedPortPool>,
        configured_bin: Option<PathBuf>,
    ) -> Self {
        self.managed = Some(ManagedVllmRuntime {
            guards,
            port_pool,
            configured_bin,
        });
        self
    }

    /// Override GPU telemetry collection (useful in unit tests).
    #[must_use]
    pub fn with_gpu_telemetry(mut self, gpu_telemetry: GpuTelemetryFn) -> Self {
        self.gpu_telemetry = gpu_telemetry;
        self
    }

    /// Number of tracked `vLLM` workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.read().len()
    }

    /// Returns `true` if `worker_id` is owned by this provider.
    #[must_use]
    pub fn has_worker(&self, worker_id: &str) -> bool {
        self.workers.read().contains_key(worker_id)
    }

    /// Resolve the upstream base URL for a tracked `vLLM` worker.
    #[must_use]
    pub fn worker_base_url(&self, worker_id: &str) -> Option<String> {
        self.workers
            .read()
            .get(worker_id)
            .map(|w| w.base_url.clone())
    }

    /// Probe worker health and optionally run a short completion check.
    pub async fn probe_worker(&self, req: ProbeRequest) -> Result<ProbeResponse, SwitchboardError> {
        let tracked = self
            .workers
            .read()
            .get(&req.worker_id)
            .cloned()
            .ok_or_else(|| {
                SwitchboardError::NotFound(format!("worker `{}` not found", req.worker_id))
            })?;

        let started = Instant::now();
        let wanted = tracked.info.read().model_name.clone();
        let healthy = query_openai_models(
            &self.http_client,
            &tracked.base_url,
            ProviderKind::Vllm,
            EXTERNAL_PROBE_TIMEOUT,
        )
        .await
        .is_ok_and(|models| tracked.is_managed || models.iter().any(|m| m.id == wanted));

        let model_name = {
            let mut info = tracked.info.write();
            info.state = if healthy {
                WorkerState::Healthy
            } else {
                WorkerState::Failed
            };
            info.model_name.clone()
        };

        let sample_output = if healthy {
            if let Some(prompt) = req.prompt.as_deref() {
                run_openai_probe_prompt(&self.http_client, &tracked.base_url, &model_name, prompt)
                    .await
            } else {
                None
            }
        } else {
            None
        };

        Ok(ProbeResponse {
            worker_id: req.worker_id,
            healthy,
            latency_ms: started.elapsed().as_millis() as u64,
            health_stats: None,
            sample_output,
        })
    }

    fn spawn_vllm_process(
        &self,
        program: &Path,
        args: &[String],
        envs: &[(String, String)],
    ) -> Result<SupervisedChild, SwitchboardError> {
        #[cfg(test)]
        if let Some(ref hook) = self.spawn_override {
            return hook(program, args, envs);
        }
        platform::spawn_supervised_with_env(program, args, envs)
    }

    async fn deploy_managed_local(
        &self,
        req: DeployRequest,
        indices: &[u32],
        canonical_dir: PathBuf,
        binary_path: PathBuf,
        port_pool: &Arc<ManagedPortPool>,
    ) -> Result<WorkerInfo, SwitchboardError> {
        let port_lease = PortLease::allocate_lease(port_pool)?;
        let port = port_lease.port();

        let model_name = if !req.model_name.trim().is_empty() {
            req.model_name.trim().to_string()
        } else {
            canonical_dir
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("vllm")
                .to_string()
        };
        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            32_768
        };

        let args = vec![
            "serve".to_string(),
            canonical_dir.display().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--served-model-name".to_string(),
            model_name.clone(),
            "--max-model-len".to_string(),
            max_seq_len.to_string(),
            "--tensor-parallel-size".to_string(),
            indices.len().to_string(),
        ];

        let envs = if indices.len() > 1 || indices != [0] {
            let indices_csv = indices
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            vec![("CUDA_VISIBLE_DEVICES".to_string(), indices_csv)]
        } else {
            Vec::new()
        };

        let child = self.spawn_vllm_process(&binary_path, &args, &envs)?;
        let pid = child.pid();
        let worker_id = format!("vllm-{}", Uuid::new_v4().simple());
        let base_url = format!("http://127.0.0.1:{port}");
        let dir_bytes = compute_safetensors_dir_bytes(&canonical_dir);
        let vram_weights_mib = (dir_bytes as f64) / (BYTES_PER_MIB as f64);
        let supports_vision = looks_like_vision_model(&model_name);

        let initial_info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::Vllm,
            model_name,
            model_path: canonical_dir.display().to_string(),
            slot: req.slot,
            gpu_index: indices[0],
            gpu_indices: compact_gpu_indices_field(indices),
            host: "127.0.0.1".to_string(),
            port,
            pid,
            state: WorkerState::Booting,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len,
            mtp_enabled: false,
            thinking_enabled: !req.no_think,
            capabilities: ProviderCapabilities {
                supports_vision,
                supports_tools: true,
                supports_engram: false,
                supports_mtp: false,
                max_seq_len,
            },
            vram_weights_mib,
            vram_kv_mib: 0.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: None,
            ttft_ms: None,
            started_at_ms: unix_time_ms(),
            last_error: None,
        };

        let entry = Arc::new(TrackedVllmWorker {
            info: RwLock::new(initial_info),
            base_url: base_url.clone(),
            is_managed: true,
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(Some(child)),
        });

        self.workers
            .write()
            .insert(worker_id.clone(), Arc::clone(&entry));

        let mut drop_guard = VllmChildKillOnDrop {
            workers: &self.workers,
            worker_id: worker_id.clone(),
            entry: Arc::clone(&entry),
            armed: true,
        };

        let boot_timeout_secs = std::env::var("SWITCHBOARD_BOOT_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(VLLM_BOOT_TIMEOUT_SECS)
            .min(3600);
        let timeout = Duration::from_secs(boot_timeout_secs);
        let started = Instant::now();

        while started.elapsed() < timeout {
            {
                let mut child_guard = entry.child.lock().await;
                if let Some(c) = child_guard.as_mut() {
                    if let Ok(Some(status)) = c.try_wait() {
                        drop(child_guard);
                        drop_guard.armed = false;
                        self.workers.write().remove(&worker_id);
                        return Err(SwitchboardError::Upstream(format!(
                            "vllm serve exited prematurely with status {status}"
                        )));
                    }
                }
            }

            if query_openai_models(
                &self.http_client,
                &base_url,
                ProviderKind::Vllm,
                Duration::from_secs(1),
            )
            .await
            .is_ok()
            {
                *entry.port_lease.lock() = Some(port_lease);
                drop_guard.armed = false;
                let final_info = {
                    let mut info = entry.info.write();
                    info.state = WorkerState::Healthy;
                    info.last_error = None;
                    info.clone()
                };
                return Ok(final_info);
            }

            tokio::time::sleep(Duration::from_millis(150)).await;
        }

        drop_guard.armed = false;
        self.workers.write().remove(&worker_id);
        if let Some(mut c) = entry.child.lock().await.take() {
            c.terminate_gracefully(VLLM_UNLOAD_GRACE).await;
        }
        drop(port_lease);

        Err(SwitchboardError::Upstream(format!(
            "vllm serve on 127.0.0.1:{port} did not become healthy within {boot_timeout_secs}s"
        )))
    }
}

#[async_trait]
impl ModelProvider for VllmProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Vllm
    }

    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
        let futures = self.probe_urls.iter().map(|url| {
            let client = self.http_client.clone();
            let base_url = url.clone();
            let timeout = self.discovery_timeout;
            async move {
                let mut models =
                    query_openai_models(&client, &base_url, ProviderKind::Vllm, timeout)
                        .await
                        .unwrap_or_default();
                for model in &mut models {
                    model.path = base_url.clone();
                }
                models
            }
        });

        let mut all = Vec::new();
        for batch in join_all(futures).await {
            all.extend(batch);
        }
        Ok(all)
    }

    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        if req.provider != ProviderKind::Vllm {
            return Err(SwitchboardError::InvalidFlag {
                flag: "provider".to_string(),
                reason: format!("expected `vllm`, got `{}`", req.provider),
            });
        }

        let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
        let trimmed_path = req.model_path.trim();
        let lower_path = trimmed_path.to_ascii_lowercase();
        let is_explicit_url =
            lower_path.starts_with("http://") || lower_path.starts_with("https://");
        let is_local_dir =
            !is_explicit_url && !trimmed_path.is_empty() && Path::new(trimmed_path).is_dir();
        let is_local_fs_candidate = !is_explicit_url
            && !trimmed_path.is_empty()
            && (is_local_dir || looks_like_local_fs_path(trimmed_path));

        let (base_url, host, port, discovered) = if is_explicit_url {
            let (base_url, host, port) = parse_endpoint_url(trimmed_path)?;
            let models = query_openai_models(
                &self.http_client,
                &base_url,
                ProviderKind::Vllm,
                EXTERNAL_PROBE_TIMEOUT,
            )
            .await?;
            (base_url, host, port, models)
        } else {
            let futures = self.probe_urls.iter().map(|url| {
                let client = self.http_client.clone();
                let u = url.clone();
                async move {
                    query_openai_models(
                        &client,
                        &u,
                        ProviderKind::Vllm,
                        MULTI_PORT_DISCOVERY_TIMEOUT,
                    )
                    .await
                    .ok()
                    .map(|models| (u, models))
                }
            });
            let live: Vec<(String, Vec<DiscoveredModel>)> =
                join_all(futures).await.into_iter().flatten().collect();

            let wanted_name = req.model_name.trim();
            let wanted_path = if is_local_fs_candidate { "" } else { trimmed_path };

            let matched = live.iter().find(|(_, models)| {
                models.iter().any(|m| {
                    (!wanted_name.is_empty() && m.id == wanted_name)
                        || (!wanted_path.is_empty() && m.id == wanted_path)
                })
            });

            if let Some((url, models)) = matched {
                let (norm, host, port) = parse_endpoint_url(url)?;
                (norm, host, port, models.clone())
            } else if is_local_fs_candidate {
                if let Some(rt) = &self.managed {
                    let canonical_dir = rt.guards.resolve_model(Path::new(trimmed_path))?;
                    if !canonical_dir.is_dir() {
                        return Err(SwitchboardError::PathTraversal {
                            path: trimmed_path.to_string(),
                            reason:
                                "vLLM local model_path must resolve to an allow-listed directory"
                                    .to_string(),
                        });
                    }
                    let gpus = (self.gpu_telemetry)();
                    if !gpus.is_empty() {
                        for &idx in &indices {
                            if !gpus.iter().any(|g| g.index == idx) {
                                return Err(SwitchboardError::NotFound(format!(
                                    "GPU index {idx} not found on this node"
                                )));
                            }
                        }
                    }
                    if !req.allow_multi_model {
                        let workers = self.workers.read();
                        for existing in workers.values() {
                            if !existing.is_managed {
                                continue;
                            }
                            let info = existing.info.read();
                            if matches!(info.state, WorkerState::Failed | WorkerState::Unloading) {
                                continue;
                            }
                            let existing_gpus =
                                effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                            if let Some(&overlap) =
                                indices.iter().find(|idx| existing_gpus.contains(idx))
                            {
                                return Err(SwitchboardError::Conflict(format!(
                                    "GPU {overlap} is already occupied by managed vLLM worker `{}` (set allow_multi_model=true to co-pack)",
                                    info.worker_id
                                )));
                            }
                        }
                    }
                    if let Ok(binary_path) = resolve_vllm_binary(rt.configured_bin.as_deref()) {
                        return self
                            .deploy_managed_local(
                                req,
                                &indices,
                                canonical_dir,
                                binary_path,
                                &rt.port_pool,
                            )
                            .await;
                    }
                }

                let (base_url, host, port) = parse_endpoint_url(&self.base_url)?;
                let models = match query_openai_models(
                    &self.http_client,
                    &base_url,
                    ProviderKind::Vllm,
                    EXTERNAL_PROBE_TIMEOUT,
                )
                .await
                {
                    Ok(models) => models,
                    Err(_) => {
                        return Err(SwitchboardError::Upstream(format!(
                            "No running vLLM/OpenAI server responded at `{base_url}` for local model directory `{trimmed_path}`. Start one with `vllm serve {trimmed_path} --port 8000` or enter a running OpenAI-compatible server URL (e.g. `http://127.0.0.1:8000` or `http://127.0.0.1:1234`)."
                        )));
                    }
                };
                (base_url, host, port, models)
            } else if self.explicit_endpoint {
                if let Some((url, models)) = live.into_iter().next() {
                    let (norm, host, port) = parse_endpoint_url(&url)?;
                    (norm, host, port, models)
                } else {
                    let (base_url, host, port) = parse_endpoint_url(&self.base_url)?;
                    let models = query_openai_models(
                        &self.http_client,
                        &base_url,
                        ProviderKind::Vllm,
                        EXTERNAL_PROBE_TIMEOUT,
                    )
                    .await?;
                    (base_url, host, port, models)
                }
            } else {
                let (base_url, host, port) = parse_endpoint_url(&self.base_url)?;
                let models = query_openai_models(
                    &self.http_client,
                    &base_url,
                    ProviderKind::Vllm,
                    EXTERNAL_PROBE_TIMEOUT,
                )
                .await?;
                (base_url, host, port, models)
            }
        };

        let model_name = if !req.model_name.trim().is_empty() {
            req.model_name.trim().to_string()
        } else if !trimmed_path.is_empty() && !is_explicit_url && !is_local_dir {
            trimmed_path.to_string()
        } else {
            discovered
                .first()
                .map(|m| m.name.clone())
                .ok_or_else(|| SwitchboardError::InvalidFlag {
                    flag: "model_name".to_string(),
                    reason: "vLLM server reported no models and model_name was empty".to_string(),
                })?
        };

        super::require_advertised_model(&discovered, &model_name)?;

        let worker_id = format!("vllm-{}", Uuid::new_v4().simple());
        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            32_768
        };
        let supports_vision = looks_like_vision_model(&model_name);

        let info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::Vllm,
            model_name,
            model_path: base_url.clone(),
            slot: req.slot,
            gpu_index: indices[0],
            gpu_indices: compact_gpu_indices_field(&indices),
            host,
            port,
            pid: None,
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len,
            mtp_enabled: false,
            thinking_enabled: !req.no_think,
            capabilities: ProviderCapabilities {
                supports_vision,
                supports_tools: true,
                supports_engram: false,
                supports_mtp: false,
                max_seq_len,
            },
            vram_weights_mib: 0.0,
            vram_kv_mib: 0.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: None,
            ttft_ms: None,
            started_at_ms: unix_time_ms(),
            last_error: None,
        };

        self.workers.write().insert(
            worker_id,
            Arc::new(TrackedVllmWorker {
                info: RwLock::new(info.clone()),
                base_url,
                is_managed: false,
                port_lease: Mutex::new(None),
                child: tokio::sync::Mutex::new(None),
            }),
        );
        Ok(info)
    }

    async fn switch_engram(&self, _req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError> {
        Err(SwitchboardError::Conflict(
            "vLLM provider does not support live Engram switching".to_string(),
        ))
    }

    async fn unload(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError> {
        let entry = self
            .workers
            .write()
            .remove(worker_id)
            .ok_or_else(|| SwitchboardError::NotFound(format!("worker `{worker_id}` not found")))?;

        entry.info.write().state = WorkerState::Unloading;
        if let Some(mut child) = entry.child.lock().await.take() {
            child.terminate_gracefully(VLLM_UNLOAD_GRACE).await;
        }
        let _ = entry.port_lease.lock().take();

        Ok(UnloadResponse {
            worker_id: worker_id.to_string(),
            unloaded: true,
            released_vram_mib: None,
        })
    }

    async fn probe(&self, worker_id: &str) -> Result<ProbeResponse, SwitchboardError> {
        self.probe_worker(ProbeRequest {
            worker_id: worker_id.to_string(),
            prompt: None,
        })
        .await
    }

    async fn list_workers(&self) -> Result<Vec<WorkerInfo>, SwitchboardError> {
        let entries: Vec<Arc<TrackedVllmWorker>> = self.workers.read().values().cloned().collect();
        let mut list = Vec::with_capacity(entries.len());
        for entry in entries {
            let exited = {
                let mut child_guard = entry.child.lock().await;
                match child_guard.as_mut() {
                    Some(c) => matches!(c.try_wait(), Ok(Some(_))),
                    None => false,
                }
            };
            if exited {
                let mut info = entry.info.write();
                if info.state != WorkerState::Unloading {
                    info.state = WorkerState::Failed;
                    if info.last_error.is_none() {
                        info.last_error = Some("vllm serve process exited unexpectedly".to_string());
                    }
                }
            }
            list.push(entry.info.read().clone());
        }
        list.sort_by_key(|w| w.started_at_ms);
        Ok(list)
    }
}

fn looks_like_local_fs_path(raw: &str) -> bool {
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
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
}

fn resolve_vllm_binary(configured: Option<&Path>) -> Result<PathBuf, SwitchboardError> {
    if let Some(explicit) = configured {
        let canon = fs::canonicalize(explicit).map_err(|err| {
            SwitchboardError::NotFound(format!(
                "configured vllm binary `{}` is not accessible: {err}",
                explicit.display()
            ))
        })?;
        if canon.is_file() {
            return Ok(canon);
        }
        return Err(SwitchboardError::NotFound(format!(
            "configured vllm path `{}` is not a regular file",
            explicit.display()
        )));
    }

    let bin_name = if cfg!(windows) { "vllm.exe" } else { "vllm" };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Ok(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
    }

    Err(SwitchboardError::NotFound(format!(
        "`{bin_name}` not found (set SWITCHBOARD_VLLM_BIN or add it to PATH)"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn vllm_provider_discovers_deploys_probes_and_detaches() {
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "Qwen/Qwen2.5-32B-Instruct" }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "content": "pong from vllm" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let provider =
            VllmProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port()))
                .expect("provider");

        let models = provider.discover_models().await.expect("discover");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].provider, ProviderKind::Vllm);
        assert_eq!(models[0].name, "Qwen/Qwen2.5-32B-Instruct");
        assert_eq!(models[0].path, format!("http://127.0.0.1:{}", addr.port()));

        let request = DeployRequest {
            provider: ProviderKind::Vllm,
            model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            model_name: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 65536,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let mut wrong = request.clone();
        wrong.model_path = format!("http://{addr}");
        wrong.model_name = "mistyped-id".to_string();
        let error = provider.deploy(wrong).await.expect_err("unknown model ID");
        assert!(error.to_string().contains("Qwen/Qwen2.5-32B-Instruct"));
        assert_eq!(provider.worker_count(), 0);

        let worker = provider.deploy(request)
            .await
            .expect("deploy");
        assert_eq!(worker.provider, ProviderKind::Vllm);
        assert_eq!(worker.port, addr.port());

        let probe = provider
            .probe_worker(ProbeRequest {
                worker_id: worker.worker_id.clone(),
                prompt: Some("hi".to_string()),
            })
            .await
            .expect("probe");
        assert!(probe.healthy);
        assert_eq!(probe.sample_output.as_deref(), Some("pong from vllm"));

        assert!(matches!(
            provider
                .switch_engram(SwitchEngramRequest {
                    worker_id: worker.worker_id.clone(),
                    engram: EngramSelection::None,
                    drain_timeout_secs: None,
                })
                .await,
            Err(SwitchboardError::Conflict(_))
        ));

        let unloaded = provider.unload(&worker.worker_id).await.expect("unload");
        assert!(unloaded.unloaded);
        assert_eq!(provider.worker_count(), 0);

        handle.abort();
    }

    #[tokio::test]
    async fn vllm_provider_multi_port_discovery_and_local_dir_guidance() {
        let srv_a = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(json!({ "data": [{ "id": "lmstudio-qwen-14b" }] }))
            }),
        );
        let srv_b = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(json!({ "data": [{ "id": "sglang-llama-8b" }] }))
            }),
        );

        let listener_a = TcpListener::bind("127.0.0.1:0").await.expect("bind a");
        let port_a = listener_a.local_addr().expect("addr a").port();
        let handle_a = tokio::spawn(async move {
            let _ = axum::serve(listener_a, srv_a).await;
        });

        let listener_b = TcpListener::bind("127.0.0.1:0").await.expect("bind b");
        let port_b = listener_b.local_addr().expect("addr b").port();
        let handle_b = tokio::spawn(async move {
            let _ = axum::serve(listener_b, srv_b).await;
        });

        let dead_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind dead");
        let dead_port = dead_listener.local_addr().expect("dead addr").port();
        drop(dead_listener);

        let url_a = format!("http://127.0.0.1:{port_a}");
        let url_b = format!("http://127.0.0.1:{port_b}");
        let url_dead = format!("http://127.0.0.1:{dead_port}");

        let provider = VllmProvider::with_probe_urls(
            vec![url_dead.clone(), url_a.clone(), url_b.clone()],
            MULTI_PORT_DISCOVERY_TIMEOUT,
        )
        .expect("multi-port provider");

        let models = provider.discover_models().await.expect("discover");
        assert_eq!(models.len(), 2);
        let m_a = models
            .iter()
            .find(|m| m.name == "lmstudio-qwen-14b")
            .expect("model a");
        assert_eq!(m_a.path, url_a);
        let m_b = models
            .iter()
            .find(|m| m.name == "sglang-llama-8b")
            .expect("model b");
        assert_eq!(m_b.path, url_b);

        // Attach to discovered LM Studio port directly via model_path = url_a.
        let attached = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: url_a.clone(),
                model_name: "lmstudio-qwen-14b".to_string(),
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
            })
            .await
            .expect("attach url_a");
        assert_eq!(attached.port, port_a);
        assert_eq!(attached.model_name, "lmstudio-qwen-14b");

        // Non-URL deploy matches model_name against live secondary port in probe_urls.
        let secondary = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: "sglang-llama-8b".to_string(),
                model_name: "sglang-llama-8b".to_string(),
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
            })
            .await
            .expect("deploy non-url secondary");
        assert_eq!(secondary.port, port_b);
        assert_eq!(secondary.model_path, url_b);
        assert_eq!(secondary.model_name, "sglang-llama-8b");

        // Deploying a local Safetensors dir while default vLLM endpoint is offline gives actionable guidance.
        let local_st_dir = TempDir::new().expect("local st dir");
        let err = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: local_st_dir.path().display().to_string(),
                model_name: "local-st".to_string(),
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
            })
            .await
            .expect_err("offline guidance");
        match err {
            SwitchboardError::Upstream(msg) => {
                assert!(msg.contains("vllm serve"), "unexpected msg: {msg}");
            }
            other => panic!("expected Upstream guidance error, got {other:?}"),
        }

        handle_a.abort();
        handle_b.abort();
    }

    #[tokio::test]
    async fn vllm_provider_magnitude_subpath_discovers_deploys_and_probes() {
        let mock_magnitude = Router::new()
            .route(
                "/inference/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "magnitude-qwen-32b" }]
                    }))
                }),
            )
            .route(
                "/inference/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "content": "pong from magnitude" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_magnitude).await;
        });

        let subpath_url = format!("http://127.0.0.1:{port}/inference");
        let subpath_url_with_v1 = format!("http://127.0.0.1:{port}/inference/v1/");

        let provider = VllmProvider::with_probe_urls(
            vec![subpath_url_with_v1.clone()],
            MULTI_PORT_DISCOVERY_TIMEOUT,
        )
        .expect("provider");

        // Auto-discovery preserves `/inference` sub-path and strips trailing `/v1/`.
        let models = provider.discover_models().await.expect("discover");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "magnitude-qwen-32b");
        assert_eq!(models[0].path, subpath_url);

        // Deploy with trailing `/v1/` stores clean `model_path = http://127.0.0.1:<port>/inference`.
        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: subpath_url_with_v1,
                model_name: String::new(),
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
            })
            .await
            .expect("deploy magnitude");
        assert_eq!(worker.model_name, "magnitude-qwen-32b");
        assert_eq!(worker.model_path, subpath_url);
        assert_eq!(worker.port, port);
        assert_eq!(
            provider.worker_base_url(&worker.worker_id).as_deref(),
            Some(subpath_url.as_str())
        );

        let probe = provider
            .probe_worker(ProbeRequest {
                worker_id: worker.worker_id.clone(),
                prompt: Some("ping".to_string()),
            })
            .await
            .expect("probe");
        assert!(probe.healthy);
        assert_eq!(probe.sample_output.as_deref(), Some("pong from magnitude"));

        handle.abort();
    }

    #[tokio::test]
    async fn vllm_managed_local_spawn_enforces_path_guard_and_emits_tensor_parallel_args() {
        let allowed = TempDir::new().expect("allowed dir");
        let outside = TempDir::new().expect("outside dir");
        let model_dir = allowed.path().join("qwen-72b-safetensors");
        fs::create_dir_all(&model_dir).expect("mkdir model");
        fs::write(model_dir.join("config.json"), b"{}").expect("write config");
        fs::write(model_dir.join("model.safetensors"), vec![0u8; 4096]).expect("write st");

        let outside_dir = outside.path().join("secret-model");
        fs::create_dir_all(&outside_dir).expect("mkdir outside");
        let fake_vllm_bin = allowed.path().join("vllm");
        fs::write(&fake_vllm_bin, b"mock").expect("write mock bin");

        let dead_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind dead");
        let dead_port = dead_listener.local_addr().expect("addr").port();
        drop(dead_listener);
        let dead_url = format!("http://127.0.0.1:{dead_port}");

        let gpus = vec![
            GpuTelemetry {
                index: 0,
                name: "GPU 0".to_string(),
                total_vram_mib: 24576,
                used_vram_mib: 512,
                free_vram_mib: 24064,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
            GpuTelemetry {
                index: 1,
                name: "GPU 1".to_string(),
                total_vram_mib: 24576,
                used_vram_mib: 512,
                free_vram_mib: 24064,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
        ];

        let captured_args = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_envs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let server_handles = Arc::new(Mutex::new(Vec::<tokio::task::JoinHandle<()>>::new()));
        let args_rec = Arc::clone(&captured_args);
        let envs_rec = Arc::clone(&captured_envs);
        let handles_rec = Arc::clone(&server_handles);

        let guards = AgentPathGuards::new(vec![allowed.path().to_path_buf()], Vec::new(), None);
        let pool = Arc::new(ManagedPortPool::new());
        let gpus_clone = gpus.clone();
        let mut provider = VllmProvider::with_probe_urls(
            vec![dead_url.clone()],
            MULTI_PORT_DISCOVERY_TIMEOUT,
        )
        .expect("provider")
        .with_managed_runtime(guards.clone(), Arc::clone(&pool), Some(fake_vllm_bin))
        .with_gpu_telemetry(Arc::new(move || gpus_clone.clone()));
        provider.spawn_override = Some(Arc::new(move |_bin, args, envs| {
            *args_rec.lock() = args.to_vec();
            *envs_rec.lock() = envs.to_vec();
            let port: u16 = args
                .windows(2)
                .find(|w| w[0] == "--port")
                .and_then(|w| w[1].parse().ok())
                .expect("port arg");
            let std_listener = std::net::TcpListener::bind(("127.0.0.1", port))?;
            std_listener.set_nonblocking(true)?;
            let tokio_listener = TcpListener::from_std(std_listener)?;
            let app = Router::new().route(
                "/v1/models",
                get(|| async { Json(json!({ "data": [{ "id": "qwen-72b" }] })) }),
            );
            handles_rec.lock().push(tokio::spawn(async move {
                let _ = axum::serve(tokio_listener, app).await;
            }));
            #[cfg(unix)]
            let child = platform::spawn_supervised(Path::new("/bin/sleep"), &["30".to_string()])?;
            #[cfg(windows)]
            let child = platform::spawn_supervised(
                Path::new("cmd.exe"),
                &["/C".to_string(), "ping -n 30 127.0.0.1 >nul".to_string()],
            )?;
            Ok(child)
        }));

        // 1. Outside local directory MUST fail with 403 PathTraversal.
        let escaped = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: outside_dir.display().to_string(),
                model_name: "secret".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 32768,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await;
        assert!(matches!(escaped, Err(SwitchboardError::PathTraversal { .. })));

        // 2. Allow-listed local directory spawns `vllm serve` with `--tensor-parallel-size 2` + `CUDA_VISIBLE_DEVICES=0,1`.
        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: model_dir.display().to_string(),
                model_name: "qwen-72b".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 65536,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("managed vllm deploy");
        assert_eq!(worker.gpu_index, 0);
        assert_eq!(worker.gpu_indices, vec![0, 1]);
        assert!((18100..=18199).contains(&worker.port));
        assert!(worker.pid.is_some());

        let args = captured_args.lock().clone();
        assert_eq!(args[0], "serve");
        assert!(args.windows(2).any(|w| w == ["--served-model-name", "qwen-72b"]));
        assert!(args.windows(2).any(|w| w == ["--max-model-len", "65536"]));
        assert!(args.windows(2).any(|w| w == ["--tensor-parallel-size", "2"]));
        assert_eq!(
            *captured_envs.lock(),
            vec![("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string())]
        );

        // 3. Unload terminates child and releases managed port lease.
        let unloaded = provider.unload(&worker.worker_id).await.expect("unload");
        assert!(unloaded.unloaded);
        assert_eq!(pool.reserved_count(), 0);

        // 4. Missing vllm binary preserves exact `vllm serve` Upstream guidance error.
        let missing_bin_provider = VllmProvider::with_probe_urls(
            vec![dead_url],
            MULTI_PORT_DISCOVERY_TIMEOUT,
        )
        .expect("provider")
        .with_managed_runtime(guards, pool, Some(allowed.path().join("missing-vllm-bin")))
        .with_gpu_telemetry(Arc::new(move || gpus.clone()));
        let missing_err = missing_bin_provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: model_dir.display().to_string(),
                model_name: "qwen-72b".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 32768,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect_err("missing bin guidance");
        assert!(matches!(missing_err, SwitchboardError::Upstream(ref msg) if msg.contains("vllm serve")));

        for h in server_handles.lock().drain(..) {
            h.abort();
        }
    }
}
