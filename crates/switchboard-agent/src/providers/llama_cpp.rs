//! `llama.cpp` (`llama-server`) managed `.gguf` spawn & external attach provider (`REQ-22`).
//!
//! - **Managed spawn mode:** validates `.gguf` paths strictly through
//!   [`AgentPathGuards`], allocates loopback ports strictly within
//!   `127.0.0.1:18100..=18199` via [`ManagedPortPool`], and supervises child
//!   processes using [`platform::spawn_supervised`] (zero orphans on exit/unload).
//! - **Attach mode:** attaches to a running `llama-server` configured via
//!   `SWITCHBOARD_LLAMACPP_URL` or an explicit `http(s)://` endpoint in
//!   `req.model_path`, recording its actual host/port.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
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

use crate::platform::{self, SupervisedChild};
use crate::port_pool::{ManagedPortPool, PortLease};
use crate::providers::{
    build_non_pooling_client, looks_like_vision_model, parse_endpoint_url, query_openai_models,
    run_openai_probe_prompt, unix_time_ms, EXTERNAL_DISCOVERY_TIMEOUT, EXTERNAL_PROBE_TIMEOUT,
};
use crate::security::AgentPathGuards;

const MAX_GGUF_SCAN_DEPTH: usize = 3;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const LLAMA_BOOT_TIMEOUT_SECS: u64 = 120;
const LLAMA_UNLOAD_GRACE: Duration = Duration::from_secs(3);

struct LlamaWorkerEntry {
    info: RwLock<WorkerInfo>,
    base_url: String,
    is_managed: bool,
    port_lease: Mutex<Option<PortLease>>,
    child: tokio::sync::Mutex<Option<SupervisedChild>>,
}

struct LlamaChildKillOnDrop<'a> {
    workers: &'a RwLock<HashMap<String, Arc<LlamaWorkerEntry>>>,
    worker_id: String,
    entry: Arc<LlamaWorkerEntry>,
    armed: bool,
}

impl Drop for LlamaChildKillOnDrop<'_> {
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

type GpuTelemetryFn = Arc<dyn Fn() -> Vec<GpuTelemetry> + Send + Sync>;

#[cfg(test)]
type LlamaSpawnOverrideFn = Arc<
    dyn Fn(&Path, &[String], &[(String, String)]) -> Result<SupervisedChild, SwitchboardError>
        + Send
        + Sync,
>;

/// Dual-mode `llama.cpp` provider supporting both managed `llama-server` `.gguf`
/// spawns and external `llama-server` HTTP attach.
pub struct LlamaCppProvider {
    guards: AgentPathGuards,
    port_pool: Arc<ManagedPortPool>,
    attach_url: Option<String>,
    configured_bin: Option<PathBuf>,
    gpu_telemetry: GpuTelemetryFn,
    http_client: Client,
    workers: RwLock<HashMap<String, Arc<LlamaWorkerEntry>>>,
    #[cfg(test)]
    spawn_override: Option<LlamaSpawnOverrideFn>,
}

impl LlamaCppProvider {
    /// Construct a `LlamaCppProvider` using `SWITCHBOARD_LLAMACPP_URL` (optional)
    /// and `SWITCHBOARD_LLAMACPP_BIN` (optional).
    pub fn from_env(
        guards: AgentPathGuards,
        port_pool: Arc<ManagedPortPool>,
    ) -> Result<Self, SwitchboardError> {
        let attach_url = std::env::var("SWITCHBOARD_LLAMACPP_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(|raw| parse_endpoint_url(&raw).map(|(norm, _, _)| norm))
            .transpose()?;

        let configured_bin = std::env::var_os("SWITCHBOARD_LLAMACPP_BIN")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());

        Self::with_options(guards, port_pool, attach_url, configured_bin)
    }

    /// Construct a `LlamaCppProvider` with explicit attach URL and/or binary path.
    pub fn with_options(
        guards: AgentPathGuards,
        port_pool: Arc<ManagedPortPool>,
        attach_url: Option<String>,
        configured_bin: Option<PathBuf>,
    ) -> Result<Self, SwitchboardError> {
        Self::with_options_and_telemetry(
            guards,
            port_pool,
            attach_url,
            configured_bin,
            Arc::new(platform::collect_gpu_telemetry),
        )
    }

    /// Construct a `LlamaCppProvider` with explicit attach URL, binary path, and GPU telemetry hook.
    pub fn with_options_and_telemetry(
        guards: AgentPathGuards,
        port_pool: Arc<ManagedPortPool>,
        attach_url: Option<String>,
        configured_bin: Option<PathBuf>,
        gpu_telemetry: GpuTelemetryFn,
    ) -> Result<Self, SwitchboardError> {
        let normalized_attach = attach_url
            .map(|raw| parse_endpoint_url(&raw).map(|(norm, _, _)| norm))
            .transpose()?;
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            guards,
            port_pool,
            attach_url: normalized_attach,
            configured_bin,
            gpu_telemetry,
            http_client,
            workers: RwLock::new(HashMap::new()),
            #[cfg(test)]
            spawn_override: None,
        })
    }

    fn spawn_llama_process(
        &self,
        program: &Path,
        args: &[String],
        envs: &[(String, String)],
    ) -> Result<SupervisedChild, SwitchboardError> {
        #[cfg(test)]
        if let Some(ref hook) = self.spawn_override {
            return hook(program, args, envs);
        }
        if envs.is_empty() {
            platform::spawn_supervised(program, args)
        } else {
            platform::spawn_supervised_with_env(program, args, envs)
        }
    }

    /// Number of tracked `llama.cpp` workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.read().len()
    }

    /// Returns `true` if `worker_id` is owned by this provider.
    #[must_use]
    pub fn has_worker(&self, worker_id: &str) -> bool {
        self.workers.read().contains_key(worker_id)
    }

    /// Resolve the upstream HTTP base URL for a tracked `llama.cpp` worker.
    #[must_use]
    pub fn worker_base_url(&self, worker_id: &str) -> Option<String> {
        self.workers
            .read()
            .get(worker_id)
            .map(|entry| entry.base_url.clone())
    }

    /// Returns `true` when either a managed `llama-server` binary is available or
    /// an external `attach_url` responds.
    pub async fn is_available(&self) -> bool {
        if resolve_llama_server_binary(self.configured_bin.as_deref()).is_ok() {
            return true;
        }
        if let Some(url) = &self.attach_url {
            return check_llama_endpoint_healthy(&self.http_client, url, EXTERNAL_DISCOVERY_TIMEOUT)
                .await;
        }
        false
    }

    /// Probe worker health and optionally run a short completion prompt.
    pub async fn probe_worker(&self, req: ProbeRequest) -> Result<ProbeResponse, SwitchboardError> {
        let entry = self
            .workers
            .read()
            .get(&req.worker_id)
            .cloned()
            .ok_or_else(|| {
                SwitchboardError::NotFound(format!("worker `{}` not found", req.worker_id))
            })?;

        let started = Instant::now();
        let healthy = if entry.is_managed {
            check_llama_endpoint_healthy(&self.http_client, &entry.base_url, EXTERNAL_PROBE_TIMEOUT).await
        } else {
            let name = entry.info.read().model_name.clone();
            query_openai_models(&self.http_client, &entry.base_url, ProviderKind::LlamaCpp, EXTERNAL_PROBE_TIMEOUT)
                .await
                .is_ok_and(|models| models.iter().any(|m| m.id == name))
        };
        let model_name = {
            let mut info = entry.info.write();
            info.state = if healthy {
                WorkerState::Healthy
            } else {
                WorkerState::Failed
            };
            info.model_name.clone()
        };

        let sample_output = if healthy {
            if let Some(prompt) = req.prompt.as_deref() {
                run_openai_probe_prompt(&self.http_client, &entry.base_url, &model_name, prompt)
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

    async fn deploy_attached(
        &self,
        req: DeployRequest,
        target_url: &str,
    ) -> Result<WorkerInfo, SwitchboardError> {
        let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
        let (base_url, host, port) = parse_endpoint_url(target_url)?;
        let discovered = query_openai_models(
            &self.http_client,
            &base_url,
            ProviderKind::LlamaCpp,
            EXTERNAL_PROBE_TIMEOUT,
        )
        .await?;
        let model_name = if req.model_name.trim().is_empty() {
            discovered.first().map(|m| m.id.clone()).unwrap_or_default()
        } else {
            req.model_name.trim().to_string()
        };
        super::require_advertised_model(&discovered, &model_name)?;

        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            32_768
        };
        let worker_id = format!("llamacpp-{}", Uuid::new_v4().simple());
        let supports_vision = looks_like_vision_model(&model_name);

        let info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::LlamaCpp,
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

        let entry = Arc::new(LlamaWorkerEntry {
            info: RwLock::new(info.clone()),
            base_url,
            is_managed: false,
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(None),
        });
        self.workers.write().insert(worker_id, entry);
        Ok(info)
    }

    async fn deploy_managed(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;
        let canonical_model = self.guards.resolve_model(Path::new(&req.model_path))?;
        if !canonical_model.is_file() {
            return Err(SwitchboardError::PathTraversal {
                path: req.model_path,
                reason: "llama.cpp model_path must resolve to an allow-listed regular file"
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
                let existing_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
                if let Some(&overlap) = indices.iter().find(|idx| existing_gpus.contains(idx)) {
                    return Err(SwitchboardError::Conflict(format!(
                        "GPU {overlap} is already occupied by managed llama.cpp worker `{}` (set allow_multi_model=true to co-pack)",
                        info.worker_id
                    )));
                }
            }
        }

        let binary_path = resolve_llama_server_binary(self.configured_bin.as_deref())?;
        let port_lease = PortLease::allocate_lease(&self.port_pool)?;
        let port = port_lease.port();

        let model_name = if !req.model_name.trim().is_empty() {
            req.model_name.trim().to_string()
        } else {
            canonical_model
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("llama-cpp")
                .to_string()
        };
        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            8192
        };

        let mut args = vec![
            "-m".to_string(),
            canonical_model.display().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--alias".to_string(),
            model_name.clone(),
            "-c".to_string(),
            max_seq_len.to_string(),
        ];

        let child = if indices.len() > 1 {
            let weights_csv = compute_llama_tensor_split_csv(&indices, &gpus);
            let indices_csv = indices
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            args.extend([
                "-ngl".to_string(),
                "999".to_string(),
                "--split-mode".to_string(),
                "layer".to_string(),
                "--tensor-split".to_string(),
                weights_csv,
                "--main-gpu".to_string(),
                "0".to_string(),
            ]);
            self.spawn_llama_process(
                &binary_path,
                &args,
                &[("CUDA_VISIBLE_DEVICES".to_string(), indices_csv)],
            )?
        } else {
            if indices[0] > 0 {
                args.push("--main-gpu".to_string());
                args.push(indices[0].to_string());
            }
            self.spawn_llama_process(&binary_path, &args, &[])?
        };

        let pid = child.pid();
        let worker_id = format!("llamacpp-{}", Uuid::new_v4().simple());
        let base_url = format!("http://127.0.0.1:{port}");
        let file_bytes = fs::metadata(&canonical_model).map(|m| m.len()).unwrap_or(0);
        let vram_weights_mib = (file_bytes as f64) / (BYTES_PER_MIB as f64);
        let supports_vision = looks_like_vision_model(&model_name);

        let initial_info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::LlamaCpp,
            model_name,
            model_path: canonical_model.display().to_string(),
            slot: req.slot,
            gpu_index: indices[0],
            gpu_indices: compact_gpu_indices_field(&indices),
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

        let entry = Arc::new(LlamaWorkerEntry {
            info: RwLock::new(initial_info),
            base_url: base_url.clone(),
            is_managed: true,
            port_lease: Mutex::new(None),
            child: tokio::sync::Mutex::new(Some(child)),
        });

        self.workers
            .write()
            .insert(worker_id.clone(), Arc::clone(&entry));

        let mut drop_guard = LlamaChildKillOnDrop {
            workers: &self.workers,
            worker_id: worker_id.clone(),
            entry: Arc::clone(&entry),
            armed: true,
        };

        let boot_timeout_secs = std::env::var("SWITCHBOARD_BOOT_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(LLAMA_BOOT_TIMEOUT_SECS)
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
                            "llama-server exited prematurely with status {status}"
                        )));
                    }
                }
            }

            if check_llama_endpoint_healthy(&self.http_client, &base_url, Duration::from_secs(1))
                .await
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

        // Boot timed out: cleanly reap managed child and release port lease once.
        drop_guard.armed = false;
        self.workers.write().remove(&worker_id);
        if let Some(mut c) = entry.child.lock().await.take() {
            c.terminate_gracefully(LLAMA_UNLOAD_GRACE).await;
        }
        drop(port_lease);

        Err(SwitchboardError::Upstream(format!(
            "llama-server on 127.0.0.1:{port} did not become healthy within {boot_timeout_secs}s"
        )))
    }
}

#[async_trait]
impl ModelProvider for LlamaCppProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::LlamaCpp
    }

    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
        let mut models = Vec::new();
        let mut visited_dirs = HashSet::new();
        let mut seen = HashSet::new();

        for root in &self.guards.model_roots() {
            scan_gguf_dir(
                root,
                0,
                &self.guards,
                &mut visited_dirs,
                &mut seen,
                &mut models,
            );
        }

        if let Some(attach_url) = &self.attach_url {
            if let Ok(remote_models) = query_openai_models(
                &self.http_client,
                attach_url,
                ProviderKind::LlamaCpp,
                EXTERNAL_DISCOVERY_TIMEOUT,
            )
            .await
            {
                for mut m in remote_models {
                    m.path = attach_url.clone();
                    models.push(m);
                }
            }
        }

        models.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
        Ok(models)
    }

    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        if req.provider != ProviderKind::LlamaCpp {
            return Err(SwitchboardError::InvalidFlag {
                flag: "provider".to_string(),
                reason: format!("expected `llama_cpp`, got `{}`", req.provider),
            });
        }

        let trimmed_path = req.model_path.trim().to_string();
        let lower_path = trimmed_path.to_ascii_lowercase();
        if lower_path.starts_with("http://") || lower_path.starts_with("https://") {
            return self.deploy_attached(req, &trimmed_path).await;
        }

        if trimmed_path.is_empty() {
            if let Some(attach_url) = self.attach_url.clone() {
                return self.deploy_attached(req, &attach_url).await;
            }
            return Err(SwitchboardError::InvalidFlag {
                flag: "model_path".to_string(),
                reason: "llama.cpp deploy requires an allow-listed `.gguf` path or attach URL"
                    .to_string(),
            });
        }

        // If an attach URL is configured and `model_path` is not a local filesystem path
        // (no path separators and not `.gguf`), treat as attach mode model selection.
        if let Some(attach_url) = self.attach_url.clone() {
            let lower = trimmed_path.to_ascii_lowercase();
            if !lower.ends_with(".gguf")
                && !trimmed_path.contains('/')
                && !trimmed_path.contains('\\')
            {
                return self.deploy_attached(req, &attach_url).await;
            }
        }

        self.deploy_managed(req).await
    }

    async fn switch_engram(&self, _req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError> {
        Err(SwitchboardError::Conflict(
            "llama.cpp provider does not support live Engram switching".to_string(),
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
            child.terminate_gracefully(LLAMA_UNLOAD_GRACE).await;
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
        let entries: Vec<Arc<LlamaWorkerEntry>> = self.workers.read().values().cloned().collect();
        let mut out = Vec::with_capacity(entries.len());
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
                        info.last_error = Some("llama-server process exited unexpectedly".to_string());
                    }
                }
            }
            out.push(entry.info.read().clone());
        }
        out.sort_by_key(|w| w.started_at_ms);
        Ok(out)
    }
}

fn compute_llama_tensor_split_csv(indices: &[u32], gpus: &[GpuTelemetry]) -> String {
    if gpus.is_empty() {
        return indices
            .iter()
            .map(|_| "1")
            .collect::<Vec<_>>()
            .join(",");
    }
    indices
        .iter()
        .map(|&idx| {
            gpus.iter()
                .find(|g| g.index == idx)
                .map(|g| g.free_vram_mib.max(256))
                .unwrap_or(256)
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",")
}

async fn check_llama_endpoint_healthy(client: &Client, base_url: &str, timeout: Duration) -> bool {
    let health_url = format!("{base_url}/health");
    if let Ok(resp) = client.get(&health_url).timeout(timeout).send().await {
        if resp.status().is_success() {
            return true;
        }
    }
    let models_url = format!("{base_url}/v1/models");
    client
        .get(&models_url)
        .timeout(timeout)
        .send()
        .await
        .is_ok_and(|resp| resp.status().is_success())
}

fn resolve_llama_server_binary(configured: Option<&Path>) -> Result<PathBuf, SwitchboardError> {
    if let Some(explicit) = configured {
        let canon = fs::canonicalize(explicit).map_err(|err| {
            SwitchboardError::NotFound(format!(
                "configured llama-server binary `{}` is not accessible: {err}",
                explicit.display()
            ))
        })?;
        if canon.is_file() {
            return Ok(canon);
        }
        return Err(SwitchboardError::NotFound(format!(
            "configured llama-server path `{}` is not a regular file",
            explicit.display()
        )));
    }

    let bin_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Ok(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
    }

    Err(SwitchboardError::NotFound(format!(
        "`{bin_name}` not found (set SWITCHBOARD_LLAMACPP_BIN or add it to PATH)"
    )))
}

fn scan_gguf_dir(
    dir: &Path,
    depth: usize,
    guards: &AgentPathGuards,
    visited_dirs: &mut HashSet<PathBuf>,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<DiscoveredModel>,
) {
    if depth > MAX_GGUF_SCAN_DEPTH {
        return;
    }
    let Ok(canon_dir) = fs::canonicalize(dir) else {
        return;
    };
    if !visited_dirs.insert(canon_dir) {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let Ok(canonical) = guards.resolve_model(&path) else {
            continue;
        };
        if canonical.is_dir() {
            scan_gguf_dir(&canonical, depth + 1, guards, visited_dirs, seen, out);
        } else if canonical.is_file()
            && canonical
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            if !seen.insert(canonical.clone()) {
                continue;
            }
            let size_bytes = fs::metadata(&canonical).map(|m| m.len()).unwrap_or(0);
            let stem = canonical
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let estimated_vram_mib = size_bytes.div_ceil(BYTES_PER_MIB).max(256);
            out.push(DiscoveredModel {
                id: format!("gguf-{}", stem.to_ascii_lowercase()),
                name: stem.clone(),
                path: canonical.display().to_string(),
                provider: ProviderKind::LlamaCpp,
                size_bytes,
                estimated_vram_mib,
                supports_engram: false,
                supports_vision: looks_like_vision_model(&stem),
                supports_tools: true,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::json;
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn llama_cpp_discovers_gguf_enforces_path_guard_and_supports_attach_lifecycle() {
        let allowed = TempDir::new().expect("allowed dir");
        let outside = TempDir::new().expect("outside dir");

        let good_gguf = allowed.path().join("qwen3-8b-q4.gguf");
        fs::write(&good_gguf, vec![0u8; 4096]).expect("write gguf");
        let outside_gguf = outside.path().join("secret.gguf");
        fs::write(&outside_gguf, vec![0u8; 1024]).expect("write outside gguf");

        let app = Router::new()
            .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "llama3-instruct-gguf" }]
                    }))
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let attach_url = format!("http://127.0.0.1:{}", addr.port());
        let guards = AgentPathGuards::new(vec![allowed.path().to_path_buf()], Vec::new(), None);
        let pool = Arc::new(ManagedPortPool::new());
        let provider =
            LlamaCppProvider::with_options(guards, pool, Some(attach_url.clone()), None)
                .expect("provider");

        // Discovery finds both allow-listed .gguf file and attached model.
        let models = provider.discover_models().await.expect("discover");
        assert!(models.iter().any(|m| m.name == "qwen3-8b-q4"));
        assert!(models.iter().any(|m| m.name == "llama3-instruct-gguf"));
        assert!(!models.iter().any(|m| m.name.contains("secret")));

        // Outside .gguf path rejected with PathTraversal (403).
        let escaped_req = DeployRequest {
            provider: ProviderKind::LlamaCpp,
            model_path: outside_gguf.display().to_string(),
            model_name: "secret".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 8192,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        assert!(matches!(
            provider.deploy(escaped_req).await,
            Err(SwitchboardError::PathTraversal { .. })
        ));

        // Attach deploy records actual external host/port (outside 18100..=18199).
        let attach_req = DeployRequest {
            provider: ProviderKind::LlamaCpp,
            model_path: attach_url,
            model_name: "llama3-instruct-gguf".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 8192,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };
        let worker = provider.deploy(attach_req).await.expect("attach deploy");
        assert_eq!(worker.provider, ProviderKind::LlamaCpp);
        assert_eq!(worker.port, addr.port());
        assert_eq!(worker.pid, None);

        let probe = provider.probe(&worker.worker_id).await.expect("probe");
        assert!(probe.healthy);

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
    async fn llama_cpp_multi_gpu_managed_spawn_emits_tensor_split_and_cuda_visible_devices() {
        let allowed = TempDir::new().expect("allowed dir");
        let gguf = allowed.path().join("qwen-32b-q4.gguf");
        fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");
        let fake_bin = allowed.path().join("llama-server");
        fs::write(&fake_bin, b"mock").expect("write bin");

        let gpus = vec![
            GpuTelemetry {
                index: 0,
                name: "GPU 0".to_string(),
                total_vram_mib: 8192,
                used_vram_mib: 2192,
                free_vram_mib: 6000,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
            GpuTelemetry {
                index: 2,
                name: "GPU 2".to_string(),
                total_vram_mib: 16384,
                used_vram_mib: 4384,
                free_vram_mib: 12000,
                temperature_c: None,
                power_watts: None,
                util_pct: None,
                is_unified_memory: false,
            },
        ];

        assert_eq!(compute_llama_tensor_split_csv(&[0, 2], &gpus), "6000,12000");
        assert_eq!(compute_llama_tensor_split_csv(&[0, 2], &[]), "1,1");

        let captured_args = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_envs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let server_handles = Arc::new(Mutex::new(Vec::<tokio::task::JoinHandle<()>>::new()));
        let args_rec = Arc::clone(&captured_args);
        let envs_rec = Arc::clone(&captured_envs);
        let handles_rec = Arc::clone(&server_handles);

        let guards = AgentPathGuards::new(vec![allowed.path().to_path_buf()], Vec::new(), None);
        let pool = Arc::new(ManagedPortPool::new());
        let gpus_clone = gpus.clone();
        let mut provider = LlamaCppProvider::with_options_and_telemetry(
            guards,
            Arc::clone(&pool),
            None,
            Some(fake_bin),
            Arc::new(move || gpus_clone.clone()),
        )
        .expect("provider");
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
            let app = Router::new().route("/health", get(|| async { Json(json!({ "status": "ok" })) }));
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

        // Out-of-range GPU index fails with NotFound.
        let bad_gpu = provider
            .deploy(DeployRequest {
                provider: ProviderKind::LlamaCpp,
                model_path: gguf.display().to_string(),
                model_name: "qwen-32b".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 5],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 8192,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await;
        assert!(matches!(bad_gpu, Err(SwitchboardError::NotFound(_))));

        // Valid multi-GPU [0, 2] spawn verifies proportional tensor-split + CUDA_VISIBLE_DEVICES.
        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::LlamaCpp,
                model_path: gguf.display().to_string(),
                model_name: "qwen-32b".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 2, 0],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 16384,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: false,
            })
            .await
            .expect("multi-gpu llama deploy");

        assert_eq!(worker.gpu_index, 0);
        assert_eq!(worker.gpu_indices, vec![0, 2]);
        assert!((18100..=18199).contains(&worker.port));

        let args = captured_args.lock().clone();
        assert!(args.windows(2).any(|w| w == ["-ngl", "999"]));
        assert!(args.windows(2).any(|w| w == ["--split-mode", "layer"]));
        assert!(args.windows(2).any(|w| w == ["--tensor-split", "6000,12000"]));
        assert!(args.windows(2).any(|w| w == ["--main-gpu", "0"]));
        assert_eq!(
            *captured_envs.lock(),
            vec![("CUDA_VISIBLE_DEVICES".to_string(), "0,2".to_string())]
        );

        // Overlapping GPU 2 rejected when allow_multi_model = false.
        let conflict = provider
            .deploy(DeployRequest {
                provider: ProviderKind::LlamaCpp,
                model_path: gguf.display().to_string(),
                model_name: "second".to_string(),
                gpu_index: 2,
                gpu_indices: Vec::new(),
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 8192,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: false,
            })
            .await;
        assert!(matches!(conflict, Err(SwitchboardError::Conflict(_))));

        // Unload cleanly releases managed child and port lease.
        let unloaded = provider.unload(&worker.worker_id).await.expect("unload");
        assert!(unloaded.unloaded);
        assert_eq!(pool.reserved_count(), 0);
        for h in server_handles.lock().drain(..) {
            h.abort();
        }
    }
}
