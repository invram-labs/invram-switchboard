//! macOS Apple Silicon `mlx_lm.server` / Metal attach provider (`REQ-22`).
//!
//! Probes `SWITCHBOARD_MLX_URL` when configured on any OS, or defaults to
//! `http://127.0.0.1:8080` on macOS. Returns an empty discovery list gracefully
//! when no MLX server is running.

use std::collections::HashMap;
use std::time::Instant;

use async_trait::async_trait;
use parking_lot::RwLock;
use reqwest::Client;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, normalize_gpu_indices, DeployRequest, DiscoveredModel, ProbeRequest,
    ProbeResponse, SwitchEngramRequest, UnloadResponse, WorkerInfo, WorkerState,
};
use switchboard_core::invram_flags::EngramSelection;
use switchboard_core::provider::{ModelProvider, ProviderCapabilities, ProviderKind};
use switchboard_core::SwitchboardError;
use uuid::Uuid;

use crate::providers::{
    build_non_pooling_client, looks_like_vision_model, parse_endpoint_url, query_openai_models,
    run_openai_probe_prompt, unix_time_ms, EXTERNAL_DISCOVERY_TIMEOUT, EXTERNAL_PROBE_TIMEOUT,
};

const DEFAULT_MLX_URL: &str = "http://127.0.0.1:8080";

fn default_platform_mlx_url() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        Some(DEFAULT_MLX_URL.to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[derive(Debug, Clone)]
struct TrackedMlxWorker {
    info: WorkerInfo,
    base_url: String,
}

/// External `ModelProvider` adapter for Apple Silicon `mlx_lm.server` endpoints.
pub struct MlxProvider {
    base_url: Option<String>,
    http_client: Client,
    workers: RwLock<HashMap<String, TrackedMlxWorker>>,
}

impl MlxProvider {
    /// Construct an `MlxProvider` honoring `SWITCHBOARD_MLX_URL` on any OS, or
    /// defaulting to `http://127.0.0.1:8080` on macOS.
    pub fn from_env() -> Result<Self, SwitchboardError> {
        let env_url = std::env::var("SWITCHBOARD_MLX_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let chosen = env_url.or_else(default_platform_mlx_url);

        let normalized = chosen
            .map(|raw| parse_endpoint_url(&raw).map(|(norm, _, _)| norm))
            .transpose()?;
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            base_url: normalized,
            http_client,
            workers: RwLock::new(HashMap::new()),
        })
    }

    /// Construct an `MlxProvider` targeting an explicit `mlx_lm.server` URL.
    pub fn with_base_url(raw_url: String) -> Result<Self, SwitchboardError> {
        let (base_url, _, _) = parse_endpoint_url(&raw_url)?;
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            base_url: Some(base_url),
            http_client,
            workers: RwLock::new(HashMap::new()),
        })
    }

    /// Number of tracked MLX workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.read().len()
    }

    /// Returns `true` if `worker_id` is owned by this provider.
    #[must_use]
    pub fn has_worker(&self, worker_id: &str) -> bool {
        self.workers.read().contains_key(worker_id)
    }

    /// Resolve the upstream base URL for a tracked MLX worker.
    #[must_use]
    pub fn worker_base_url(&self, worker_id: &str) -> Option<String> {
        self.workers
            .read()
            .get(worker_id)
            .map(|w| w.base_url.clone())
    }

    /// Probe worker health and optionally run a short completion prompt.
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
        let healthy = query_openai_models(
            &self.http_client,
            &tracked.base_url,
            ProviderKind::Mlx,
            EXTERNAL_PROBE_TIMEOUT,
        )
        .await
        .is_ok_and(|models| models.iter().any(|m| m.id == tracked.info.model_name));

        if let Some(entry) = self.workers.write().get_mut(&req.worker_id) {
            entry.info.state = if healthy {
                WorkerState::Healthy
            } else {
                WorkerState::Failed
            };
        }

        let sample_output = if healthy {
            if let Some(prompt) = req.prompt.as_deref() {
                run_openai_probe_prompt(
                    &self.http_client,
                    &tracked.base_url,
                    &tracked.info.model_name,
                    prompt,
                )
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
}

#[async_trait]
impl ModelProvider for MlxProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Mlx
    }

    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
        let Some(base_url) = &self.base_url else {
            return Ok(Vec::new());
        };
        Ok(query_openai_models(
            &self.http_client,
            base_url,
            ProviderKind::Mlx,
            EXTERNAL_DISCOVERY_TIMEOUT,
        )
        .await
        .unwrap_or_default())
    }

    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        if req.provider != ProviderKind::Mlx {
            return Err(SwitchboardError::InvalidFlag {
                flag: "provider".to_string(),
                reason: format!("expected `mlx`, got `{}`", req.provider),
            });
        }
        let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;

        let trimmed_path = req.model_path.trim();
        let lower_path = trimmed_path.to_ascii_lowercase();
        let is_explicit_url =
            lower_path.starts_with("http://") || lower_path.starts_with("https://");

        let target_url = if is_explicit_url {
            trimmed_path.to_string()
        } else {
            self.base_url
                .clone()
                .unwrap_or_else(|| DEFAULT_MLX_URL.to_string())
        };

        let (base_url, host, port) = parse_endpoint_url(&target_url)?;
        let discovered = query_openai_models(
            &self.http_client,
            &base_url,
            ProviderKind::Mlx,
            EXTERNAL_PROBE_TIMEOUT,
        )
        .await?;

        let model_name = if !req.model_name.trim().is_empty() {
            req.model_name.trim().to_string()
        } else if !trimmed_path.is_empty() && !is_explicit_url {
            trimmed_path.to_string()
        } else {
            discovered
                .first()
                .map(|m| m.name.clone())
                .ok_or_else(|| {
                    SwitchboardError::InvalidFlag {
                        flag: "model_name".to_string(),
                        reason: "MLX server reported no models and model_name was empty"
                            .to_string(),
                    }
                })?
        };

        super::require_advertised_model(&discovered, &model_name)?;
        let worker_id = format!("mlx-{}", Uuid::new_v4().simple());
        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            32_768
        };
        let supports_vision = looks_like_vision_model(&model_name);

        let info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::Mlx,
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
            TrackedMlxWorker {
                info: info.clone(),
                base_url,
            },
        );
        Ok(info)
    }

    async fn switch_engram(&self, _req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError> {
        Err(SwitchboardError::Conflict(
            "MLX provider does not support live Engram switching".to_string(),
        ))
    }

    async fn unload(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError> {
        self.workers
            .write()
            .remove(worker_id)
            .ok_or_else(|| SwitchboardError::NotFound(format!("worker `{worker_id}` not found")))?;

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
        let mut list: Vec<WorkerInfo> = self
            .workers
            .read()
            .values()
            .map(|w| w.info.clone())
            .collect();
        list.sort_by_key(|w| w.started_at_ms);
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn mlx_provider_discovers_deploys_probes_and_detaches() {
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{ "id": "mlx-community/Qwen2.5-VL-7B-4bit" }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "content": "pong from mlx" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let provider =
            MlxProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port()))
                .expect("provider");

        let models = provider.discover_models().await.expect("discover");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].provider, ProviderKind::Mlx);
        assert!(models[0].supports_vision);

        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Mlx,
                model_path: "mlx-community/Qwen2.5-VL-7B-4bit".to_string(),
                model_name: "mlx-community/Qwen2.5-VL-7B-4bit".to_string(),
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
            .expect("deploy");
        assert_eq!(worker.provider, ProviderKind::Mlx);
        assert_eq!(worker.port, addr.port());
        assert_eq!(worker.model_path, format!("http://127.0.0.1:{}", addr.port()));
        assert!(worker.capabilities.supports_vision);

        let probe = provider
            .probe_worker(ProbeRequest {
                worker_id: worker.worker_id.clone(),
                prompt: Some("hi".to_string()),
            })
            .await
            .expect("probe");
        assert!(probe.healthy);
        assert_eq!(probe.sample_output.as_deref(), Some("pong from mlx"));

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
}
