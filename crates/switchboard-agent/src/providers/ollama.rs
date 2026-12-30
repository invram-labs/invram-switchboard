//! Ollama (`:11434`) auto-detect, warm/attach, probe, and unload provider (`REQ-22`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use parking_lot::RwLock;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, normalize_gpu_indices, DeployRequest, DiscoveredModel, ProbeRequest,
    ProbeResponse, SwitchEngramRequest, UnloadResponse, WorkerInfo, WorkerState,
};
use switchboard_core::invram_flags::EngramSelection;
use switchboard_core::provider::{ModelProvider, ProviderCapabilities, ProviderKind};
use switchboard_core::SwitchboardError;
use uuid::Uuid;

use crate::providers::{
    build_non_pooling_client, looks_like_vision_model, parse_endpoint_url, run_openai_probe_prompt,
    unix_time_ms, EXTERNAL_DISCOVERY_TIMEOUT, EXTERNAL_PROBE_TIMEOUT,
};

const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";
const OLLAMA_WARM_TIMEOUT: Duration = Duration::from_secs(5);
const OLLAMA_UNLOAD_TIMEOUT: Duration = Duration::from_secs(3);
const BYTES_PER_MIB: u64 = 1024 * 1024;

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagModel {
    name: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Clone)]
struct TrackedOllamaWorker {
    info: WorkerInfo,
    base_url: String,
}

/// External `ModelProvider` adapter for a local or LAN Ollama daemon (`:11434`).
pub struct OllamaProvider {
    base_url: String,
    host: String,
    port: u16,
    http_client: Client,
    workers: RwLock<HashMap<String, TrackedOllamaWorker>>,
}

impl OllamaProvider {
    /// Construct an `OllamaProvider` reading `SWITCHBOARD_OLLAMA_URL`
    /// (defaulting to `http://127.0.0.1:11434`).
    pub fn from_env() -> Result<Self, SwitchboardError> {
        let raw = std::env::var("SWITCHBOARD_OLLAMA_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_OLLAMA_URL.to_string());
        Self::with_base_url(raw)
    }

    /// Construct an `OllamaProvider` targeting an explicit Ollama daemon URL.
    pub fn with_base_url(raw_url: String) -> Result<Self, SwitchboardError> {
        let (base_url, host, port) = parse_endpoint_url(&raw_url)?;
        let http_client = build_non_pooling_client()?;
        Ok(Self {
            base_url,
            host,
            port,
            http_client,
            workers: RwLock::new(HashMap::new()),
        })
    }

    /// Number of currently tracked Ollama workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.read().len()
    }

    /// Resolve the upstream base URL for a tracked Ollama worker (for single-port proxying).
    #[must_use]
    pub fn worker_base_url(&self, worker_id: &str) -> Option<String> {
        self.workers
            .read()
            .get(worker_id)
            .map(|w| w.base_url.clone())
    }

    /// Returns `true` if `worker_id` is owned by this provider.
    #[must_use]
    pub fn has_worker(&self, worker_id: &str) -> bool {
        self.workers.read().contains_key(worker_id)
    }

    /// Probe worker health and optionally run a short completion test prompt.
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
        let tags_url = format!("{}/api/tags", tracked.base_url);
        let healthy = self
            .http_client
            .get(&tags_url)
            .timeout(EXTERNAL_PROBE_TIMEOUT)
            .send()
            .await
            .is_ok_and(|resp| resp.status().is_success());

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

    /// Check whether the Ollama daemon is currently responding on `/api/tags`.
    pub async fn is_reachable(&self) -> bool {
        let url = format!("{}/api/tags", self.base_url);
        self.http_client
            .get(&url)
            .timeout(EXTERNAL_DISCOVERY_TIMEOUT)
            .send()
            .await
            .is_ok_and(|resp| resp.status().is_success())
    }

    async fn fetch_tags(&self, timeout: Duration) -> Result<Vec<OllamaTagModel>, SwitchboardError> {
        let url = format!("{}/api/tags", self.base_url);
        let resp = self
            .http_client
            .get(&url)
            .timeout(timeout)
            .send()
            .await
            .map_err(|err| {
                SwitchboardError::Upstream(format!("Ollama daemon `{url}` unreachable: {err}"))
            })?;

        if !resp.status().is_success() {
            return Err(SwitchboardError::Upstream(format!(
                "Ollama `/api/tags` returned HTTP {}",
                resp.status()
            )));
        }

        let parsed: OllamaTagsResponse = resp.json().await.map_err(|err| {
            SwitchboardError::Upstream(format!("invalid Ollama `/api/tags` JSON: {err}"))
        })?;
        Ok(parsed.models)
    }
}

#[async_trait]
impl ModelProvider for OllamaProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Ollama
    }

    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
        let Ok(tags) = self.fetch_tags(EXTERNAL_DISCOVERY_TIMEOUT).await else {
            return Ok(Vec::new());
        };

        Ok(tags
            .into_iter()
            .filter(|m| !m.name.trim().is_empty())
            .map(|m| {
                let name = m.name.trim().to_string();
                let estimated_vram_mib = if m.size > 0 {
                    m.size.div_ceil(BYTES_PER_MIB).max(256)
                } else {
                    0
                };
                DiscoveredModel {
                    id: name.clone(),
                    name: name.clone(),
                    path: name.clone(),
                    provider: ProviderKind::Ollama,
                    size_bytes: m.size,
                    estimated_vram_mib,
                    supports_engram: false,
                    supports_vision: looks_like_vision_model(&name),
                    supports_tools: true,
                }
            })
            .collect())
    }

    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError> {
        if req.provider != ProviderKind::Ollama {
            return Err(SwitchboardError::InvalidFlag {
                flag: "provider".to_string(),
                reason: format!("expected `ollama`, got `{}`", req.provider),
            });
        }
        let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)?;

        let model_tag = if !req.model_name.trim().is_empty() {
            req.model_name.trim().to_string()
        } else if !req.model_path.trim().is_empty() {
            req.model_path.trim().to_string()
        } else {
            return Err(SwitchboardError::InvalidFlag {
                flag: "model_name".to_string(),
                reason: "Ollama deploy requires a non-empty model name or tag".to_string(),
            });
        };

        // Verify Ollama is reachable and validate tag against discovered tags when present.
        let tags = self.fetch_tags(EXTERNAL_PROBE_TIMEOUT).await?;
        let mut matched_size_bytes = 0u64;
        if !tags.is_empty() {
            let found = tags.iter().find(|t| {
                t.name == model_tag
                    || t.name == format!("{model_tag}:latest")
                    || t.name.strip_suffix(":latest") == Some(model_tag.as_str())
            });
            match found {
                Some(entry) => matched_size_bytes = entry.size,
                None => {
                    return Err(SwitchboardError::NotFound(format!(
                        "Ollama model `{model_tag}` not found in `/api/tags`"
                    )));
                }
            }
        }

        // Warm the model in Ollama (non-fatal if warming takes longer than timeout).
        let generate_url = format!("{}/api/generate", self.base_url);
        let warm_body = json!({
            "model": model_tag,
            "prompt": "",
            "stream": false,
            "keep_alive": "5m"
        });
        if let Err(err) = self
            .http_client
            .post(&generate_url)
            .timeout(OLLAMA_WARM_TIMEOUT)
            .json(&warm_body)
            .send()
            .await
        {
            tracing::debug!(model = %model_tag, error = %err, "ollama warm request did not complete within timeout; proceeding");
        }

        let worker_id = format!("ollama-{}", Uuid::new_v4().simple());
        let max_seq_len = if req.max_seq_len > 0 {
            req.max_seq_len
        } else {
            32_768
        };
        let supports_vision = looks_like_vision_model(&model_tag);
        let vram_weights_mib = if matched_size_bytes > 0 {
            (matched_size_bytes as f64) / (BYTES_PER_MIB as f64)
        } else {
            0.0
        };

        let model_path = if has_https_or_subpath(&self.base_url) {
            self.base_url.clone()
        } else {
            model_tag.clone()
        };

        let info = WorkerInfo {
            worker_id: worker_id.clone(),
            provider: ProviderKind::Ollama,
            model_name: model_tag,
            model_path,
            slot: req.slot,
            gpu_index: indices[0],
            gpu_indices: compact_gpu_indices_field(&indices),
            host: self.host.clone(),
            port: self.port,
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

        self.workers.write().insert(
            worker_id,
            TrackedOllamaWorker {
                info: info.clone(),
                base_url: self.base_url.clone(),
            },
        );

        Ok(info)
    }

    async fn switch_engram(&self, _req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError> {
        Err(SwitchboardError::Conflict(
            "Ollama provider does not support live Engram switching".to_string(),
        ))
    }

    async fn unload(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError> {
        let removed = self
            .workers
            .write()
            .remove(worker_id)
            .ok_or_else(|| SwitchboardError::NotFound(format!("worker `{worker_id}` not found")))?;

        let generate_url = format!("{}/api/generate", removed.base_url);
        let _ = self
            .http_client
            .post(&generate_url)
            .timeout(OLLAMA_UNLOAD_TIMEOUT)
            .json(&json!({
                "model": removed.info.model_name,
                "prompt": "",
                "stream": false,
                "keep_alive": 0
            }))
            .send()
            .await;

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

fn has_https_or_subpath(base_url: &str) -> bool {
    if base_url.starts_with("https://") {
        return true;
    }
    base_url
        .strip_prefix("http://")
        .is_some_and(|rest| rest.contains('/'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn ollama_provider_discovers_deploys_probes_unloads_and_rejects_engram() {
        let keep_alive_zero_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&keep_alive_zero_hits);

        let app = Router::new()
            .route(
                "/api/tags",
                get(|| async {
                    Json(json!({
                        "models": [
                            { "name": "qwen2.5-coder:7b", "size": 4_500_000_000u64 },
                            { "name": "llava-vision:latest", "size": 5_000_000_000u64 }
                        ]
                    }))
                }),
            )
            .route(
                "/api/generate",
                post(move |Json(body): Json<serde_json::Value>| {
                    let hits = Arc::clone(&hits_clone);
                    async move {
                        if body["keep_alive"] == json!(0) {
                            hits.fetch_add(1, Ordering::SeqCst);
                        }
                        Json(json!({ "done": true }))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "content": "pong from ollama" } }]
                    }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let provider =
            OllamaProvider::with_base_url(format!("http://127.0.0.1:{}", addr.port()))
                .expect("provider");

        let models = provider.discover_models().await.expect("discover");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].provider, ProviderKind::Ollama);
        assert!(!models[0].supports_engram);
        assert!(models[1].supports_vision);

        let deploy_req = DeployRequest {
            provider: ProviderKind::Ollama,
            model_path: "qwen2.5-coder:7b".to_string(),
            model_name: "qwen2.5-coder:7b".to_string(),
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

        let worker = provider.deploy(deploy_req).await.expect("deploy");
        assert_eq!(worker.provider, ProviderKind::Ollama);
        assert_eq!(worker.port, addr.port());
        assert_eq!(worker.host, "127.0.0.1");
        assert_eq!(worker.engram_gpu_vram_mib, 0);

        let probe = provider
            .probe_worker(ProbeRequest {
                worker_id: worker.worker_id.clone(),
                prompt: Some("ping".to_string()),
            })
            .await
            .expect("probe");
        assert!(probe.healthy);
        assert_eq!(probe.sample_output.as_deref(), Some("pong from ollama"));

        // Engram switching is unsupported on Ollama -> Conflict.
        let sw_err = provider
            .switch_engram(SwitchEngramRequest {
                worker_id: worker.worker_id.clone(),
                engram: EngramSelection::None,
                drain_timeout_secs: None,
            })
            .await
            .expect_err("engram conflict");
        assert!(matches!(sw_err, SwitchboardError::Conflict(_)));

        let unloaded = provider.unload(&worker.worker_id).await.expect("unload");
        assert!(unloaded.unloaded);
        assert_eq!(keep_alive_zero_hits.load(Ordering::SeqCst), 1);
        assert_eq!(provider.worker_count(), 0);

        handle.abort();
    }

    #[tokio::test]
    async fn ollama_provider_discover_returns_empty_gracefully_when_offline() {
        // Bind and immediately drop a port so connection is refused cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);

        let provider =
            OllamaProvider::with_base_url(format!("http://127.0.0.1:{port}")).expect("provider");
        let models = provider.discover_models().await.expect("graceful empty");
        assert!(models.is_empty());
    }
}
