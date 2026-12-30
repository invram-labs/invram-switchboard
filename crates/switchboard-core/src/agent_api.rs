//! Switchboard Node Agent (`:8089`) REST & SSE control-plane schemas (`REQ-04`, `REQ-11`..`REQ-16`).

use serde::{Deserialize, Serialize};

use crate::error::SwitchboardError;
use crate::invram_flags::{EngramMode, EngramSelection, InvramHealthStats};
use crate::provider::{ProviderCapabilities, ProviderKind};
use crate::routing::SlotAlias;

/// Maximum number of GPUs that may be pooled for a single model on one workstation.
pub const MAX_POOLED_GPUS_PER_WORKSTATION: usize = 16;

/// Validate and normalize a workstation GPU selection (`primary`, `indices`).
///
/// - Rejects more than [`MAX_POOLED_GPUS_PER_WORKSTATION`] entries with
///   [`SwitchboardError::InvalidFlag`] (`flag = "gpu_indices"`).
/// - Deduplicates indices while preserving caller order.
/// - Falls back to `vec![primary]` when `indices` is empty.
pub fn normalize_gpu_indices(
    primary: u32,
    indices: &[u32],
) -> Result<Vec<u32>, SwitchboardError> {
    if indices.len() > MAX_POOLED_GPUS_PER_WORKSTATION {
        return Err(SwitchboardError::InvalidFlag {
            flag: "gpu_indices".to_string(),
            reason: format!(
                "at most {MAX_POOLED_GPUS_PER_WORKSTATION} GPUs may be pooled on a single workstation, got {}",
                indices.len()
            ),
        });
    }

    let mut dedup = Vec::with_capacity(indices.len().max(1));
    for &idx in indices {
        if !dedup.contains(&idx) {
            dedup.push(idx);
        }
    }
    if dedup.is_empty() {
        dedup.push(primary);
    }
    if dedup.len() > MAX_POOLED_GPUS_PER_WORKSTATION {
        return Err(SwitchboardError::InvalidFlag {
            flag: "gpu_indices".to_string(),
            reason: format!(
                "at most {MAX_POOLED_GPUS_PER_WORKSTATION} unique GPUs may be pooled on a single workstation, got {}",
                dedup.len()
            ),
        });
    }
    Ok(dedup)
}

/// Infallibly resolve the effective ordered, deduplicated GPU list (capped at
/// [`MAX_POOLED_GPUS_PER_WORKSTATION`]), falling back to `vec![primary]` when empty.
#[must_use]
pub fn effective_gpu_indices(primary: u32, indices: &[u32]) -> Vec<u32> {
    let mut dedup = Vec::with_capacity(indices.len().clamp(1, MAX_POOLED_GPUS_PER_WORKSTATION));
    for &idx in indices {
        if !dedup.contains(&idx) {
            dedup.push(idx);
            if dedup.len() >= MAX_POOLED_GPUS_PER_WORKSTATION {
                break;
            }
        }
    }
    if dedup.is_empty() {
        dedup.push(primary);
    }
    dedup
}

/// Compact a normalized GPU list for wire serialization so single-GPU payloads
/// omit `gpu_indices` (`Vec::new()`) and remain 100% backwards-compatible.
#[must_use]
pub fn compact_gpu_indices_field(indices: &[u32]) -> Vec<u32> {
    if indices.len() <= 1 {
        Vec::new()
    } else {
        indices.to_vec()
    }
}

/// Per-GPU or Apple Silicon unified-memory telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub index: u32,
    pub name: String,
    pub total_vram_mib: u64,
    pub used_vram_mib: u64,
    pub free_vram_mib: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_watts: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub util_pct: Option<u32>,
    pub is_unified_memory: bool,
}

/// Host operating system, CPU, and RAM telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostTelemetry {
    pub os: String,
    pub arch: String,
    pub hostname: String,
    pub cpu_cores: u32,
    pub ram_total_mib: u64,
    pub ram_free_mib: u64,
}

/// Lifecycle state of a managed or attached inference worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Booting,
    Healthy,
    Draining,
    SwitchingEngram,
    Unloading,
    Failed,
}

/// Full runtime metadata and telemetry for a running worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub worker_id: String,
    pub provider: ProviderKind,
    pub model_name: String,
    pub model_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<SlotAlias>,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    pub host: String,
    pub port: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub state: WorkerState,
    #[serde(default)]
    pub engram: EngramSelection,
    /// Always `0` for host-RAM and NVMe Engram tables.
    pub engram_gpu_vram_mib: u64,
    pub max_seq_len: u32,
    pub mtp_enabled: bool,
    pub thinking_enabled: bool,
    pub capabilities: ProviderCapabilities,
    pub vram_weights_mib: f64,
    pub vram_kv_mib: f64,
    pub uva_host_mib: f64,
    pub queue_depth: u64,
    pub in_flight: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    pub started_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

/// Lightweight health payload returned by Node Agent `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentHealthResponse {
    pub status: String,
    pub version: String,
    pub os: String,
    pub arch: String,
    pub auth_required: bool,
    pub worker_count: usize,
}

/// Full node telemetry and worker roster returned by `GET /agent/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentStatusResponse {
    pub node_id: String,
    pub version: String,
    pub host: HostTelemetry,
    pub gpus: Vec<GpuTelemetry>,
    pub workers: Vec<WorkerInfo>,
    pub uptime_secs: u64,
}

/// Single model artifact discovered on a node by `GET /agent/inventory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub name: String,
    pub path: String,
    pub provider: ProviderKind,
    pub size_bytes: u64,
    pub estimated_vram_mib: u64,
    pub supports_engram: bool,
    pub supports_vision: bool,
    pub supports_tools: bool,
}

/// Single Engram `.bin` cartridge discovered on a node by `GET /agent/inventory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredEngram {
    pub id: String,
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub recommended_mode: EngramMode,
}

/// Model & Engram inventory returned by `GET /agent/inventory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentInventoryResponse {
    pub models: Vec<DiscoveredModel>,
    pub engrams: Vec<DiscoveredEngram>,
    pub available_providers: Vec<ProviderKind>,
}

/// Request payload for `POST /agent/deploy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeployRequest {
    pub provider: ProviderKind,
    pub model_path: String,
    pub model_name: String,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<SlotAlias>,
    #[serde(default)]
    pub engram: EngramSelection,
    #[serde(
        default,
        deserialize_with = "crate::invram_flags::deserialize_max_seq_len_or_auto"
    )]
    pub max_seq_len: u32,
    pub mtp: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_vocab_limit: Option<u32>,
    pub no_think: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cubin_dir: Option<String>,
    #[serde(default)]
    pub allow_multi_model: bool,
}

/// Streamed SSE progress event emitted during `POST /agent/deploy`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum DeployBootEvent {
    PreflightOk {
        gpu_index: u32,
        free_vram_mib: u64,
        estimated_total_mib: u64,
        engram_gpu_vram_mib: u64,
    },
    SpawningWorker {
        worker_id: String,
        port: u16,
        pid: Option<u32>,
    },
    LoadingWeights {
        worker_id: String,
        message: String,
    },
    CapturingCudaGraph {
        worker_id: String,
        message: String,
    },
    Healthy {
        worker: Box<WorkerInfo>,
    },
    Failed {
        worker_id: Option<String>,
        error: String,
    },
}

/// Synchronous deploy completion response payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeployResponse {
    pub worker: WorkerInfo,
}

/// Request payload for `POST /agent/switch-engram`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchEngramRequest {
    pub worker_id: String,
    pub engram: EngramSelection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_timeout_secs: Option<u64>,
}

/// Request payload for `POST /agent/unload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadRequest {
    pub worker_id: String,
}

/// Response payload for `POST /agent/unload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadResponse {
    pub worker_id: String,
    pub unloaded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_vram_mib: Option<u64>,
}

/// Request payload for `POST /agent/probe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeRequest {
    pub worker_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

/// Response payload for `POST /agent/probe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeResponse {
    pub worker_id: String,
    pub healthy: bool,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_stats: Option<InvramHealthStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_output: Option<String>,
}

/// Pre-flight stacked VRAM headroom indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreflightLevel {
    Green,
    Amber,
    Red,
}

/// Request payload for VRAM headroom preflight estimation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramPreflightRequest {
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    pub model_path: String,
    #[serde(
        default,
        deserialize_with = "crate::invram_flags::deserialize_max_seq_len_or_auto"
    )]
    pub max_seq_len: u32,
    #[serde(default)]
    pub engram: EngramSelection,
}

/// Stacked VRAM headroom preflight report.
///
/// `engram_gpu_vram_mib` is always `0` because Engram lives strictly in host RAM or NVMe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramPreflightResponse {
    pub level: PreflightLevel,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    pub gpu_total_mib: u64,
    pub currently_used_mib: u64,
    pub estimated_weights_mib: u64,
    pub estimated_kv_mib: u64,
    pub engram_gpu_vram_mib: u64,
    pub projected_total_mib: u64,
    pub projected_free_mib: i64,
    #[serde(default)]
    pub conflicting_worker_ids: Vec<String>,
    pub message: String,
}

impl VramPreflightResponse {
    /// Compute a stacked preflight verdict with `0 MiB` GPU VRAM overhead for Engram.
    #[must_use]
    pub fn evaluate(
        gpu_index: u32,
        gpu_total_mib: u64,
        currently_used_mib: u64,
        estimated_weights_mib: u64,
        estimated_kv_mib: u64,
        conflicting_worker_ids: Vec<String>,
    ) -> Self {
        let engram_gpu_vram_mib = 0u64;
        let projected_total_mib = currently_used_mib
            .saturating_add(estimated_weights_mib)
            .saturating_add(estimated_kv_mib);
        let projected_free_mib = (gpu_total_mib as i64) - (projected_total_mib as i64);

        let (level, message) = if projected_free_mib < 256 {
            (
                PreflightLevel::Red,
                format!(
                    "Insufficient VRAM on GPU {gpu_index}: projected {projected_total_mib} MiB / {gpu_total_mib} MiB (Engram GPU VRAM: 0 MiB)"
                ),
            )
        } else if projected_free_mib < 1024 {
            (
                PreflightLevel::Amber,
                format!(
                    "Tight VRAM headroom on GPU {gpu_index}: {projected_free_mib} MiB remaining (Engram GPU VRAM: 0 MiB)"
                ),
            )
        } else {
            (
                PreflightLevel::Green,
                format!(
                    "Healthy VRAM headroom on GPU {gpu_index}: {projected_free_mib} MiB remaining (Engram GPU VRAM: 0 MiB)"
                ),
            )
        };

        Self {
            level,
            gpu_index,
            gpu_indices: Vec::new(),
            gpu_total_mib,
            currently_used_mib,
            estimated_weights_mib,
            estimated_kv_mib,
            engram_gpu_vram_mib,
            projected_total_mib,
            projected_free_mib,
            conflicting_worker_ids,
            message,
        }
    }

    /// Compute a stacked preflight verdict pooled across 2+ GPUs on the same workstation.
    ///
    /// Delegates directly to [`Self::evaluate`] when `gpu_indices.len() <= 1`.
    #[must_use]
    pub fn evaluate_pooled(
        gpu_indices: &[u32],
        gpu_total_mib: u64,
        currently_used_mib: u64,
        min_per_gpu_free_mib: u64,
        estimated_weights_mib: u64,
        estimated_kv_mib: u64,
        conflicting_worker_ids: Vec<String>,
    ) -> Self {
        if gpu_indices.len() <= 1 {
            return Self::evaluate(
                gpu_indices.first().copied().unwrap_or(0),
                gpu_total_mib,
                currently_used_mib,
                estimated_weights_mib,
                estimated_kv_mib,
                conflicting_worker_ids,
            );
        }

        let n = gpu_indices.len() as i64;
        let engram_gpu_vram_mib = 0u64;
        let projected_total_mib = currently_used_mib
            .saturating_add(estimated_weights_mib)
            .saturating_add(estimated_kv_mib);
        let projected_free_mib = (gpu_total_mib as i64) - (projected_total_mib as i64);

        let (level, message) = if projected_free_mib < 256 * n || min_per_gpu_free_mib < 256 {
            let msg = if projected_free_mib < 256 * n {
                format!(
                    "Insufficient pooled VRAM on GPUs {gpu_indices:?}: projected {projected_total_mib} MiB / {gpu_total_mib} MiB (Engram GPU VRAM: 0 MiB)"
                )
            } else {
                format!(
                    "Insufficient per-GPU headroom on GPUs {gpu_indices:?}: tightest GPU has {min_per_gpu_free_mib} MiB free (< 256 MiB) (Engram GPU VRAM: 0 MiB)"
                )
            };
            (PreflightLevel::Red, msg)
        } else if projected_free_mib < 1024 * n {
            (
                PreflightLevel::Amber,
                format!(
                    "Tight pooled VRAM headroom on GPUs {gpu_indices:?}: {projected_free_mib} MiB remaining (Engram GPU VRAM: 0 MiB)"
                ),
            )
        } else {
            (
                PreflightLevel::Green,
                format!(
                    "Healthy pooled VRAM headroom on GPUs {gpu_indices:?}: {projected_free_mib} MiB remaining (Engram GPU VRAM: 0 MiB)"
                ),
            )
        };

        Self {
            level,
            gpu_index: gpu_indices[0],
            gpu_indices: gpu_indices.to_vec(),
            gpu_total_mib,
            currently_used_mib,
            estimated_weights_mib,
            estimated_kv_mib,
            engram_gpu_vram_mib,
            projected_total_mib,
            projected_free_mib,
            conflicting_worker_ids,
            message,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_preflight_always_reports_zero_engram_gpu_vram() {
        let green = VramPreflightResponse::evaluate(0, 12288, 1024, 7200, 512, vec![]);
        assert_eq!(green.level, PreflightLevel::Green);
        assert_eq!(green.engram_gpu_vram_mib, 0);
        assert_eq!(green.projected_total_mib, 8736);

        let red = VramPreflightResponse::evaluate(0, 12288, 8000, 7200, 512, vec!["w-1".into()]);
        assert_eq!(red.level, PreflightLevel::Red);
        assert_eq!(red.engram_gpu_vram_mib, 0);
        assert!(red.projected_free_mib < 0);
        assert!(red.gpu_indices.is_empty());
    }

    #[test]
    fn normalize_and_compact_gpu_indices_dedup_preserve_order_and_cap_at_16() {
        assert_eq!(normalize_gpu_indices(2, &[]).expect("fallback"), vec![2]);
        assert_eq!(
            normalize_gpu_indices(0, &[2, 0, 2, 1]).expect("dedup"),
            vec![2, 0, 1]
        );
        assert_eq!(effective_gpu_indices(3, &[]), vec![3]);
        assert_eq!(effective_gpu_indices(0, &[1, 0, 1]), vec![1, 0]);
        assert_eq!(compact_gpu_indices_field(&[]), Vec::<u32>::new());
        assert_eq!(compact_gpu_indices_field(&[0]), Vec::<u32>::new());
        assert_eq!(compact_gpu_indices_field(&[0, 1]), vec![0, 1]);

        let seventeen: Vec<u32> = (0..17).collect();
        let err = normalize_gpu_indices(0, &seventeen).expect_err("reject >16 GPUs");
        assert!(matches!(
            err,
            SwitchboardError::InvalidFlag { ref flag, .. } if flag == "gpu_indices"
        ));
        assert_eq!(effective_gpu_indices(0, &seventeen).len(), 16);
    }

    #[test]
    fn evaluate_pooled_scales_thresholds_and_enforces_per_gpu_floor() {
        // Single GPU delegates to evaluate() and leaves gpu_indices empty.
        let single = VramPreflightResponse::evaluate_pooled(&[1], 12288, 1024, 11264, 4000, 256, vec![]);
        assert_eq!(single.gpu_index, 1);
        assert!(single.gpu_indices.is_empty());
        assert_eq!(single.level, PreflightLevel::Green);
        let single_json = serde_json::to_string(&single).expect("json");
        assert!(!single_json.contains("gpu_indices"));

        // 2-GPU Green: total 24576, used 2000, model 16000, kv 512 -> free 6064 >= 2048.
        let green = VramPreflightResponse::evaluate_pooled(
            &[0, 1],
            24576,
            2000,
            10000,
            16000,
            512,
            vec![],
        );
        assert_eq!(green.level, PreflightLevel::Green);
        assert_eq!(green.gpu_index, 0);
        assert_eq!(green.gpu_indices, vec![0, 1]);
        assert_eq!(green.engram_gpu_vram_mib, 0);
        assert!(green.message.contains("GPUs [0, 1]"));
        assert!(green.message.contains("(Engram GPU VRAM: 0 MiB)"));

        // 2-GPU Amber: projected_free = 1500 (< 1024 * 2, >= 256 * 2), min_per_gpu_free = 800 >= 256.
        let amber = VramPreflightResponse::evaluate_pooled(
            &[0, 1],
            16000,
            2000,
            800,
            12000,
            500,
            vec![],
        );
        assert_eq!(amber.level, PreflightLevel::Amber);
        assert!(amber.message.contains("GPUs [0, 1]"));

        // 2-GPU Red due to min_per_gpu_free_mib < 256 even when pooled total has plenty of headroom.
        let red_floor = VramPreflightResponse::evaluate_pooled(
            &[0, 1],
            24576,
            8000,
            128,
            4000,
            512,
            vec!["w-busy".into()],
        );
        assert_eq!(red_floor.level, PreflightLevel::Red);
        assert_eq!(red_floor.conflicting_worker_ids, vec!["w-busy"]);
        assert!(red_floor.message.contains("GPUs [0, 1]"));
        assert!(red_floor.message.contains("(Engram GPU VRAM: 0 MiB)"));

        // 2-GPU Red due to total free < 256 * 2.
        let red_total = VramPreflightResponse::evaluate_pooled(
            &[0, 1],
            16000,
            2000,
            6000,
            13500,
            200,
            vec![],
        );
        assert_eq!(red_total.level, PreflightLevel::Red);
        assert_eq!(red_total.projected_free_mib, 300);
    }

    #[test]
    fn deploy_and_preflight_requests_accept_auto_and_numeric_max_seq_len() {
        let deploy_auto: DeployRequest = serde_json::from_str(
            r#"{
                "provider": "invram_native",
                "model_path": "/models/demo.g8d",
                "model_name": "demo",
                "gpu_index": 0,
                "max_seq_len": "auto",
                "mtp": true,
                "no_think": false
            }"#,
        )
        .expect("deploy auto");
        assert_eq!(deploy_auto.max_seq_len, 0);

        let deploy_str: DeployRequest = serde_json::from_str(
            r#"{
                "provider": "invram_native",
                "model_path": "/models/demo.g8d",
                "model_name": "demo",
                "gpu_index": 0,
                "max_seq_len": "32768",
                "mtp": true,
                "no_think": false
            }"#,
        )
        .expect("deploy str");
        assert_eq!(deploy_str.max_seq_len, 32768);

        let pf_auto: VramPreflightRequest = serde_json::from_str(
            r#"{
                "gpu_index": 0,
                "model_path": "/models/demo.g8d",
                "max_seq_len": "AUTO"
            }"#,
        )
        .expect("preflight auto");
        assert_eq!(pf_auto.max_seq_len, 0);

        let pf_default: VramPreflightRequest = serde_json::from_str(
            r#"{
                "gpu_index": 0,
                "model_path": "/models/demo.g8d"
            }"#,
        )
        .expect("preflight default");
        assert_eq!(pf_default.max_seq_len, 0);
    }
}
