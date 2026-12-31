//! Exact `invram-run v0.3.0` CLI flag builder, strict port validator, and
//! `/health` telemetry schema (`ORD-002`, `REQ-02`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::agent_api::MAX_POOLED_GPUS_PER_WORKSTATION;
use crate::constants::{
    AGENT_DEFAULT_PORT, DEFAULT_MTP_K, DEFAULT_MTP_VOCAB_LIMIT, GATEWAY_DEFAULT_PORT,
    MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN, MAX_SEQ_LEN_AUTO, MAX_SEQ_LEN_MAX,
    MAX_SEQ_LEN_MIN,
};
use crate::error::SwitchboardError;

/// Backing storage tier for a mounted modular Engram table.
///
/// All 3 modes (`ram`, `nvme`, `auto`) keep GPU VRAM overhead at `0 MiB`.
/// `Auto` (`--engram-mode auto`) enables per-prompt Auto-Engram gating on
/// `invram-run v0.3.6+` while staying backwards-compatible with `v0.3.0..v0.3.5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngramMode {
    /// Keep Engram table resident in host RAM.
    Ram,
    /// Stream Engram table asynchronously from NVMe storage.
    Nvme,
    /// Enable per-prompt Auto-Engram gating on `invram-run v0.3.6+`
    /// (`0 MiB` GPU VRAM; backwards-compatible with `v0.3.0..v0.3.5`).
    Auto,
}

impl EngramMode {
    /// Exact CLI value accepted by `invram-run --engram-mode`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ram => "ram",
            Self::Nvme => "nvme",
            Self::Auto => "auto",
        }
    }
}

/// Engram mounting selection for a managed `invram-run` worker.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EngramSelection {
    /// Engram explicitly disabled (emits `--engram none` so `v0.3.0` does not auto-detect).
    #[default]
    None,
    /// Mount a specific canonical Engram `.bin` file in host RAM, NVMe, or Auto-Engram mode.
    File { path: PathBuf, mode: EngramMode },
}

/// Validated launch configuration for a managed `invram-run v0.3.0 serve` worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvramRunConfig {
    /// Path to model directory or `.g8d` model file.
    pub model: PathBuf,
    /// CUDA GPU ordinal passed to `--device`.
    pub device: u32,
    /// Optional multi-GPU device list passed to `--devices` when the installed engine advertises that flag.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<u32>,
    /// Bind host (must be `"127.0.0.1"` for managed local workers).
    pub host: String,
    /// Managed worker port (must be within `18100..=18199`).
    pub port: u16,
    /// Logical model or slot identifier passed to `--model-name`.
    pub model_name: String,
    /// Engram selection (`None` emits `--engram none`).
    #[serde(default)]
    pub engram: EngramSelection,
    /// Static KV cache sequence length (`0` for `auto`, or `4096..=1048576`).
    pub max_seq_len: u32,
    /// Enable (`--mtp`) or disable (`--no-mtp`) speculative multi-token decoding.
    pub mtp: bool,
    /// Speculative draft depth passed to `--mtp-k` when `mtp == true`.
    pub mtp_k: u32,
    /// Optional vocabulary narrowing limit passed to `--mtp-vocab-limit` when `mtp == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_vocab_limit: Option<u32>,
    /// Disable default `<think>` prefill via `--no-think`.
    ///
    /// When `false`, no thinking flag is emitted (`--think` does not exist in `v0.3.0`).
    pub no_think: bool,
    /// Optional explicit AOT cubin directory. Omitted when `None` so `invram-run` auto-resolves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cubin_dir: Option<PathBuf>,
}

impl InvramRunConfig {
    /// Convenience constructor with safe `invram-run v0.3.0` defaults.
    #[must_use]
    pub fn new(
        model: PathBuf,
        device: u32,
        port: u16,
        model_name: impl Into<String>,
    ) -> Self {
        Self {
            model,
            device,
            devices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port,
            model_name: model_name.into(),
            engram: EngramSelection::None,
            max_seq_len: MAX_SEQ_LEN_MIN,
            mtp: true,
            mtp_k: DEFAULT_MTP_K,
            mtp_vocab_limit: Some(DEFAULT_MTP_VOCAB_LIMIT),
            no_think: false,
            cubin_dir: None,
        }
    }

    /// Validate all ports, bounds, and safety invariants before spawning `invram-run`.
    pub fn validate(&self) -> Result<(), SwitchboardError> {
        validate_managed_port(self.port)?;

        if self.devices.len() > MAX_POOLED_GPUS_PER_WORKSTATION {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--devices".to_string(),
                reason: format!(
                    "at most {MAX_POOLED_GPUS_PER_WORKSTATION} devices may be passed to --devices, got {}",
                    self.devices.len()
                ),
            });
        }

        if self.host != "127.0.0.1" {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--host".to_string(),
                reason: format!(
                    "managed invram-run workers must bind strictly to 127.0.0.1, got `{}`",
                    self.host
                ),
            });
        }

        let model_str = path_to_clean_str(&self.model, "--model")?;
        if model_str.trim().is_empty() {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--model".to_string(),
                reason: "model path must not be empty".to_string(),
            });
        }

        if self.model_name.trim().is_empty()
            || self.model_name.starts_with('-')
            || self.model_name.chars().any(char::is_control)
        {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--model-name".to_string(),
                reason: "model_name must be non-empty, not start with `-`, and contain no control characters".to_string(),
            });
        }

        if self.max_seq_len != MAX_SEQ_LEN_AUTO
            && !(MAX_SEQ_LEN_MIN..=MAX_SEQ_LEN_MAX).contains(&self.max_seq_len)
        {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--max-seq-len".to_string(),
                reason: format!(
                    "max_seq_len {} is outside supported range {}..={} (or {} for auto)",
                    self.max_seq_len, MAX_SEQ_LEN_MIN, MAX_SEQ_LEN_MAX, MAX_SEQ_LEN_AUTO
                ),
            });
        }

        if self.mtp && !(1..=16).contains(&self.mtp_k) {
            return Err(SwitchboardError::InvalidFlag {
                flag: "--mtp-k".to_string(),
                reason: format!("mtp_k {} must be within 1..=16", self.mtp_k),
            });
        }

        if let EngramSelection::File { path, .. } = &self.engram {
            let engram_str = path_to_clean_str(path, "--engram")?;
            if engram_str.trim().is_empty()
                || engram_str.eq_ignore_ascii_case("none")
                || engram_str.eq_ignore_ascii_case("auto")
            {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "--engram".to_string(),
                    reason: "engram file path must be a concrete file path, not empty/none/auto"
                        .to_string(),
                });
            }
        }

        if let Some(cubin_dir) = &self.cubin_dir {
            let cubin_str = path_to_clean_str(cubin_dir, "--cubin-dir")?;
            if cubin_str.trim().is_empty() {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "--cubin-dir".to_string(),
                    reason: "cubin_dir must not be empty when specified".to_string(),
                });
            }
        }

        Ok(())
    }

    /// Build the exact `argv` vector for `invram-run serve ...` using ONLY
    /// verified `v0.3.0` flags (`ORD-002`).
    pub fn to_serve_args(&self) -> Result<Vec<String>, SwitchboardError> {
        self.validate()?;

        let model_str = path_to_clean_str(&self.model, "--model")?;
        let mut args = vec![
            "serve".to_string(),
            "--model".to_string(),
            model_str,
        ];
        if self.devices.len() > 1 {
            let csv = self
                .devices
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            args.push("--devices".to_string());
            args.push(csv);
        } else {
            args.push("--device".to_string());
            args.push(self.device.to_string());
        }
        args.extend([
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            self.port.to_string(),
            "--model-name".to_string(),
            self.model_name.clone(),
        ]);

        match &self.engram {
            EngramSelection::None => {
                // CRITICAL: omitting --engram defaults to "auto" in invram-run v0.3.0.
                args.push("--engram".to_string());
                args.push("none".to_string());
            }
            EngramSelection::File { path, mode } => {
                let engram_str = path_to_clean_str(path, "--engram")?;
                args.push("--engram".to_string());
                args.push(engram_str);
                args.push("--engram-mode".to_string());
                args.push(mode.as_str().to_string());
            }
        }

        args.push("--max-seq-len".to_string());
        if self.max_seq_len == MAX_SEQ_LEN_AUTO {
            args.push("auto".to_string());
        } else {
            args.push(self.max_seq_len.to_string());
        }

        if self.mtp {
            args.push("--mtp".to_string());
            args.push("--mtp-k".to_string());
            args.push(self.mtp_k.to_string());
            if let Some(limit) = self.mtp_vocab_limit {
                args.push("--mtp-vocab-limit".to_string());
                args.push(limit.to_string());
            }
        } else {
            args.push("--no-mtp".to_string());
        }

        if self.no_think {
            args.push("--no-think".to_string());
        }

        if let Some(cubin_dir) = &self.cubin_dir {
            let cubin_str = path_to_clean_str(cubin_dir, "--cubin-dir")?;
            args.push("--cubin-dir".to_string());
            args.push(cubin_str);
        }

        Ok(args)
    }
}

fn path_to_clean_str(path: &std::path::Path, flag: &str) -> Result<String, SwitchboardError> {
    let s = path.to_str().ok_or_else(|| SwitchboardError::InvalidFlag {
        flag: flag.to_string(),
        reason: "path must be valid UTF-8".to_string(),
    })?;
    if s.chars().any(char::is_control) {
        return Err(SwitchboardError::InvalidFlag {
            flag: flag.to_string(),
            reason: "path must not contain control characters".to_string(),
        });
    }
    Ok(s.to_string())
}

/// Strictly validate a managed worker port (`18100..=18199`).
///
/// Explicitly rejects Gateway port `8088`, Agent port `8089`, and any port
/// outside `18100..=18199` (`ORD-002`).
pub fn validate_managed_port(port: u16) -> Result<u16, SwitchboardError> {
    if port == GATEWAY_DEFAULT_PORT {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: "port 8088 is reserved exclusively for Switchboard Gateway".to_string(),
        });
    }
    if port == AGENT_DEFAULT_PORT {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: "port 8089 is reserved exclusively for Switchboard Node Agent".to_string(),
        });
    }
    if !(MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&port) {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: format!(
                "managed worker port must be within {}..={}",
                MANAGED_WORKER_PORT_MIN, MANAGED_WORKER_PORT_MAX
            ),
        });
    }
    Ok(port)
}

/// Exact JSON schema returned by `invram-run v0.3.0` `GET /health`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct InvramHealthStats {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub python: bool,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub vocab_size: u64,
    #[serde(default)]
    pub num_layers: u32,
    #[serde(default)]
    pub has_mtp: bool,
    #[serde(default)]
    pub has_engram: bool,
    #[serde(default)]
    pub vram_weights_mib: f64,
    #[serde(default)]
    pub vram_kv_mib: f64,
    #[serde(default)]
    pub uva_host_mib: f64,
    #[serde(default)]
    pub gpu_sm_arch: i64,
    #[serde(default)]
    pub gpu_sm_count: i64,
    #[serde(default)]
    pub graphs_per_decode_step: i64,
    #[serde(default)]
    pub cuda_graph_b1_active: bool,
    #[serde(default)]
    pub cuda_graph_verify_active: bool,
    #[serde(default)]
    pub cuda_graph_mtp_active: bool,
    #[serde(default)]
    pub mtp_steps: u64,
    #[serde(default)]
    pub mtp_drafted: u64,
    #[serde(default)]
    pub mtp_accepted: u64,
    #[serde(default)]
    pub queue_depth: u64,
    #[serde(default)]
    pub max_seq_len: u32,
}

/// Parse a user-supplied `--max-seq-len` string (`"auto"` case-insensitive -> `0`,
/// or integer `0` / `4096..=1048576`), rejecting `1..4096`, `> 1_048_576`, negative,
/// and non-numeric inputs with [`SwitchboardError::InvalidFlag`].
pub fn parse_max_seq_len_str(raw: &str) -> Result<u32, SwitchboardError> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(MAX_SEQ_LEN_AUTO);
    }
    let parsed = trimmed
        .parse::<u32>()
        .map_err(|_| SwitchboardError::InvalidFlag {
            flag: "max_seq_len".to_string(),
            reason: format!(
                "invalid max_seq_len `{trimmed}`; expected `auto`, `0`, or integer in {MAX_SEQ_LEN_MIN}..={MAX_SEQ_LEN_MAX}"
            ),
        })?;
    if parsed == MAX_SEQ_LEN_AUTO || (MAX_SEQ_LEN_MIN..=MAX_SEQ_LEN_MAX).contains(&parsed) {
        Ok(parsed)
    } else {
        Err(SwitchboardError::InvalidFlag {
            flag: "max_seq_len".to_string(),
            reason: format!(
                "max_seq_len {parsed} is outside supported range {MAX_SEQ_LEN_MIN}..={MAX_SEQ_LEN_MAX} (or {MAX_SEQ_LEN_AUTO} for auto)"
            ),
        })
    }
}

struct MaxSeqLenVisitor;

impl serde::de::Visitor<'_> for MaxSeqLenVisitor {
    type Value = u32;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an unsigned integer max_seq_len, numeric string, or \"auto\"")
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        u32::try_from(v).map_err(|_| E::custom(format!("max_seq_len {v} exceeds u32::MAX")))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        u32::try_from(v).map_err(|_| {
            E::custom(format!(
                "max_seq_len {v} must be non-negative and <= u32::MAX"
            ))
        })
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        let trimmed = v.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(MAX_SEQ_LEN_AUTO);
        }
        trimmed.parse::<u32>().map_err(|_| {
            E::custom(format!(
                "invalid max_seq_len `{trimmed}`; expected `auto` or non-negative integer"
            ))
        })
    }
}

/// Deserialize `max_seq_len` from a JSON unsigned integer, numeric string (`"32768"`),
/// or `"auto"` (case-insensitive -> `0`).
pub fn deserialize_max_seq_len_or_auto<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(MaxSeqLenVisitor)
}

struct OptMaxSeqLenVisitor;

impl<'de> serde::de::Visitor<'de> for OptMaxSeqLenVisitor {
    type Value = Option<u32>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("null, an unsigned integer max_seq_len, numeric string, or \"auto\"")
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_max_seq_len_or_auto(deserializer).map(Some)
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        MaxSeqLenVisitor.visit_u64(v).map(Some)
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        MaxSeqLenVisitor.visit_i64(v).map(Some)
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        MaxSeqLenVisitor.visit_str(v).map(Some)
    }
}

/// Deserialize `Option<u32>` `max_seq_len` accepting `null`, unsigned integer,
/// numeric string (`"32768"`), or `"auto"` (case-insensitive -> `Some(0)`).
pub fn deserialize_opt_max_seq_len_or_auto<'de, D>(
    deserializer: D,
) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_option(OptMaxSeqLenVisitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_port_validation_enforces_range_and_reservations() {
        assert!(validate_managed_port(8088).is_err());
        assert!(validate_managed_port(8089).is_err());
        assert!(validate_managed_port(18099).is_err());
        assert!(validate_managed_port(18200).is_err());
        assert!(validate_managed_port(0).is_err());

        assert_eq!(validate_managed_port(18100).expect("min port"), 18100);
        assert_eq!(validate_managed_port(18142).expect("mid port"), 18142);
        assert_eq!(validate_managed_port(18199).expect("max port"), 18199);
    }

    #[test]
    fn serve_args_emits_engram_none_and_omits_no_think_when_thinking_enabled() {
        let cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18100, "coder");
        let args = cfg.to_serve_args().expect("build serve args");

        assert_eq!(args[0], "serve");
        assert!(args.windows(2).any(|w| w == ["--engram", "none"]));
        assert!(!args.iter().any(|a| a == "--engram-mode"));
        assert!(!args.iter().any(|a| a == "--no-think"));
        assert!(!args.iter().any(|a| a == "--think"));
        assert!(!args.iter().any(|a| a == "--cubin-dir"));
        assert!(args.iter().any(|a| a == "--mtp"));
        assert!(args.windows(2).any(|w| w == ["--mtp-k", "4"]));
        assert!(args.windows(2).any(|w| w == ["--mtp-vocab-limit", "65536"]));
    }

    #[test]
    fn serve_args_emits_engram_file_mode_no_mtp_and_no_think() {
        let mut cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 1, 18105, "planner");
        cfg.engram = EngramSelection::File {
            path: PathBuf::from("/engrams/coding.bin"),
            mode: EngramMode::Nvme,
        };
        cfg.max_seq_len = 131_072;
        cfg.mtp = false;
        cfg.no_think = true;
        cfg.cubin_dir = Some(PathBuf::from("/opt/invram/cubins"));

        let args = cfg.to_serve_args().expect("build serve args");
        assert!(args.windows(2).any(|w| w == ["--device", "1"]));
        assert!(args
            .windows(2)
            .any(|w| w == ["--engram", "/engrams/coding.bin"]));
        assert!(args.windows(2).any(|w| w == ["--engram-mode", "nvme"]));
        assert!(args.windows(2).any(|w| w == ["--max-seq-len", "131072"]));
        assert!(args.iter().any(|a| a == "--no-mtp"));
        assert!(!args.iter().any(|a| a == "--mtp"));
        assert!(!args.iter().any(|a| a == "--mtp-k"));
        assert!(args.iter().any(|a| a == "--no-think"));
        assert!(!args.iter().any(|a| a == "--think"));
        assert!(args
            .windows(2)
            .any(|w| w == ["--cubin-dir", "/opt/invram/cubins"]));
    }

    #[test]
    fn serve_args_rejects_bad_host_port_and_seq_len() {
        let mut bad_host = InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 0, 18100, "a");
        bad_host.host = "0.0.0.0".to_string();
        assert!(bad_host.to_serve_args().is_err());

        let bad_port = InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 0, 8088, "a");
        assert!(bad_port.to_serve_args().is_err());

        let mut bad_seq = InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 0, 18100, "a");
        bad_seq.max_seq_len = 1024;
        assert!(bad_seq.to_serve_args().is_err());

        let mut too_many_devices =
            InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 0, 18100, "a");
        too_many_devices.devices = (0..17).collect();
        assert!(matches!(
            too_many_devices.to_serve_args(),
            Err(SwitchboardError::InvalidFlag { ref flag, .. }) if flag == "--devices"
        ));
    }

    #[test]
    fn serve_args_emits_devices_csv_for_multi_gpu_and_preserves_device_for_single_gpu() {
        let mut single = InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 2, 18100, "a");
        single.devices = vec![2];
        let single_args = single.to_serve_args().expect("single args");
        assert!(single_args.windows(2).any(|w| w == ["--device", "2"]));
        assert!(!single_args.iter().any(|a| a == "--devices"));

        let mut pooled = InvramRunConfig::new(PathBuf::from("/models/a.g8d"), 0, 18100, "a");
        pooled.devices = vec![0, 2];
        let pooled_args = pooled.to_serve_args().expect("pooled args");
        assert!(pooled_args.windows(2).any(|w| w == ["--devices", "0,2"]));
        assert!(!pooled_args.iter().any(|a| a == "--device"));
    }

    #[test]
    fn invram_health_stats_deserializes_v030_payload() {
        let raw = r#"{
            "status": "ok",
            "engine": "invram-native-cpp17",
            "version": "0.3.0",
            "python": false,
            "model": "coder",
            "arch": "qwen",
            "vocab_size": 151936,
            "num_layers": 40,
            "has_mtp": true,
            "has_engram": true,
            "vram_weights_mib": 7820.5,
            "vram_kv_mib": 512.0,
            "uva_host_mib": 2048.0,
            "gpu_sm_arch": 89,
            "gpu_sm_count": 76,
            "graphs_per_decode_step": 1,
            "cuda_graph_b1_active": true,
            "cuda_graph_verify_active": true,
            "cuda_graph_mtp_active": true,
            "mtp_steps": 100,
            "mtp_drafted": 400,
            "mtp_accepted": 280,
            "queue_depth": 0
        }"#;
        let stats: InvramHealthStats = serde_json::from_str(raw).expect("parse health");
        assert_eq!(stats.status, "ok");
        assert!(!stats.python);
        assert!(stats.has_engram);
        assert_eq!(stats.max_seq_len, 0);
        assert!((stats.vram_weights_mib - 7820.5).abs() < 1e-6);

        let with_seq: InvramHealthStats =
            serde_json::from_str(r#"{"status":"ok","max_seq_len":16384}"#).expect("parse seq");
        assert_eq!(with_seq.max_seq_len, 16384);
    }

    #[test]
    fn max_seq_len_auto_validates_emits_auto_and_parses_strings() {
        let mut cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18100, "coder");
        cfg.max_seq_len = MAX_SEQ_LEN_AUTO;
        let args = cfg.to_serve_args().expect("auto serve args");
        assert!(args.windows(2).any(|w| w == ["--max-seq-len", "auto"]));

        // Still rejects 1..4096 and > 1_048_576.
        for bad in [1, 1024, 2048, 4095, 1_048_577] {
            cfg.max_seq_len = bad;
            assert!(cfg.validate().is_err(), "expected {bad} to fail validation");
        }

        // parse_max_seq_len_str
        assert_eq!(parse_max_seq_len_str("auto").expect("auto"), 0);
        assert_eq!(parse_max_seq_len_str("  AUTO ").expect("AUTO"), 0);
        assert_eq!(parse_max_seq_len_str("0").expect("0"), 0);
        assert_eq!(parse_max_seq_len_str("4096").expect("4096"), 4096);
        assert_eq!(parse_max_seq_len_str("1048576").expect("1M"), 1_048_576);
        for bad in ["1", "1024", "2048", "1048577", "-1", "abc", ""] {
            assert!(
                matches!(
                    parse_max_seq_len_str(bad),
                    Err(SwitchboardError::InvalidFlag { ref flag, .. }) if flag == "max_seq_len"
                ),
                "expected `{bad}` to return InvalidFlag"
            );
        }

        #[derive(Deserialize)]
        struct Helper {
            #[serde(default, deserialize_with = "deserialize_max_seq_len_or_auto")]
            req: u32,
            #[serde(default, deserialize_with = "deserialize_opt_max_seq_len_or_auto")]
            opt: Option<u32>,
        }
        let a: Helper = serde_json::from_str(r#"{"req":"AUTO","opt":"auto"}"#).expect("auto");
        assert_eq!(a.req, 0);
        assert_eq!(a.opt, Some(0));

        let b: Helper = serde_json::from_str(r#"{"req":"32768","opt":"65536"}"#).expect("str");
        assert_eq!(b.req, 32768);
        assert_eq!(b.opt, Some(65536));

        let c: Helper = serde_json::from_str(r#"{"req":16384,"opt":null}"#).expect("num");
        assert_eq!(c.req, 16384);
        assert_eq!(c.opt, None);

        let d: Helper = serde_json::from_str(r#"{}"#).expect("default");
        assert_eq!(d.req, 0);
        assert_eq!(d.opt, None);

        assert!(serde_json::from_str::<Helper>(r#"{"req":"nope"}"#).is_err());
        assert!(serde_json::from_str::<Helper>(r#"{"req":-5}"#).is_err());
    }

    #[test]
    fn engram_mode_auto_serde_roundtrip_and_serve_args_emission() {
        let json = serde_json::to_string(&EngramMode::Auto).expect("serialize auto");
        assert_eq!(json, "\"auto\"");
        let parsed: EngramMode = serde_json::from_str(&json).expect("deserialize auto");
        assert_eq!(parsed, EngramMode::Auto);
        assert_eq!(EngramMode::Auto.as_str(), "auto");

        let sel = EngramSelection::File {
            path: PathBuf::from("/engrams/coding.bin"),
            mode: EngramMode::Auto,
        };
        let sel_json = serde_json::to_string(&sel).expect("serialize selection");
        let sel_roundtrip: EngramSelection =
            serde_json::from_str(&sel_json).expect("deserialize selection");
        assert_eq!(sel_roundtrip, sel);

        let mut cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18106, "coder");
        cfg.engram = sel;
        let args = cfg.to_serve_args().expect("build serve args");
        assert!(args
            .windows(2)
            .any(|w| w == ["--engram", "/engrams/coding.bin"]));
        assert!(args.windows(2).any(|w| w == ["--engram-mode", "auto"]));
    }
}
