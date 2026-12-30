//! Modular inference runtime provider backends (`REQ-13`, `REQ-14`, `REQ-22`).
//!
//! - [`invram_native::InvramNativeProvider`] (`invram-run v0.3.0+`)
//! - [`ollama::OllamaProvider`] (Ollama daemon `:11434`)
//! - [`llama_cpp::LlamaCppProvider`] (`llama-server` managed `.gguf` spawn & attach)
//! - [`vllm::VllmProvider`] (OpenAI-compatible `vLLM` attach `:8000`)
//! - [`mlx::MlxProvider`] (macOS Apple Silicon `mlx_lm.server` / Metal attach `:8080`)

pub mod invram_native;
pub mod llama_cpp;
pub mod mlx;
pub mod ollama;
pub mod vllm;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use switchboard_core::agent_api::DiscoveredModel;
use switchboard_core::provider::ProviderKind;
use switchboard_core::SwitchboardError;

use crate::transports::lan::validate_lan_endpoint_url;

/// Static descriptor for a supported provider backend owned by `switchboard-agent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderModuleInfo {
    /// Strongly-typed provider kind from `switchboard-core`.
    pub kind: ProviderKind,
    /// Human-readable provider display name.
    pub display_name: &'static str,
    /// Target implementation phase.
    pub phase: u8,
}

/// Ordered list of provider modules owned by `switchboard-agent`.
pub const SUPPORTED_PROVIDERS: &[ProviderModuleInfo] = &[
    ProviderModuleInfo {
        kind: ProviderKind::InvramNative,
        display_name: "InVRAM Native (invram-run)",
        phase: 1,
    },
    ProviderModuleInfo {
        kind: ProviderKind::Ollama,
        display_name: "Ollama",
        phase: 2,
    },
    ProviderModuleInfo {
        kind: ProviderKind::LlamaCpp,
        display_name: "llama.cpp",
        phase: 2,
    },
    ProviderModuleInfo {
        kind: ProviderKind::Vllm,
        display_name: "vLLM",
        phase: 2,
    },
    ProviderModuleInfo {
        kind: ProviderKind::Mlx,
        display_name: "MLX (Apple Silicon)",
        phase: 2,
    },
];

pub(crate) const EXTERNAL_DISCOVERY_TIMEOUT: Duration = Duration::from_millis(1200);
pub(crate) const EXTERNAL_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
pub(crate) const EXTERNAL_COMPLETION_TIMEOUT: Duration = Duration::from_secs(30);

/// Build a pure-Rust `reqwest::Client` with `pool_max_idle_per_host(0)` so
/// `Connection: close` workers and ephemeral daemons never suffer stale sockets.
pub(crate) fn build_non_pooling_client() -> Result<Client, SwitchboardError> {
    Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .map_err(|err| SwitchboardError::Internal(format!("failed to build HTTP client: {err}")))
}

/// Parse a validated HTTP(S) base URL into `(normalized_base_url, host, port)`.
///
/// Trims trailing `/` and strips an optional trailing `/v1` suffix
/// (case-insensitive, only on the path portion) while preserving arbitrary
/// sub-paths such as `http://127.0.0.1:10100/inference` (`ORD-016`).
pub(crate) fn parse_endpoint_url(raw: &str) -> Result<(String, String, u16), SwitchboardError> {
    let normalized = validate_lan_endpoint_url(raw)?;
    let (scheme, default_port, rest) = if let Some(after) = normalized.strip_prefix("http://") {
        ("http", 80u16, after)
    } else if let Some(after) = normalized.strip_prefix("https://") {
        ("https", 443u16, after)
    } else {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "unsupported URL scheme".to_string(),
        });
    };

    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };

    let cleaned_path = if path.len() >= 3
        && path.as_bytes()[path.len() - 3..].eq_ignore_ascii_case(b"/v1")
    {
        path[..path.len() - 3].trim_end_matches('/')
    } else {
        path
    };
    let normalized_base_url = format!("{scheme}://{authority}{cleaned_path}");

    if authority.starts_with('[') {
        let close = authority.find(']').ok_or_else(|| SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "missing closing bracket in IPv6 host".to_string(),
        })?;
        let host = authority[..=close].to_string();
        let rem = &authority[close + 1..];
        let port = if let Some(p) = rem.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| SwitchboardError::InvalidFlag {
                flag: "endpoint_url".to_string(),
                reason: format!("invalid port `{p}`"),
            })?
        } else {
            default_port
        };
        return Ok((normalized_base_url, host, port));
    }

    let (host, port) = match authority.split_once(':') {
        Some((h, p)) => {
            let parsed = p.parse::<u16>().map_err(|_| SwitchboardError::InvalidFlag {
                flag: "endpoint_url".to_string(),
                reason: format!("invalid port `{p}`"),
            })?;
            (h.to_string(), parsed)
        }
        None => (authority.to_string(), default_port),
    };

    Ok((normalized_base_url, host, port))
}

/// Heuristic check whether a model identifier advertises vision/multimodal support.
#[must_use]
pub(crate) fn looks_like_vision_model(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("vision")
        || lower.contains("-vl")
        || lower.contains("_vl")
        || lower.contains("vl-")
        || lower.contains("llava")
        || lower.contains("pixtral")
        || lower.contains("minicpm-v")
        || lower.contains("moondream")
        || lower.contains("mmproj")
}

pub(crate) fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelEntry {
    id: String,
}

/// Keep a mistyped or stale model ID out of routing until the server advertises it.
pub(super) fn require_advertised_model(
    discovered: &[DiscoveredModel],
    model_name: &str,
) -> Result<(), SwitchboardError> {
    if !discovered.iter().any(|m| m.id == model_name) {
        let examples = discovered.iter().take(3)
            .map(|m| m.id.chars().take(100).collect::<String>())
            .collect::<Vec<_>>().join(", ");
        let hint = if examples.is_empty() {
            "Load a model on that server first.".to_string()
        } else {
            format!("Reported model IDs include: {examples}.")
        };
        return Err(SwitchboardError::InvalidFlag {
            flag: "model_name".to_string(),
            reason: format!("The server does not list model '{model_name}'. {hint}"),
        });
    }
    Ok(())
}

/// Query an OpenAI-compatible `GET <base_url>/v1/models` endpoint and convert
/// listed models into [`DiscoveredModel`] entries.
pub(crate) async fn query_openai_models(
    client: &Client,
    base_url: &str,
    provider: ProviderKind,
    timeout: Duration,
) -> Result<Vec<DiscoveredModel>, SwitchboardError> {
    let url = format!("{base_url}/v1/models");
    let resp = client
        .get(&url)
        .timeout(timeout)
        .send()
        .await
        .map_err(|err| SwitchboardError::Upstream(format!("GET `{url}` failed: {err}")))?;

    if !resp.status().is_success() {
        return Err(SwitchboardError::Upstream(format!(
            "GET `{url}` returned HTTP {}",
            resp.status()
        )));
    }

    let parsed: OpenAiModelsResponse = resp.json().await.map_err(|err| {
        SwitchboardError::Upstream(format!("invalid `/v1/models` JSON from `{url}`: {err}"))
    })?;

    Ok(parsed
        .data
        .into_iter()
        .filter(|entry| !entry.id.trim().is_empty())
        .map(|entry| {
            let id = entry.id.trim().to_string();
            let supports_vision = looks_like_vision_model(&id);
            DiscoveredModel {
                id: id.clone(),
                name: id.clone(),
                path: id,
                provider,
                size_bytes: 0,
                estimated_vram_mib: 0,
                supports_engram: false,
                supports_vision,
                supports_tools: true,
            }
        })
        .collect())
}

/// Run a lightweight OpenAI-compatible `POST <base_url>/v1/chat/completions`
/// probe with `max_tokens: 16` when a user supplies an optional test prompt.
pub(crate) async fn run_openai_probe_prompt(
    client: &Client,
    base_url: &str,
    model_name: &str,
    prompt: &str,
) -> Option<String> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return None;
    }

    let url = format!("{base_url}/v1/chat/completions");
    let body = json!({
        "model": model_name,
        "messages": [{ "role": "user", "content": trimmed }],
        "max_completion_tokens": 16,
        "max_tokens": 16,
        "stream": false
    });

    let resp = client
        .post(&url)
        .timeout(EXTERNAL_COMPLETION_TIMEOUT)
        .json(&body)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }

    let val: serde_json::Value = resp.json().await.ok()?;
    val["choices"][0]["message"]["content"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            val["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .filter(|s| !s.is_empty())
        })
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_endpoint_url_strips_optional_trailing_v1_and_preserves_subpaths() {
        assert_eq!(
            parse_endpoint_url("http://127.0.0.1:10100/inference/v1/").expect("magnitude v1"),
            (
                "http://127.0.0.1:10100/inference".to_string(),
                "127.0.0.1".to_string(),
                10100
            )
        );
        assert_eq!(
            parse_endpoint_url("http://127.0.0.1:10100/inference/V1").expect("magnitude V1"),
            (
                "http://127.0.0.1:10100/inference".to_string(),
                "127.0.0.1".to_string(),
                10100
            )
        );
        assert_eq!(
            parse_endpoint_url("http://127.0.0.1:1234/v1").expect("lmstudio v1"),
            (
                "http://127.0.0.1:1234".to_string(),
                "127.0.0.1".to_string(),
                1234
            )
        );
        assert_eq!(
            parse_endpoint_url("http://127.0.0.1:10100/inference").expect("magnitude clean"),
            (
                "http://127.0.0.1:10100/inference".to_string(),
                "127.0.0.1".to_string(),
                10100
            )
        );
        assert_eq!(
            parse_endpoint_url("http://127.0.0.1:8000/myv1").expect("preserve myv1"),
            (
                "http://127.0.0.1:8000/myv1".to_string(),
                "127.0.0.1".to_string(),
                8000
            )
        );
        assert_eq!(
            parse_endpoint_url("http://[::1]:10100/inference/v1/").expect("ipv6 subpath"),
            (
                "http://[::1]:10100/inference".to_string(),
                "[::1]".to_string(),
                10100
            )
        );
    }
}
