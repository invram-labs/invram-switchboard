//! Modular `ModelProvider` trait and provider capability metadata (`REQ-04`, `REQ-13`, `REQ-22`).

use std::fmt;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::agent_api::{
    DeployRequest, DiscoveredModel, ProbeResponse, SwitchEngramRequest, UnloadResponse, WorkerInfo,
};
use crate::error::SwitchboardError;

/// Supported local and attached inference provider backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// First-class managed `invram-run v0.3.0+` native provider.
    InvramNative,
    /// Local Ollama daemon (`:11434`) auto-detect and proxy provider.
    Ollama,
    /// Managed or attached `llama-server` (`llama.cpp`) provider.
    LlamaCpp,
    /// Attached OpenAI-compatible `vLLM` server provider.
    Vllm,
    /// macOS Apple Silicon `mlx_lm.server` / Metal provider.
    Mlx,
}

impl ProviderKind {
    /// Canonical lowercase wire identifier for this provider.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvramNative => "invram_native",
            Self::Ollama => "ollama",
            Self::LlamaCpp => "llama_cpp",
            Self::Vllm => "vllm",
            Self::Mlx => "mlx",
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Capability profile advertised by a provider worker for deterministic routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    pub supports_vision: bool,
    pub supports_tools: bool,
    pub supports_engram: bool,
    pub supports_mtp: bool,
    pub max_seq_len: u32,
}

/// Unified asynchronous lifecycle contract implemented by every Node Agent provider.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    /// Return the provider variant implemented by this backend.
    fn kind(&self) -> ProviderKind;

    /// Discover models available for deployment or attachment on this node.
    async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, SwitchboardError>;

    /// Deploy or attach a model worker according to `req`.
    async fn deploy(&self, req: DeployRequest) -> Result<WorkerInfo, SwitchboardError>;

    /// Live-switch the mounted Engram cartridge on an existing worker.
    async fn switch_engram(&self, req: SwitchEngramRequest) -> Result<WorkerInfo, SwitchboardError>;

    /// Surgically unload a single worker without disturbing sibling workers.
    async fn unload(&self, worker_id: &str) -> Result<UnloadResponse, SwitchboardError>;

    /// Probe worker health and optionally run a short latency check.
    async fn probe(&self, worker_id: &str) -> Result<ProbeResponse, SwitchboardError>;

    /// List all workers currently tracked by this provider.
    async fn list_workers(&self) -> Result<Vec<WorkerInfo>, SwitchboardError>;
}
