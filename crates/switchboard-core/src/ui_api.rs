//! Locked Gateway `/api/*` control-plane schemas consumed by the embedded
//! offline `ui/index.html` dashboard (`REQ-03`, `REQ-25`..`REQ-29`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::agent_api::AgentStatusResponse;
use crate::openai::UsageStats;
use crate::routing::{
    RoutingFeedEntry, SlotAlias, SlotBinding, SmartRoutingConfig, WorkstationPreset,
};
use crate::transport::{NodeDescriptor, SshTunnelSpec, TailscalePeer, TransportKind};

/// Health response returned by Gateway `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayHealthResponse {
    pub status: String,
    pub version: String,
    pub pure_native_rust: bool,
    pub python: bool,
    pub local_agent_url: String,
    pub online_nodes: usize,
    pub active_workers: usize,
}

/// Per-node fleet card snapshot returned inside `FleetSnapshotResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeFleetEntry {
    pub descriptor: NodeDescriptor,
    pub online: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<AgentStatusResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

/// Failover alert banner entry surfaced in the Fleet UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverAlert {
    pub id: String,
    pub node_id: String,
    pub severity: String,
    pub message: String,
    pub timestamp_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_target: Option<String>,
}

/// Complete fleet overview payload returned by `GET /api/fleet`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetSnapshotResponse {
    pub nodes: Vec<NodeFleetEntry>,
    pub slots: Vec<SlotBinding>,
    pub failover_alerts: Vec<FailoverAlert>,
    pub routing_config: SmartRoutingConfig,
    pub presets: Vec<WorkstationPreset>,
}

/// Request payload for `POST /api/nodes` to register a LAN, Tailscale, or SSH node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddNodeRequest {
    pub name: String,
    pub transport: TransportKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh_tunnel: Option<SshTunnelSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tailscale_host: Option<String>,
}

/// Response payload for `GET /api/tailscale/discover`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailscaleDiscoveryResponse {
    pub available: bool,
    pub peers: Vec<TailscalePeer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Response payload for `GET /api/nodes/:id/logs` (SSH tunnel / node log ring buffer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeLogsResponse {
    pub node_id: String,
    pub lines: Vec<String>,
}

/// Request payload for `POST /api/test-prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestPromptRequest {
    pub slot_or_model: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

/// Response payload for `POST /api/test-prompt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestPromptResponse {
    pub model: String,
    pub output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    pub ttft_ms: u64,
    pub tok_per_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
}

/// Response payload for `GET /api/routing`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingStateResponse {
    pub config: SmartRoutingConfig,
    pub slots: Vec<SlotBinding>,
    pub feed: Vec<RoutingFeedEntry>,
}

/// Request payload for `POST /api/routing`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateRoutingRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<SmartRoutingConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind_slot: Option<SlotBinding>,
}

/// Request payload for `POST /api/launch-terminal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchTerminalRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_terminal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<SlotAlias>,
}

/// Response payload for `POST /api/launch-terminal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchTerminalResponse {
    pub launched: bool,
    pub terminal: String,
    pub os: String,
    pub exported_env: BTreeMap<String, String>,
    pub message: String,
}

/// Response payload for user-triggered-only `POST /api/check-updates` & Security Drawer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResponse {
    pub current_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    pub update_available: bool,
    pub release_url: String,
    pub sha256_sums: BTreeMap<String, String>,
    pub local_binary_sha256: String,
    pub linked_libraries: Vec<String>,
    pub zero_python_verified: bool,
    pub agent_verify_prompt: String,
    pub checked_online: bool,
    pub note: String,
}
