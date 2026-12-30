//! Gateway control-plane `/api/*` handlers bridging `:8088` <-> `:8089`
//! Node Agents across Local, LAN, Tailscale, and SSH Tunnel transports,
//! atomic slot re-binding, and `/api/test-prompt` (`REQ-10`, `REQ-17`..`REQ-24`).

use std::path::{Path as FsPath, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use switchboard_agent::transports::ssh::{discover_user_ssh_hosts, ssh_binary_path};
use switchboard_agent::transports::tailscale::discover_tailscale_peers;
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, AgentInventoryResponse, DeployBootEvent,
    DeployRequest, DeployResponse, PreflightLevel, SwitchEngramRequest, UnloadRequest,
    UnloadResponse, VramPreflightRequest, VramPreflightResponse,
};
use switchboard_core::constants::{
    AGENT_DEFAULT_PORT, GATEWAY_DEFAULT_PORT, MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN,
};
use switchboard_core::invram_flags::EngramSelection;
use switchboard_core::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatContent, ChatMessage,
    UsageStats,
};
use switchboard_core::provider::ProviderKind;
use switchboard_core::transport::{SshTunnelSpec, TransportKind};
use switchboard_core::ui_api::{
    AddNodeRequest, FleetSnapshotResponse, GatewayHealthResponse, NodeFleetEntry,
    RoutingStateResponse, TailscaleDiscoveryResponse, TestPromptRequest, TestPromptResponse,
    UpdateRoutingRequest,
};
use switchboard_core::SwitchboardError;
use tokio::io::AsyncWriteExt;

use crate::state::{
    gateway_error_response, json_error_response, unix_timestamp_ms, ClientActivityResponse,
    GatewayState, ParkedWorkerEntry, ReloadGuard,
};

#[derive(Debug, Default, Deserialize)]
pub struct NodeQuery {
    pub node_id: Option<String>,
}

/// Optional body shape for `POST /api/workers/:worker_id/switch-engram` so
/// callers may either pass a full [`SwitchEngramRequest`] or omit `worker_id`
/// since it is already in the URL path.
#[derive(Debug, Deserialize)]
pub struct SwitchEngramBody {
    #[serde(default)]
    pub worker_id: Option<String>,
    pub engram: EngramSelection,
    #[serde(default)]
    pub drain_timeout_secs: Option<u64>,
}

/// Response payload returned by `DELETE /api/nodes/:node_id`.
#[derive(Debug, Serialize, Deserialize)]
pub struct DeleteNodeResponse {
    pub node_id: String,
    pub deleted: bool,
}

/// Optional body shape for `POST /api/workers/:worker_id/reconfigure` (`ORD-015`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReconfigureWorkerBody {
    #[serde(default)]
    pub worker_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram: Option<EngramSelection>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "switchboard_core::invram_flags::deserialize_opt_max_seq_len_or_auto"
    )]
    pub max_seq_len: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_think: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_timeout_secs: Option<u64>,
}

#[derive(Debug, Serialize)]
struct AgentReconfigurePayload {
    worker_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    engram: Option<EngramSelection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_seq_len: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    no_think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drain_timeout_secs: Option<u64>,
}

/// Optional request body for `POST /api/workers/:worker_id/pack-replica` (`ORD-015`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct PackReplicaRequest {
    #[serde(default)]
    pub gpu_index: Option<u32>,
}

/// Response payload returned by `GET /api/workers/parked` (`ORD-015`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParkedWorkersResponse {
    pub parked_workers: Vec<ParkedWorkerEntry>,
}

/// Response payload returned by `POST /api/workers/:worker_id/park` (`ORD-015`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParkWorkerResponse {
    pub parked: ParkedWorkerEntry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_vram_mib: Option<u64>,
}

/// Response payload returned by `DELETE /api/workers/parked/:worker_id` (`ORD-015`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoveParkedWorkerResponse {
    pub worker_id: String,
    pub removed: bool,
}

/// `GET /health` — real Gateway health with live online node & worker counts.
pub async fn gateway_health(State(state): State<GatewayState>) -> Json<GatewayHealthResponse> {
    Json(state.health_snapshot())
}

/// `GET /api/fleet` — complete multi-node fleet snapshot (`FleetSnapshotResponse`).
pub async fn get_fleet(State(state): State<GatewayState>) -> Json<FleetSnapshotResponse> {
    state.sync_all_nodes().await;
    Json(state.fleet_snapshot())
}

/// `GET /api/nodes` — list all registered compute nodes (`REQ-23`, `REQ-24`).
pub async fn list_nodes(State(state): State<GatewayState>) -> Json<Vec<NodeFleetEntry>> {
    Json(state.list_nodes())
}

/// `POST /api/nodes` — validate & register a `Lan`, `Tailscale`, or `SshTunnel`
/// node, immediately attempting an initial `sync_node` (`REQ-23`, `REQ-24`).
pub async fn add_node(
    State(state): State<GatewayState>,
    Json(req): Json<AddNodeRequest>,
) -> Response {
    let entry = match state.add_node(req) {
        Ok(e) => e,
        Err(err) => return gateway_error_response(err),
    };

    let node_id = entry.descriptor.node_id.clone();
    let _ = state.sync_node(&node_id).await;
    let updated = state.get_node_entry(&node_id).unwrap_or(entry);
    (StatusCode::OK, Json(updated)).into_response()
}

/// `DELETE /api/nodes/:node_id` — stop SSH tunnel (if any) and remove node &
/// its workers/slots; rejects deleting `"local"` (`REQ-23`, `REQ-24`).
pub async fn delete_node(
    State(state): State<GatewayState>,
    Path(node_id): Path<String>,
) -> Response {
    match state.remove_node(&node_id) {
        Ok(()) => (
            StatusCode::OK,
            Json(DeleteNodeResponse {
                node_id,
                deleted: true,
            }),
        )
            .into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `GET /api/tailscale/discover` — discover Tailscale mesh peers and probe
/// `:8089` reachability (`REQ-23`).
pub async fn discover_tailscale(
    State(state): State<GatewayState>,
) -> Json<TailscaleDiscoveryResponse> {
    Json(discover_tailscale_peers(&state.http).await)
}

/// `GET /api/nodes/:node_id/logs` — return SSH tunnel and node heartbeat log
/// ring buffer (`REQ-24`).
pub async fn get_node_logs(
    State(state): State<GatewayState>,
    Path(node_id): Path<String>,
) -> Response {
    match state.node_logs(&node_id) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `GET /api/nodes/:node_id/inventory` — proxies `GET /agent/inventory`.
pub async fn get_node_inventory(
    State(state): State<GatewayState>,
    Path(node_id): Path<String>,
) -> Response {
    let req = match state.agent_request(&node_id, reqwest::Method::GET, "/agent/inventory") {
        Ok(r) => r,
        Err(err) => return gateway_error_response(err),
    };

    proxy_json_response(req).await
}

/// Request body for `POST /api/nodes/:node_id/model-dirs` (`ORD-028`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeModelDirBody {
    pub path: String,
}

/// `GET /api/nodes/:node_id/model-dirs` — proxies `GET /agent/model-dirs` (`ORD-028`).
pub async fn get_node_model_dirs(
    State(state): State<GatewayState>,
    Path(node_id): Path<String>,
) -> Response {
    let req = match state.agent_request(&node_id, reqwest::Method::GET, "/agent/model-dirs") {
        Ok(r) => r,
        Err(err) => return gateway_error_response(err),
    };

    proxy_json_response(req).await
}

/// `POST /api/nodes/:node_id/model-dirs` — proxies `POST /agent/model-dirs` (`ORD-028`).
pub async fn add_node_model_dir(
    State(state): State<GatewayState>,
    Path(node_id): Path<String>,
    Json(payload): Json<NodeModelDirBody>,
) -> Response {
    let req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/model-dirs") {
        Ok(r) => r.json(&payload),
        Err(err) => return gateway_error_response(err),
    };

    proxy_json_response(req).await
}

/// Merged SSH + Tailscale peer entry returned by `GET /api/peers/discover` (`ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredPeerEntry {
    pub name: String,
    pub ssh_target: String,
    pub ssh_user: Option<String>,
    pub ssh_port: u16,
    pub tailscale_ips: Vec<String>,
    pub dns_name: String,
    pub os: String,
    pub tailscale_online: bool,
    pub agent_reachable: bool,
    pub has_ssh_config: bool,
}

/// Combined SSH config + Tailscale mesh discovery response (`GET /api/peers/discover`, `ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeersDiscoveryResponse {
    pub peers: Vec<DiscoveredPeerEntry>,
    pub tailscale_available: bool,
    pub ssh_config_count: usize,
}

fn short_dns_host_label(dns: &str) -> &str {
    let trimmed = dns.trim().trim_end_matches('.');
    trimmed.split('.').next().unwrap_or(trimmed)
}

/// `GET /api/peers/discover` — combines `discover_user_ssh_hosts()` (`~/.ssh/config`)
/// and `discover_tailscale_peers()` into a unified 1-click peer list (`ORD-028`).
pub async fn discover_peers(State(state): State<GatewayState>) -> Json<PeersDiscoveryResponse> {
    let ssh_hosts = discover_user_ssh_hosts();
    let ssh_config_count = ssh_hosts.len();
    let ts = discover_tailscale_peers(&state.http).await;

    let mut peers: Vec<DiscoveredPeerEntry> = Vec::with_capacity(ssh_hosts.len() + ts.peers.len());
    let mut ssh_host_names: Vec<Option<String>> = Vec::with_capacity(ssh_hosts.len());

    for sh in ssh_hosts {
        ssh_host_names.push(sh.host_name.clone());
        peers.push(DiscoveredPeerEntry {
            name: sh.alias.clone(),
            ssh_target: sh.alias,
            ssh_user: sh.user,
            ssh_port: sh.port,
            tailscale_ips: Vec::new(),
            dns_name: sh.host_name.unwrap_or_default(),
            os: String::new(),
            tailscale_online: false,
            agent_reachable: false,
            has_ssh_config: true,
        });
    }

    for tp in ts.peers {
        let tp_host_lower = tp.host_name.trim().to_ascii_lowercase();
        let tp_dns_lower = tp.dns_name.trim().trim_end_matches('.').to_ascii_lowercase();
        let tp_short_lower = short_dns_host_label(&tp.dns_name).to_ascii_lowercase();

        let matched_idx = peers.iter().enumerate().position(|(idx, p)| {
            let p_name = p.name.to_ascii_lowercase();
            if p_name == tp_host_lower
                || (!tp_dns_lower.is_empty() && p_name == tp_dns_lower)
                || (!tp_short_lower.is_empty() && p_name == tp_short_lower)
            {
                return true;
            }
            if let Some(Some(ref hn)) = ssh_host_names.get(idx) {
                let hn_lower = hn.trim().trim_end_matches('.').to_ascii_lowercase();
                if hn_lower == tp_host_lower
                    || (!tp_dns_lower.is_empty() && hn_lower == tp_dns_lower)
                    || tp.tailscale_ips.iter().any(|ip| ip.eq_ignore_ascii_case(&hn_lower))
                {
                    return true;
                }
            }
            false
        });

        if let Some(idx) = matched_idx {
            let existing = &mut peers[idx];
            existing.tailscale_ips = tp.tailscale_ips;
            if !tp.dns_name.is_empty() {
                existing.dns_name = tp.dns_name;
            }
            if !tp.os.is_empty() {
                existing.os = tp.os;
            }
            existing.tailscale_online = tp.online;
            existing.agent_reachable = tp.agent_reachable;
        } else {
            let candidate_target = tp
                .tailscale_ips
                .iter()
                .find(|ip| !ip.contains(':'))
                .cloned()
                .or_else(|| (!tp.dns_name.is_empty()).then(|| tp.dns_name.clone()))
                .unwrap_or_else(|| tp.host_name.clone());

            let valid_target = SshTunnelSpec {
                user: None,
                host: candidate_target.clone(),
                ssh_port: 22,
                local_port: 19100,
                remote_port: AGENT_DEFAULT_PORT,
            }
            .validate()
            .is_ok();
            if !valid_target {
                continue;
            }

            ssh_host_names.push(None);
            peers.push(DiscoveredPeerEntry {
                name: tp.host_name,
                ssh_target: candidate_target,
                ssh_user: None,
                ssh_port: 22,
                tailscale_ips: tp.tailscale_ips,
                dns_name: tp.dns_name,
                os: tp.os,
                tailscale_online: tp.online,
                agent_reachable: tp.agent_reachable,
                has_ssh_config: false,
            });
        }
    }

    peers.sort_by(|a, b| {
        let a_score = (a.has_ssh_config || a.tailscale_online, a.agent_reachable, a.has_ssh_config);
        let b_score = (b.has_ssh_config || b.tailscale_online, b.agent_reachable, b.has_ssh_config);
        b_score
            .cmp(&a_score)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });

    Json(PeersDiscoveryResponse {
        peers,
        tailscale_available: ts.available,
        ssh_config_count,
    })
}

/// Request payload for `POST /api/nodes/bootstrap-ssh` (`ORD-028`).
#[derive(Debug, Clone, Deserialize)]
pub struct BootstrapSshRequest {
    pub target: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub ssh_port: Option<u16>,
    #[serde(default)]
    pub remote_agent_port: Option<u16>,
    #[serde(default)]
    pub name: Option<String>,
}

/// Response payload returned by `POST /api/nodes/bootstrap-ssh` (`ORD-028`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapSshResponse {
    pub node: NodeFleetEntry,
    pub binary_pushed: bool,
    pub remote_os: String,
    pub remote_arch: String,
    pub gpu_count: usize,
    pub discovered_models_count: usize,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ValidatedBootstrapTarget {
    user: Option<String>,
    host: String,
    ssh_port: u16,
    remote_port: u16,
    node_name: String,
}

fn parse_and_validate_bootstrap_ssh(
    req: &BootstrapSshRequest,
) -> Result<ValidatedBootstrapTarget, SwitchboardError> {
    let raw_target = &req.target;
    if raw_target.chars().any(char::is_control) {
        return Err(SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "SSH target must not contain control characters".to_string(),
        });
    }
    let trimmed = raw_target.trim();
    if trimmed.is_empty() {
        return Err(SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "SSH target must not be empty".to_string(),
        });
    }
    if trimmed.chars().any(|c| {
        matches!(
            c,
            ';' | '|' | '&' | '$' | '`' | '(' | ')' | '<' | '>' | '"' | '\'' | '\\'
        )
    }) {
        return Err(SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "SSH target contains disallowed shell metacharacters".to_string(),
        });
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let mut parsed_port: Option<u16> = None;

    let dest_tok: &str = if tokens.first().copied() == Some("ssh") {
        let mut idx = 1usize;
        let mut found_dest: Option<&str> = None;
        while idx < tokens.len() {
            let tok = tokens[idx];
            if tok == "-p" {
                idx += 1;
                let port_str = tokens.get(idx).copied().ok_or_else(|| {
                    SwitchboardError::InvalidSshTarget {
                        target: raw_target.clone(),
                        reason: "`ssh -p` is missing a port number".to_string(),
                    }
                })?;
                let p = port_str.parse::<u16>().ok().filter(|&p| p > 0).ok_or_else(|| {
                    SwitchboardError::InvalidSshTarget {
                        target: raw_target.clone(),
                        reason: format!("invalid SSH port `{port_str}`"),
                    }
                })?;
                parsed_port = Some(p);
            } else if let Some(rest_p) = tok.strip_prefix("-p") {
                let p = rest_p.parse::<u16>().ok().filter(|&p| p > 0).ok_or_else(|| {
                    SwitchboardError::InvalidSshTarget {
                        target: raw_target.clone(),
                        reason: format!("invalid SSH port flag `{tok}`"),
                    }
                })?;
                parsed_port = Some(p);
            } else if tok.starts_with('-') {
                return Err(SwitchboardError::InvalidSshTarget {
                    target: raw_target.clone(),
                    reason: format!("SSH flag `{tok}` is not allowed in target"),
                });
            } else if found_dest.is_none() {
                found_dest = Some(tok);
            } else {
                return Err(SwitchboardError::InvalidSshTarget {
                    target: raw_target.clone(),
                    reason: "unexpected extra arguments in SSH target".to_string(),
                });
            }
            idx += 1;
        }
        found_dest.ok_or_else(|| SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "missing SSH host after `ssh`".to_string(),
        })?
    } else if tokens.len() == 1 {
        tokens[0]
    } else {
        return Err(SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "SSH target must not contain whitespace".to_string(),
        });
    };

    if dest_tok.starts_with('-') {
        return Err(SwitchboardError::InvalidSshTarget {
            target: raw_target.clone(),
            reason: "SSH target must not start with `-`".to_string(),
        });
    }

    let (parsed_user, host_and_port) = match dest_tok.split_once('@') {
        Some((u, rest)) => {
            if u.is_empty() || rest.is_empty() || rest.contains('@') {
                return Err(SwitchboardError::InvalidSshTarget {
                    target: raw_target.clone(),
                    reason: "malformed `user@host` SSH target".to_string(),
                });
            }
            (Some(u.to_string()), rest)
        }
        None => (None, dest_tok),
    };

    let host = if let Some(bracket_rest) = host_and_port.strip_prefix('[') {
        if let Some((ipv6, tail)) = bracket_rest.split_once(']') {
            if tail.is_empty() {
                ipv6.to_string()
            } else if let Some(port_str) = tail.strip_prefix(':') {
                let p = port_str.parse::<u16>().ok().filter(|&p| p > 0).ok_or_else(|| {
                    SwitchboardError::InvalidSshTarget {
                        target: raw_target.clone(),
                        reason: format!("invalid SSH port `{port_str}`"),
                    }
                })?;
                parsed_port = Some(p);
                ipv6.to_string()
            } else {
                return Err(SwitchboardError::InvalidSshTarget {
                    target: raw_target.clone(),
                    reason: "malformed bracketed IPv6 SSH target".to_string(),
                });
            }
        } else {
            return Err(SwitchboardError::InvalidSshTarget {
                target: raw_target.clone(),
                reason: "unclosed `[` in SSH target".to_string(),
            });
        }
    } else if !host_and_port.contains("::") && host_and_port.matches(':').count() == 1 {
        let (h, port_str) = host_and_port.split_once(':').unwrap_or((host_and_port, ""));
        let p = port_str.parse::<u16>().ok().filter(|&p| p > 0).ok_or_else(|| {
            SwitchboardError::InvalidSshTarget {
                target: raw_target.clone(),
                reason: format!("invalid SSH port `{port_str}`"),
            }
        })?;
        parsed_port = Some(p);
        h.to_string()
    } else {
        host_and_port.to_string()
    };

    let final_user = match &req.user {
        Some(raw_u) => {
            if raw_u.chars().any(char::is_control) {
                return Err(SwitchboardError::InvalidSshTarget {
                    target: raw_u.clone(),
                    reason: "SSH user must not contain control characters".to_string(),
                });
            }
            let u_trim = raw_u.trim();
            if u_trim.is_empty() {
                parsed_user
            } else {
                Some(u_trim.to_string())
            }
        }
        None => parsed_user,
    };

    let ssh_port = match req.ssh_port {
        Some(0) => {
            return Err(SwitchboardError::InvalidPort {
                port: 0,
                reason: "ssh_port must be non-zero".to_string(),
            });
        }
        Some(p) => p,
        None => parsed_port.unwrap_or(22),
    };

    let remote_port = req.remote_agent_port.unwrap_or(AGENT_DEFAULT_PORT);
    if remote_port == 0 {
        return Err(SwitchboardError::InvalidPort {
            port: 0,
            reason: "remote_agent_port must be non-zero".to_string(),
        });
    }
    if remote_port == GATEWAY_DEFAULT_PORT {
        return Err(SwitchboardError::InvalidPort {
            port: remote_port,
            reason: format!(
                "port {GATEWAY_DEFAULT_PORT} is reserved for Switchboard Gateway"
            ),
        });
    }
    if (MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&remote_port) {
        return Err(SwitchboardError::InvalidPort {
            port: remote_port,
            reason: format!(
                "ports {MANAGED_WORKER_PORT_MIN}..={MANAGED_WORKER_PORT_MAX} are reserved for managed workers"
            ),
        });
    }

    let check_spec = SshTunnelSpec {
        user: final_user.clone(),
        host: host.clone(),
        ssh_port,
        local_port: 19100,
        remote_port,
    };
    check_spec.validate()?;

    let node_name = match &req.name {
        Some(raw_n) => {
            if raw_n.chars().any(char::is_control) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "name".to_string(),
                    reason: "node name must not contain control characters".to_string(),
                });
            }
            let trimmed_n = raw_n.trim();
            if trimmed_n.is_empty() {
                host.clone()
            } else {
                trimmed_n.to_string()
            }
        }
        None => host.clone(),
    };

    Ok(ValidatedBootstrapTarget {
        user: final_user,
        host,
        ssh_port,
        remote_port,
        node_name,
    })
}

const SSH_STEP_A_PROBE_SCRIPT: &str = "\
UNAME_S=$(uname -s 2>/dev/null || echo unknown); \
UNAME_M=$(uname -m 2>/dev/null || echo unknown); \
BIN=\"$HOME/.local/bin/invram-switchboard\"; \
HASH=\"missing\"; \
if [ -x \"$BIN\" ] && [ -f \"$BIN\" ]; then \
  if command -v sha256sum >/dev/null 2>&1; then \
    HASH=$(sha256sum \"$BIN\" 2>/dev/null | awk '{print $1}'); \
  elif command -v shasum >/dev/null 2>&1; then \
    HASH=$(shasum -a 256 \"$BIN\" 2>/dev/null | awk '{print $1}'); \
  else \
    HASH=\"present_no_hash\"; \
  fi; \
fi; \
ALT=\"none\"; \
if [ -x \"$BIN\" ]; then \
  ALT=\"local_bin\"; \
elif command -v invram-switchboard >/dev/null 2>&1; then \
  ALT=\"path_invram_switchboard\"; \
elif command -v switchboard >/dev/null 2>&1; then \
  ALT=\"path_switchboard\"; \
elif [ -x \"$HOME/switchboard-test/switchboard\" ]; then \
  ALT=\"home_test_switchboard\"; \
fi; \
printf 'SB_OS=%s\\nSB_ARCH=%s\\nSB_SHA256=%s\\nSB_ALT=%s\\n' \"$UNAME_S\" \"$UNAME_M\" \"$HASH\" \"$ALT\"";

const SSH_STEP_B_UPLOAD_SCRIPT: &str = "\
set -e; \
mkdir -p \"$HOME/.local/bin\"; \
TMP=\"$HOME/.local/bin/.invram-switchboard.tmp.$$\"; \
trap 'rm -f \"$TMP\"' EXIT INT TERM; \
cat > \"$TMP\"; \
chmod 755 \"$TMP\"; \
mv -f \"$TMP\" \"$HOME/.local/bin/invram-switchboard\"; \
trap - EXIT INT TERM";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RemoteSwitchboardBin {
    LocalBin,
    PathInvramSwitchboard,
    PathSwitchboard,
    HomeTestSwitchboard,
}

impl RemoteSwitchboardBin {
    const fn shell_expr(self) -> &'static str {
        match self {
            Self::LocalBin => "\"$HOME/.local/bin/invram-switchboard\"",
            Self::PathInvramSwitchboard => "invram-switchboard",
            Self::PathSwitchboard => "switchboard",
            Self::HomeTestSwitchboard => "\"$HOME/switchboard-test/switchboard\"",
        }
    }
}

fn normalize_remote_os(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.contains("linux") {
        "linux".to_string()
    } else if lower.contains("darwin") || lower.contains("mac") {
        "macos".to_string()
    } else if lower.contains("mingw") || lower.contains("msys") || lower.contains("windows") {
        "windows".to_string()
    } else {
        lower
    }
}

fn normalize_remote_arch(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "x86_64" | "amd64" => "x86_64".to_string(),
        "aarch64" | "arm64" => "aarch64".to_string(),
        _ => lower,
    }
}

fn format_friendly_ssh_error(dest: &str, ssh_port: u16, stderr_raw: &str) -> String {
    let lower = stderr_raw.to_ascii_lowercase();
    let one_line = stderr_raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("SSH command failed");
    if lower.contains("permission denied") || lower.contains("publickey") {
        format!(
            "SSH key login to `{dest}` failed (password prompts are disabled in 1-click BatchMode). Set up key login once with `ssh-copy-id {dest}` (and verify `ssh {dest}` connects without a password), then click Auto-Connect again."
        )
    } else if lower.contains("host key verification failed") {
        format!(
            "SSH host key check failed for `{dest}` ({one_line}). Run `ssh {dest}` once in a terminal to verify the host key, then click Auto-Connect again."
        )
    } else if lower.contains("could not resolve hostname")
        || lower.contains("name or service not known")
    {
        format!(
            "Could not resolve SSH host `{dest}`. Check the hostname, `~/.ssh/config` alias, or Tailscale connection."
        )
    } else if lower.contains("connection refused")
        || lower.contains("timed out")
        || lower.contains("no route to host")
    {
        format!(
            "Could not connect to `{dest}` on SSH port {ssh_port} ({one_line}). Verify the second computer is turned on and OpenSSH Server (`sshd`) is running."
        )
    } else {
        format!("SSH setup on `{dest}` failed: {one_line}")
    }
}

async fn run_ssh_remote_command(
    ssh_bin: &FsPath,
    ssh_port: u16,
    dest: &str,
    remote_script: &str,
    stdin_payload: Option<&[u8]>,
    timeout_dur: Duration,
) -> Result<std::process::Output, SwitchboardError> {
    let mut cmd = tokio::process::Command::new(ssh_bin);
    cmd.arg("-o")
        .arg("BatchMode=yes")
        .arg("-o")
        .arg("ConnectTimeout=8")
        .arg("-o")
        .arg("StrictHostKeyChecking=accept-new")
        .arg("-p")
        .arg(ssh_port.to_string())
        .arg("--")
        .arg(dest)
        .arg(remote_script)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    if let Some(bytes) = stdin_payload {
        cmd.stdin(Stdio::piped());
        let mut child = cmd.spawn().map_err(|err| {
            SwitchboardError::Upstream(format!(
                "failed to launch OpenSSH client (`{}`): {err}",
                ssh_bin.display()
            ))
        })?;
        let mut child_stdin = child.stdin.take();
        let write_fut = async move {
            if let Some(ref mut stdin) = child_stdin {
                stdin.write_all(bytes).await?;
                stdin.shutdown().await?;
            }
            drop(child_stdin);
            Ok::<(), std::io::Error>(())
        };
        let combined = async move {
            let (write_res, wait_res) = tokio::join!(write_fut, child.wait_with_output());
            let out = wait_res?;
            if out.status.success() {
                write_res?;
            }
            Ok::<std::process::Output, std::io::Error>(out)
        };
        match tokio::time::timeout(timeout_dur, combined).await {
            Ok(Ok(out)) => Ok(out),
            Ok(Err(err)) => Err(SwitchboardError::Upstream(format!(
                "SSH binary stream to `{dest}` failed: {err}"
            ))),
            Err(_) => Err(SwitchboardError::Upstream(format!(
                "SSH binary upload to `{dest}` timed out after {}s",
                timeout_dur.as_secs()
            ))),
        }
    } else {
        cmd.stdin(Stdio::null());
        match tokio::time::timeout(timeout_dur, cmd.output()).await {
            Ok(Ok(out)) => Ok(out),
            Ok(Err(err)) => Err(SwitchboardError::Upstream(format!(
                "failed to execute OpenSSH client (`{}`): {err}",
                ssh_bin.display()
            ))),
            Err(_) => Err(SwitchboardError::Upstream(format!(
                "SSH connection to `{dest}` timed out after {}s",
                timeout_dur.as_secs()
            ))),
        }
    }
}

fn read_bootstrap_source_binary_and_sha256() -> Result<(Vec<u8>, String), SwitchboardError> {
    let bin_path = std::env::var_os("SWITCHBOARD_BOOTSTRAP_SOURCE_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .map_or_else(std::env::current_exe, Ok)?;
    let bytes = std::fs::read(&bin_path).map_err(|err| {
        SwitchboardError::Internal(format!(
            "failed to read local Switchboard binary `{}`: {err}",
            bin_path.display()
        ))
    })?;
    if bytes.is_empty() {
        return Err(SwitchboardError::Internal(
            "local Switchboard binary is empty".to_string(),
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha_hex = hex::encode(hasher.finalize());
    Ok((bytes, sha_hex))
}

/// `POST /api/nodes/bootstrap-ssh` — 1-click zero-SSH-command remote setup & encrypted
/// Managed SSH Tunnel attach (`ORD-028`).
pub async fn bootstrap_ssh_node(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(req): Json<BootstrapSshRequest>,
) -> Response {
    if !crate::is_loopback_host(&state.config.host) {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "loopback_only",
            format!(
                "SSH auto-bootstrap requires a loopback-bound gateway (bound to `{}`)",
                state.config.host
            ),
        );
    }
    if let Some(host_val) = headers.get(header::HOST) {
        if !host_val.to_str().is_ok_and(crate::is_loopback_host) {
            return json_error_response(
                StatusCode::FORBIDDEN,
                "loopback_only",
                "SSH auto-bootstrap requires a loopback Host header",
            );
        }
    }

    let parsed = match parse_and_validate_bootstrap_ssh(&req) {
        Ok(v) => v,
        Err(err) => return gateway_error_response(err),
    };

    let dest = match &parsed.user {
        Some(u) => format!("{u}@{}", parsed.host),
        None => parsed.host.clone(),
    };
    let ssh_bin = ssh_binary_path();

    // Step A (10s): Probe remote OS, arch, and existing ~/.local/bin/invram-switchboard SHA-256.
    let probe_out = match run_ssh_remote_command(
        &ssh_bin,
        parsed.ssh_port,
        &dest,
        SSH_STEP_A_PROBE_SCRIPT,
        None,
        Duration::from_secs(10),
    )
    .await
    {
        Ok(out) => out,
        Err(err) => return gateway_error_response(err),
    };

    if !probe_out.status.success() {
        let stderr = String::from_utf8_lossy(&probe_out.stderr);
        return gateway_error_response(SwitchboardError::Upstream(format_friendly_ssh_error(
            &dest,
            parsed.ssh_port,
            &stderr,
        )));
    }

    let probe_stdout = String::from_utf8_lossy(&probe_out.stdout);
    let mut raw_os = String::new();
    let mut raw_arch = String::new();
    let mut remote_sha256 = "missing".to_string();
    let mut remote_alt = "none".to_string();
    for line in probe_stdout.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("SB_OS=") {
            raw_os = v.trim().to_string();
        } else if let Some(v) = trimmed.strip_prefix("SB_ARCH=") {
            raw_arch = v.trim().to_string();
        } else if let Some(v) = trimmed.strip_prefix("SB_SHA256=") {
            remote_sha256 = v.trim().to_string();
        } else if let Some(v) = trimmed.strip_prefix("SB_ALT=") {
            remote_alt = v.trim().to_string();
        }
    }

    let remote_os = normalize_remote_os(&raw_os);
    let remote_arch = normalize_remote_arch(&raw_arch);
    let local_os = std::env::consts::OS;
    let local_arch = std::env::consts::ARCH;

    // Step B (30s): Push matching local binary over SSH stdin when missing/outdated, or locate existing cross-OS binary.
    let (binary_pushed, remote_bin) = if remote_os == local_os && remote_arch == local_arch {
        let (local_bytes, local_sha256) = match read_bootstrap_source_binary_and_sha256() {
            Ok(pair) => pair,
            Err(err) => return gateway_error_response(err),
        };
        if remote_sha256.eq_ignore_ascii_case(&local_sha256) {
            (false, RemoteSwitchboardBin::LocalBin)
        } else {
            let upload_out = match run_ssh_remote_command(
                &ssh_bin,
                parsed.ssh_port,
                &dest,
                SSH_STEP_B_UPLOAD_SCRIPT,
                Some(&local_bytes),
                Duration::from_secs(30),
            )
            .await
            {
                Ok(out) => out,
                Err(err) => return gateway_error_response(err),
            };
            if !upload_out.status.success() {
                let stderr = String::from_utf8_lossy(&upload_out.stderr);
                return gateway_error_response(SwitchboardError::Upstream(format!(
                    "Failed installing Switchboard binary into `~/.local/bin/invram-switchboard` on `{dest}`: {}",
                    stderr.trim()
                )));
            }
            (true, RemoteSwitchboardBin::LocalBin)
        }
    } else {
        let matched = match remote_alt.as_str() {
            "local_bin" => Some(RemoteSwitchboardBin::LocalBin),
            "path_invram_switchboard" => Some(RemoteSwitchboardBin::PathInvramSwitchboard),
            "path_switchboard" => Some(RemoteSwitchboardBin::PathSwitchboard),
            "home_test_switchboard" => Some(RemoteSwitchboardBin::HomeTestSwitchboard),
            _ => None,
        };
        match matched {
            Some(bin_kind) => (false, bin_kind),
            None => {
                return gateway_error_response(SwitchboardError::Upstream(format!(
                    "This computer runs `{local_os}/{local_arch}`, while `{dest}` runs `{remote_os}/{remote_arch}`, and Switchboard is not installed on `{dest}` yet. Place the `{remote_os}/{remote_arch}` `switchboard` binary at `~/.local/bin/invram-switchboard` on `{dest}` once, then click Auto-Connect again."
                )));
            }
        }
    };

    // Step C (12s): Launch detached remote Node Agent strictly using `$HOME` + numeric `u16` port (ZERO user strings!).
    let remote_port = parsed.remote_port;
    let launch_script = if binary_pushed {
        format!(
            "\"$HOME/.local/bin/invram-switchboard\" agent --stop >/dev/null 2>&1 || true; \"$HOME/.local/bin/invram-switchboard\" agent --daemon --host 127.0.0.1 --port {remote_port}"
        )
    } else {
        let bin_expr = remote_bin.shell_expr();
        format!("{bin_expr} agent --daemon --host 127.0.0.1 --port {remote_port}")
    };

    let launch_out = match run_ssh_remote_command(
        &ssh_bin,
        parsed.ssh_port,
        &dest,
        &launch_script,
        None,
        Duration::from_secs(12),
    )
    .await
    {
        Ok(out) => out,
        Err(err) => return gateway_error_response(err),
    };
    if !launch_out.status.success() {
        let stderr = String::from_utf8_lossy(&launch_out.stderr);
        let stdout = String::from_utf8_lossy(&launch_out.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim().to_string()
        } else {
            stdout.trim().to_string()
        };
        return gateway_error_response(SwitchboardError::Upstream(format!(
            "Failed starting background Switchboard Node Agent on `{dest}` (port {remote_port}): {detail}"
        )));
    }

    // Step D (8s): Upsert SshTunnel node, poll sync_node every 150ms up to 6s, fetch inventory count, return 200 OK.
    let add_req = AddNodeRequest {
        name: parsed.node_name.clone(),
        transport: TransportKind::SshTunnel,
        endpoint_url: None,
        bearer_token: None,
        tailscale_host: None,
        ssh_tunnel: Some(SshTunnelSpec {
            user: parsed.user,
            host: parsed.host,
            ssh_port: parsed.ssh_port,
            local_port: 0,
            remote_port,
        }),
    };

    let initial_entry = match state.add_node(add_req) {
        Ok(entry) => entry,
        Err(err) => return gateway_error_response(err),
    };
    let node_id = initial_entry.descriptor.node_id.clone();

    let poll_deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < poll_deadline {
        if state.sync_node(&node_id).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    let final_node = state.get_node_entry(&node_id).unwrap_or(initial_entry);
    if !final_node.online {
        let err_tail = final_node
            .last_error
            .as_deref()
            .unwrap_or("SSH tunnel did not reach remote Node Agent");
        return gateway_error_response(SwitchboardError::Upstream(format!(
            "Remote Switchboard Agent started on `{dest}`, but the encrypted SSH port-forwarding tunnel did not connect within 6s ({err_tail}). Verify `AllowTcpForwarding yes` is enabled in `{dest}`'s `sshd_config`."
        )));
    }

    let gpu_count = final_node
        .status
        .as_ref()
        .map(|s| s.gpus.len())
        .unwrap_or(0);

    let discovered_models_count = match state.agent_request(
        &node_id,
        reqwest::Method::GET,
        "/agent/inventory",
    ) {
        Ok(req_builder) => match req_builder.timeout(Duration::from_secs(3)).send().await {
            Ok(resp) if resp.status().is_success() => resp
                .json::<AgentInventoryResponse>()
                .await
                .map(|inv| inv.models.len())
                .unwrap_or(0),
            _ => 0,
        },
        Err(_) => 0,
    };

    let gpu_word = if gpu_count == 1 { "GPU" } else { "GPUs" };
    let model_word = if discovered_models_count == 1 {
        "model"
    } else {
        "models"
    };
    let message = format!(
        "Connected \"{}\" over SSH ({gpu_count} {gpu_word}, {discovered_models_count} {model_word} discovered)!",
        final_node.descriptor.name
    );

    (
        StatusCode::OK,
        Json(BootstrapSshResponse {
            node: final_node,
            binary_pushed,
            remote_os,
            remote_arch,
            gpu_count,
            discovered_models_count,
            message,
        }),
    )
        .into_response()
}

/// `POST /api/deploy/preflight` — proxies `POST /agent/preflight`.
pub async fn deploy_preflight(
    State(state): State<GatewayState>,
    Query(query): Query<NodeQuery>,
    Json(payload): Json<VramPreflightRequest>,
) -> Response {
    let node_id = query.node_id.as_deref().unwrap_or("local");
    let req = match state.agent_request(node_id, reqwest::Method::POST, "/agent/preflight") {
        Ok(r) => r.json(&payload),
        Err(err) => return gateway_error_response(err),
    };

    proxy_json_response(req).await
}

/// `POST /api/deploy` — proxies `POST /agent/deploy` supporting both JSON and
/// `Accept: text/event-stream` SSE pass-through, auto-binding `req.slot` and
/// `SlotAlias::Default` when unbound.
pub async fn deploy_worker(
    State(state): State<GatewayState>,
    Query(query): Query<NodeQuery>,
    headers: HeaderMap,
    Json(payload): Json<DeployRequest>,
) -> Response {
    let node_id = query.node_id.unwrap_or_else(|| "local".to_string());
    let wants_sse = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"));

    let reload_slots = payload.slot.into_iter().collect::<Vec<_>>();
    let reload_guard = if reload_slots.is_empty() {
        None
    } else {
        Some(state.grace.begin_reload(reload_slots, None))
    };

    let mut req_builder = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/deploy")
    {
        Ok(r) => r.json(&payload),
        Err(err) => return gateway_error_response(err),
    };
    if wants_sse {
        req_builder = req_builder.header(header::ACCEPT, "text/event-stream");
    }

    let upstream = match req_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent deploy request failed: {err}"
            )));
        }
    };

    let status = upstream.status();
    let is_sse_resp = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"));

    if !status.is_success() {
        let body = upstream.bytes().await.unwrap_or_default();
        return forward_agent_bytes(status, HeaderValue::from_static("application/json"), body);
    }

    if is_sse_resp {
        let state_clone = state.clone();
        let node_id_clone = node_id.clone();
        let upstream_stream = upstream.bytes_stream();

        let pass_through = futures_util::stream::unfold(
            DeploySsePassThrough {
                upstream: upstream_stream,
                state: state_clone,
                node_id: node_id_clone,
                line_buf: Vec::new(),
                _reload_guard: reload_guard,
            },
            |mut st| async move {
                match st.upstream.next().await {
                    Some(Ok(chunk)) => {
                        st.inspect_chunk(&chunk);
                        Some((Ok::<Bytes, std::io::Error>(chunk), st))
                    }
                    Some(Err(err)) => {
                        tracing::warn!(error = %err, "agent deploy SSE stream error");
                        None
                    }
                    None => {
                        if !st.line_buf.is_empty() {
                            let tail = std::mem::take(&mut st.line_buf);
                            st.inspect_line(&tail);
                        }
                        None
                    }
                }
            },
        );

        let mut response = Response::new(Body::from_stream(pass_through));
        *response.status_mut() = StatusCode::OK;
        let resp_headers = response.headers_mut();
        resp_headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        resp_headers.insert(
            header::HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
        return response;
    }

    let body = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading agent deploy response: {err}"
            )));
        }
    };

    if let Ok(deploy_resp) = serde_json::from_slice::<DeployResponse>(&body) {
        state.register_worker(&node_id, &deploy_resp.worker, true);
    }
    drop(reload_guard);

    forward_agent_bytes(status, HeaderValue::from_static("application/json"), body)
}

struct DeploySsePassThrough<S> {
    upstream: S,
    state: GatewayState,
    node_id: String,
    line_buf: Vec<u8>,
    _reload_guard: Option<ReloadGuard>,
}

impl<S> DeploySsePassThrough<S> {
    fn inspect_chunk(&mut self, chunk: &[u8]) {
        self.line_buf.extend_from_slice(chunk);
        let mut start = 0usize;
        while let Some(rel_nl) = self.line_buf[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel_nl;
            let line = self.line_buf[start..end].to_vec();
            self.inspect_line(&line);
            start = end + 1;
        }
        if start > 0 {
            self.line_buf.drain(..start);
        }
    }

    fn inspect_line(&mut self, raw: &[u8]) {
        let stripped = raw.strip_suffix(b"\r").unwrap_or(raw);
        let text = String::from_utf8_lossy(stripped);
        let Some(data) = text.trim().strip_prefix("data:").map(str::trim) else {
            return;
        };
        if let Ok(DeployBootEvent::Healthy { worker }) = serde_json::from_str(data) {
            self.state.register_worker(&self.node_id, &worker, true);
            // Release reload guard as soon as Healthy is received so waiting
            // callers wake immediately.
            self._reload_guard = None;
        }
    }
}

/// `POST /api/workers/:worker_id/switch-engram` — marks bound slot(s) and
/// `worker_id` reloading in the Grace Queue, proxies `POST /agent/switch-engram`,
/// updates `Arc<WorkerTarget>`, and wakes all waiting callers (`REQ-10`).
pub async fn switch_engram(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
    Json(body): Json<SwitchEngramBody>,
) -> Response {
    let target_worker_id = body.worker_id.unwrap_or(worker_id);
    let node_id = state.node_for_worker(&target_worker_id);
    let bound_slots = state.slots_for_worker(&target_worker_id);

    // Hold ReloadGuard across the entire agent switch-engram RPC so incoming
    // chat/messages requests park in the bounded Grace Queue instead of 502ing.
    let reload_guard = state
        .grace
        .begin_reload(bound_slots.clone(), Some(target_worker_id.clone()));

    let agent_payload = SwitchEngramRequest {
        worker_id: target_worker_id.clone(),
        engram: body.engram,
        drain_timeout_secs: body.drain_timeout_secs,
    };

    let req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/switch-engram") {
        Ok(r) => r.json(&agent_payload),
        Err(err) => return gateway_error_response(err),
    };

    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent switch-engram failed for `{target_worker_id}`: {err}"
            )));
        }
    };

    let status = upstream.status();
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading switch-engram response: {err}"
            )));
        }
    };

    if status.is_success() {
        if let Ok(deploy_resp) = serde_json::from_slice::<DeployResponse>(&resp_bytes) {
            state.register_worker(&node_id, &deploy_resp.worker, false);
        }
    }

    // Explicitly drop ReloadGuard after registry update so all parked callers
    // immediately wake and resolve the fresh `Arc<WorkerTarget>`.
    drop(reload_guard);

    forward_agent_bytes(
        status,
        HeaderValue::from_static("application/json"),
        resp_bytes,
    )
}

/// `POST /api/workers/:worker_id/unload` — proxies `POST /agent/unload` and
/// removes the worker & slot bindings cleanly.
pub async fn unload_worker(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
) -> Response {
    let node_id = state.node_for_worker(&worker_id);
    let payload = UnloadRequest {
        worker_id: worker_id.clone(),
    };
    let req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/unload") {
        Ok(r) => r.json(&payload),
        Err(err) => return gateway_error_response(err),
    };

    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent unload failed for `{worker_id}`: {err}"
            )));
        }
    };

    let status = upstream.status();
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading unload response: {err}"
            )));
        }
    };

    if status.is_success() {
        if let Ok(unloaded) = serde_json::from_slice::<UnloadResponse>(&resp_bytes) {
            if unloaded.unloaded {
                state.remove_worker(&worker_id);
            }
        } else {
            state.remove_worker(&worker_id);
        }
    }

    forward_agent_bytes(
        status,
        HeaderValue::from_static("application/json"),
        resp_bytes,
    )
}

/// `POST /api/workers/:worker_id/reconfigure` — holds `GraceQueue` `ReloadGuard`
/// on bound slots + `worker_id`, proxies to node's `POST /agent/reconfigure`,
/// updates the live registry, and returns `200 OK` `DeployResponse` (`ORD-015`).
pub async fn reconfigure_worker(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
    Json(body): Json<ReconfigureWorkerBody>,
) -> Response {
    if let Some(ref body_wid) = body.worker_id {
        if body_wid != &worker_id {
            return gateway_error_response(SwitchboardError::InvalidFlag {
                flag: "worker_id".to_string(),
                reason: format!(
                    "body worker_id `{body_wid}` does not match path worker_id `{worker_id}`"
                ),
            });
        }
    }
    let target_worker_id = worker_id;
    let node_id = state.node_for_worker(&target_worker_id);
    let bound_slots = state.slots_for_worker(&target_worker_id);

    let reload_guard = state
        .grace
        .begin_reload(bound_slots.clone(), Some(target_worker_id.clone()));

    let payload = AgentReconfigurePayload {
        worker_id: target_worker_id.clone(),
        engram: body.engram,
        max_seq_len: body.max_seq_len,
        mtp: body.mtp,
        no_think: body.no_think,
        drain_timeout_secs: body.drain_timeout_secs,
    };

    let req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/reconfigure") {
        Ok(r) => r.json(&payload),
        Err(err) => return gateway_error_response(err),
    };

    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent reconfigure failed for `{target_worker_id}`: {err}"
            )));
        }
    };

    let status = upstream.status();
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading reconfigure response: {err}"
            )));
        }
    };

    if status.is_success() {
        if let Ok(deploy_resp) = serde_json::from_slice::<DeployResponse>(&resp_bytes) {
            state.register_worker(&node_id, &deploy_resp.worker, false);
            state.rebind_worker_slots(&node_id, &deploy_resp.worker, &bound_slots);
        }
    }

    drop(reload_guard);

    forward_agent_bytes(
        status,
        HeaderValue::from_static("application/json"),
        resp_bytes,
    )
}

/// `POST /api/workers/:worker_id/pack-replica` — packs an identical `.g8d`
/// sibling replica on the same GPU (or best-fit sibling GPU on that node) with
/// `allow_multi_model: true` and registers it with `auto_bind = false` so all
/// replicas immediately load-balance together (`ORD-015`).
pub async fn pack_replica(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
    body: Bytes,
) -> Response {
    let req: PackReplicaRequest = if body.is_empty() {
        PackReplicaRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return gateway_error_response(SwitchboardError::InvalidFlag {
                    flag: "body".to_string(),
                    reason: format!("invalid JSON body: {err}"),
                });
            }
        }
    };

    let mut found = state.worker_info_and_target(&worker_id);
    if found.is_none() && state.has_no_workers() {
        state.sync_all_nodes().await;
        found = state.worker_info_and_target(&worker_id);
    }

    let Some((node_id, info, _target, bound_slots)) = found else {
        return gateway_error_response(SwitchboardError::NotFound(format!(
            "worker `{worker_id}` not found"
        )));
    };

    if info.provider != ProviderKind::InvramNative {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "provider".to_string(),
            reason: format!(
                "pack-replica is exclusive to native .g8d workers (`{worker_id}` uses {:?})",
                info.provider
            ),
        });
    }

    let primary_gpu = req.gpu_index.unwrap_or(info.gpu_index);
    let primary_preflight = match run_node_preflight(
        &state,
        &node_id,
        primary_gpu,
        &info.model_path,
        info.max_seq_len,
        &info.engram,
    )
    .await
    {
        Ok(pf) => pf,
        Err(resp) => return resp,
    };

    let chosen_gpu = if primary_preflight.level != PreflightLevel::Red {
        primary_gpu
    } else if req.gpu_index.is_some() {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(primary_preflight)).into_response();
    } else {
        let mut gpu_indices = state.node_gpu_indices(&node_id);
        if gpu_indices.len() <= 1 {
            let _ = state.sync_node(&node_id).await;
            gpu_indices = state.node_gpu_indices(&node_id);
        }

        let mut best_alt: Option<VramPreflightResponse> = None;
        for gpu_idx in gpu_indices {
            if gpu_idx == primary_gpu {
                continue;
            }
            if let Ok(pf) = run_node_preflight(
                &state,
                &node_id,
                gpu_idx,
                &info.model_path,
                info.max_seq_len,
                &info.engram,
            )
            .await
            {
                if pf.level != PreflightLevel::Red {
                    let is_better = best_alt
                        .as_ref()
                        .is_none_or(|cur| pf.projected_free_mib > cur.projected_free_mib);
                    if is_better {
                        best_alt = Some(pf);
                    }
                }
            }
        }

        match best_alt {
            Some(alt) => alt.gpu_index,
            None => {
                return (StatusCode::UNPROCESSABLE_ENTITY, Json(primary_preflight)).into_response();
            }
        }
    };

    let replica_slot = info.slot.or_else(|| bound_slots.first().copied());
    let deploy_req = DeployRequest {
        provider: ProviderKind::InvramNative,
        model_path: info.model_path.clone(),
        model_name: info.model_name.clone(),
        gpu_index: chosen_gpu,
        gpu_indices: Vec::new(),
        slot: replica_slot,
        engram: info.engram.clone(),
        max_seq_len: info.max_seq_len,
        mtp: info.mtp_enabled,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: !info.thinking_enabled,
        cubin_dir: None,
        allow_multi_model: true,
    };

    let deploy_builder =
        match state.agent_request(&node_id, reqwest::Method::POST, "/agent/deploy") {
            Ok(r) => r.json(&deploy_req),
            Err(err) => return gateway_error_response(err),
        };

    let upstream = match deploy_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent deploy failed while packing replica of `{worker_id}`: {err}"
            )));
        }
    };

    let status = upstream.status();
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading replica deploy response: {err}"
            )));
        }
    };

    if !status.is_success() {
        return forward_agent_bytes(
            status,
            HeaderValue::from_static("application/json"),
            resp_bytes,
        );
    }

    match serde_json::from_slice::<DeployResponse>(&resp_bytes) {
        Ok(mut deploy_resp) => {
            if deploy_resp.worker.slot.is_none() {
                deploy_resp.worker.slot = replica_slot;
            }
            // auto_bind = false: keep worker.slot populated without overwriting healthy SlotBinding.
            state.register_worker(&node_id, &deploy_resp.worker, false);
            (StatusCode::OK, Json(deploy_resp)).into_response()
        }
        Err(_) => forward_agent_bytes(
            status,
            HeaderValue::from_static("application/json"),
            resp_bytes,
        ),
    }
}

/// `GET /api/workers/parked` — list all zero-VRAM parked `.g8d` workers (`ORD-015`).
pub async fn list_parked_workers(State(state): State<GatewayState>) -> Json<ParkedWorkersResponse> {
    Json(ParkedWorkersResponse {
        parked_workers: state.list_parked_workers(),
    })
}

/// `POST /api/workers/:worker_id/park` — drain active requests (up to 5s),
/// unload via `POST /agent/unload` to free 100% GPU VRAM, retain parked card &
/// sleeping slot wake specs, and persist (`ORD-015`).
pub async fn park_worker(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
) -> Response {
    let mut found = state.worker_info_and_target(&worker_id);
    if found.is_none() && state.has_no_workers() {
        state.sync_all_nodes().await;
        found = state.worker_info_and_target(&worker_id);
    }

    let Some((node_id, info, target, bound_slots)) = found else {
        return gateway_error_response(SwitchboardError::NotFound(format!(
            "worker `{worker_id}` not found"
        )));
    };

    if info.provider != ProviderKind::InvramNative {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "provider".to_string(),
            reason: format!(
                "zero-VRAM parking is exclusive to native .g8d workers (`{worker_id}` uses {:?})",
                info.provider
            ),
        });
    }

    // Hold a GraceQueue ReloadGuard across drain -> /agent/unload -> park_worker_record
    // so concurrent requests wait cleanly instead of racing with unload.
    let _reload_guard = state
        .grace
        .begin_reload(bound_slots.clone(), Some(worker_id.clone()));

    // Drain active in-flight requests up to 5s before unloading GPU memory.
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while target.in_flight_count() > 0 && Instant::now() < drain_deadline {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let unload_req = match state.agent_request(&node_id, reqwest::Method::POST, "/agent/unload") {
        Ok(r) => r.json(&UnloadRequest {
            worker_id: worker_id.clone(),
        }),
        Err(err) => return gateway_error_response(err),
    };

    let upstream = match unload_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent unload failed while parking `{worker_id}`: {err}"
            )));
        }
    };

    let status = upstream.status();
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading park unload response: {err}"
            )));
        }
    };

    if !status.is_success() {
        return forward_agent_bytes(
            status,
            HeaderValue::from_static("application/json"),
            resp_bytes,
        );
    }

    let previous_vram_mib = info.vram_weights_mib + info.vram_kv_mib;
    let released_vram_mib = serde_json::from_slice::<UnloadResponse>(&resp_bytes)
        .ok()
        .and_then(|u| u.released_vram_mib)
        .or_else(|| Some(previous_vram_mib.round().max(0.0) as u64));

    let primary_slot = bound_slots.first().copied();
    let effective_gpus = effective_gpu_indices(info.gpu_index, &info.gpu_indices);
    let compact_gpus = compact_gpu_indices_field(&effective_gpus);
    let deploy_req = DeployRequest {
        provider: info.provider,
        model_path: info.model_path.clone(),
        model_name: info.model_name.clone(),
        gpu_index: effective_gpus[0],
        gpu_indices: compact_gpus.clone(),
        slot: primary_slot,
        engram: info.engram.clone(),
        max_seq_len: info.max_seq_len,
        mtp: info.mtp_enabled,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: !info.thinking_enabled,
        cubin_dir: None,
        allow_multi_model: true,
    };

    let entry = ParkedWorkerEntry {
        worker_id: info.worker_id.clone(),
        node_id,
        gpu_index: effective_gpus[0],
        gpu_indices: compact_gpus,
        model_name: info.model_name,
        model_path: info.model_path,
        slot: primary_slot,
        deploy_req,
        previous_vram_mib,
        parked_at_ms: unix_timestamp_ms(),
    };

    state.park_worker_record(entry.clone(), &bound_slots);

    (
        StatusCode::OK,
        Json(ParkWorkerResponse {
            parked: entry,
            released_vram_mib,
        }),
    )
        .into_response()
}

/// `POST /api/workers/:worker_id/wake` — wake a parked `.g8d` worker under
/// `GraceQueue` `ReloadGuard`, restore slots, fire silent `max_tokens: 1` KV
/// prefix pre-warm if checkpointed, and return `200 OK` `DeployResponse` (`ORD-015`).
pub async fn wake_worker(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
) -> Response {
    match state.wake_parked_worker(&worker_id).await {
        Ok(deploy_resp) => (StatusCode::OK, Json(deploy_resp)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `DELETE /api/workers/parked/:worker_id` — remove a parked `.g8d` worker card
/// and its sleeping slot entries (`ORD-015`).
pub async fn delete_parked_worker(
    State(state): State<GatewayState>,
    Path(worker_id): Path<String>,
) -> Response {
    if state.remove_parked_worker(&worker_id) {
        (
            StatusCode::OK,
            Json(RemoveParkedWorkerResponse {
                worker_id,
                removed: true,
            }),
        )
            .into_response()
    } else {
        gateway_error_response(SwitchboardError::NotFound(format!(
            "parked worker `{worker_id}` not found"
        )))
    }
}

async fn run_node_preflight(
    state: &GatewayState,
    node_id: &str,
    gpu_index: u32,
    model_path: &str,
    max_seq_len: u32,
    engram: &EngramSelection,
) -> Result<VramPreflightResponse, Response> {
    let payload = VramPreflightRequest {
        gpu_index,
        gpu_indices: Vec::new(),
        model_path: model_path.to_string(),
        max_seq_len,
        engram: engram.clone(),
    };
    let req = state
        .agent_request(node_id, reqwest::Method::POST, "/agent/preflight")
        .map_err(gateway_error_response)?
        .json(&payload);

    let upstream = req.send().await.map_err(|err| {
        gateway_error_response(SwitchboardError::Upstream(format!(
            "agent preflight failed on node `{node_id}` GPU {gpu_index}: {err}"
        )))
    })?;

    let status = upstream.status();
    let bytes = upstream.bytes().await.map_err(|err| {
        gateway_error_response(SwitchboardError::Upstream(format!(
            "failed reading preflight response: {err}"
        )))
    })?;

    if !status.is_success() {
        return Err(forward_agent_bytes(
            status,
            HeaderValue::from_static("application/json"),
            bytes,
        ));
    }

    serde_json::from_slice::<VramPreflightResponse>(&bytes).map_err(|err| {
        gateway_error_response(SwitchboardError::Upstream(format!(
            "invalid preflight JSON from node `{node_id}`: {err}"
        )))
    })
}

/// `GET /api/routing` — inspect routing config, slot bindings, and last-50 feed.
pub async fn get_routing(State(state): State<GatewayState>) -> Json<RoutingStateResponse> {
    Json(state.routing_state())
}

/// `GET /api/client-activity` — inspect external vs. built-in inference request
/// activity for honest per-app connection verification (`ORD-033`).
pub async fn get_client_activity(State(state): State<GatewayState>) -> Json<ClientActivityResponse> {
    Json(state.client_activity())
}

/// `POST /api/routing` — atomic mid-session slot re-binding & routing config update.
pub async fn update_routing(
    State(state): State<GatewayState>,
    Json(req): Json<UpdateRoutingRequest>,
) -> Response {
    if req.bind_slot.is_some() && state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    match state.update_routing(req.config, req.bind_slot) {
        Ok(updated) => (StatusCode::OK, Json(updated)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `POST /api/test-prompt` — runs a short prompt against a slot or model and
/// reports TTFT, `tok/s`, output, reasoning, and usage.
pub async fn test_prompt(
    State(state): State<GatewayState>,
    Json(req): Json<TestPromptRequest>,
) -> Response {
    let resolved = match state
        .resolve_target_with_signals(
            &req.slot_or_model,
            "/api/test-prompt",
            None,
            &Default::default(),
        )
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };
    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;

    let chat_req = ChatCompletionRequest {
        model: target.model_name.clone(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Some(ChatContent::Text(req.prompt)),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        tools: None,
        tool_choice: None,
        response_format: None,
        stream: Some(true),
        stream_options: Some(serde_json::json!({ "include_usage": true })),
        max_tokens: Some(req.max_tokens.unwrap_or(64)),
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        stop: None,
        reasoning_effort: None,
        enable_thinking: None,
        extra: Default::default(),
    };

    let started = Instant::now();
    let upstream = match state
        .worker_post(&target, "/v1/chat/completions")
        .json(&chat_req)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "upstream_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "test-prompt upstream failed: {err}"
            )));
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        let body = upstream.text().await.unwrap_or_default();
        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            started.elapsed().as_millis() as u64,
            None,
            None,
            &format!("http_{}", status.as_u16()),
        );
        return gateway_error_response(SwitchboardError::Upstream(format!(
            "test-prompt worker returned HTTP {status}: {body}"
        )));
    }

    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"));

    let mut output = String::new();
    let mut reasoning = String::new();
    let mut usage: Option<UsageStats> = None;
    let mut ttft_ms: Option<u64> = None;
    let mut token_chunks = 0u32;

    if is_sse {
        let mut stream = upstream.bytes_stream();
        let mut line_buf = Vec::new();
        while let Some(item) = stream.next().await {
            let Ok(bytes) = item else { break };
            line_buf.extend_from_slice(&bytes);
            let mut start = 0usize;
            while let Some(rel_nl) = line_buf[start..].iter().position(|&b| b == b'\n') {
                let end = start + rel_nl;
                let line = &line_buf[start..end];
                start = end + 1;
                let line_str = String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line));
                let Some(data) = line_str.trim().strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                if let Ok(chunk) = serde_json::from_str::<ChatCompletionChunk>(data) {
                    if let Some(u) = chunk.usage {
                        usage = Some(u);
                    }
                    if let Some(choice) = chunk.choices.first() {
                        if let Some(rc) = &choice.delta.reasoning_content {
                            if !rc.is_empty() {
                                ttft_ms.get_or_insert_with(|| started.elapsed().as_millis() as u64);
                                reasoning.push_str(rc);
                                token_chunks += 1;
                            }
                        }
                        if let Some(c) = &choice.delta.content {
                            if !c.is_empty() {
                                ttft_ms.get_or_insert_with(|| started.elapsed().as_millis() as u64);
                                output.push_str(c);
                                token_chunks += 1;
                            }
                        }
                    }
                }
            }
            if start > 0 {
                line_buf.drain(..start);
            }
        }
    } else if let Ok(parsed) = upstream.json::<ChatCompletionResponse>().await {
        ttft_ms = Some(started.elapsed().as_millis() as u64);
        usage = parsed.usage;
        if let Some(choice) = parsed.choices.first() {
            if let Some(rc) = &choice.message.reasoning_content {
                reasoning.push_str(rc);
            }
            if let Some(ChatContent::Text(t)) = &choice.message.content {
                output.push_str(t);
            }
        }
    }

    drop(guard);

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
    let completion_tokens = usage
        .map(|u| u.completion_tokens)
        .filter(|&n| n > 0)
        .unwrap_or(token_chunks.max(1));
    let tok_per_sec = f64::from(completion_tokens) / elapsed_secs;
    let final_ttft = ttft_ms.unwrap_or(elapsed_ms);

    state.record_request_completion(
        &target.worker_id,
        &feed_id,
        elapsed_ms,
        Some(final_ttft as f64),
        Some(tok_per_sec),
        "ok",
    );

    let response = TestPromptResponse {
        model: target.model_name.clone(),
        output,
        reasoning: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
        ttft_ms: final_ttft,
        tok_per_sec,
        usage,
    };

    (StatusCode::OK, Json(response)).into_response()
}

async fn proxy_json_response(req: reqwest::RequestBuilder) -> Response {
    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "agent request failed: {err}"
            )));
        }
    };
    let status = upstream.status();
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let body = match upstream.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed reading agent response: {err}"
            )));
        }
    };
    forward_agent_bytes(status, content_type, body)
}

fn forward_agent_bytes(status: StatusCode, content_type: HeaderValue, body: Bytes) -> Response {
    let mut response = (status, body).into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_ssh_parser_accepts_forgiving_forms_and_rejects_injection_and_reserved_ports() {
        let p1 = parse_and_validate_bootstrap_ssh(&BootstrapSshRequest {
            target: "ssh -p 2222 ubuntu@192.168.1.50".to_string(),
            user: None,
            ssh_port: None,
            remote_agent_port: None,
            name: None,
        })
        .expect("ssh -p user@host");
        assert_eq!(p1.user.as_deref(), Some("ubuntu"));
        assert_eq!(p1.host, "192.168.1.50");
        assert_eq!(p1.ssh_port, 2222);
        assert_eq!(p1.remote_port, 8089);
        assert_eq!(p1.node_name, "192.168.1.50");

        let p2 = parse_and_validate_bootstrap_ssh(&BootstrapSshRequest {
            target: "ops@gpu-box.lan:2200".to_string(),
            user: None,
            ssh_port: None,
            remote_agent_port: Some(8090),
            name: Some("GPU Box".to_string()),
        })
        .expect("user@host:port");
        assert_eq!(p2.user.as_deref(), Some("ops"));
        assert_eq!(p2.host, "gpu-box.lan");
        assert_eq!(p2.ssh_port, 2200);
        assert_eq!(p2.remote_port, 8090);
        assert_eq!(p2.node_name, "GPU Box");

        for bad_target in [
            "",
            "-oProxyCommand=id",
            "ssh -oProxyCommand=id gpu-box",
            "gpu-box;id",
            "gpu-box $(id)",
            "gpu-box\nid",
            "user@host extra",
        ] {
            assert!(
                parse_and_validate_bootstrap_ssh(&BootstrapSshRequest {
                    target: bad_target.to_string(),
                    user: None,
                    ssh_port: None,
                    remote_agent_port: None,
                    name: None,
                })
                .is_err(),
                "expected rejection for `{bad_target}`"
            );
        }

        for reserved_port in [0u16, 8088, 18100, 18150, 18199] {
            assert!(
                matches!(
                    parse_and_validate_bootstrap_ssh(&BootstrapSshRequest {
                        target: "gpu-box".to_string(),
                        user: None,
                        ssh_port: None,
                        remote_agent_port: Some(reserved_port),
                        name: None,
                    }),
                    Err(SwitchboardError::InvalidPort { .. })
                ),
                "expected InvalidPort for {reserved_port}"
            );
        }
    }

    #[test]
    fn gateway_add_node_upserts_matching_nodes_and_prunes_offline_duplicates() {
        let state = GatewayState::new(crate::GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            local_agent_url: "http://127.0.0.1:8089".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });

        let first = state
            .add_node(AddNodeRequest {
                name: "workstation-b".to_string(),
                transport: TransportKind::Lan,
                endpoint_url: Some("http://192.168.1.77:8089".to_string()),
                bearer_token: Some("tok-1".to_string()),
                tailscale_host: None,
                ssh_tunnel: None,
            })
            .expect("first add");
        let first_id = first.descriptor.node_id.clone();

        // Re-adding with different casing / Tailscale host while offline reuses node_id in place.
        let second = state
            .add_node(AddNodeRequest {
                name: "Workstation-B".to_string(),
                transport: TransportKind::Tailscale,
                endpoint_url: None,
                bearer_token: Some("tok-2".to_string()),
                tailscale_host: Some("192.168.1.77".to_string()),
                ssh_tunnel: None,
            })
            .expect("upsert");
        assert_eq!(second.descriptor.node_id, first_id);
        assert_eq!(second.descriptor.transport, TransportKind::Tailscale);

        // Distinct machine keeps its own node_id.
        let other = state
            .add_node(AddNodeRequest {
                name: "workstation-c".to_string(),
                transport: TransportKind::Lan,
                endpoint_url: Some("http://192.168.1.78:8089".to_string()),
                bearer_token: None,
                tailscale_host: None,
                ssh_tunnel: None,
            })
            .expect("other node");
        assert_ne!(other.descriptor.node_id, first_id);
        assert_eq!(state.list_nodes().len(), 3); // local + workstation-b + workstation-c
    }
}
