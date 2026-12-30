//! Cross-platform Tailscale mesh discovery (`tailscale status --json`) and
//! concurrent `:8089` Node Agent reachability probing (`REQ-23`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use serde::Deserialize;
use switchboard_core::constants::AGENT_DEFAULT_PORT;
use switchboard_core::transport::TailscalePeer;
use switchboard_core::ui_api::TailscaleDiscoveryResponse;
use switchboard_core::SwitchboardError;
use tokio::process::Command;

const TAILSCALE_CMD_TIMEOUT: Duration = Duration::from_secs(5);
const TAILSCALE_PEER_PROBE_TIMEOUT: Duration = Duration::from_millis(1200);

#[derive(Debug, Deserialize)]
struct RawTailscaleStatus {
    #[serde(rename = "Peer", default)]
    peer: Option<BTreeMap<String, RawTailscalePeer>>,
}

#[derive(Debug, Deserialize)]
struct RawTailscalePeer {
    #[serde(rename = "HostName", default)]
    host_name: String,
    #[serde(rename = "DNSName", default)]
    dns_name: String,
    #[serde(rename = "TailscaleIPs", default)]
    tailscale_ips: Vec<String>,
    #[serde(rename = "OS", default)]
    os: String,
    #[serde(rename = "Online", default)]
    online: bool,
}

/// Return ordered OS-appropriate candidate paths for the `tailscale` CLI.
///
/// Honors optional `SWITCHBOARD_TAILSCALE_BIN` first so operators and tests
/// can supply an explicit binary location.
#[must_use]
pub fn tailscale_binary_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(env_bin) = std::env::var_os("SWITCHBOARD_TAILSCALE_BIN") {
        let trimmed = env_bin.to_string_lossy().trim().to_string();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }

    #[cfg(target_os = "macos")]
    {
        out.push(PathBuf::from(
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        ));
        out.push(PathBuf::from("tailscale"));
    }

    #[cfg(windows)]
    {
        out.push(PathBuf::from("tailscale.exe"));
        out.push(PathBuf::from(r"C:\Program Files\Tailscale\tailscale.exe"));
    }

    #[cfg(not(any(target_os = "macos", windows)))]
    {
        out.push(PathBuf::from("tailscale"));
    }

    out
}

/// Parse the JSON output of `tailscale status --json` into normalized
/// [`TailscalePeer`] records.
///
/// Skips entries lacking both a usable `DNSName` and `TailscaleIPs`, trims any
/// trailing `.` from `DNSName`, and initializes `agent_reachable: false` and
/// `latency_ms: None`.
pub fn parse_tailscale_status_json(json_text: &str) -> Result<Vec<TailscalePeer>, SwitchboardError> {
    let parsed: RawTailscaleStatus = serde_json::from_str(json_text).map_err(|err| {
        SwitchboardError::Upstream(format!("failed to parse `tailscale status --json`: {err}"))
    })?;

    let mut peers = Vec::new();
    if let Some(peer_map) = parsed.peer {
        for raw in peer_map.into_values() {
            let dns_name = raw.dns_name.trim().trim_end_matches('.').to_string();
            let tailscale_ips: Vec<String> = raw
                .tailscale_ips
                .into_iter()
                .map(|ip| ip.trim().to_string())
                .filter(|ip| !ip.is_empty())
                .collect();

            if dns_name.is_empty() && tailscale_ips.is_empty() {
                continue;
            }

            let host_name = {
                let h = raw.host_name.trim();
                if !h.is_empty() {
                    h.to_string()
                } else if !dns_name.is_empty() {
                    dns_name.clone()
                } else {
                    tailscale_ips[0].clone()
                }
            };

            peers.push(TailscalePeer {
                host_name,
                dns_name,
                tailscale_ips,
                os: raw.os.trim().to_string(),
                online: raw.online,
                agent_reachable: false,
                latency_ms: None,
            });
        }
    }

    peers.sort_by(|a, b| {
        b.online
            .cmp(&a.online)
            .then_with(|| a.host_name.cmp(&b.host_name))
            .then_with(|| a.dns_name.cmp(&b.dns_name))
    });

    Ok(peers)
}

/// Discover Tailscale peers on this machine via `tailscale status --json` and
/// concurrently probe `http://<peer>:8089/health` on every online peer.
pub async fn discover_tailscale_peers(client: &reqwest::Client) -> TailscaleDiscoveryResponse {
    let candidates = tailscale_binary_candidates();
    let mut last_error: Option<String> = None;
    let mut status_json: Option<String> = None;

    for candidate in candidates {
        let mut cmd = Command::new(&candidate);
        cmd.args(["status", "--json"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match tokio::time::timeout(TAILSCALE_CMD_TIMEOUT, cmd.output()).await {
            Ok(Ok(output)) if output.status.success() => {
                status_json = Some(String::from_utf8_lossy(&output.stdout).into_owned());
                break;
            }
            Ok(Ok(output)) => {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                last_error = Some(if stderr.is_empty() {
                    format!(
                        "`{}` exited with status {}",
                        candidate.display(),
                        output.status
                    )
                } else {
                    format!("`{}` failed: {stderr}", candidate.display())
                });
            }
            Ok(Err(err)) => {
                last_error = Some(format!("`{}` unavailable: {err}", candidate.display()));
            }
            Err(_) => {
                last_error = Some(format!(
                    "`{}` timed out after {}s",
                    candidate.display(),
                    TAILSCALE_CMD_TIMEOUT.as_secs()
                ));
            }
        }
    }

    let Some(raw_json) = status_json else {
        return TailscaleDiscoveryResponse {
            available: false,
            peers: Vec::new(),
            message: Some(last_error.unwrap_or_else(|| {
                "Tailscale CLI not found or daemon is not running".to_string()
            })),
        };
    };

    let peers = match parse_tailscale_status_json(&raw_json) {
        Ok(peers) => peers,
        Err(err) => {
            return TailscaleDiscoveryResponse {
                available: false,
                peers: Vec::new(),
                message: Some(err.to_string()),
            };
        }
    };

    let probed_peers = join_all(peers.into_iter().map(|mut peer| {
        let client = client.clone();
        async move {
            if !peer.online {
                return peer;
            }
            if let Some(target) = select_peer_probe_host(&peer) {
                let url = format!("http://{target}:{AGENT_DEFAULT_PORT}/health");
                let started = Instant::now();
                if let Ok(resp) = client
                    .get(&url)
                    .timeout(TAILSCALE_PEER_PROBE_TIMEOUT)
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        peer.agent_reachable = true;
                        peer.latency_ms = Some(started.elapsed().as_millis() as u64);
                    }
                }
            }
            peer
        }
    }))
    .await;

    TailscaleDiscoveryResponse {
        available: true,
        peers: probed_peers,
        message: None,
    }
}

fn select_peer_probe_host(peer: &TailscalePeer) -> Option<String> {
    if let Some(ipv4) = peer.tailscale_ips.iter().find(|ip| !ip.contains(':')) {
        return Some(ipv4.clone());
    }
    if let Some(first_ip) = peer.tailscale_ips.first() {
        if first_ip.contains(':') && !first_ip.starts_with('[') {
            return Some(format!("[{first_ip}]"));
        }
        return Some(first_ip.clone());
    }
    if !peer.dns_name.is_empty() {
        return Some(peer.dns_name.clone());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tailscale_status_json_extracts_peers_trims_dot_and_skips_incomplete() {
        let sample = r#"{
            "Peer": {
                "nodekey:aaa": {
                    "HostName": "workstation-a",
                    "DNSName": "workstation-a.tail1234.ts.net.",
                    "TailscaleIPs": ["100.64.0.10", "fd7a:115c:a1e0::1"],
                    "OS": "linux",
                    "Online": true
                },
                "nodekey:bbb": {
                    "HostName": "macbook-pro",
                    "DNSName": "macbook-pro.tail1234.ts.net.",
                    "TailscaleIPs": ["100.64.0.11"],
                    "OS": "macOS",
                    "Online": false
                },
                "nodekey:empty": {
                    "HostName": "ghost-node",
                    "DNSName": "",
                    "TailscaleIPs": [],
                    "OS": "linux",
                    "Online": true
                }
            }
        }"#;

        let peers = parse_tailscale_status_json(sample).expect("parse tailscale json");
        assert_eq!(peers.len(), 2);

        // Online peer sorted first.
        assert_eq!(peers[0].host_name, "workstation-a");
        assert_eq!(peers[0].dns_name, "workstation-a.tail1234.ts.net");
        assert_eq!(peers[0].tailscale_ips, vec!["100.64.0.10", "fd7a:115c:a1e0::1"]);
        assert_eq!(peers[0].os, "linux");
        assert!(peers[0].online);
        assert!(!peers[0].agent_reachable);
        assert_eq!(peers[0].latency_ms, None);

        assert_eq!(peers[1].host_name, "macbook-pro");
        assert_eq!(peers[1].dns_name, "macbook-pro.tail1234.ts.net");
        assert!(!peers[1].online);
    }

    #[test]
    fn parse_tailscale_status_json_handles_null_peers_and_rejects_malformed_json() {
        let empty = parse_tailscale_status_json(r#"{"Peer": null}"#).expect("null peer map");
        assert!(empty.is_empty());

        let err = parse_tailscale_status_json("{not valid json").expect_err("malformed json");
        assert!(matches!(err, SwitchboardError::Upstream(_)));
    }

    #[test]
    fn tailscale_binary_candidates_is_non_empty() {
        let candidates = tailscale_binary_candidates();
        assert!(!candidates.is_empty());
    }
}
