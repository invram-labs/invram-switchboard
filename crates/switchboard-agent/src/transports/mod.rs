//! Cross-platform node transport managers (`Local`, `LAN`, `Tailscale`, `SSH Tunnel`).
//!
//! Implements zero-config Localhost, LAN HTTP + Bearer validation & probing,
//! cross-platform Tailscale peer discovery (`tailscale status --json`), and
//! managed OpenSSH tunnel supervision with strict argument validation,
//! zero-orphan OS supervision, bounded log ring buffers, and reconnect backoff
//! (`REQ-23`, `REQ-24`).

pub mod lan;
pub mod ssh;
pub mod tailscale;

use std::net::TcpListener;

use switchboard_core::constants::{
    AGENT_DEFAULT_PORT, GATEWAY_DEFAULT_PORT, MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN,
};
use switchboard_core::transport::TransportKind;
use switchboard_core::SwitchboardError;

/// Inclusive lower bound for ephemeral local ports allocated for managed SSH tunnels.
pub const SSH_LOCAL_PORT_MIN: u16 = 19100;

/// Inclusive upper bound for ephemeral local ports allocated for managed SSH tunnels.
pub const SSH_LOCAL_PORT_MAX: u16 = 19999;

/// Static descriptor for a supported node transport owned by `switchboard-agent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportModuleInfo {
    /// Strongly-typed transport kind from `switchboard-core`.
    pub kind: TransportKind,
    /// Human-readable transport display name.
    pub display_name: &'static str,
    /// Target implementation phase.
    pub phase: u8,
}

/// Ordered list of node transports owned by `switchboard-agent`.
pub const SUPPORTED_TRANSPORTS: &[TransportModuleInfo] = &[
    TransportModuleInfo {
        kind: TransportKind::Local,
        display_name: "Localhost",
        phase: 1,
    },
    TransportModuleInfo {
        kind: TransportKind::Lan,
        display_name: "LAN HTTP + Bearer",
        phase: 2,
    },
    TransportModuleInfo {
        kind: TransportKind::Tailscale,
        display_name: "Tailscale Mesh",
        phase: 2,
    },
    TransportModuleInfo {
        kind: TransportKind::SshTunnel,
        display_name: "Managed SSH Tunnel",
        phase: 2,
    },
];

/// Validate a local TCP port chosen for an SSH port-forwarding tunnel.
///
/// Rejects `0`, the Gateway port (`8088`), the Node Agent port (`8089`), and
/// the entire managed local worker port range (`18100..=18199`).
pub fn validate_ssh_local_port(port: u16) -> Result<u16, SwitchboardError> {
    if port == 0 {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: "SSH tunnel local_port must be non-zero".to_string(),
        });
    }
    if port == GATEWAY_DEFAULT_PORT {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: format!(
                "port {GATEWAY_DEFAULT_PORT} is reserved exclusively for Switchboard Gateway"
            ),
        });
    }
    if port == AGENT_DEFAULT_PORT {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: format!(
                "port {AGENT_DEFAULT_PORT} is reserved exclusively for Switchboard Node Agent"
            ),
        });
    }
    if (MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&port) {
        return Err(SwitchboardError::InvalidPort {
            port,
            reason: format!(
                "ports {MANAGED_WORKER_PORT_MIN}..={MANAGED_WORKER_PORT_MAX} are reserved for managed local workers"
            ),
        });
    }
    Ok(port)
}

/// Find and return an unused loopback TCP port in `19100..=19999` that passes
/// [`validate_ssh_local_port`].
pub fn allocate_ephemeral_ssh_local_port() -> Result<u16, SwitchboardError> {
    for port in SSH_LOCAL_PORT_MIN..=SSH_LOCAL_PORT_MAX {
        let validated = validate_ssh_local_port(port)?;
        if TcpListener::bind(("127.0.0.1", validated)).is_ok() {
            return Ok(validated);
        }
    }
    Err(SwitchboardError::Conflict(format!(
        "no free loopback TCP ports available for SSH tunnel in 127.0.0.1:{SSH_LOCAL_PORT_MIN}..={SSH_LOCAL_PORT_MAX}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_ssh_local_port_rejects_reserved_ports_and_accepts_tunnel_range() {
        assert!(matches!(
            validate_ssh_local_port(0),
            Err(SwitchboardError::InvalidPort { port: 0, .. })
        ));
        assert!(matches!(
            validate_ssh_local_port(GATEWAY_DEFAULT_PORT),
            Err(SwitchboardError::InvalidPort { port: 8088, .. })
        ));
        assert!(matches!(
            validate_ssh_local_port(AGENT_DEFAULT_PORT),
            Err(SwitchboardError::InvalidPort { port: 8089, .. })
        ));
        assert!(matches!(
            validate_ssh_local_port(MANAGED_WORKER_PORT_MIN),
            Err(SwitchboardError::InvalidPort { port: 18100, .. })
        ));
        assert!(matches!(
            validate_ssh_local_port(18150),
            Err(SwitchboardError::InvalidPort { port: 18150, .. })
        ));
        assert!(matches!(
            validate_ssh_local_port(MANAGED_WORKER_PORT_MAX),
            Err(SwitchboardError::InvalidPort { port: 18199, .. })
        ));

        assert_eq!(validate_ssh_local_port(19100).expect("valid"), 19100);
        assert_eq!(validate_ssh_local_port(19999).expect("valid"), 19999);
    }

    #[test]
    fn allocate_ephemeral_ssh_local_port_returns_valid_port_in_range() {
        let port = allocate_ephemeral_ssh_local_port().expect("ephemeral ssh port");
        assert!((SSH_LOCAL_PORT_MIN..=SSH_LOCAL_PORT_MAX).contains(&port));
        assert_eq!(validate_ssh_local_port(port).expect("validated"), port);
    }
}
