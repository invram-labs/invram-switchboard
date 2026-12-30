//! 4-Transport node descriptors and strict argument-injection-proof SSH tunnel
//! specification (`REQ-04`, `REQ-23`, `REQ-24`).

use serde::{Deserialize, Serialize};

use crate::error::SwitchboardError;

/// Supported transport mechanisms for reaching a Switchboard Node Agent (`:8089`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportKind {
    Local,
    Lan,
    Tailscale,
    SshTunnel,
}

/// Metadata describing a registered compute node in the Switchboard fleet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeDescriptor {
    pub node_id: String,
    pub name: String,
    pub transport: TransportKind,
    pub agent_base_url: String,
    pub has_bearer_token: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh_tunnel: Option<SshTunnelSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tailscale_dns: Option<String>,
}

/// Discovered Tailscale peer returned by `tailscale status --json` discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailscalePeer {
    pub host_name: String,
    pub dns_name: String,
    pub tailscale_ips: Vec<String>,
    pub os: String,
    pub online: bool,
    pub agent_reachable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
}

/// Cross-platform OpenSSH local port-forwarding tunnel specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshTunnelSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    pub host: String,
    #[serde(default = "default_ssh_port")]
    pub ssh_port: u16,
    pub local_port: u16,
    pub remote_port: u16,
}

const fn default_ssh_port() -> u16 {
    22
}

fn validate_ssh_token(value: &str, label: &str, allow_colon: bool) -> Result<(), SwitchboardError> {
    if value.is_empty() {
        return Err(SwitchboardError::InvalidSshTarget {
            target: value.to_string(),
            reason: format!("{label} must not be empty"),
        });
    }
    if value.starts_with('-') {
        return Err(SwitchboardError::InvalidSshTarget {
            target: value.to_string(),
            reason: format!("{label} must not start with `-` (option injection rejected)"),
        });
    }
    for ch in value.chars() {
        if ch.is_whitespace() || ch.is_control() || ch == '@' {
            return Err(SwitchboardError::InvalidSshTarget {
                target: value.to_string(),
                reason: format!("{label} contains forbidden whitespace, control, or `@` character"),
            });
        }
        let allowed = ch.is_ascii_alphanumeric()
            || matches!(ch, '.' | '_' | '-')
            || (allow_colon && ch == ':');
        if !allowed {
            return Err(SwitchboardError::InvalidSshTarget {
                target: value.to_string(),
                reason: format!("{label} contains disallowed character `{ch}`"),
            });
        }
    }
    Ok(())
}

impl SshTunnelSpec {
    /// Strictly validate user, host, and ports to eliminate SSH option/argument injection.
    pub fn validate(&self) -> Result<(), SwitchboardError> {
        validate_ssh_token(&self.host, "host", true)?;
        if let Some(user) = &self.user {
            validate_ssh_token(user, "user", false)?;
        }
        if self.ssh_port == 0 {
            return Err(SwitchboardError::InvalidSshTarget {
                target: self.host.clone(),
                reason: "ssh_port must be non-zero".to_string(),
            });
        }
        if self.local_port == 0 {
            return Err(SwitchboardError::InvalidSshTarget {
                target: self.host.clone(),
                reason: "local_port must be non-zero".to_string(),
            });
        }
        if self.remote_port == 0 {
            return Err(SwitchboardError::InvalidSshTarget {
                target: self.host.clone(),
                reason: "remote_port must be non-zero".to_string(),
            });
        }
        Ok(())
    }

    /// Build the exact OpenSSH argument list with `-- <target>` separator.
    pub fn to_ssh_args(&self) -> Result<Vec<String>, SwitchboardError> {
        self.validate()?;

        let mut args = vec![
            "-N".to_string(),
            "-o".to_string(),
            "BatchMode=yes".to_string(),
            "-o".to_string(),
            "ExitOnForwardFailure=yes".to_string(),
            "-o".to_string(),
            "ServerAliveInterval=15".to_string(),
            "-o".to_string(),
            "ServerAliveCountMax=3".to_string(),
        ];

        if self.ssh_port != 22 {
            args.push("-p".to_string());
            args.push(self.ssh_port.to_string());
        }

        args.push("-L".to_string());
        args.push(format!(
            "127.0.0.1:{}:127.0.0.1:{}",
            self.local_port, self.remote_port
        ));
        args.push("--".to_string());

        let target = match &self.user {
            Some(user) => format!("{user}@{}", self.host),
            None => self.host.clone(),
        };
        args.push(target);

        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssh_tunnel_spec_builds_safe_args() {
        let spec = SshTunnelSpec {
            user: Some("ops".to_string()),
            host: "gpu-box.lan".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        };
        let args = spec.to_ssh_args().expect("valid ssh args");
        assert_eq!(
            args,
            vec![
                "-N",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-L",
                "127.0.0.1:19089:127.0.0.1:8089",
                "--",
                "ops@gpu-box.lan",
            ]
        );
    }

    #[test]
    fn ssh_tunnel_spec_rejects_option_injection_whitespace_control_and_at() {
        let bad_cases = [
            SshTunnelSpec {
                user: None,
                host: "-oProxyCommand=id".to_string(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: Some("-oProxyCommand=id".to_string()),
                host: "gpu-box".to_string(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: None,
                host: "gpu box".to_string(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: None,
                host: "gpu\nbox".to_string(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: Some("a@b".to_string()),
                host: "gpu-box".to_string(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: None,
                host: String::new(),
                ssh_port: 22,
                local_port: 19089,
                remote_port: 8089,
            },
            SshTunnelSpec {
                user: None,
                host: "gpu-box".to_string(),
                ssh_port: 0,
                local_port: 19089,
                remote_port: 8089,
            },
        ];

        for case in bad_cases {
            assert!(case.validate().is_err(), "expected failure for {case:?}");
            assert!(case.to_ssh_args().is_err());
        }
    }
}
