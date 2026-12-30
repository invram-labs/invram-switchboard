//! Cross-platform Managed OpenSSH Tunnel supervision (`REQ-24`).
//!
//! Spawns OS-supervised `ssh` child processes (`PR_SET_PDEATHSIG(SIGKILL)` +
//! process groups on Linux, Win32 Job Object + `CREATE_NO_WINDOW` on Windows,
//! process groups on macOS) with:
//! - Strict target validation via `SshTunnelSpec::to_ssh_args()` (zero option injection)
//! - Reserved-port rejection (`8088`, `8089`, `18100..=18199`)
//! - Bounded 200-line per-node log ring buffer capturing both `stdout` and `stderr`
//! - Exponential backoff auto-reconnect (`1s`, `2s`, `4s`, `8s`, `16s`, capped at `30s`)
//! - Synchronous zero-orphan `Drop` cleanup when the last handle drops

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::net::{IpAddr, TcpListener};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use switchboard_core::transport::SshTunnelSpec;
use switchboard_core::SwitchboardError;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::platform::{self, SupervisedChild};
use crate::transports::{validate_ssh_local_port, SSH_LOCAL_PORT_MIN};

/// Inclusive upper bound for atomically reserved ephemeral SSH local ports.
const SSH_EPHEMERAL_PORT_MAX: u16 = 19199;

/// Maximum number of log lines retained per tunnel node ID.
pub const SSH_LOG_RING_CAPACITY: usize = 200;

const INITIAL_BACKOFF_SECS: u64 = 1;
const MAX_BACKOFF_SECS: u64 = 30;
const HEALTHY_SESSION_RESET_SECS: u64 = 10;

/// Resolve the OS-native OpenSSH client binary path.
///
/// Honors optional `SWITCHBOARD_SSH_BIN` first. On Windows prefers the built-in
/// `C:\Windows\System32\OpenSSH\ssh.exe` when present, falling back to `ssh.exe`.
/// On Unix returns `ssh`.
#[must_use]
pub fn ssh_binary_path() -> PathBuf {
    if let Some(env_bin) = std::env::var_os("SWITCHBOARD_SSH_BIN") {
        let trimmed = env_bin.to_string_lossy().trim().to_string();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    #[cfg(windows)]
    {
        let builtin = PathBuf::from(r"C:\Windows\System32\OpenSSH\ssh.exe");
        if builtin.is_file() {
            return builtin;
        }
        PathBuf::from("ssh.exe")
    }

    #[cfg(not(windows))]
    {
        PathBuf::from("ssh")
    }
}

struct ActiveTunnel {
    reserved_port: u16,
    cancel_tx: watch::Sender<bool>,
    active_child: Arc<Mutex<Option<SupervisedChild>>>,
    task: JoinHandle<()>,
}

impl ActiveTunnel {
    fn shutdown_sync(self) {
        let _ = self.cancel_tx.send(true);
        self.task.abort();
        // Dropping the taken `SupervisedChild` triggers OS-native synchronous
        // kill (Linux/macOS process-group SIGKILL, Windows Job Object terminate).
        let _child = self.active_child.lock().take();
    }
}

type LogStore = Arc<Mutex<HashMap<String, VecDeque<String>>>>;

struct SshTunnelManagerInner {
    tunnels: Mutex<HashMap<String, ActiveTunnel>>,
    reserved_ports: Mutex<HashSet<u16>>,
    logs: LogStore,
}

impl Drop for SshTunnelManagerInner {
    fn drop(&mut self) {
        let active: Vec<ActiveTunnel> = self
            .tunnels
            .lock()
            .drain()
            .map(|(_, entry)| entry)
            .collect();
        for tunnel in active {
            tunnel.shutdown_sync();
        }
        self.reserved_ports.lock().clear();
    }
}

/// Clone-safe manager supervising cross-platform OpenSSH port-forwarding tunnels.
///
/// When the last clone of an [`SshTunnelManager`] drops, all active child `ssh`
/// processes are terminated synchronously so zero orphans remain.
#[derive(Clone)]
pub struct SshTunnelManager {
    inner: Arc<SshTunnelManagerInner>,
}

impl std::fmt::Debug for SshTunnelManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SshTunnelManager")
            .field("active_nodes", &self.active_node_ids())
            .finish()
    }
}

impl Default for SshTunnelManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SshTunnelManager {
    /// Create a new empty SSH tunnel manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SshTunnelManagerInner {
                tunnels: Mutex::new(HashMap::new()),
                reserved_ports: Mutex::new(HashSet::new()),
                logs: Arc::new(Mutex::new(HashMap::new())),
            }),
        }
    }

    fn reserve_ephemeral_port(&self) -> Result<u16, SwitchboardError> {
        let mut reserved = self.inner.reserved_ports.lock();
        for port in SSH_LOCAL_PORT_MIN..=SSH_EPHEMERAL_PORT_MAX {
            if reserved.contains(&port) {
                continue;
            }
            let validated = validate_ssh_local_port(port)?;
            if TcpListener::bind(("127.0.0.1", validated)).is_ok() {
                reserved.insert(validated);
                return Ok(validated);
            }
        }
        Err(SwitchboardError::Conflict(format!(
            "no free loopback TCP ports available for SSH tunnel in 127.0.0.1:{SSH_LOCAL_PORT_MIN}..={SSH_EPHEMERAL_PORT_MAX}"
        )))
    }

    fn reserve_explicit_port(
        &self,
        node_id: &str,
        port: u16,
    ) -> Result<bool, SwitchboardError> {
        let validated = validate_ssh_local_port(port)?;
        let owned_by_self = self
            .inner
            .tunnels
            .lock()
            .get(node_id)
            .is_some_and(|t| t.reserved_port == validated);
        if owned_by_self {
            return Ok(false);
        }
        let mut reserved = self.inner.reserved_ports.lock();
        if !reserved.insert(validated) {
            return Err(SwitchboardError::Conflict(format!(
                "SSH tunnel local port {validated} is already reserved by another tunnel"
            )));
        }
        Ok(true)
    }

    /// Validate `spec` and start a supervised background SSH tunnel for `node_id`.
    ///
    /// If `spec.local_port == 0`, atomically reserves an unused loopback port in
    /// `19100..=19199` across reconnect backoffs until `stop_tunnel` removes the tunnel.
    /// Rejects reserved ports (`8088`, `8089`, `18100..=18199`) and any SSH option
    /// injection / control-character payload.
    pub fn start_tunnel(
        &self,
        node_id: String,
        mut spec: SshTunnelSpec,
    ) -> Result<SshTunnelSpec, SwitchboardError> {
        if node_id.trim().is_empty() {
            return Err(SwitchboardError::InvalidFlag {
                flag: "node_id".to_string(),
                reason: "node_id must not be empty".to_string(),
            });
        }

        let newly_reserved = if spec.local_port == 0 {
            spec.local_port = self.reserve_ephemeral_port()?;
            true
        } else {
            self.reserve_explicit_port(&node_id, spec.local_port)?
        };

        let cleanup_port = |reserved: bool, port: u16| {
            if reserved {
                self.inner.reserved_ports.lock().remove(&port);
            }
        };

        if let Err(err) = validate_ssh_local_port(spec.local_port) {
            cleanup_port(newly_reserved, spec.local_port);
            return Err(err);
        }
        if let Err(err) = spec.validate() {
            cleanup_port(newly_reserved, spec.local_port);
            return Err(err);
        }
        let args = match spec.to_ssh_args() {
            Ok(a) => a,
            Err(err) => {
                cleanup_port(newly_reserved, spec.local_port);
                return Err(err);
            }
        };

        let handle = match tokio::runtime::Handle::try_current() {
            Ok(h) => h,
            Err(_) => {
                cleanup_port(newly_reserved, spec.local_port);
                return Err(SwitchboardError::Internal(
                    "Tokio runtime is required to supervise managed SSH tunnels".to_string(),
                ));
            }
        };

        // Replace any existing tunnel for this node_id cleanly.
        self.stop_tunnel(&node_id);
        if !newly_reserved {
            self.inner.reserved_ports.lock().insert(spec.local_port);
        }

        let ssh_bin = ssh_binary_path();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let active_child = Arc::new(Mutex::new(None));
        let logs = Arc::clone(&self.inner.logs);

        push_log_line(
            &logs,
            &node_id,
            format!(
                "starting managed ssh tunnel: 127.0.0.1:{} -> 127.0.0.1:{} via {}",
                spec.local_port,
                spec.remote_port,
                ssh_bin.display()
            ),
        );

        let task_node_id = node_id.clone();
        let task_child = Arc::clone(&active_child);
        let task = handle.spawn(async move {
            supervise_ssh_loop(task_node_id, ssh_bin, args, cancel_rx, task_child, logs).await;
        });

        self.inner.tunnels.lock().insert(
            node_id,
            ActiveTunnel {
                reserved_port: spec.local_port,
                cancel_tx,
                active_child,
                task,
            },
        );

        Ok(spec)
    }

    /// Signal cancellation, terminate the active SSH tunnel process tree, release its
    /// reserved local port, and prune logs for `node_id`.
    pub fn stop_tunnel(&self, node_id: &str) {
        let removed = self.inner.tunnels.lock().remove(node_id);
        if let Some(tunnel) = removed {
            let port = tunnel.reserved_port;
            tunnel.shutdown_sync();
            self.inner.reserved_ports.lock().remove(&port);
            self.inner.logs.lock().remove(node_id);
        }
    }

    /// Return a snapshot of the bounded (max 200 lines) log ring buffer for `node_id`.
    #[must_use]
    pub fn get_logs(&self, node_id: &str) -> Vec<String> {
        self.inner
            .logs
            .lock()
            .get(node_id)
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Append a line into `node_id`'s bounded 200-line log ring buffer.
    pub fn push_log(&self, node_id: &str, line: impl Into<String>) {
        push_log_line(&self.inner.logs, node_id, line.into());
    }

    /// Return the sorted list of node IDs currently owning an active SSH tunnel task.
    #[must_use]
    pub fn active_node_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.inner.tunnels.lock().keys().cloned().collect();
        ids.sort();
        ids
    }
}

fn push_log_line(logs: &LogStore, node_id: &str, line: String) {
    let mut map = logs.lock();
    let ring = map
        .entry(node_id.to_string())
        .or_insert_with(|| VecDeque::with_capacity(SSH_LOG_RING_CAPACITY));
    while ring.len() >= SSH_LOG_RING_CAPACITY {
        ring.pop_front();
    }
    ring.push_back(line);
}

fn next_backoff_secs(current: u64) -> u64 {
    current.saturating_mul(2).min(MAX_BACKOFF_SECS)
}

async fn supervise_ssh_loop(
    node_id: String,
    ssh_bin: PathBuf,
    args: Vec<String>,
    mut cancel_rx: watch::Receiver<bool>,
    active_child: Arc<Mutex<Option<SupervisedChild>>>,
    logs: LogStore,
) {
    let mut backoff_secs = INITIAL_BACKOFF_SECS;

    loop {
        if *cancel_rx.borrow() {
            break;
        }

        let spawned_at = Instant::now();
        let mut child = match platform::spawn_supervised_piped(&ssh_bin, &args) {
            Ok(c) => c,
            Err(err) => {
                push_log_line(
                    &logs,
                    &node_id,
                    format!(
                        "ssh spawn failed ({err}); reconnecting in {backoff_secs}s"
                    ),
                );
                if wait_backoff_or_cancel(&mut cancel_rx, Duration::from_secs(backoff_secs)).await {
                    break;
                }
                backoff_secs = next_backoff_secs(backoff_secs);
                continue;
            }
        };

        if *cancel_rx.borrow() {
            child.kill_immediate();
            break;
        }

        let pid = child.pid();
        push_log_line(
            &logs,
            &node_id,
            format!("ssh process started (pid={pid:?})"),
        );

        if let Some(stdout) = child.take_stdout() {
            let log_ref = Arc::clone(&logs);
            let nid = node_id.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        push_log_line(&log_ref, &nid, format!("[stdout] {trimmed}"));
                    }
                }
            });
        }

        if let Some(stderr) = child.take_stderr() {
            let log_ref = Arc::clone(&logs);
            let nid = node_id.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        push_log_line(&log_ref, &nid, format!("[stderr] {trimmed}"));
                    }
                }
            });
        }

        *active_child.lock() = Some(child);

        let exit_summary = loop {
            if *cancel_rx.borrow() {
                let child = active_child.lock().take();
                if let Some(mut c) = child {
                    c.terminate_gracefully(Duration::from_millis(400)).await;
                }
                return;
            }

            let exited = {
                let mut guard = active_child.lock();
                match guard.as_mut() {
                    Some(c) => match c.try_wait() {
                        Ok(Some(status)) => {
                            guard.take();
                            Some(format!("exited with status {status}"))
                        }
                        Ok(None) => None,
                        Err(err) => {
                            guard.take();
                            Some(format!("wait error: {err}"))
                        }
                    },
                    None => Some("process handle closed".to_string()),
                }
            };

            if let Some(summary) = exited {
                break summary;
            }

            tokio::select! {
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        let child = active_child.lock().take();
                        if let Some(mut c) = child {
                            c.terminate_gracefully(Duration::from_millis(400)).await;
                        }
                        return;
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(50)) => {}
            }
        };

        if spawned_at.elapsed() >= Duration::from_secs(HEALTHY_SESSION_RESET_SECS) {
            backoff_secs = INITIAL_BACKOFF_SECS;
        }

        push_log_line(
            &logs,
            &node_id,
            format!("ssh tunnel disconnected ({exit_summary}); reconnecting in {backoff_secs}s"),
        );

        if wait_backoff_or_cancel(&mut cancel_rx, Duration::from_secs(backoff_secs)).await {
            break;
        }
        backoff_secs = next_backoff_secs(backoff_secs);
    }
}

async fn wait_backoff_or_cancel(
    cancel_rx: &mut watch::Receiver<bool>,
    duration: Duration,
) -> bool {
    tokio::select! {
        _ = cancel_rx.changed() => *cancel_rx.borrow(),
        _ = tokio::time::sleep(duration) => *cancel_rx.borrow(),
    }
}

/// Maximum bytes read from `~/.ssh/config` (`256 KiB`, `ORD-028`).
const MAX_SSH_CONFIG_BYTES: u64 = 256 * 1024;

/// Concrete SSH host entry discovered from `~/.ssh/config` (`ORD-028`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSshHost {
    pub alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    pub port: u16,
}

fn strip_optional_quotes(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

fn split_ssh_config_directive(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let eq_idx = trimmed.find('=');
    let ws_idx = trimmed.find(char::is_whitespace);
    match (eq_idx, ws_idx) {
        (Some(e), Some(w)) if e < w => {
            let key = trimmed[..e].trim();
            let val = trimmed[e + 1..].trim();
            (!key.is_empty() && !val.is_empty()).then_some((key, val))
        }
        (Some(e), None) => {
            let key = trimmed[..e].trim();
            let val = trimmed[e + 1..].trim();
            (!key.is_empty() && !val.is_empty()).then_some((key, val))
        }
        (_, Some(w)) => {
            let key = trimmed[..w].trim();
            let rest = trimmed[w..].trim_start();
            let val = rest.strip_prefix('=').map(str::trim_start).unwrap_or(rest).trim();
            (!key.is_empty() && !val.is_empty()).then_some((key, val))
        }
        (None, None) => None,
    }
}

fn is_loopback_or_forge_ssh_host(token: &str) -> bool {
    let lower = token
        .trim()
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if lower.is_empty()
        || lower == "localhost"
        || lower == "127.0.0.1"
        || lower == "::1"
        || lower.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    {
        return true;
    }
    const FORGES: &[&str] = &[
        "github.com",
        "gitlab.com",
        "bitbucket.org",
        "ssh.dev.azure.com",
        "vs-ssh.visualstudio.com",
    ];
    for forge in FORGES {
        if lower == *forge || lower.ends_with(&format!(".{forge}")) {
            return true;
        }
    }
    false
}

fn is_safe_concrete_ssh_host_token(token: &str) -> bool {
    if token.is_empty()
        || token.starts_with('-')
        || token.contains(['*', '?', '!'])
        || token.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    if is_loopback_or_forge_ssh_host(token) {
        return false;
    }
    SshTunnelSpec {
        user: None,
        host: token.to_string(),
        ssh_port: 22,
        local_port: 19100,
        remote_port: 8089,
    }
    .validate()
    .is_ok()
}

fn sanitize_ssh_config_user(raw: &str) -> Option<String> {
    let candidate = strip_optional_quotes(raw).trim();
    if candidate.is_empty() || candidate.contains(['*', '?', '!']) {
        return None;
    }
    SshTunnelSpec {
        user: Some(candidate.to_string()),
        host: "host.example".to_string(),
        ssh_port: 22,
        local_port: 19100,
        remote_port: 8089,
    }
    .validate()
    .is_ok()
    .then(|| candidate.to_string())
}

/// Pure-Rust parser extracting concrete, safe SSH hosts from `~/.ssh/config` text (`ORD-028`).
///
/// Skips wildcard patterns (`*`, `?`, `!`), `localhost` / `127.0.0.1` / `::1`, common Git
/// forges (`github.com`, `gitlab.com`, `bitbucket.org`, `ssh.dev.azure.com`), leading `-`,
/// and any whitespace or control characters.
#[must_use]
pub fn parse_ssh_config_hosts(contents: &str) -> Vec<DiscoveredSshHost> {
    #[derive(Default)]
    struct PendingBlock {
        aliases: Vec<String>,
        host_name: Option<String>,
        user: Option<String>,
        port: Option<u16>,
    }

    fn flush_block(
        block: PendingBlock,
        seen_lower: &mut HashSet<String>,
        out: &mut Vec<DiscoveredSshHost>,
    ) {
        if block.aliases.is_empty() {
            return;
        }
        if let Some(ref hn) = block.host_name {
            if is_loopback_or_forge_ssh_host(hn) || !is_safe_concrete_ssh_host_token(hn) {
                return;
            }
        }
        let port = block.port.unwrap_or(22);
        for alias in block.aliases {
            if !is_safe_concrete_ssh_host_token(&alias) {
                continue;
            }
            if seen_lower.insert(alias.to_ascii_lowercase()) {
                out.push(DiscoveredSshHost {
                    alias,
                    host_name: block.host_name.clone(),
                    user: block.user.clone(),
                    port,
                });
            }
        }
    }

    let mut out = Vec::new();
    let mut seen_lower = HashSet::new();
    let mut current: Option<PendingBlock> = None;

    for raw_line in contents.lines() {
        let Some((key, val)) = split_ssh_config_directive(raw_line) else {
            continue;
        };
        if key.eq_ignore_ascii_case("Host") {
            if let Some(prev) = current.take() {
                flush_block(prev, &mut seen_lower, &mut out);
            }
            let aliases: Vec<String> = val
                .split_whitespace()
                .map(strip_optional_quotes)
                .filter(|tok| is_safe_concrete_ssh_host_token(tok))
                .map(ToOwned::to_owned)
                .collect();
            if !aliases.is_empty() {
                current = Some(PendingBlock {
                    aliases,
                    ..PendingBlock::default()
                });
            }
        } else if key.eq_ignore_ascii_case("Match") {
            if let Some(prev) = current.take() {
                flush_block(prev, &mut seen_lower, &mut out);
            }
        } else if let Some(ref mut block) = current {
            if key.eq_ignore_ascii_case("HostName") && block.host_name.is_none() {
                let hn = strip_optional_quotes(val).trim();
                if !hn.is_empty() && !hn.contains('%') {
                    block.host_name = Some(hn.to_string());
                }
            } else if key.eq_ignore_ascii_case("User") && block.user.is_none() {
                block.user = sanitize_ssh_config_user(val);
            } else if key.eq_ignore_ascii_case("Port") && block.port.is_none() {
                if let Ok(p) = strip_optional_quotes(val).trim().parse::<u16>() {
                    if p > 0 {
                        block.port = Some(p);
                    }
                }
            }
        }
    }

    if let Some(prev) = current.take() {
        flush_block(prev, &mut seen_lower, &mut out);
    }

    out
}

/// Discover concrete SSH hosts from `~/.ssh/config` (`<= 256 KiB`), honoring optional
/// `SWITCHBOARD_SSH_CONFIG` path override for isolated tests (`ORD-028`).
#[must_use]
pub fn discover_user_ssh_hosts() -> Vec<DiscoveredSshHost> {
    let config_path = if let Some(override_path) =
        std::env::var_os("SWITCHBOARD_SSH_CONFIG").filter(|v| !v.is_empty())
    {
        PathBuf::from(override_path)
    } else if let Some(home) = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
    {
        PathBuf::from(home).join(".ssh").join("config")
    } else {
        return Vec::new();
    };

    let Ok(file) = File::open(&config_path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    if !meta.is_file() {
        return Vec::new();
    }

    let mut buf = Vec::new();
    if file.take(MAX_SSH_CONFIG_BYTES).read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let contents = String::from_utf8_lossy(&buf);
    parse_ssh_config_hosts(&contents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_backoff_sequence_matches_1s_to_30s_cap() {
        let mut b = INITIAL_BACKOFF_SECS;
        let mut seq = vec![b];
        for _ in 0..6 {
            b = next_backoff_secs(b);
            seq.push(b);
        }
        assert_eq!(seq, vec![1, 2, 4, 8, 16, 30, 30]);
    }

    #[test]
    fn log_ring_buffer_caps_at_200_lines_fifo() {
        let mgr = SshTunnelManager::new();
        for i in 0..250 {
            mgr.push_log("node-a", format!("line-{i}"));
        }
        let logs = mgr.get_logs("node-a");
        assert_eq!(logs.len(), SSH_LOG_RING_CAPACITY);
        assert_eq!(logs.first().map(String::as_str), Some("line-50"));
        assert_eq!(logs.last().map(String::as_str), Some("line-249"));
    }

    #[tokio::test]
    async fn start_tunnel_rejects_injection_and_reserved_ports() {
        let mgr = SshTunnelManager::new();

        // Option injection rejected before spawning.
        let injected = SshTunnelSpec {
            user: None,
            host: "-oProxyCommand=id".to_string(),
            ssh_port: 22,
            local_port: 19200,
            remote_port: 8089,
        };
        assert!(matches!(
            mgr.start_tunnel("bad-1".to_string(), injected),
            Err(SwitchboardError::InvalidSshTarget { .. })
        ));

        // Reserved ports 8088, 8089, 18100..=18199 rejected.
        for reserved in [8088u16, 8089, 18100, 18150, 18199] {
            let spec = SshTunnelSpec {
                user: Some("ops".to_string()),
                host: "gpu-box.lan".to_string(),
                ssh_port: 22,
                local_port: reserved,
                remote_port: 8089,
            };
            assert!(
                matches!(
                    mgr.start_tunnel("bad-port".to_string(), spec),
                    Err(SwitchboardError::InvalidPort { .. })
                ),
                "expected InvalidPort for {reserved}"
            );
        }

        assert!(mgr.active_node_ids().is_empty());
    }

    static SSH_BIN_ENV_LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> =
        std::sync::OnceLock::new();

    struct SshBinEnvGuard {
        prev: Option<std::ffi::OsString>,
    }

    impl SshBinEnvGuard {
        fn set(val: impl AsRef<std::ffi::OsStr>) -> Self {
            let prev = std::env::var_os("SWITCHBOARD_SSH_BIN");
            std::env::set_var("SWITCHBOARD_SSH_BIN", val);
            Self { prev }
        }
    }

    impl Drop for SshBinEnvGuard {
        fn drop(&mut self) {
            if let Some(ref prev) = self.prev {
                std::env::set_var("SWITCHBOARD_SSH_BIN", prev);
            } else {
                std::env::remove_var("SWITCHBOARD_SSH_BIN");
            }
        }
    }

    #[tokio::test]
    async fn ssh_tunnel_manager_reserves_distinct_ports_across_ephemeral_specs() {
        let _env_lock = SSH_BIN_ENV_LOCK
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        let _env_guard = SshBinEnvGuard::set("/nonexistent/switchboard-test-ssh");
        let mgr = SshTunnelManager::new();
        let make_spec = |host: &str| SshTunnelSpec {
            user: Some("ops".to_string()),
            host: host.to_string(),
            ssh_port: 22,
            local_port: 0,
            remote_port: 8089,
        };

        let s1 = mgr
            .start_tunnel("ephem-a".to_string(), make_spec("box-a.lan"))
            .expect("start ephem-a");
        let s2 = mgr
            .start_tunnel("ephem-b".to_string(), make_spec("box-b.lan"))
            .expect("start ephem-b");

        assert!((19100..=19199).contains(&s1.local_port));
        assert!((19100..=19199).contains(&s2.local_port));
        assert_ne!(s1.local_port, s2.local_port);

        // Explicit collision with an already-reserved port fails with Conflict.
        let mut conflict = make_spec("box-c.lan");
        conflict.local_port = s1.local_port;
        assert!(matches!(
            mgr.start_tunnel("ephem-c".to_string(), conflict),
            Err(SwitchboardError::Conflict(_))
        ));

        // Stopping frees both the reserved port and the per-node log entry.
        mgr.stop_tunnel("ephem-a");
        assert!(mgr.get_logs("ephem-a").is_empty());
        assert!(!mgr.inner.reserved_ports.lock().contains(&s1.local_port));
        assert!(mgr.inner.reserved_ports.lock().contains(&s2.local_port));

        mgr.stop_tunnel("ephem-b");
        assert!(mgr.inner.reserved_ports.lock().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn start_stop_and_drop_cleanup_terminates_mock_ssh_child_and_captures_logs() {
        use std::os::unix::fs::PermissionsExt;
        use tempfile::TempDir;

        let _env_lock = SSH_BIN_ENV_LOCK
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;

        let dir = TempDir::new().expect("tempdir");
        let pid_file = dir.path().join("mock_ssh.pid");
        let script = dir.path().join("mock-ssh.sh");
        let body = format!(
            "#!/bin/sh\necho $$ > \"{}\"\necho \"mock ssh stdout ready\"\necho \"mock ssh stderr ready\" >&2\nsleep 30\n",
            pid_file.display()
        );
        std::fs::write(&script, body).expect("write mock ssh");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");

        // Point SWITCHBOARD_SSH_BIN at our mock script for this test via RAII guard.
        let _env_guard = SshBinEnvGuard::set(&script);

        let spec = SshTunnelSpec {
            user: Some("ops".to_string()),
            host: "gpu-box.lan".to_string(),
            ssh_port: 22,
            local_port: 0, // triggers ephemeral port allocation in 19100..=19999
            remote_port: 8089,
        };

        let mgr = SshTunnelManager::new();
        let resolved = mgr
            .start_tunnel("ssh-node-1".to_string(), spec)
            .expect("start tunnel");
        assert!((19100..=19999).contains(&resolved.local_port));
        assert_eq!(mgr.active_node_ids(), vec!["ssh-node-1".to_string()]);

        // Wait briefly for mock script to emit both stdout/stderr and write PID.
        for _ in 0..40 {
            let logs = mgr.get_logs("ssh-node-1");
            if pid_file.exists()
                && logs.iter().any(|l| l.contains("mock ssh stdout ready"))
                && logs.iter().any(|l| l.contains("mock ssh stderr ready"))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let logs = mgr.get_logs("ssh-node-1");
        assert!(logs.iter().any(|l| l.contains("mock ssh stdout ready")));
        assert!(logs.iter().any(|l| l.contains("mock ssh stderr ready")));

        let pid: i32 = std::fs::read_to_string(&pid_file)
            .expect("read pid")
            .trim()
            .parse()
            .expect("parse pid");

        // Test explicit stop_tunnel terminates the active child, reserves distinct ports, and prunes logs.
        let resolved2 = mgr
            .start_tunnel(
                "ssh-node-2".to_string(),
                SshTunnelSpec {
                    user: Some("ops".to_string()),
                    host: "gpu-box-2.lan".to_string(),
                    ssh_port: 22,
                    local_port: 0,
                    remote_port: 8089,
                },
            )
            .expect("start tunnel 2");
        assert!((19100..=19199).contains(&resolved2.local_port));
        assert_ne!(resolved.local_port, resolved2.local_port);
        mgr.stop_tunnel("ssh-node-2");
        assert!(!mgr.active_node_ids().contains(&"ssh-node-2".to_string()));
        assert!(mgr.get_logs("ssh-node-2").is_empty());

        // Dropping the last SshTunnelManager handle must synchronously kill remaining children.
        drop(mgr);
        drop(_env_guard);

        // Give OS a short moment to reap the killed process.
        let mut dead = false;
        for _ in 0..20 {
            // SAFETY: kill(pid, 0) only probes process existence.
            let alive = unsafe { libc::kill(pid, 0) } == 0;
            if !alive {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(dead, "mock ssh child pid {pid} survived SshTunnelManager drop");
    }

    #[test]
    fn parse_ssh_config_hosts_extracts_concrete_hosts_and_skips_wildcards_loopback_and_forges() {
        let cfg = "\
# Sample user SSH config
Host *
    ServerAliveInterval 30

Host github.com
    User git
    HostName ssh.github.com

Host local-dev
    HostName 127.0.0.1
    Port 2222

Host -oProxyCommand=id
    HostName 10.0.0.99

Host gpu-rig-a gpu-rig-b *.internal !blocked
    HostName 192.168.1.50
    User ubuntu
    Port 2202

Host=workstation-2
    User=ops
";
        let hosts = parse_ssh_config_hosts(cfg);
        assert_eq!(hosts.len(), 3);
        assert_eq!(
            hosts[0],
            DiscoveredSshHost {
                alias: "gpu-rig-a".to_string(),
                host_name: Some("192.168.1.50".to_string()),
                user: Some("ubuntu".to_string()),
                port: 2202,
            }
        );
        assert_eq!(hosts[1].alias, "gpu-rig-b");
        assert_eq!(hosts[1].port, 2202);
        assert_eq!(
            hosts[2],
            DiscoveredSshHost {
                alias: "workstation-2".to_string(),
                host_name: None,
                user: Some("ops".to_string()),
                port: 22,
            }
        );
    }
}
