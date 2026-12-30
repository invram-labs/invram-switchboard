//! Node Agent security hardening: 32-byte Bearer authentication (`0600` Unix
//! perms / Windows ACL, constant-time compare), canonical `PathGuard` containment,
//! and strict `invram-run` binary resolution (`REQ-12`).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use axum::extract::ConnectInfo;
use http::header::AUTHORIZATION;
use http::{Extensions, HeaderMap};
use parking_lot::RwLock;
use switchboard_core::invram_flags::EngramSelection;
use switchboard_core::security::{
    constant_time_eq, generate_bearer_token_hex, is_loopback_host, PathGuard,
};
use switchboard_core::SwitchboardError;

use crate::platform;
use crate::AgentServerConfig;

/// Runtime Bearer authentication policy resolved at Node Agent startup.
#[derive(Debug, Clone)]
pub struct AgentAuth {
    /// Whether authentication is unconditionally enforced on `/agent/*`.
    ///
    /// Always `true` whenever binding non-loopback, or when an explicit token
    /// or token file was configured.
    auth_required: bool,
    /// Active 32-byte hex Bearer secret (also used as fail-closed secret if a
    /// non-loopback peer connects to a loopback-configured router).
    expected_token: String,
    /// Optional filesystem path where the token was loaded from or persisted to.
    token_file_path: Option<PathBuf>,
}

impl AgentAuth {
    /// Initialize Node Agent authentication from [`AgentServerConfig`].
    pub fn from_config(config: &AgentServerConfig) -> Result<Self, SwitchboardError> {
        let non_loopback = !is_loopback_host(&config.host);
        let explicit_token = config
            .bearer_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let auth_required =
            non_loopback || explicit_token.is_some() || config.token_file.is_some();

        if let Some(token) = explicit_token {
            if let Some(token_file) = &config.token_file {
                write_token_file_secure(token_file, &token)?;
            }
            return Ok(Self {
                auth_required,
                expected_token: token,
                token_file_path: config.token_file.clone(),
            });
        }

        if let Some(token_file) = &config.token_file {
            let token = load_or_create_token_file(token_file)?;
            return Ok(Self {
                auth_required,
                expected_token: token,
                token_file_path: Some(token_file.clone()),
            });
        }

        if non_loopback {
            let default_path = default_token_file_path()?;
            let token = load_or_create_token_file(&default_path)?;
            tracing::info!(
                token_file = %default_path.display(),
                "non-loopback bind active: Bearer authentication enforced"
            );
            return Ok(Self {
                auth_required: true,
                expected_token: token,
                token_file_path: Some(default_path),
            });
        }

        // Loopback-only without configured token: no Bearer required for loopback
        // peers, while keeping an ephemeral CSPRNG secret ready so any unexpected
        // non-loopback peer IP fails closed with 401 Unauthorized.
        let ephemeral = generate_bearer_token_hex()?;
        Ok(Self {
            auth_required: false,
            expected_token: ephemeral,
            token_file_path: None,
        })
    }

    /// Whether Bearer auth is required by the configured bind host / token policy.
    #[must_use]
    pub const fn auth_required(&self) -> bool {
        self.auth_required
    }

    /// Path of the persisted token file, if any.
    #[must_use]
    pub fn token_file_path(&self) -> Option<&Path> {
        self.token_file_path.as_deref()
    }

    /// Enforce Bearer token authentication on `/agent/*` requests.
    ///
    /// Uses constant-time comparison and fails closed for non-loopback peer IPs
    /// even when the server host is configured as loopback.
    pub fn verify_request(
        &self,
        headers: &HeaderMap,
        peer_ip: Option<IpAddr>,
    ) -> Result<(), SwitchboardError> {
        let peer_is_remote = peer_ip.is_some_and(|ip| !ip.is_loopback());
        if !self.auth_required && !peer_is_remote {
            return Ok(());
        }

        let auth_header = headers
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| {
                SwitchboardError::Unauthorized("missing Authorization Bearer token".to_string())
            })?;

        let provided = auth_header.strip_prefix("Bearer ").ok_or_else(|| {
            SwitchboardError::Unauthorized(
                "Authorization header must use `Bearer <token>` scheme".to_string(),
            )
        })?;

        if provided.is_empty()
            || !constant_time_eq(provided.as_bytes(), self.expected_token.as_bytes())
        {
            return Err(SwitchboardError::Unauthorized(
                "invalid Bearer token".to_string(),
            ));
        }

        Ok(())
    }
}

/// Extract the peer IP address from Axum request extensions if `ConnectInfo` was injected.
#[must_use]
pub fn extract_peer_ip(extensions: &Extensions) -> Option<IpAddr> {
    extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(addr)| addr.ip())
}

#[derive(Debug)]
struct AgentPathGuardsInner {
    model_guard: PathGuard,
    engram_guard: PathGuard,
    cubin_guard: PathGuard,
}

/// Shared, live canonical allow-list containment guards for models, Engrams, and optional cubin dirs (`ORD-028`).
///
/// Cloning shares the underlying `Arc<parking_lot::RwLock<...>>` so runtime folder additions
/// and discovered `invram-run` cubin directories immediately take effect across `AgentState`,
/// `InvramNativeProvider`, `LlamaCppProvider`, and `VllmProvider`.
#[derive(Debug, Clone)]
pub struct AgentPathGuards {
    inner: Arc<RwLock<AgentPathGuardsInner>>,
}

fn push_root_dedup(guard: &mut PathGuard, canon: PathBuf) {
    if guard.roots().contains(&canon) {
        return;
    }
    let mut roots = guard.roots().to_vec();
    roots.push(canon);
    *guard = PathGuard::new(roots);
}

fn expand_tilde_path(raw: &Path) -> PathBuf {
    let Some(s) = raw.to_str() else {
        return raw.to_path_buf();
    };
    let trimmed = s.trim();
    if trimmed == "~" {
        if let Some(home) = user_home_dir_opt() {
            return home;
        }
    } else if let Some(rest) = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"))
    {
        if let Some(home) = user_home_dir_opt() {
            return home.join(rest);
        }
    }
    PathBuf::from(trimmed)
}

pub(crate) fn user_home_dir_opt() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

const PROTECTED_SENSITIVE_DIR_NAMES: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".gcloud",
    ".kube",
    ".docker",
    ".git",
    ".hg",
    ".svn",
    "$recycle.bin",
    "system volume information",
];

fn matches_excluded_dir_pattern(seg_lower: &str, raw_pattern: &str) -> bool {
    let pat = raw_pattern.trim().to_ascii_lowercase();
    if pat.is_empty() || pat == "*" {
        return false;
    }
    if let Some((pre, suf)) = pat.split_once('*') {
        if suf.contains('*') {
            return false;
        }
        seg_lower.len() >= pre.len() + suf.len()
            && seg_lower.starts_with(pre)
            && seg_lower.ends_with(suf)
    } else {
        seg_lower == pat
    }
}

#[must_use]
pub(crate) fn excluded_dir_reason_with_policy(
    segment: &str,
    policy: Option<&str>,
) -> Option<String> {
    if segment.is_empty() || segment == "." || segment == ".." {
        return None;
    }
    let lower = segment.to_ascii_lowercase();
    if PROTECTED_SENSITIVE_DIR_NAMES
        .iter()
        .any(|&protected| lower == protected)
    {
        return Some(format!(
            "directory '{segment}' is a protected credential, system, or version-control folder and cannot be used as a model directory"
        ));
    }
    if let Some(raw_policy) = policy {
        if raw_policy
            .split(',')
            .any(|pat| matches_excluded_dir_pattern(&lower, pat))
        {
            return Some(format!(
                "directory '{segment}' is excluded by SWITCHBOARD_EXCLUDED_DIRS policy"
            ));
        }
    }
    None
}

/// Exact case-insensitive check against protected credential, VCS, and OS recycle
/// folders plus optional `SWITCHBOARD_EXCLUDED_DIRS` exact or `prefix*` / `*suffix` rules (`ORD-033`).
#[must_use]
pub(crate) fn excluded_dir_reason(segment: &str) -> Option<String> {
    let policy = std::env::var("SWITCHBOARD_EXCLUDED_DIRS").ok();
    excluded_dir_reason_with_policy(segment, policy.as_deref())
}

/// Returns an actionable exclusion reason if any normal component or `/` / `\` segment
/// of `path` matches [`excluded_dir_reason`].
#[must_use]
pub(crate) fn path_excluded_component_reason(path: &Path) -> Option<String> {
    for comp in path.components() {
        if let Component::Normal(os_seg) = comp {
            if let Some(reason) = excluded_dir_reason(&os_seg.to_string_lossy()) {
                return Some(reason);
            }
        }
    }
    let raw = path.to_string_lossy();
    for seg in raw
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
    {
        if let Some(reason) = excluded_dir_reason(seg) {
            return Some(reason);
        }
    }
    None
}

fn home_is_unix_root_home() -> bool {
    let Some(home) = user_home_dir_opt() else {
        return false;
    };
    if home == Path::new("/root") {
        return true;
    }
    fs::canonicalize(&home).is_ok_and(|c| c == Path::new("/root"))
}

/// Returns `true` if `path` refers to a forbidden OS/system root directory:
/// `/`, `/etc`, `/proc`, `/sys`, `/dev`, `/boot`, `/var`, `/usr`, `/root` (unless `$HOME == /root`),
/// `C:\`, `C:\Windows`, or `C:\Windows\System32` (`C:\Windows\*`).
#[must_use]
pub(crate) fn is_forbidden_system_root(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }

    // Strip Windows extended-length UNC prefix (`\\?\` or `//?/`) if present.
    let unprefixed = trimmed
        .strip_prefix(r"\\?\")
        .or_else(|| trimmed.strip_prefix("//?/"))
        .unwrap_or(trimmed);

    let slash_norm = unprefixed.replace('\\', "/");
    let clean = if slash_norm.len() > 1 {
        slash_norm.trim_end_matches('/')
    } else {
        slash_norm.as_str()
    };
    let lower = clean.to_ascii_lowercase();

    // Windows C:\ root and C:\Windows* subtree.
    if lower == "c:" || lower == "c:/windows" || lower.starts_with("c:/windows/") {
        return true;
    }

    // Unix root & exact top-level system roots.
    if matches!(
        clean,
        "/"
            | "/private"
            | "/var"
            | "/private/var"
            | "/usr"
            | "/usr/bin"
            | "/usr/sbin"
            | "/usr/lib"
            | "/bin"
            | "/sbin"
            | "/lib"
            | "/lib64"
    ) {
        return true;
    }

    // Sensitive system/virtual subtrees rejected both at root and for any descendant.
    for prefix in ["/etc", "/private/etc", "/proc", "/sys", "/dev", "/boot"] {
        if clean == prefix || clean.starts_with(&format!("{prefix}/")) {
            return true;
        }
    }

    (clean == "/root" || clean.starts_with("/root/")) && !home_is_unix_root_home()
}

fn collect_invram_bin_cubin_candidates(bin: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let resolved_bin = fs::canonicalize(bin).unwrap_or_else(|_| bin.to_path_buf());
    if let Some(parent) = resolved_bin.parent() {
        out.push(parent.to_path_buf());
        out.push(parent.join("cubin"));
        out.push(parent.join("..").join("..").join("engine").join("cubin"));
    }
    out
}

impl AgentPathGuards {
    /// Construct canonical guards from `model_dirs`, `engram_dirs`, and optional
    /// `invram_bin` parent/cubin directories (for cubin lookup containment).
    #[must_use]
    pub fn new(
        model_dirs: Vec<PathBuf>,
        engram_dirs: Vec<PathBuf>,
        invram_bin: Option<&Path>,
    ) -> Self {
        let mut engram_roots = engram_dirs;
        engram_roots.extend(model_dirs.iter().cloned());

        let mut cubin_roots = engram_roots.clone();
        if let Some(bin) = invram_bin {
            cubin_roots.extend(collect_invram_bin_cubin_candidates(bin));
        }
        cubin_roots.extend(allowed_runtime_install_dirs());

        Self {
            inner: Arc::new(RwLock::new(AgentPathGuardsInner {
                model_guard: PathGuard::new(model_dirs),
                engram_guard: PathGuard::new(engram_roots),
                cubin_guard: PathGuard::new(cubin_roots),
            })),
        }
    }

    /// Canonicalize and verify `model_path` lies strictly inside allow-listed `model_dirs`.
    pub fn resolve_model(&self, model_path: &Path) -> Result<PathBuf, SwitchboardError> {
        self.inner.read().model_guard.resolve_contained(model_path)
    }

    /// Canonicalize and verify any file-backed [`EngramSelection`] lies strictly
    /// inside allow-listed `engram_dirs` + `model_dirs`.
    pub fn resolve_engram(
        &self,
        selection: &EngramSelection,
    ) -> Result<EngramSelection, SwitchboardError> {
        match selection {
            EngramSelection::None => Ok(EngramSelection::None),
            EngramSelection::File { path, mode } => {
                let canonical = self.inner.read().engram_guard.resolve_contained(path)?;
                if !canonical.is_file() {
                    return Err(SwitchboardError::PathTraversal {
                        path: path.display().to_string(),
                        reason: "engram path must resolve to a regular file".to_string(),
                    });
                }
                Ok(EngramSelection::File {
                    path: canonical,
                    mode: *mode,
                })
            }
        }
    }

    /// Canonicalize and verify an optional `cubin_dir` path.
    pub fn resolve_cubin_dir(
        &self,
        cubin_dir: Option<&str>,
    ) -> Result<Option<PathBuf>, SwitchboardError> {
        match cubin_dir {
            None => Ok(None),
            Some(raw) if raw.trim().is_empty() => Ok(None),
            Some(raw) => {
                let candidate = Path::new(raw);
                let guard_res = self.inner.read().cubin_guard.resolve_contained(candidate);
                let canonical = guard_res.or_else(|_| {
                    PathGuard::new(allowed_runtime_install_dirs()).resolve_contained(candidate)
                })?;
                if !canonical.is_dir() {
                    return Err(SwitchboardError::PathTraversal {
                        path: raw.to_string(),
                        reason: "cubin_dir must resolve to an allow-listed directory".to_string(),
                    });
                }
                Ok(Some(canonical))
            }
        }
    }

    /// Snapshot the canonicalized model root directories.
    #[must_use]
    pub fn model_roots(&self) -> Vec<PathBuf> {
        self.inner.read().model_guard.roots().to_vec()
    }

    /// Snapshot the canonicalized Engram root directories (`engram_dirs + model_dirs`).
    #[must_use]
    pub fn engram_roots(&self) -> Vec<PathBuf> {
        self.inner.read().engram_guard.roots().to_vec()
    }

    /// Snapshot the canonicalized cubin root directories.
    #[must_use]
    pub fn cubin_roots(&self) -> Vec<PathBuf> {
        self.inner.read().cubin_guard.roots().to_vec()
    }

    /// Validate, canonicalize, and live-register a model directory across all sharing
    /// providers (`model_dirs`, `engram_roots`, and `cubin_roots`, deduplicated).
    ///
    /// Rejects empty/control-character paths (`PathTraversal`), system roots (`PathTraversal`),
    /// paths containing restricted components (`PathTraversal`), and non-existent or
    /// non-directory paths (`NotFound`).
    pub fn add_model_dir(&self, raw_dir: &Path) -> Result<PathBuf, SwitchboardError> {
        let display = raw_dir.display().to_string();
        if raw_dir.as_os_str().is_empty()
            || display.chars().any(char::is_control)
            || raw_dir
                .to_str()
                .is_some_and(|s| s.trim().is_empty() || s.chars().any(char::is_control))
            || display.trim().is_empty()
        {
            return Err(SwitchboardError::PathTraversal {
                path: display,
                reason: "model directory path must be non-empty and contain no control characters"
                    .to_string(),
            });
        }

        let expanded = expand_tilde_path(raw_dir);
        if is_forbidden_system_root(raw_dir) || is_forbidden_system_root(&expanded) {
            return Err(SwitchboardError::PathTraversal {
                path: display.clone(),
                reason: format!(
                    "system root '{display}' cannot be added directly; choose a user subfolder such as ~/Models or ~/Shared/Models"
                ),
            });
        }
        if let Some(reason) = path_excluded_component_reason(raw_dir)
            .or_else(|| path_excluded_component_reason(&expanded))
        {
            return Err(SwitchboardError::PathTraversal {
                path: display,
                reason,
            });
        }

        let meta = fs::metadata(&expanded).map_err(|err| match err.kind() {
            std::io::ErrorKind::PermissionDenied => SwitchboardError::PathTraversal {
                path: display.clone(),
                reason: "permission denied accessing model directory".to_string(),
            },
            _ => SwitchboardError::NotFound(format!(
                "model directory `{display}` does not exist"
            )),
        })?;
        if !meta.is_dir() {
            return Err(SwitchboardError::NotFound(format!(
                "model directory `{display}` is not a directory"
            )));
        }

        let canonical = fs::canonicalize(&expanded).map_err(|err| match err.kind() {
            std::io::ErrorKind::PermissionDenied => SwitchboardError::PathTraversal {
                path: display.clone(),
                reason: "permission denied canonicalizing model directory".to_string(),
            },
            _ => SwitchboardError::NotFound(format!(
                "model directory `{display}` is not accessible: {err}"
            )),
        })?;
        if !canonical.is_dir() {
            return Err(SwitchboardError::NotFound(format!(
                "model directory `{display}` is not a directory"
            )));
        }

        if is_forbidden_system_root(&canonical) {
            return Err(SwitchboardError::PathTraversal {
                path: display,
                reason: format!(
                    "system root '{}' cannot be added directly; choose a user subfolder such as ~/Models or ~/Shared/Models",
                    canonical.display()
                ),
            });
        }
        if let Some(reason) = path_excluded_component_reason(&canonical) {
            return Err(SwitchboardError::PathTraversal {
                path: display,
                reason,
            });
        }

        let mut guard = self.inner.write();
        push_root_dedup(&mut guard.model_guard, canonical.clone());
        push_root_dedup(&mut guard.engram_guard, canonical.clone());
        push_root_dedup(&mut guard.cubin_guard, canonical.clone());
        Ok(canonical)
    }

    /// Allow-list an existing safe cubin directory (e.g. discovered `invram-run` parent,
    /// sibling `cubin`, or `../../engine/cubin`).
    pub fn add_cubin_dir(&self, dir: &Path) {
        let raw_str = dir.to_string_lossy();
        if dir.as_os_str().is_empty()
            || raw_str.trim().is_empty()
            || raw_str.chars().any(char::is_control)
        {
            return;
        }
        if is_forbidden_system_root(dir) || path_excluded_component_reason(dir).is_some() {
            return;
        }
        let Ok(canonical) = fs::canonicalize(dir) else {
            return;
        };
        if !canonical.is_dir()
            || is_forbidden_system_root(&canonical)
            || path_excluded_component_reason(&canonical).is_some()
        {
            return;
        }
        let mut guard = self.inner.write();
        push_root_dedup(&mut guard.cubin_guard, canonical);
    }

    /// Register parent, `<bin_dir>/cubin`, and `<bin_dir>/../../engine/cubin` (when existing dirs)
    /// for a discovered or configured `invram-run` binary.
    pub fn register_invram_binary_cubin_dirs(&self, bin_path: &Path) {
        for cand in collect_invram_bin_cubin_candidates(bin_path) {
            if cand.is_dir() {
                self.add_cubin_dir(&cand);
            }
        }
    }
}

const MIN_NATIVE_INVRAM_BIN_BYTES: u64 = 65_536;
const MAX_BIN_DISCOVERY_DEPTH: usize = 3;
const MAX_BIN_DISCOVERY_DIRS_PER_ROOT: usize = 800;
const BIN_ROOT_BUDGET: Duration = Duration::from_millis(150);
const BIN_TOTAL_BUDGET: Duration = Duration::from_millis(600);

fn invram_binary_filename_matches(name: &str) -> bool {
    if cfg!(windows) {
        name.eq_ignore_ascii_case("invram-run.exe") || name.eq_ignore_ascii_case("invram-run")
    } else {
        name == "invram-run"
    }
}

fn has_native_executable_magic(header: &[u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        header.len() >= 4 && header[0..4] == [0x7F, b'E', b'L', b'F']
    }
    #[cfg(target_os = "macos")]
    {
        if header.len() < 4 {
            return false;
        }
        matches!(
            [header[0], header[1], header[2], header[3]],
            [0xFE, 0xED, 0xFA, 0xCE]
                | [0xCE, 0xFA, 0xED, 0xFE]
                | [0xFE, 0xED, 0xFA, 0xCF]
                | [0xCF, 0xFA, 0xED, 0xFE]
                | [0xCA, 0xFE, 0xBA, 0xBE]
                | [0xBE, 0xBA, 0xFE, 0xCA]
                | [0xCA, 0xFE, 0xBA, 0xBF]
                | [0xBF, 0xBA, 0xFE, 0xCA]
        )
    }
    #[cfg(windows)]
    {
        header.len() >= 2 && &header[0..2] == b"MZ"
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        (header.len() >= 4 && header[0..4] == [0x7F, b'E', b'L', b'F'])
            || (header.len() >= 2 && &header[0..2] == b"MZ")
    }
}

fn inspect_native_invram_candidate(candidate: &Path) -> Option<(PathBuf, Option<SystemTime>)> {
    if path_excluded_component_reason(candidate).is_some() {
        return None;
    }
    let meta = fs::metadata(candidate).ok()?;
    if !meta.is_file() || meta.len() < MIN_NATIVE_INVRAM_BIN_BYTES {
        return None;
    }
    let canonical = fs::canonicalize(candidate).ok()?;
    if path_excluded_component_reason(&canonical).is_some() {
        return None;
    }
    let mut file = File::open(&canonical).ok()?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic).ok()?;
    if !has_native_executable_magic(&magic[..n]) {
        return None;
    }
    let mtime = fs::metadata(&canonical)
        .ok()
        .and_then(|m| m.modified().ok())
        .or_else(|| meta.modified().ok());
    Some((canonical, mtime))
}

fn should_skip_bin_walk_subdir(name: &str, parent: &Path) -> bool {
    if name.is_empty() || excluded_dir_reason(name).is_some() {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("venv") {
        return true;
    }
    if matches!(
        lower.as_str(),
        ".git"
            | "target"
            | "node_modules"
            | "blobs"
            | "refs"
            | "proc"
            | "sys"
            | "dev"
            | "appdata"
            | "library"
    ) {
        return true;
    }
    if name.starts_with('.') {
        if name == ".local" || name == ".cache" {
            return false;
        }
        return true;
    }
    // Inside `.cache`, only descend into `invram`.
    parent
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|p| p == ".cache")
        && lower != "invram"
}

struct BinWalkState {
    total_started: Instant,
    root_started: Instant,
    root_visited_count: usize,
    visited_dirs: HashSet<PathBuf>,
    best: Option<(PathBuf, Option<SystemTime>)>,
}

impl BinWalkState {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            total_started: now,
            root_started: now,
            root_visited_count: 0,
            visited_dirs: HashSet::new(),
            best: None,
        }
    }

    fn reset_root_budget(&mut self) {
        self.root_visited_count = 0;
        self.root_started = Instant::now();
    }

    fn total_budget_exhausted(&self) -> bool {
        self.total_started.elapsed() >= BIN_TOTAL_BUDGET
    }

    fn root_budget_exhausted(&self) -> bool {
        self.root_visited_count >= MAX_BIN_DISCOVERY_DIRS_PER_ROOT
            || self.root_started.elapsed() >= BIN_ROOT_BUDGET
            || self.total_budget_exhausted()
    }

    fn consider_file(&mut self, candidate: &Path) {
        let Some((canon, mtime)) = inspect_native_invram_candidate(candidate) else {
            return;
        };
        let replace = match &self.best {
            None => true,
            Some((best_path, best_mtime)) => match (mtime, *best_mtime) {
                (Some(cur), Some(prev)) => cur > prev || (cur == prev && canon < *best_path),
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => canon < *best_path,
            },
        };
        if replace {
            self.best = Some((canon, mtime));
        }
    }

    fn walk_dir(&mut self, dir: &Path, depth: usize, max_depth: usize) {
        if depth > max_depth || self.root_budget_exhausted() {
            return;
        }
        if is_forbidden_system_root(dir) || path_excluded_component_reason(dir).is_some() {
            return;
        }
        let Ok(canon_dir) = fs::canonicalize(dir) else {
            return;
        };
        if is_forbidden_system_root(&canon_dir)
            || path_excluded_component_reason(&canon_dir).is_some()
        {
            return;
        }
        if !self.visited_dirs.insert(canon_dir.clone()) {
            return;
        }
        self.root_visited_count += 1;

        let Ok(entries) = fs::read_dir(&canon_dir) else {
            return;
        };

        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            if self.root_started.elapsed() >= BIN_ROOT_BUDGET || self.total_budget_exhausted() {
                break;
            }
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_file() || ft.is_symlink() {
                if invram_binary_filename_matches(&name_str) {
                    self.consider_file(&path);
                } else if ft.is_symlink()
                    && depth < max_depth
                    && !should_skip_bin_walk_subdir(&name_str, &canon_dir)
                    && path.is_dir()
                {
                    subdirs.push(path);
                }
            } else if ft.is_dir()
                && depth < max_depth
                && !should_skip_bin_walk_subdir(&name_str, &canon_dir)
            {
                subdirs.push(path);
            }
        }

        for sub in subdirs {
            if self.root_budget_exhausted() {
                break;
            }
            self.walk_dir(&sub, depth + 1, max_depth);
        }
    }
}

/// Testable helper discovering the newest valid native `invram-run` binary (`>= 64 KiB` +
/// OS native executable magic header, zero wrapper scripts) across explicit `roots` (`depth <= 3`),
/// giving each root its own isolated per-root walk budget (`ORD-030`).
#[must_use]
pub fn discover_invram_binary_in_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    let mut state = BinWalkState::new();
    for root in roots {
        if state.total_budget_exhausted() {
            break;
        }
        state.reset_root_budget();
        if root.is_file() {
            if let Some(name) = root.file_name().and_then(|n| n.to_str()) {
                if invram_binary_filename_matches(name) {
                    state.consider_file(root);
                }
            }
        } else if root.is_dir() {
            state.walk_dir(root, 0, MAX_BIN_DISCOVERY_DEPTH);
        }
    }
    state.best.map(|(path, _)| path)
}

/// Auto-discover a local native `invram-run` executable across `$PATH`,
/// [`allowed_runtime_install_dirs`], `/usr/local/bin`, `/models` (`depth <= 4`),
/// `/opt` (`depth <= 3`), `$HOME/.local/bin`, `$HOME/bin`, `$HOME/.cache/invram` (`depth <= 4`),
/// and non-hidden `$HOME/*` (`depth <= 3`), resetting per-root walk budgets so large generic
/// home subdirectories never starve dedicated binary/model roots (`ORD-028`, `ORD-030`).
#[must_use]
pub fn discover_local_invram_binary() -> Option<PathBuf> {
    let mut state = BinWalkState::new();
    let bin_names: &[&str] = if cfg!(windows) {
        &["invram-run.exe", "invram-run"]
    } else {
        &["invram-run"]
    };

    // 1. Direct `$PATH` entries (depth 0 probe so huge system dirs like `/usr/bin` stay O(1)).
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for bin_name in bin_names {
                state.consider_file(&dir.join(bin_name));
            }
        }
    }

    // 2. Allowed runtime install dirs (depth <= 1).
    for dir in allowed_runtime_install_dirs() {
        if state.total_budget_exhausted() {
            break;
        }
        if dir.is_dir() {
            state.reset_root_budget();
            state.walk_dir(&dir, 0, 1);
        }
    }

    // 3. Dedicated Unix system/model roots BEFORE generic `$HOME/*` (`ORD-030`).
    #[cfg(unix)]
    {
        let usr_local_bin = Path::new("/usr/local/bin");
        for bin_name in bin_names {
            state.consider_file(&usr_local_bin.join(bin_name));
        }
        if !state.total_budget_exhausted() && usr_local_bin.is_dir() {
            state.reset_root_budget();
            state.walk_dir(usr_local_bin, 0, 1);
        }

        let models_root = Path::new("/models");
        if !state.total_budget_exhausted() && models_root.is_dir() {
            state.reset_root_budget();
            state.walk_dir(models_root, 0, 4);
        }

        let opt_root = Path::new("/opt");
        if !state.total_budget_exhausted() && opt_root.is_dir() {
            state.reset_root_budget();
            state.walk_dir(opt_root, 0, 3);
        }
    }

    // 4. Dedicated user binary/cache/model dirs BEFORE walking generic `$HOME/*` (`ORD-030`).
    if let Some(home) = user_home_dir_opt() {
        for direct_dir in [home.join(".local").join("bin"), home.join("bin")] {
            for bin_name in bin_names {
                state.consider_file(&direct_dir.join(bin_name));
            }
            if !state.total_budget_exhausted() && direct_dir.is_dir() {
                state.reset_root_budget();
                state.walk_dir(&direct_dir, 0, 1);
            }
        }
        for bin_name in bin_names {
            state.consider_file(&home.join(bin_name));
        }

        let cache_invram = home.join(".cache").join("invram");
        if !state.total_budget_exhausted() && cache_invram.is_dir() {
            state.reset_root_budget();
            state.walk_dir(&cache_invram, 0, 4);
        }

        for user_models_dir in [home.join("models"), home.join("Models")] {
            if !state.total_budget_exhausted() && user_models_dir.is_dir() {
                state.reset_root_budget();
                state.walk_dir(&user_models_dir, 0, MAX_BIN_DISCOVERY_DEPTH);
            }
        }

        // 5. Generic non-hidden `$HOME/*` subdirectories, each with an isolated per-root budget.
        if !state.total_budget_exhausted() {
            if let Ok(entries) = fs::read_dir(&home) {
                for entry in entries.flatten() {
                    if state.total_budget_exhausted() {
                        break;
                    }
                    let name = entry.file_name();
                    let name_str = name.to_string_lossy();
                    if name_str.starts_with('.') || should_skip_bin_walk_subdir(&name_str, &home) {
                        continue;
                    }
                    let sub = entry.path();
                    if sub.is_dir() {
                        state.reset_root_budget();
                        state.walk_dir(&sub, 0, MAX_BIN_DISCOVERY_DEPTH);
                    }
                }
            }
        }
    }

    state.best.map(|(path, _)| path)
}

/// Shared OS state directory for Switchboard Node Agent (`SWITCHBOARD_STATE_DIR` override,
/// `~/.local/state/invram-switchboard` on Linux, `~/Library/Application Support/InVRAM-Switchboard`
/// on macOS, `%LOCALAPPDATA%\InVRAM\Switchboard` on Windows).
#[must_use]
pub fn agent_state_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("SWITCHBOARD_STATE_DIR").filter(|v| !v.is_empty())
    {
        return PathBuf::from(override_dir);
    }

    #[cfg(target_os = "macos")]
    {
        user_home_dir_opt()
            .unwrap_or_else(std::env::temp_dir)
            .join("Library")
            .join("Application Support")
            .join("InVRAM-Switchboard")
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                user_home_dir_opt()
                    .unwrap_or_else(std::env::temp_dir)
                    .join("AppData")
                    .join("Local")
            });
        base.join("InVRAM").join("Switchboard")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("invram-switchboard");
        }
        user_home_dir_opt()
            .unwrap_or_else(std::env::temp_dir)
            .join(".local")
            .join("state")
            .join("invram-switchboard")
    }
    #[cfg(not(any(unix, windows)))]
    {
        std::env::temp_dir().join("invram-switchboard")
    }
}

/// Resolve the `invram-run` executable strictly from trusted local sources:
/// 1. `config.invram_bin` (or hot-paired binary verified via [`resolve_allowed_runtime_binary`])
/// 2. `SWITCHBOARD_INVRAM_BIN` environment variable
/// 3. `PATH` lookup (`invram-run` / `invram-run.exe`)
///
/// Arbitrary uncontained HTTP payload paths are never accepted.
pub fn resolve_invram_binary(configured: Option<&Path>) -> Result<PathBuf, SwitchboardError> {
    if let Some(explicit) = configured {
        let canon = fs::canonicalize(explicit).map_err(|err| {
            SwitchboardError::NotFound(format!(
                "configured invram-run binary `{}` is not accessible: {err}",
                explicit.display()
            ))
        })?;
        if canon.is_file() {
            return Ok(canon);
        }
        return Err(SwitchboardError::NotFound(format!(
            "configured invram-run path `{}` is not a regular file",
            explicit.display()
        )));
    }

    if let Some(env_bin) = std::env::var_os("SWITCHBOARD_INVRAM_BIN") {
        let candidate = PathBuf::from(&env_bin);
        if let Ok(canon) = fs::canonicalize(&candidate) {
            if canon.is_file() {
                return Ok(canon);
            }
        }
        return Err(SwitchboardError::NotFound(format!(
            "SWITCHBOARD_INVRAM_BIN `{}` does not point to an accessible file",
            candidate.display()
        )));
    }

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Ok(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
    }

    Err(SwitchboardError::NotFound(format!(
        "`{bin_name}` not found (configure --invram-bin, SWITCHBOARD_INVRAM_BIN, or add it to PATH)"
    )))
}

/// Return the allow-listed directories that may hold a hot-paired `invram-run`
/// runtime binary registered via `POST /agent/runtime` (`ORD-015`).
///
/// Permitted roots:
/// - `SWITCHBOARD_RUNTIME_INSTALL_DIR` environment override (when non-empty)
/// - `~/.local/share/invram-switchboard/bin`
/// - `%LOCALAPPDATA%\invram-switchboard\bin`
/// - `std::env::current_exe().parent()`
#[must_use]
pub fn allowed_runtime_install_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    if let Some(override_dir) =
        std::env::var_os("SWITCHBOARD_RUNTIME_INSTALL_DIR").filter(|v| !v.is_empty())
    {
        dirs.push(PathBuf::from(override_dir));
    }

    if let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        dirs.push(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("invram-switchboard")
                .join("bin"),
        );
    }

    if let Some(local_app_data) =
        std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())
    {
        dirs.push(
            PathBuf::from(local_app_data)
                .join("invram-switchboard")
                .join("bin"),
        );
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }

    dirs
}

/// Canonicalize `raw_path` and verify it is an existing regular file strictly
/// contained inside [`allowed_runtime_install_dirs`], returning
/// `SwitchboardError::PathTraversal` (`403 Forbidden`) on any escape or mismatch.
pub fn resolve_allowed_runtime_binary(raw_path: &Path) -> Result<PathBuf, SwitchboardError> {
    resolve_allowed_runtime_binary_in(raw_path, allowed_runtime_install_dirs())
}

/// Core containment check for [`resolve_allowed_runtime_binary`] against explicit `allowed_dirs`.
pub fn resolve_allowed_runtime_binary_in(
    raw_path: &Path,
    allowed_dirs: Vec<PathBuf>,
) -> Result<PathBuf, SwitchboardError> {
    let display = raw_path.display().to_string();
    let trimmed = raw_path.to_str().map(str::trim);
    if trimmed.is_some_and(|s| s.is_empty() || s.chars().any(char::is_control)) {
        return Err(SwitchboardError::PathTraversal {
            path: display,
            reason: "runtime binary path must be non-empty and contain no control characters"
                .to_string(),
        });
    }

    let guard = PathGuard::new(allowed_dirs);
    let canonical = guard.resolve_contained(raw_path)?;
    if !canonical.is_file() {
        return Err(SwitchboardError::PathTraversal {
            path: display,
            reason: "runtime binary path must resolve to an existing regular file".to_string(),
        });
    }
    let valid_name = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            name.get(.."invram-run".len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("invram-run"))
        });
    if !valid_name {
        return Err(SwitchboardError::PathTraversal {
            path: display,
            reason: "runtime binary filename must start with `invram-run`".to_string(),
        });
    }
    Ok(canonical)
}

/// Returns the default OS-appropriate config path for persisting the agent token.
pub fn default_token_file_path() -> Result<PathBuf, SwitchboardError> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").ok_or_else(|| {
            SwitchboardError::Internal("HOME environment variable is unset".to_string())
        })?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("invram-switchboard")
            .join("agent.token"))
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("APPDATA")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .ok_or_else(|| {
                SwitchboardError::Internal(
                    "APPDATA/USERPROFILE environment variable is unset".to_string(),
                )
            })?;
        Ok(PathBuf::from(base)
            .join("invram-switchboard")
            .join("agent.token"))
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(xdg)
                .join("invram-switchboard")
                .join("agent.token"));
        }
        let home = std::env::var_os("HOME").ok_or_else(|| {
            SwitchboardError::Internal("HOME environment variable is unset".to_string())
        })?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("invram-switchboard")
            .join("agent.token"))
    }
}

fn load_or_create_token_file(path: &Path) -> Result<String, SwitchboardError> {
    if path.exists() {
        let raw = fs::read_to_string(path)?;
        let trimmed = raw.trim().to_string();
        if !trimmed.is_empty() {
            let _ = platform::set_restrictive_token_file_permissions(path);
            return Ok(trimmed);
        }
    }

    let token = generate_bearer_token_hex()?;
    write_token_file_secure(path, &token)?;
    Ok(token)
}

fn write_token_file_secure(path: &Path, token: &str) -> Result<(), SwitchboardError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(token.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        platform::set_restrictive_token_file_permissions(path)?;
    }

    #[cfg(not(unix))]
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.write_all(token.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        platform::set_restrictive_token_file_permissions(path)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;
    use std::net::Ipv4Addr;
    use tempfile::TempDir;

    fn cfg(host: &str, bearer: Option<String>, token_file: Option<PathBuf>) -> AgentServerConfig {
        AgentServerConfig {
            host: host.to_string(),
            port: 8089,
            bearer_token: bearer,
            token_file,
            model_dirs: Vec::new(),
            engram_dirs: Vec::new(),
            invram_bin: None,
        }
    }

    #[test]
    fn non_loopback_auto_generates_64_hex_token_file_with_strict_perms() {
        let dir = TempDir::new().expect("tempdir");
        let token_path = dir.path().join("agent.token");
        let auth = AgentAuth::from_config(&cfg("0.0.0.0", None, Some(token_path.clone())))
            .expect("init auth");

        assert!(auth.auth_required());
        let saved = fs::read_to_string(&token_path)
            .expect("read token")
            .trim()
            .to_string();
        assert_eq!(saved.len(), 64);
        assert!(saved.chars().all(|c| c.is_ascii_hexdigit()));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&token_path)
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Reloading reuses the persisted token.
        let auth2 =
            AgentAuth::from_config(&cfg("0.0.0.0", None, Some(token_path))).expect("reload auth");
        let mut good_headers = HeaderMap::new();
        good_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {saved}")).expect("hdr"),
        );
        assert!(auth2.verify_request(&good_headers, None).is_ok());

        // Missing or wrong token rejected with Unauthorized.
        assert!(matches!(
            auth2.verify_request(&HeaderMap::new(), None),
            Err(SwitchboardError::Unauthorized(_))
        ));
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        assert!(matches!(
            auth2.verify_request(&bad_headers, None),
            Err(SwitchboardError::Unauthorized(_))
        ));
    }

    #[test]
    fn loopback_config_still_rejects_remote_peer_ip_without_token() {
        let auth = AgentAuth::from_config(&cfg("127.0.0.1", None, None)).expect("init auth");
        assert!(!auth.auth_required());

        // Local peer allowed.
        assert!(auth
            .verify_request(&HeaderMap::new(), Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
            .is_ok());

        // Remote peer IP fails closed with 401.
        let remote = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55));
        assert!(matches!(
            auth.verify_request(&HeaderMap::new(), Some(remote)),
            Err(SwitchboardError::Unauthorized(_))
        ));
    }

    #[test]
    fn runtime_binary_containment_accepts_allowed_dir_and_rejects_outside_and_symlinks() {
        let allowed = TempDir::new().expect("allowed dir");
        let outside = TempDir::new().expect("outside dir");

        let good_bin = allowed.path().join("invram-run");
        fs::write(&good_bin, b"binary").expect("write good bin");
        let outside_bin = outside.path().join("invram-run");
        fs::write(&outside_bin, b"evil").expect("write outside bin");

        let allowed_dirs = vec![allowed.path().to_path_buf()];

        // Contained regular file accepted.
        let resolved = resolve_allowed_runtime_binary_in(&good_bin, allowed_dirs.clone())
            .expect("allowed bin");
        assert_eq!(resolved, fs::canonicalize(&good_bin).expect("canon"));

        // Outside file rejected with PathTraversal.
        assert!(matches!(
            resolve_allowed_runtime_binary_in(&outside_bin, allowed_dirs.clone()),
            Err(SwitchboardError::PathTraversal { .. })
        ));

        // Directory itself rejected (must be a regular file).
        assert!(matches!(
            resolve_allowed_runtime_binary_in(allowed.path(), allowed_dirs.clone()),
            Err(SwitchboardError::PathTraversal { .. })
        ));

        // Missing file rejected.
        assert!(matches!(
            resolve_allowed_runtime_binary_in(
                &allowed.path().join("missing"),
                allowed_dirs.clone()
            ),
            Err(SwitchboardError::PathTraversal { .. })
        ));

        // Symlink inside allowed dir escaping outside rejected.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let escape_link = allowed.path().join("escape-bin");
            symlink(&outside_bin, &escape_link).expect("symlink");
            assert!(matches!(
                resolve_allowed_runtime_binary_in(&escape_link, allowed_dirs.clone()),
                Err(SwitchboardError::PathTraversal { .. })
            ));
        }

        // Sibling binaries not starting with `invram-run` rejected with 403 PathTraversal.
        for bad_name in ["switchboard", "bash", "not-invram-run"] {
            let sibling = allowed.path().join(bad_name);
            fs::write(&sibling, b"binary").expect("write sibling");
            let err = resolve_allowed_runtime_binary_in(&sibling, allowed_dirs.clone())
                .expect_err("sibling must be rejected");
            assert!(matches!(err, SwitchboardError::PathTraversal { .. }));
            assert_eq!(err.status_code(), http::StatusCode::FORBIDDEN);
        }
    }

    #[test]
    fn path_guards_cubin_roots_include_allowed_runtime_install_dirs_and_reject_outside() {
        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let expected_exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .and_then(|d| fs::canonicalize(d).ok())
            .expect("canonical current_exe parent");

        assert!(
            guards.cubin_roots().contains(&expected_exe_dir),
            "cubin_roots should include allowed_runtime_install_dirs()"
        );
        let resolved = guards
            .resolve_cubin_dir(expected_exe_dir.to_str())
            .expect("allowed runtime dir should resolve")
            .expect("some cubin dir");
        assert_eq!(resolved, expected_exe_dir);

        let outside = TempDir::new().expect("outside dir");
        let err = guards
            .resolve_cubin_dir(outside.path().to_str())
            .expect_err("outside cubin dir must be rejected");
        assert!(matches!(err, SwitchboardError::PathTraversal { .. }));
    }

    #[test]
    fn shared_live_path_guards_add_model_dir_and_reject_system_and_restricted_roots() {
        let base = tempfile::Builder::new()
            .prefix("sb-guard-")
            .tempdir()
            .expect("tempdir");
        let guards_a = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        let guards_b = guards_a.clone();

        let models_sub = base.path().join("user_packs");
        fs::create_dir_all(&models_sub).expect("create models_sub");
        let model_file = models_sub.join("demo.g8d");
        fs::write(&model_file, b"G8D1").expect("write model");
        let engram_file = models_sub.join("engram_code.bin");
        fs::write(&engram_file, b"ENG").expect("write engram");

        // Before adding, resolution fails on both clones.
        assert!(guards_b.resolve_model(&model_file).is_err());

        // Adding via guards_a is immediately visible through cloned guards_b.
        let added = guards_a
            .add_model_dir(&models_sub)
            .expect("add valid model dir");
        assert_eq!(added, fs::canonicalize(&models_sub).expect("canon"));
        assert!(guards_b.model_roots().contains(&added));
        assert!(guards_b.engram_roots().contains(&added));
        assert!(guards_b.cubin_roots().contains(&added));
        assert_eq!(
            guards_b.resolve_model(&model_file).expect("resolve model"),
            fs::canonicalize(&model_file).expect("canon file")
        );

        // Deduplicated on repeat add.
        let count_before = guards_b.model_roots().len();
        let _ = guards_a.add_model_dir(&models_sub).expect("repeat add");
        assert_eq!(guards_b.model_roots().len(), count_before);

        // Empty / control-char paths -> PathTraversal (403).
        assert!(matches!(
            guards_a.add_model_dir(Path::new("")),
            Err(SwitchboardError::PathTraversal { .. })
        ));
        assert!(matches!(
            guards_a.add_model_dir(Path::new("/tmp/bad\nline")),
            Err(SwitchboardError::PathTraversal { .. })
        ));

        // Ordinary English folder names (`Shared/Models`, `Local/Models`, `Filtered/Models`,
        // `Prepared/Models`, `Credits`) MUST be accepted by default (`ORD-033`).
        for ordinary_rel in [
            "Shared/Models",
            "Local/Models",
            "Filtered/Models",
            "Prepared/Models",
            "Credits",
        ] {
            let ordinary_dir = base.path().join(ordinary_rel);
            fs::create_dir_all(&ordinary_dir).expect("create ordinary dir");
            let added_ord = guards_a
                .add_model_dir(&ordinary_dir)
                .unwrap_or_else(|e| panic!("ordinary dir `{ordinary_rel}` must be accepted: {e}"));
            assert_eq!(added_ord, fs::canonicalize(&ordinary_dir).expect("canon"));
        }

        // System roots -> PathTraversal (403) with actionable message.
        for sys in [
            "/",
            "/etc",
            "/proc",
            "/sys",
            "/dev",
            "/boot",
            "/var",
            "/usr",
            r"C:\",
            r"C:\Windows",
            r"C:\Windows\System32",
        ] {
            match guards_a.add_model_dir(Path::new(sys)) {
                Err(SwitchboardError::PathTraversal { reason, .. }) => {
                    assert!(
                        reason.contains("cannot be added directly")
                            && reason.contains("~/Shared/Models"),
                        "expected actionable system-root message for {sys}, got: {reason}"
                    );
                }
                other => panic!("expected PathTraversal for system root {sys}, got {other:?}"),
            }
        }

        // Exact protected credential, VCS, and OS recycle folders -> PathTraversal (403).
        for protected in [
            ".ssh",
            ".gnupg",
            ".aws",
            ".git",
            "$RECYCLE.BIN",
            "System Volume Information",
        ] {
            let dir_p = base.path().join(protected);
            fs::create_dir_all(&dir_p).expect("create protected dir");
            match guards_a.add_model_dir(&dir_p) {
                Err(SwitchboardError::PathTraversal { reason, .. }) => {
                    assert!(
                        reason.contains("protected credential, system, or version-control folder"),
                        "expected protected folder reason for {protected}, got: {reason}"
                    );
                }
                other => panic!("expected PathTraversal for {protected}, got {other:?}"),
            }
        }

        // Optional `SWITCHBOARD_EXCLUDED_DIRS` policy supports exact & `prefix*` / `*suffix` globs
        // without mid-word substring false positives.
        struct ExcludedDirsEnvGuard(Option<std::ffi::OsString>);
        impl Drop for ExcludedDirsEnvGuard {
            fn drop(&mut self) {
                match &self.0 {
                    Some(prev) => std::env::set_var("SWITCHBOARD_EXCLUDED_DIRS", prev),
                    None => std::env::remove_var("SWITCHBOARD_EXCLUDED_DIRS"),
                }
            }
        }
        {
            let _env_guard = ExcludedDirsEnvGuard(std::env::var_os("SWITCHBOARD_EXCLUDED_DIRS"));
            std::env::set_var(
                "SWITCHBOARD_EXCLUDED_DIRS",
                "corp_vault_exact, priv_hold_*, *_archive_hold",
            );

            for blocked_name in ["corp_vault_exact", "CORP_VAULT_EXACT", "priv_hold_2026", "team_archive_hold"] {
                let blocked_dir = base.path().join(blocked_name);
                fs::create_dir_all(&blocked_dir).expect("create blocked_dir");
                match guards_a.add_model_dir(&blocked_dir) {
                    Err(SwitchboardError::PathTraversal { reason, .. }) => {
                        assert!(
                            reason.contains("SWITCHBOARD_EXCLUDED_DIRS"),
                            "expected SWITCHBOARD_EXCLUDED_DIRS reason for {blocked_name}, got: {reason}"
                        );
                    }
                    other => panic!("expected PathTraversal for {blocked_name}, got {other:?}"),
                }
            }

            // Mid-word substring `my_corp_vault_exact_models` is NOT matched by exact `corp_vault_exact`.
            let non_matching_midword = base.path().join("my_corp_vault_exact_models");
            fs::create_dir_all(&non_matching_midword).expect("create non_matching_midword");
            guards_a
                .add_model_dir(&non_matching_midword)
                .expect("exact policy rule must never block mid-word substrings");
        }

        // Non-existent or regular file -> NotFound (404).
        assert!(matches!(
            guards_a.add_model_dir(&base.path().join("missing_folder")),
            Err(SwitchboardError::NotFound(_))
        ));
        assert!(matches!(
            guards_a.add_model_dir(&model_file),
            Err(SwitchboardError::NotFound(_))
        ));
    }

    #[test]
    fn discover_invram_binary_filters_wrappers_and_picks_newest_native_binary() {
        let base = tempfile::Builder::new()
            .prefix("sb-bindisc-")
            .tempdir()
            .expect("tempdir");

        let bin_name = if cfg!(windows) {
            "invram-run.exe"
        } else {
            "invram-run"
        };

        let native_prefix: &[u8] = if cfg!(target_os = "macos") {
            &[0xCF, 0xFA, 0xED, 0xFE]
        } else if cfg!(windows) {
            b"MZ\x90\x00"
        } else {
            &[0x7F, b'E', b'L', b'F']
        };

        // 1. Large Python wrapper script (>= 65536 bytes, wrong magic) -> MUST be skipped.
        let wrapper_dir = base.path().join("wrapper");
        fs::create_dir_all(&wrapper_dir).expect("wrapper dir");
        let mut wrapper_bytes = b"#!/usr/bin/env python3\n".to_vec();
        wrapper_bytes.resize(70_000, b'#');
        fs::write(wrapper_dir.join(bin_name), &wrapper_bytes).expect("write wrapper");

        // 2. Tiny ELF stub (< 65536 bytes) -> MUST be skipped.
        let tiny_dir = base.path().join("tiny");
        fs::create_dir_all(&tiny_dir).expect("tiny dir");
        let mut tiny_bytes = native_prefix.to_vec();
        tiny_bytes.resize(4096, 0);
        fs::write(tiny_dir.join(bin_name), &tiny_bytes).expect("write tiny");

        // 3. Valid native binary inside `*venv*` -> MUST be skipped.
        let venv_dir = base.path().join("my_venv").join("bin");
        fs::create_dir_all(&venv_dir).expect("venv dir");
        let mut valid_bytes = native_prefix.to_vec();
        valid_bytes.resize(70_000, 0);
        fs::write(venv_dir.join(bin_name), &valid_bytes).expect("write venv bin");

        assert_eq!(
            discover_invram_binary_in_roots(&[base.path().to_path_buf()]),
            None
        );

        // 4. Older valid native binary vs newer valid native binary + cubin sibling registration.
        let older_dir = base.path().join("rel_v1").join("bin");
        let newer_dir = base.path().join("rel_v2").join("build").join("bin");
        let engine_cubin = base.path().join("rel_v2").join("engine").join("cubin");
        fs::create_dir_all(&older_dir).expect("older dir");
        fs::create_dir_all(&newer_dir).expect("newer dir");
        fs::create_dir_all(&engine_cubin).expect("engine cubin");

        let older_bin = older_dir.join(bin_name);
        fs::write(&older_bin, &valid_bytes).expect("write older");
        std::thread::sleep(Duration::from_millis(25));
        let newer_bin = newer_dir.join(bin_name);
        fs::write(&newer_bin, &valid_bytes).expect("write newer");

        let found = discover_invram_binary_in_roots(&[base.path().to_path_buf()])
            .expect("should discover native binary");
        assert_eq!(found, fs::canonicalize(&newer_bin).expect("canon newer"));

        let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
        guards.register_invram_binary_cubin_dirs(&found);
        let canon_engine_cubin = fs::canonicalize(&engine_cubin).expect("canon cubin");
        assert!(guards.cubin_roots().contains(&canon_engine_cubin));
    }

    #[test]
    fn discover_invram_binary_per_root_budget_prevents_850_subdirs_from_starving_models_root() {
        let base = tempfile::Builder::new()
            .prefix("sb-rootbudget-")
            .tempdir()
            .expect("tempdir");

        let bin_name = if cfg!(windows) {
            "invram-run.exe"
        } else {
            "invram-run"
        };

        let native_prefix: &[u8] = if cfg!(target_os = "macos") {
            &[0xCF, 0xFA, 0xED, 0xFE]
        } else if cfg!(windows) {
            b"MZ\x90\x00"
        } else {
            &[0x7F, b'E', b'L', b'F']
        };

        let dir_with_850_empty_subdirs = base.path().join("huge_home_root");
        fs::create_dir_all(&dir_with_850_empty_subdirs).expect("create huge root");
        for i in 0..850 {
            fs::create_dir(dir_with_850_empty_subdirs.join(format!("empty_sub_{i:03}")))
                .expect("create empty subdir");
        }

        let models_dir_with_invram_run = base.path().join("models");
        let nested_bin_dir = models_dir_with_invram_run.join("runtime").join("bin");
        fs::create_dir_all(&nested_bin_dir).expect("create models runtime bin dir");
        let mut valid_bytes = native_prefix.to_vec();
        valid_bytes.resize(70_000, 0);
        let target_bin = nested_bin_dir.join(bin_name);
        fs::write(&target_bin, &valid_bytes).expect("write invram-run");

        let discovered = discover_invram_binary_in_roots(&[
            dir_with_850_empty_subdirs,
            models_dir_with_invram_run,
        ])
        .expect("per-root budget must allow second root (models) to discover invram-run");
        assert_eq!(
            discovered,
            fs::canonicalize(&target_bin).expect("canonical target_bin")
        );
    }
}
