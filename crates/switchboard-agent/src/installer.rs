//! Verified release selection, download and archive handling shared by the
//! gateway updater and node-local engine installer.
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use switchboard_core::{security::constant_time_eq, ApiErrorResponse, SwitchboardError};
use tokio::process::Command;
use uuid::Uuid;

fn json_error_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (status, Json(ApiErrorResponse::new(code, code, message))).into_response()
}

/// Default GitHub Releases API endpoint for paired `invram-run` native runtime
/// binaries (queried only after an explicit setup or update request).
pub const DEFAULT_RUNTIME_UPDATE_URL: &str =
    "https://api.github.com/repos/invram-labs/invram-run/releases/latest";

/// Supported verified release archive formats for bundled installs (`ORD-022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    TarGz,
    Zip,
}

/// Detect whether a release asset filename is a supported archive bundle
/// (`.tar.gz`, `.tgz`, or `.zip`).
#[must_use]
pub fn detect_archive_kind(asset_name: &str) -> Option<ArchiveKind> {
    let lower = asset_name.trim().to_ascii_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        Some(ArchiveKind::TarGz)
    } else if lower.ends_with(".zip") {
        Some(ArchiveKind::Zip)
    } else {
        None
    }
}

/// Single verifiable download candidate surfaced inside the install preview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCandidate {
    /// `"switchboard"` or `"invram_run"`.
    pub target: String,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    pub update_available: bool,
    pub release_url: String,
    pub asset_name: String,
    pub download_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    pub install_path: String,
    pub command_preview: Vec<String>,
    pub can_apply: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Resolve the runtime binary install directory (`SWITCHBOARD_RUNTIME_INSTALL_DIR`
/// override, or `~/.local/share/invram-switchboard/bin` on Unix /
/// `%LOCALAPPDATA%\invram-switchboard\bin` on Windows).
#[must_use]
pub fn resolve_runtime_install_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("SWITCHBOARD_RUNTIME_INSTALL_DIR") {
        let p = PathBuf::from(override_dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }

    #[cfg(unix)]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("invram-switchboard")
                .join("bin");
        }
        std::env::temp_dir().join("invram-switchboard").join("bin")
    }

    #[cfg(windows)]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(local_app_data)
                .join("invram-switchboard")
                .join("bin");
        }
        std::env::temp_dir().join("invram-switchboard").join("bin")
    }

    #[cfg(not(any(unix, windows)))]
    {
        std::env::temp_dir().join("invram-switchboard").join("bin")
    }
}

/// Return canonical platform target string for release asset matching.
#[must_use]
pub fn current_platform_target() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "linux-x86_64",
        ("linux", "aarch64") => "linux-aarch64",
        ("windows", "x86_64") => "windows-x86_64",
        ("macos", "aarch64") => "macos-aarch64",
        ("macos", "x86_64") => "macos-x86_64",
        _ => std::env::consts::OS,
    }
}

/// Validate strict 64-character ASCII hex SHA-256 string.
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Validate strict single-segment `[A-Za-z0-9._-]+` filename with no `..`, `/`,
/// `\`, or leading `.`/`-`.
#[must_use]
pub fn is_valid_asset_name(name: &str) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.starts_with('.')
        || name.starts_with('-')
    {
        return false;
    }
    if name.contains('/') || name.contains('\\') {
        return false;
    }
    name.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Enforce the strict official InVRAM GitHub Release URL allow-list using
/// structured `reqwest::Url::parse` validation (rejecting dot-segment/encoded
/// traversal, userinfo `@`, fragments, non-default HTTPS ports, and backslashes;
/// loopback HTTP is permitted ONLY when `SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST=1`).
#[must_use]
pub fn is_allowed_download_url(url: &str) -> bool {
    if url.is_empty() || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }

    // Reject dot-segments, backslashes, and percent-encoded path/separator tricks
    // before curl or URL normalization can collapse them out of `/invram-labs/`.
    let lower = url.to_ascii_lowercase();
    if url.contains("..")
        || url.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
    {
        return false;
    }

    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };

    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
        || parsed.path().len() <= 1
    {
        return false;
    }

    if parsed.scheme() == "https" && parsed.port().is_none() {
        let host = parsed.host_str();
        if host == Some("github.com") && parsed.path().starts_with("/invram-labs/") {
            return true;
        }
        if host == Some("objects.githubusercontent.com") {
            return true;
        }
        return false;
    }

    let loopback_allowed = std::env::var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST")
        .ok()
        .as_deref()
        == Some("1");
    loopback_allowed
        && parsed.scheme() == "http"
        && parsed.port().is_some()
        && matches!(parsed.host_str(), Some("127.0.0.1" | "[::1]"))
}

fn create_private_0700_file(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .open(path)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        Ok(())
    }
}

fn atomic_install_file(tmp_path: &Path, final_path: &Path) -> std::io::Result<()> {
    match std::fs::rename(tmp_path, final_path) {
        Ok(()) => Ok(()),
        Err(err) => {
            #[cfg(windows)]
            {
                if final_path.exists() {
                    if std::fs::remove_file(final_path).is_err() {
                        let mut old_name = final_path.as_os_str().to_os_string();
                        old_name.push(".old");
                        let old_path = PathBuf::from(old_name);
                        let _ = std::fs::remove_file(&old_path);
                        let _ = std::fs::rename(final_path, &old_path);
                    }
                    if std::fs::rename(tmp_path, final_path).is_ok() {
                        return Ok(());
                    }
                }
            }
            Err(err)
        }
    }
}

/// Bounded archive command timeout for pre-inspection and extraction (`ORD-022`).
const ARCHIVE_TOOL_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum directory nesting depth inspected when searching extracted archives.
const MAX_EXTRACT_WALK_DEPTH: usize = 4;

/// Maximum directory nesting depth allowed when cleaning up private staging dirs.
const MAX_SAFE_REMOVE_DEPTH: usize = 16;

fn create_private_0700_dir(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Pure-Rust bounded recursive directory removal (zero shell calls, never follows
/// symlinks, and refuses to operate outside `allowed_parent`).
pub fn remove_dir_all_safe(target: &Path, allowed_parent: &Path) -> std::io::Result<()> {
    if target == allowed_parent || !target.starts_with(allowed_parent) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to delete directory outside runtime install root",
        ));
    }
    remove_dir_recursive_bounded(target, 0)
}

fn remove_dir_recursive_bounded(path: &Path, depth: usize) -> std::io::Result<()> {
    if depth > MAX_SAFE_REMOVE_DEPTH {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "directory nesting exceeded safe removal depth",
        ));
    }
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return std::fs::remove_file(path);
    }
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        remove_dir_recursive_bounded(&entry.path(), depth + 1)?;
    }
    std::fs::remove_dir(path)
}

pub fn bundle_layout(extracted: &Path, relative_binary: &Path) -> (PathBuf, PathBuf) {
    let mut root = extracted.to_path_buf();
    let mut relative = relative_binary;
    while let Some((component, rest)) = relative.iter().next().and_then(|first| {
        let tail = relative.strip_prefix(first).ok()?;
        (!tail.as_os_str().is_empty()).then_some((first, tail))
    }) {
        let Ok(mut entries) = std::fs::read_dir(&root) else {
            break;
        };
        let Some(Ok(entry)) = entries.next() else {
            break;
        };
        if entries.next().is_some()
            || entry.file_name() != component
            || !entry.file_type().is_ok_and(|kind| kind.is_dir())
        {
            break;
        }
        root = entry.path();
        relative = rest;
    }
    (root, relative.to_path_buf())
}

fn atomic_install_bundle_dir(
    extract_dir: &Path,
    bundle_dir: &Path,
    install_dir: &Path,
) -> std::io::Result<()> {
    if bundle_dir.exists() {
        remove_dir_all_safe(bundle_dir, install_dir)?;
    }
    std::fs::rename(extract_dir, bundle_dir)
}

/// Validate a single archive entry path against Zip-Slip, absolute paths,
/// Windows drive letters, and control characters (`ORD-022`).
pub fn validate_archive_entry_path(raw_path: &str) -> Result<(), String> {
    if raw_path.is_empty() {
        return Err("archive contains an empty entry path".to_string());
    }
    if raw_path.chars().any(char::is_control) {
        return Err(format!(
            "archive entry `{raw_path}` contains control characters"
        ));
    }
    if raw_path.starts_with('/') || raw_path.starts_with('\\') {
        return Err(format!("archive entry `{raw_path}` uses an absolute path"));
    }
    let bytes = raw_path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "archive entry `{raw_path}` contains a Windows drive letter"
        ));
    }
    for segment in raw_path.split(['/', '\\']) {
        if segment == ".." {
            return Err(format!(
                "archive entry `{raw_path}` contains parent traversal `..`"
            ));
        }
        let sb = segment.as_bytes();
        if sb.len() >= 2 && sb[0].is_ascii_alphabetic() && sb[1] == b':' {
            return Err(format!(
                "archive entry `{raw_path}` contains a drive-prefixed segment"
            ));
        }
    }
    Ok(())
}

fn split_whitespace_spans(line: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in line.char_indices() {
        if ch.is_ascii_whitespace() {
            if let Some(s) = start.take() {
                out.push((s, idx, &line[s..idx]));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push((s, line.len(), &line[s..]));
    }
    out
}

fn is_forbidden_mode_char(mode_char: char) -> bool {
    matches!(mode_char, 'l' | 'h' | 'p' | 'c' | 'b' | 's')
}

/// Parse and strictly validate `tar -ztvf` / `tar -tvf` listing output
/// (supports both GNU tar and BSD/macOS/Windows `tar.exe` columns).
pub fn parse_tar_tvf_output(stdout: &str) -> Result<usize, String> {
    let mut count = 0usize;
    for raw_line in stdout.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let Some(mode_char) = line.chars().next() else {
            continue;
        };
        if is_forbidden_mode_char(mode_char) {
            return Err(format!(
                "archive entry with forbidden file type `{mode_char}` rejected: `{line}`"
            ));
        }
        if !matches!(mode_char, '-' | 'd') {
            return Err(format!(
                "archive entry with unsupported tar mode `{mode_char}` rejected: `{line}`"
            ));
        }

        let spans = split_whitespace_spans(line);
        // GNU tar:  mode owner/group size YYYY-MM-DD HH:MM path... (6+ tokens)
        // BSD tar:  mode links owner group size Mon DD HH:MM|YYYY path... (9+ tokens)
        let path = if spans.len() >= 6
            && spans[3].2.len() == 10
            && spans[3].2.as_bytes()[4] == b'-'
            && spans[3].2.as_bytes()[7] == b'-'
            && spans[4].2.contains(':')
        {
            &line[spans[5].0..]
        } else if spans.len() >= 9
            && spans[5].2.len() == 3
            && spans[5].2.chars().all(|c| c.is_ascii_alphabetic())
            && spans[6].2.chars().all(|c| c.is_ascii_digit())
        {
            &line[spans[8].0..]
        } else if spans.len() >= 6 && spans[4].2.contains(':') {
            &line[spans[5].0..]
        } else if spans.len() >= 9 {
            &line[spans[8].0..]
        } else {
            return Err(format!("unrecognized tar listing line `{line}`"));
        };

        validate_archive_entry_path(path)?;
        count += 1;
    }

    if count == 0 {
        return Err("archive contains no entries".to_string());
    }
    Ok(count)
}

/// Parse and strictly validate `unzip -Z -l` (ZipInfo long) listing output.
pub fn parse_unzip_zl_output(stdout: &str) -> Result<usize, String> {
    let mut count = 0usize;
    for raw_line in stdout.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("Archive:")
            || trimmed.starts_with("Zip file size:")
            || trimmed.eq_ignore_ascii_case("Empty zipfile.")
        {
            continue;
        }

        // Skip totals footer line emitted by `unzip -Z -l` (e.g. `3 files, 120 bytes...`).
        let spans = split_whitespace_spans(line);
        if spans.len() >= 2
            && spans[0].2.chars().all(|c| c.is_ascii_digit())
            && matches!(spans[1].2, "file," | "files,")
        {
            continue;
        }

        let Some(mode_char) = spans.first().and_then(|s| s.2.chars().next()) else {
            return Err(format!("unrecognized unzip listing line `{line}`"));
        };
        if is_forbidden_mode_char(mode_char) {
            return Err(format!(
                "zip archive entry with forbidden file type `{mode_char}` rejected: `{line}`"
            ));
        }
        if !matches!(mode_char, '-' | 'd') {
            return Err(format!(
                "zip archive entry with unsupported mode `{mode_char}` rejected: `{line}`"
            ));
        }
        // `unzip -Z -l` long format has 9 metadata tokens before the filename:
        // perms ver os uncomp_size type comp_size method date time filename...
        if spans.len() < 10 {
            return Err(format!("unrecognized unzip -Z -l entry line `{line}`"));
        }
        let path = &line[spans[9].0..];
        validate_archive_entry_path(path)?;
        count += 1;
    }

    if count == 0 {
        return Err("zip archive contains no entries".to_string());
    }
    Ok(count)
}

pub fn parse_powershell_zip_listing(stdout: &str) -> Result<usize, String> {
    let mut count = 0usize;
    for raw_line in stdout.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((kind_str, path)) = line.split_once('\t') else {
            return Err(format!("unrecognized PowerShell zip listing line `{line}`"));
        };
        let Some(mode_char) = kind_str.chars().next() else {
            return Err("missing entry kind in PowerShell zip listing".to_string());
        };
        if is_forbidden_mode_char(mode_char) || !matches!(mode_char, '-' | 'd') {
            return Err(format!(
                "zip archive entry `{path}` has forbidden type `{mode_char}`"
            ));
        }
        validate_archive_entry_path(path)?;
        count += 1;
    }
    if count == 0 {
        return Err("zip archive contains no entries".to_string());
    }
    Ok(count)
}

async fn run_archive_tool(mut cmd: Command, label: &str) -> Result<String, String> {
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = tokio::time::timeout(ARCHIVE_TOOL_TIMEOUT, cmd.output())
        .await
        .map_err(|_| {
            format!(
                "{label} timed out after {}s",
                ARCHIVE_TOOL_TIMEOUT.as_secs()
            )
        })?
        .map_err(|err| format!("failed invoking `{label}`: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("{label} exited with status {}", output.status)
        } else {
            stderr
        });
    }

    String::from_utf8(output.stdout)
        .map_err(|err| format!("non-UTF-8 output from `{label}`: {err}"))
}

async fn inspect_archive_entries(archive_path: &Path, kind: ArchiveKind) -> Result<usize, String> {
    match kind {
        ArchiveKind::TarGz => {
            #[cfg(windows)]
            let tar_bin = "tar.exe";
            #[cfg(not(windows))]
            let tar_bin = "tar";

            let mut cmd = Command::new(tar_bin);
            cmd.arg("-ztvf").arg(archive_path);
            let stdout = run_archive_tool(cmd, "tar -ztvf").await?;
            parse_tar_tvf_output(&stdout)
        }
        ArchiveKind::Zip => {
            #[cfg(windows)]
            {
                let mut tar_cmd = Command::new("tar.exe");
                tar_cmd.arg("-tvf").arg(archive_path);
                if let Ok(stdout) = run_archive_tool(tar_cmd, "tar.exe -tvf").await {
                    return parse_tar_tvf_output(&stdout);
                }

                // Fallback on Windows when tar.exe is unavailable or rejects a zip:
                // env-var-parameterized PowerShell ZipFile pre-inspection (zero interpolation).
                let mut ps_cmd = Command::new("powershell.exe");
                ps_cmd
                    .args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                         $z = [System.IO.Compression.ZipFile]::OpenRead($env:SB_ARCHIVE_PATH); \
                         try { foreach ($e in $z.Entries) { \
                           $m = ($e.ExternalAttributes -shr 16) -band 0xF000; \
                           $k = if ($m -eq 0xA000) { 'l' } elseif ($e.FullName.EndsWith('/') -or $e.FullName.EndsWith('\\')) { 'd' } else { '-' }; \
                           Write-Output ($k + \"`t\" + $e.FullName) \
                         } } finally { $z.Dispose() }",
                    ])
                    .env("SB_ARCHIVE_PATH", archive_path);
                let stdout = run_archive_tool(ps_cmd, "powershell ZipFile inspect").await?;
                parse_powershell_zip_listing(&stdout)
            }
            #[cfg(not(windows))]
            {
                let mut unzip_cmd = Command::new("unzip");
                unzip_cmd.args(["-Z", "-l"]).arg(archive_path);
                match run_archive_tool(unzip_cmd, "unzip -Z -l").await {
                    Ok(stdout) => parse_unzip_zl_output(&stdout),
                    Err(unzip_err) => {
                        let mut tar_cmd = Command::new("tar");
                        tar_cmd.arg("-tvf").arg(archive_path);
                        match run_archive_tool(tar_cmd, "tar -tvf").await {
                            Ok(stdout) => parse_tar_tvf_output(&stdout),
                            Err(tar_err) => Err(format!(
                                "zip pre-inspection failed (`unzip -Z -l`: {unzip_err}; `tar -tvf`: {tar_err})"
                            )),
                        }
                    }
                }
            }
        }
    }
}

async fn extract_archive_to_dir(
    archive_path: &Path,
    extract_dir: &Path,
    kind: ArchiveKind,
) -> Result<(), String> {
    match kind {
        ArchiveKind::TarGz => {
            #[cfg(windows)]
            let tar_bin = "tar.exe";
            #[cfg(not(windows))]
            let tar_bin = "tar";

            let mut cmd = Command::new(tar_bin);
            cmd.arg("-zxf").arg(archive_path).arg("-C").arg(extract_dir);
            let _ = run_archive_tool(cmd, "tar -zxf").await?;
            Ok(())
        }
        ArchiveKind::Zip => {
            #[cfg(windows)]
            {
                let mut tar_cmd = Command::new("tar.exe");
                tar_cmd
                    .arg("-xf")
                    .arg(archive_path)
                    .arg("-C")
                    .arg(extract_dir);
                if run_archive_tool(tar_cmd, "tar.exe -xf").await.is_ok() {
                    return Ok(());
                }

                let mut ps_cmd = Command::new("powershell.exe");
                ps_cmd
                    .args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                         [System.IO.Compression.ZipFile]::ExtractToDirectory($env:SB_ARCHIVE_PATH, $env:SB_EXTRACT_DIR)",
                    ])
                    .env("SB_ARCHIVE_PATH", archive_path)
                    .env("SB_EXTRACT_DIR", extract_dir);
                let _ = run_archive_tool(ps_cmd, "powershell ZipFile extract").await?;
                Ok(())
            }
            #[cfg(not(windows))]
            {
                let mut unzip_cmd = Command::new("unzip");
                unzip_cmd
                    .arg("-q")
                    .arg(archive_path)
                    .arg("-d")
                    .arg(extract_dir);
                match run_archive_tool(unzip_cmd, "unzip -q").await {
                    Ok(_) => Ok(()),
                    Err(unzip_err) => {
                        let mut tar_cmd = Command::new("tar");
                        tar_cmd
                            .arg("-xf")
                            .arg(archive_path)
                            .arg("-C")
                            .arg(extract_dir);
                        run_archive_tool(tar_cmd, "tar -xf")
                            .await
                            .map(|_| ())
                            .map_err(|tar_err| {
                                format!(
                                    "zip extraction failed (`unzip -q`: {unzip_err}; `tar -xf`: {tar_err})"
                                )
                            })
                    }
                }
            }
        }
    }
}

pub fn target_executable_candidates(target: &str) -> &'static [&'static str] {
    match target {
        "invram_run" => &["invram-run", "invram-run.exe"],
        _ => &["switchboard", "switchboard.exe"],
    }
}

/// Walk the extracted archive tree (`<= 4` depth), verifying zero symlinks and
/// strict containment inside `extract_dir`, `chmod 0755` executable(s) and `*.so`
/// libraries on Unix, and returning the relative path of the target executable.
fn locate_and_prepare_extracted_bundle(
    extract_dir: &Path,
    target: &str,
) -> Result<PathBuf, String> {
    let canonical_root = std::fs::canonicalize(extract_dir)
        .map_err(|err| format!("failed canonicalizing extract directory: {err}"))?;
    let expected_names = target_executable_candidates(target);
    let mut found_rel: Option<PathBuf> = None;

    walk_extracted_tree(
        extract_dir,
        &canonical_root,
        0,
        expected_names,
        &mut found_rel,
    )?;

    found_rel.ok_or_else(|| {
        format!(
            "target executable ({}) not found inside extracted archive (depth <= {MAX_EXTRACT_WALK_DEPTH})",
            expected_names.join(" / ")
        )
    })
}

fn walk_extracted_tree(
    dir: &Path,
    canonical_root: &Path,
    depth: usize,
    expected_names: &[&str],
    found_rel: &mut Option<PathBuf>,
) -> Result<(), String> {
    if depth > MAX_EXTRACT_WALK_DEPTH {
        return Ok(());
    }

    let entries = std::fs::read_dir(dir).map_err(|err| {
        format!(
            "failed reading extracted directory `{}`: {err}",
            dir.display()
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("failed reading extracted entry: {err}"))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path).map_err(|err| {
            format!(
                "failed inspecting extracted path `{}`: {err}",
                path.display()
            )
        })?;

        if meta.file_type().is_symlink() {
            return Err(format!(
                "symlink detected after extraction at `{}`",
                path.display()
            ));
        }

        let canonical_entry = std::fs::canonicalize(&path).map_err(|err| {
            format!(
                "failed canonicalizing extracted path `{}`: {err}",
                path.display()
            )
        })?;
        if !canonical_entry.starts_with(canonical_root) {
            return Err(format!(
                "extracted path `{}` escapes staging directory",
                path.display()
            ));
        }

        if meta.is_dir() {
            walk_extracted_tree(&path, canonical_root, depth + 1, expected_names, found_rel)?;
        } else if meta.is_file() {
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let is_target_exec = expected_names
                .iter()
                .any(|cand| file_name.eq_ignore_ascii_case(cand));
            let is_shared_lib = file_name.ends_with(".so") || file_name.contains(".so.");

            #[cfg(unix)]
            if is_target_exec || is_shared_lib {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).map_err(
                    |err| {
                        format!(
                            "failed setting 0755 permissions on `{}`: {err}",
                            path.display()
                        )
                    },
                )?;
            }

            #[cfg(not(unix))]
            let _ = is_shared_lib;

            if is_target_exec && found_rel.is_none() {
                if let Ok(rel) = canonical_entry.strip_prefix(canonical_root) {
                    *found_rel = Some(rel.to_path_buf());
                }
            }
        }
    }

    Ok(())
}

async fn download_file_via_curl(url: &str, dest_path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let curl_bin = "curl.exe";
    #[cfg(not(windows))]
    let curl_bin = "curl";

    let mut cmd = Command::new(curl_bin);
    cmd.arg("--disable").stdin(Stdio::null()).kill_on_drop(true);
    if url.starts_with("https://") {
        cmd.args(["--proto", "=https", "--proto-redir", "=https", "--tlsv1.2"]);
    } else {
        cmd.args(["--proto", "=http,https", "--proto-redir", "=http,https"]);
    }
    cmd.args([
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        "120",
        "--output",
    ]);
    cmd.arg(dest_path);
    cmd.args(["--", url]);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd
        .output()
        .await
        .map_err(|err| format!("failed invoking `{curl_bin}`: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("{curl_bin} exited with status {}", output.status)
        } else {
            stderr
        });
    }

    Ok(())
}

/// Compute lowercase hex SHA-256 of any local file using streaming 64 KiB reads.
pub fn compute_file_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub async fn fetch_release_json_via_curl(url: &str) -> Result<String, String> {
    fetch_release_text(url, false).await
}

pub(super) async fn fetch_license_via_curl(url: &str) -> Result<String, String> {
    fetch_release_text(url, true).await
}

async fn fetch_release_text(url: &str, license: bool) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://"))
        || url.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("invalid update URL scheme or characters".to_string());
    }

    #[cfg(windows)]
    let curl_bin = "curl.exe";
    #[cfg(not(windows))]
    let curl_bin = "curl";

    let mut cmd = Command::new(curl_bin);
    cmd.arg("--disable").stdin(Stdio::null()).kill_on_drop(true);
    if license {
        let protocols = if url.starts_with("https://") {
            "=https"
        } else {
            "=http,https"
        };
        cmd.args([
            "--location",
            "--proto",
            protocols,
            "--proto-redir",
            protocols,
        ]);
    }
    cmd.args([
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        "12",
        "--max-filesize",
        if license { "131072" } else { "10485760" },
        "-H",
        "User-Agent: invram-switchboard",
        "-H",
        if license {
            "Accept: application/octet-stream"
        } else {
            "Accept: application/vnd.github+json"
        },
        "--",
        url,
    ]);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd
        .output()
        .await
        .map_err(|err| format!("failed invoking `{curl_bin}`: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("{curl_bin} exited with status {}", output.status)
        } else {
            stderr
        });
    }

    String::from_utf8(output.stdout).map_err(|err| format!("non-UTF-8 release response: {err}"))
}

#[derive(Debug, Clone)]
pub struct ParsedReleaseAsset {
    pub name: String,
    pub download_url: Option<String>,
    pub sha256: Option<String>,
}

#[derive(Debug, Default)]
pub struct ParsedRelease {
    pub latest_version: Option<String>,
    pub release_url: Option<String>,
    pub sha256_sums: BTreeMap<String, String>,
    pub assets: Vec<ParsedReleaseAsset>,
}

pub fn parse_release_payload(raw_json: &str) -> Result<ParsedRelease, String> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| e.to_string())?;
    let latest_version = val
        .get("tag_name")
        .or_else(|| val.get("latest_version"))
        .and_then(Value::as_str)
        .and_then(|raw| {
            let tag = raw.trim();
            let version = version_token(tag)?;
            (tag == version || tag.strip_prefix('v') == Some(version)).then(|| version.to_string())
        });

    let release_url = val
        .get("html_url")
        .or_else(|| val.get("release_url"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"));

    let mut sha256_sums = BTreeMap::new();
    let mut assets = Vec::new();

    if let Some(map) = val.get("sha256_sums").and_then(Value::as_object) {
        for (k, v) in map {
            if let Some(hex_str) = v.as_str() {
                let clean = hex_str.strip_prefix("sha256:").unwrap_or(hex_str).trim();
                if is_valid_sha256_hex(clean) {
                    sha256_sums.insert(k.clone(), clean.to_ascii_lowercase());
                } else {
                    sha256_sums.insert(k.clone(), hex_str.to_string());
                }
            }
        }
    }

    if let Some(raw_assets) = val.get("assets").and_then(Value::as_array) {
        for asset in raw_assets {
            let Some(name) = asset.get("name").and_then(Value::as_str) else {
                continue;
            };
            let download_url = asset
                .get("browser_download_url")
                .or_else(|| asset.get("download_url"))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let sha256 = asset
                .get("digest")
                .or_else(|| asset.get("sha256"))
                .and_then(Value::as_str)
                .and_then(|d| {
                    let clean = d.strip_prefix("sha256:").unwrap_or(d).trim();
                    is_valid_sha256_hex(clean).then(|| clean.to_ascii_lowercase())
                });
            if let Some(ref digest) = sha256 {
                sha256_sums.insert(name.to_string(), digest.clone());
            }
            assets.push(ParsedReleaseAsset {
                name: name.to_string(),
                download_url,
                sha256,
            });
        }
    }

    if let Some(body) = val.get("body").and_then(Value::as_str) {
        for line in body.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(hash), Some(name)) = (parts.next(), parts.next()) {
                if is_valid_sha256_hex(hash) {
                    sha256_sums
                        .entry(name.trim_start_matches('*').to_string())
                        .or_insert_with(|| hash.to_ascii_lowercase());
                }
            }
        }
    }

    Ok(ParsedRelease {
        latest_version,
        release_url,
        sha256_sums,
        assets,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_update_candidate(
    target: &str,
    display_name: &str,
    current_version: Option<String>,
    release: Option<&ParsedRelease>,
    fallback_release_url: &str,
    platform_target: &str,
    install_dir: &Path,
    force_available_when_missing: bool,
) -> UpdateCandidate {
    let current_version =
        current_version.map(|text| version_token(&text).map(str::to_owned).unwrap_or(text));
    let release_url = release
        .and_then(|r| r.release_url.clone())
        .unwrap_or_else(|| fallback_release_url.to_string());
    let latest_version = release.and_then(|r| r.latest_version.clone());

    let matched_asset =
        release.and_then(|r| pick_platform_asset(&r.assets, target, platform_target));
    let asset_name = matched_asset.map(|a| a.name.clone()).unwrap_or_default();
    let download_url = matched_asset
        .and_then(|a| a.download_url.clone())
        .unwrap_or_default();
    let expected_sha256 = matched_asset.and_then(|a| a.sha256.clone()).or_else(|| {
        release
            .and_then(|r| r.sha256_sums.get(&asset_name))
            .filter(|h| is_valid_sha256_hex(h))
            .cloned()
    });

    let update_available = matched_asset.is_some()
        && match (&latest_version, &current_version) {
            (Some(latest), Some(cur)) => is_newer_version(latest, cur),
            (Some(latest), None) => force_available_when_missing && version_token(latest).is_some(),
            _ => false,
        };

    let is_archive = detect_archive_kind(&asset_name).is_some();
    let expected_exec_name = match (target, std::env::consts::OS) {
        ("invram_run", "windows") => "invram-run.exe",
        ("invram_run", _) => "invram-run",
        (_, "windows") => "switchboard.exe",
        _ => "switchboard",
    };
    let sha12 = expected_sha256
        .as_deref()
        .filter(|s| s.len() >= 12)
        .map(|s| &s[..12])
        .unwrap_or("verified");
    let bundle_dir_path = install_dir.join(format!("{target}-{sha12}"));
    let install_path = if matched_asset.is_none() {
        String::new()
    } else if is_archive {
        bundle_dir_path
            .join(expected_exec_name)
            .to_string_lossy()
            .to_string()
    } else {
        install_dir.join(&asset_name).to_string_lossy().to_string()
    };

    let can_apply = update_available
        && expected_sha256.as_deref().is_some_and(is_valid_sha256_hex)
        && is_valid_asset_name(&asset_name)
        && is_allowed_download_url(&download_url);

    let mut command_preview = Vec::new();
    #[cfg(windows)]
    let curl_bin = "curl.exe";
    #[cfg(not(windows))]
    let curl_bin = "curl";

    let tmp_preview_path = if is_archive {
        install_dir
            .join(format!("{asset_name}.tmp"))
            .to_string_lossy()
            .to_string()
    } else {
        format!("{install_path}.tmp")
    };

    if !download_url.is_empty() {
        let tls_flags = if download_url.starts_with("https://") {
            "--proto =https --proto-redir =https --tlsv1.2 "
        } else {
            "--proto =http,https --proto-redir =http,https "
        };
        command_preview.push(format!(
            "{curl_bin} {tls_flags}--fail --silent --show-error --location --max-time 120 --output \"{tmp_preview_path}\" -- \"{download_url}\""
        ));
    } else {
        command_preview.push(format!(
            "# No downloadable release asset matched `{platform_target}` (offline or release unpublished)"
        ));
    }
    if let Some(ref sha) = expected_sha256 {
        command_preview.push(format!(
            "verify sha256(\"{tmp_preview_path}\") == {sha} (unlink immediately on mismatch)"
        ));
    }
    if is_archive {
        let bundle_dir_str = bundle_dir_path.to_string_lossy();
        command_preview.push(format!(
            "inspect archive entries (reject symlinks/traversal/absolute paths) && extract bundle -> \"{bundle_dir_str}\""
        ));
        command_preview.push(format!(
            "chmod 0755 \"{expected_exec_name}\" & *.so && atomic move bundle -> \"{bundle_dir_str}\""
        ));
    } else {
        command_preview.push(format!(
            "chmod 0755 \"{tmp_preview_path}\" && rename -> \"{install_path}\""
        ));
    }
    if target == "invram_run" {
        command_preview.push(format!(
            "POST /agent/runtime {{\"binary_path\": \"{install_path}\"}}"
        ));
    }

    let note = if can_apply {
        None
    } else if release.is_none() {
        Some(
            "No published release could be reached. Check your connection or try again later."
                .into(),
        )
    } else if latest_version.as_deref().and_then(version_token).is_none() {
        Some("Unknown release version. Check the release tag before installing.".into())
    } else if matched_asset.is_none() {
        Some(format!("No compatible download for {platform_target}. Use a supported computer or build from source if available."))
    } else if !update_available {
        if current_version.as_deref().and_then(version_token).is_some()
            && latest_version.as_deref().and_then(version_token).is_some()
        {
            Some("Up to date. No newer version is available.".into())
        } else {
            Some("Unable to compare these versions. Check the release manually.".into())
        }
    } else if expected_sha256.is_none() {
        Some("The publisher has not supplied a valid SHA-256 checksum for this download.".into())
    } else {
        Some("No approved download URL is available for this file.".into())
    };
    if !can_apply {
        command_preview.clear();
    }

    UpdateCandidate {
        target: target.to_string(),
        display_name: display_name.to_string(),
        current_version,
        latest_version,
        update_available: can_apply,
        release_url,
        asset_name,
        download_url,
        expected_sha256,
        install_path,
        command_preview,
        can_apply,
        note,
    }
}

// Match the complete product and platform, not arbitrary substrings. Metadata,
// checksums and archives for a different OS or CPU must never be fallbacks.
pub fn release_file_matches(name: &str, target: &str, platform: &str) -> bool {
    if !is_valid_asset_name(name) {
        return false;
    }
    let name = name.to_ascii_lowercase();
    let Some(stem) = (match target {
        "invram_run" => name.strip_prefix("invram-run-"),
        "switchboard" => name
            .strip_prefix("invram-switchboard-")
            .or_else(|| name.strip_prefix("switchboard-")),
        _ => None,
    }) else {
        return false;
    };
    let stem = if let Some(s) = stem.strip_suffix(".exe") {
        if !platform.starts_with("windows-") {
            return false;
        }
        s
    } else {
        stem.strip_suffix(".tar.gz")
            .or_else(|| stem.strip_suffix(".tgz"))
            .or_else(|| stem.strip_suffix(".zip"))
            .unwrap_or(stem)
    };
    let stem = stem.strip_suffix("-experimental").unwrap_or(stem);
    let triple = match stem.split_once('-') {
        Some((version, rest)) if version_token(version).is_some() => rest,
        _ => stem,
    };
    match platform {
        "linux-x86_64" => matches!(
            triple,
            "linux-x86_64" | "linux-amd64" | "x86_64-unknown-linux-gnu"
        ),
        "linux-aarch64" => matches!(
            triple,
            "linux-aarch64" | "linux-arm64" | "aarch64-unknown-linux-gnu"
        ),
        "macos-x86_64" => matches!(triple, "macos-x86_64" | "x86_64-apple-darwin"),
        "macos-aarch64" => matches!(
            triple,
            "macos-aarch64" | "macos-arm64" | "aarch64-apple-darwin"
        ),
        "windows-x86_64" => matches!(
            triple,
            "windows-x86_64"
                | "win64-x86_64"
                | "windows-amd64"
                | "x86_64-pc-windows-gnu"
                | "x86_64-pc-windows-msvc"
        ),
        _ => false,
    }
}

fn pick_platform_asset<'a>(
    assets: &'a [ParsedReleaseAsset],
    target: &str,
    platform: &str,
) -> Option<&'a ParsedReleaseAsset> {
    assets
        .iter()
        .filter(|a| release_file_matches(&a.name, target, platform))
        .max_by_key(|a| {
            (
                a.download_url
                    .as_deref()
                    .is_some_and(is_allowed_download_url),
                a.sha256.is_some(),
                detect_archive_kind(&a.name).is_some(),
            )
        })
}

// The runtime reports a complete banner, whereas GitHub reports a tag.
pub fn version_token(raw: &str) -> Option<&str> {
    let raw = raw.trim();
    let token = raw
        .strip_prefix("invram-run ")
        .or_else(|| raw.strip_prefix("invram-run-"))
        .or_else(|| raw.strip_prefix("switchboard "))
        .unwrap_or(raw)
        .split_whitespace()
        .next()?;
    let token = token.strip_prefix('v').unwrap_or(token);
    let core = token.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    for _ in 0..3 {
        parts.next()?.parse::<u64>().ok()?;
    }
    parts.next().is_none().then_some(token)
}

/// Compare release versions without treating malformed banners as version zero.
#[must_use]
pub fn is_newer_version(latest: &str, current: &str) -> bool {
    fn parse(value: &str) -> Option<(u64, u64, u64, bool)> {
        let version = version_token(value)?.split('+').next()?;
        let mut parts = version.split(['.', '-']);
        Some((
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
            !version.contains('-'),
        ))
    }
    matches!((parse(latest),parse(current)), (Some(a),Some(b)) if a>b)
}

/// Install only the verified payload, without selecting it for future jobs.
pub async fn install_verified(
    target: &str,
    asset_name: &str,
    download_url: &str,
    expected_sha256: &str,
) -> Result<(PathBuf, String), Response> {
    if !matches!(target, "switchboard" | "invram_run")
        || !is_valid_asset_name(asset_name)
        || !is_allowed_download_url(download_url)
        || !is_valid_sha256_hex(expected_sha256)
    {
        return Err(json_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_release",
            "Invalid release package.",
        ));
    }
    let install_dir = resolve_runtime_install_dir();
    if let Err(err) = std::fs::create_dir_all(&install_dir) {
        return Err(super::error_response(SwitchboardError::Internal(format!(
            "failed creating runtime install directory `{}`: {err}",
            install_dir.display()
        ))));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&install_dir, std::fs::Permissions::from_mode(0o700));
    }

    let tmp_path = install_dir.join(format!(".update-{}.tmp", Uuid::new_v4().simple()));
    if let Err(err) = create_private_0700_file(&tmp_path) {
        return Err(super::error_response(SwitchboardError::Internal(format!(
            "failed creating private temporary download file: {err}"
        ))));
    }

    if let Err(err) = download_file_via_curl(download_url, &tmp_path).await {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(super::error_response(SwitchboardError::Upstream(format!(
            "download failed for `{asset_name}`: {err}"
        ))));
    }

    let actual_sha256 = match compute_file_sha256(&tmp_path) {
        Ok(digest) => digest.to_ascii_lowercase(),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(super::error_response(SwitchboardError::Internal(format!(
                "failed hashing downloaded file: {err}"
            ))));
        }
    };

    if !constant_time_eq(actual_sha256.as_bytes(), expected_sha256.as_bytes()) {
        // Security invariant: immediately unlink temp file on SHA-256 mismatch.
        let _ = std::fs::remove_file(&tmp_path);
        return Err(json_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            "sha256_mismatch",
            format!(
                "SHA-256 verification failed for `{asset_name}`: expected {expected_sha256}, got {actual_sha256} (temporary download unlinked)"
            ),
        ));
    }

    let final_path = if let Some(archive_kind) = detect_archive_kind(asset_name) {
        // Pre-inspect archive entries BEFORE extraction (`ORD-022`).
        if let Err(err) = inspect_archive_entries(&tmp_path, archive_kind).await {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(json_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_archive",
                format!("archive pre-inspection rejected `{asset_name}`: {err}"),
            ));
        }

        let extract_dir = install_dir.join(format!(".extract-{}", Uuid::new_v4().simple()));
        if let Err(err) = create_private_0700_dir(&extract_dir) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(super::error_response(SwitchboardError::Internal(format!(
                "failed creating private archive extraction directory: {err}"
            ))));
        }

        let extract_res = extract_archive_to_dir(&tmp_path, &extract_dir, archive_kind).await;
        // Always unlink temporary archive right after extraction completes or fails.
        let _ = std::fs::remove_file(&tmp_path);
        if let Err(err) = extract_res {
            let _ = remove_dir_all_safe(&extract_dir, &install_dir);
            return Err(json_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_archive",
                format!("failed extracting verified archive `{asset_name}`: {err}"),
            ));
        }

        let rel_exec_path = match locate_and_prepare_extracted_bundle(&extract_dir, target) {
            Ok(rel) => rel,
            Err(err) => {
                let _ = remove_dir_all_safe(&extract_dir, &install_dir);
                return Err(json_error_response(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "invalid_archive",
                    format!("extracted archive `{asset_name}` rejected: {err}"),
                ));
            }
        };

        let bundle_dir = install_dir.join(format!("{target}-{}", &actual_sha256[..12]));
        // Official archives may wrap all files in a platform directory. Strip
        // just that wrapper, never a directory with siblings (libraries, etc.).
        let (bundle_root, relative_binary) = bundle_layout(&extract_dir, &rel_exec_path);
        if let Err(err) = atomic_install_bundle_dir(&bundle_root, &bundle_dir, &install_dir) {
            let _ = remove_dir_all_safe(&extract_dir, &install_dir);
            return Err(super::error_response(SwitchboardError::Internal(format!(
                "failed moving verified bundle into `{}`: {err}",
                bundle_dir.display()
            ))));
        }

        if bundle_root != extract_dir {
            let _ = remove_dir_all_safe(&extract_dir, &install_dir);
        }
        bundle_dir.join(relative_binary)
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(err) =
                std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755))
            {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(super::error_response(SwitchboardError::Internal(format!(
                    "failed setting executable permissions on verified binary: {err}"
                ))));
            }
        }

        let dest = install_dir.join(asset_name);
        if let Err(err) = atomic_install_file(&tmp_path, &dest) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(super::error_response(SwitchboardError::Internal(format!(
                "failed installing verified binary to `{}`: {err}",
                dest.display()
            ))));
        }
        dest
    };

    Ok((final_path, actual_sha256))
}
