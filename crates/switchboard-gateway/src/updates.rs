//! Strictly user-triggered Manual Update Check & Local Binary Security Audit
//! (`REQ-29`, `ORD-008`, `ORD-011`).
//!
//! NEVER invoked on startup or background timers. Uses `sha2` + `hex` for local
//! binary integrity hashing, OS-native linked-library inspection (`ldd` /
//! `otool -L`), and OS-native `curl` / `curl.exe` so `Cargo.lock` stays 100%
//! free of C/TLS build scripts (`ORD-008`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use switchboard_core::constants::{PUBLIC_HOME_URL, SWITCHBOARD_VERSION};
use switchboard_core::security::constant_time_eq;
use switchboard_core::ui_api::UpdateCheckResponse;
use switchboard_core::SwitchboardError;
use tokio::process::Command;
use uuid::Uuid;

use crate::state::{gateway_error_response, json_error_response, GatewayState};

/// Default GitHub Releases API endpoint queried ONLY on explicit user click.
pub const DEFAULT_UPDATE_URL: &str =
    "https://api.github.com/repos/invram-labs/invram-switchboard/releases/latest";

/// Default GitHub Releases API endpoint for paired `invram-run` native runtime
/// binaries (queried ONLY on explicit user click in Security Drawer).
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

#[derive(Debug)]
pub(crate) struct PendingRuntime {
    path: String,
    executable_sha256: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeReadiness {
    #[default]
    Unreachable,
    Missing,
    Unusable,
    Staged,
    Connected,
}

/// Status of the paired local `invram-run` native runtime binary (`GET /api/runtime/status`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStatusResponse {
    #[serde(default)]
    pub readiness: RuntimeReadiness,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default)]
    pub supports_multi_gpu: bool,
}

/// Single verifiable download candidate surfaced inside [`PreInstallManifestResponse`].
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

/// Click-triggered pre-install security manifest returned by `POST /api/updates/manifest` (`ORD-015`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreInstallManifestResponse {
    pub switchboard_audit: UpdateCheckResponse,
    pub runtime_status: RuntimeStatusResponse,
    pub platform_target: String,
    pub install_dir: String,
    pub candidates: Vec<UpdateCandidate>,
    pub agent_verify_prompt: String,
}

/// Request payload for gated `POST /api/updates/apply` (`ORD-015`).
#[derive(Debug, Clone, Deserialize)]
pub struct ApplyUpdateRequest {
    pub target: String,
    pub download_url: String,
    pub asset_name: String,
    pub expected_sha256: String,
    #[serde(default)]
    pub user_approved: bool,
}

/// Response payload returned by `POST /api/updates/apply` (`ORD-015`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyUpdateResponse {
    pub target: String,
    pub installed_path: String,
    pub verified_sha256: String,
    pub hot_registered: bool,
    pub message: String,
}

/// `POST /api/check-updates` — user-triggered manual update check & local
/// binary SHA-256 / zero-Python linked-library security audit.
pub async fn check_updates() -> Response {
    let response = perform_update_check().await;
    (StatusCode::OK, Json(response)).into_response()
}

/// `GET /api/runtime/status` — inspect a node's paired `invram-run` binary
/// (`?node_id=<node_id>`, defaulting to `"local"`), filling `sha256` locally via
/// streaming SHA-256 ONLY for `"local"` when omitted by the agent (`ORD-015`, `ORD-029`).
pub async fn runtime_status(
    State(state): State<GatewayState>,
    Query(query): Query<crate::api_handlers::NodeQuery>,
) -> Response {
    let node_id = query
        .node_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("local");
    let status = fetch_node_runtime_status(&state, node_id).await;
    (StatusCode::OK, Json(status)).into_response()
}

/// `POST /api/updates/manifest` — strictly click-triggered pre-install security
/// manifest covering Switchboard + paired `invram-run` runtime binaries (`ORD-015`).
pub async fn updates_manifest(State(state): State<GatewayState>) -> Response {
    let (switchboard_audit, switchboard_release) = perform_update_check_with_release().await;
    let runtime_status = fetch_local_runtime_status(&state).await;
    let platform_target = current_platform_target().to_string();
    let install_dir_path = resolve_runtime_install_dir();
    let install_dir = install_dir_path.to_string_lossy().to_string();

    let runtime_url = std::env::var("SWITCHBOARD_RUNTIME_UPDATE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_RUNTIME_UPDATE_URL.to_string());

    let runtime_release = match fetch_release_json_via_curl(&runtime_url).await {
        Ok(raw) => parse_release_payload(&raw).ok(),
        Err(_) => None,
    };

    let mut candidates = vec![
        switchboard_candidate(switchboard_release.as_ref(), &switchboard_audit.release_url),
        build_update_candidate(
            "invram_run",
            "invram-run Native Runtime",
            runtime_status.version.clone(),
            runtime_release.as_ref(),
            PUBLIC_HOME_URL,
            &platform_target,
            &install_dir_path,
            runtime_status.readiness == RuntimeReadiness::Missing,
        ),
    ];
    let problem = match runtime_status.readiness {
        RuntimeReadiness::Unreachable => Some("Start the local agent and re-check to see which engine is installed."),
        RuntimeReadiness::Unusable => Some("The engine file failed its version check. Check permissions and platform compatibility."),
        RuntimeReadiness::Staged => Some("Engine saved. Fix the agent error and retry pairing without another download."),
        _ => None,
    };
    if let Some(problem) = problem {
        let runtime = &mut candidates[1];
        runtime.update_available = false;
        runtime.can_apply = false;
        runtime.note = Some(problem.to_string());
        runtime.command_preview.clear();
    }

    let agent_verify_prompt = build_manifest_agent_verify_prompt(
        &switchboard_audit,
        &runtime_status,
        &platform_target,
        &install_dir,
        &candidates,
    );

    let manifest = PreInstallManifestResponse {
        switchboard_audit,
        runtime_status,
        platform_target,
        install_dir,
        candidates,
        agent_verify_prompt,
    };

    (StatusCode::OK, Json(manifest)).into_response()
}

/// `POST /api/updates/apply` — strictly gated update/runtime installer with
/// explicit `user_approved`, 64-hex SHA-256 verification, strict URL allow-list,
/// `0700` temp download, immediate unlink + `422` on mismatch, atomic `0755`
/// install, and live `POST /agent/runtime` hot-registration (`ORD-015`).
pub async fn apply_update(
    State(state): State<GatewayState>,
    Json(req): Json<ApplyUpdateRequest>,
) -> Response {
    let target = req.target.trim();
    if target != "switchboard" && target != "invram_run" {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "target".to_string(),
            reason: format!(
                "invalid update target `{target}`: expected \"switchboard\" or \"invram_run\""
            ),
        });
    }

    if !req.user_approved {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "user_approved".to_string(),
            reason: "explicit user approval (`user_approved: true`) is required before downloading or installing binaries".to_string(),
        });
    }

    let expected_sha256 = req.expected_sha256.trim().to_ascii_lowercase();
    if !is_valid_sha256_hex(&expected_sha256) {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "expected_sha256".to_string(),
            reason: "expected_sha256 must be exactly 64 ASCII hexadecimal characters".to_string(),
        });
    }

    let asset_name = req.asset_name.trim();
    if !is_valid_asset_name(asset_name) {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "asset_name".to_string(),
            reason: "asset_name must be a single clean filename segment matching [A-Za-z0-9._-]+ without `..`, `/`, or `\\`".to_string(),
        });
    }

    let download_url = req.download_url.trim();
    if !is_allowed_download_url(download_url) {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "forbidden_download_url",
            "download_url is outside the official InVRAM GitHub Release allow-list",
        );
    }

    // Keep explicit plain executable installs working. Release metadata must
    // always provide the full platform name, even for a single-asset release.
    if !release_file_matches(asset_name, target, current_platform_target())
        && !target_executable_candidates(target).contains(&asset_name)
    {
        return json_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unsupported_asset",
            "Choose a matching Switchboard or invram-run build for this computer.",
        );
    }
    if download_url.starts_with("https://github.com/")
        && download_url.rsplit('/').next() != Some(asset_name)
    {
        return json_error_response(
            StatusCode::BAD_REQUEST,
            "asset_name_mismatch",
            "The GitHub download must name the selected file.",
        );
    }

    // Serialize replacement and retry so a retry can only pair the verified file.
    let mut pending = if target == "invram_run" {
        Some(state.pending_runtime.lock().await)
    } else {
        None
    };
    let install_dir = resolve_runtime_install_dir();
    if let Err(err) = std::fs::create_dir_all(&install_dir) {
        return gateway_error_response(SwitchboardError::Internal(format!(
            "failed creating runtime install directory `{}`: {err}",
            install_dir.display()
        )));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&install_dir, std::fs::Permissions::from_mode(0o700));
    }

    let tmp_path = install_dir.join(format!(".update-{}.tmp", Uuid::new_v4().simple()));
    if let Err(err) = create_private_0700_file(&tmp_path) {
        return gateway_error_response(SwitchboardError::Internal(format!(
            "failed creating private temporary download file: {err}"
        )));
    }

    if let Err(err) = download_file_via_curl(download_url, &tmp_path).await {
        let _ = std::fs::remove_file(&tmp_path);
        return gateway_error_response(SwitchboardError::Upstream(format!(
            "download failed for `{asset_name}`: {err}"
        )));
    }

    let actual_sha256 = match compute_file_sha256(&tmp_path) {
        Ok(digest) => digest.to_ascii_lowercase(),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            return gateway_error_response(SwitchboardError::Internal(format!(
                "failed hashing downloaded file: {err}"
            )));
        }
    };

    if !constant_time_eq(actual_sha256.as_bytes(), expected_sha256.as_bytes()) {
        // Security invariant: immediately unlink temp file on SHA-256 mismatch.
        let _ = std::fs::remove_file(&tmp_path);
        return json_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            "sha256_mismatch",
            format!(
                "SHA-256 verification failed for `{asset_name}`: expected {expected_sha256}, got {actual_sha256} (temporary download unlinked)"
            ),
        );
    }

    let final_path = if let Some(archive_kind) = detect_archive_kind(asset_name) {
        // Pre-inspect archive entries BEFORE extraction (`ORD-022`).
        if let Err(err) = inspect_archive_entries(&tmp_path, archive_kind).await {
            let _ = std::fs::remove_file(&tmp_path);
            return json_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_archive",
                format!("archive pre-inspection rejected `{asset_name}`: {err}"),
            );
        }

        let extract_dir = install_dir.join(format!(".extract-{}", Uuid::new_v4().simple()));
        if let Err(err) = create_private_0700_dir(&extract_dir) {
            let _ = std::fs::remove_file(&tmp_path);
            return gateway_error_response(SwitchboardError::Internal(format!(
                "failed creating private archive extraction directory: {err}"
            )));
        }

        let extract_res = extract_archive_to_dir(&tmp_path, &extract_dir, archive_kind).await;
        // Always unlink temporary archive right after extraction completes or fails.
        let _ = std::fs::remove_file(&tmp_path);
        if let Err(err) = extract_res {
            let _ = remove_dir_all_safe(&extract_dir, &install_dir);
            return json_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_archive",
                format!("failed extracting verified archive `{asset_name}`: {err}"),
            );
        }

        let rel_exec_path = match locate_and_prepare_extracted_bundle(&extract_dir, target) {
            Ok(rel) => rel,
            Err(err) => {
                let _ = remove_dir_all_safe(&extract_dir, &install_dir);
                return json_error_response(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "invalid_archive",
                    format!("extracted archive `{asset_name}` rejected: {err}"),
                );
            }
        };

        let bundle_dir = install_dir.join(format!("{target}-{}", &actual_sha256[..12]));
        // Official archives may wrap all files in a platform directory. Strip
        // just that wrapper, never a directory with siblings (libraries, etc.).
        let (bundle_root, relative_binary) = bundle_layout(&extract_dir, &rel_exec_path);
        if let Err(err) = atomic_install_bundle_dir(&bundle_root, &bundle_dir, &install_dir) {
            let _ = remove_dir_all_safe(&extract_dir, &install_dir);
            return gateway_error_response(SwitchboardError::Internal(format!(
                "failed moving verified bundle into `{}`: {err}",
                bundle_dir.display()
            )));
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
                return gateway_error_response(SwitchboardError::Internal(format!(
                    "failed setting executable permissions on verified binary: {err}"
                )));
            }
        }

        let dest = install_dir.join(asset_name);
        if let Err(err) = atomic_install_file(&tmp_path, &dest) {
            let _ = std::fs::remove_file(&tmp_path);
            return gateway_error_response(SwitchboardError::Internal(format!(
                "failed installing verified binary to `{}`: {err}",
                dest.display()
            )));
        }
        dest
    };

    let installed_path = final_path.to_string_lossy().to_string();
    let mut hot_registered = false;
    let message = if let Some(pending) = pending.as_mut() {
        **pending = None;
        let Ok(executable_sha256) = compute_file_sha256(&final_path) else {
            return gateway_error_response(SwitchboardError::Internal(
                "Could not read the installed engine for pairing.".to_string(),
            ));
        };
        **pending = Some(PendingRuntime { path: installed_path.clone(), executable_sha256 });
        match register_local_runtime(&state, &installed_path).await {
            Ok(()) => {
                **pending = None;
                hot_registered = true;
                format!(
                    "Verified SHA-256 and hot-registered invram-run at `{installed_path}`."
                )
            }
            Err(err) => format!(
                "Engine saved at {installed_path}. Pairing failed ({err}). Fix the agent error and retry pairing."
            ),
        }
    } else {
        format!("Verified SHA-256 and staged Switchboard binary at `{installed_path}`.")
    };

    (
        StatusCode::OK,
        Json(ApplyUpdateResponse {
            target: target.to_string(),
            installed_path,
            verified_sha256: actual_sha256,
            hot_registered,
            message,
        }),
    )
        .into_response()
}

/// Fetch `GET /agent/runtime` on `node_id`, filling `sha256` from local disk
/// ONLY when `node_id == "local"` (`ORD-029`).
pub async fn fetch_node_runtime_status(
    state: &GatewayState,
    node_id: &str,
) -> RuntimeStatusResponse {
    let target_node = {
        let trimmed = node_id.trim();
        if trimmed.is_empty() {
            "local"
        } else {
            trimmed
        }
    };
    if target_node == "local" {
        if let Some(pending) = state.pending_runtime.lock().await.as_ref() {
            return RuntimeStatusResponse {
                readiness: RuntimeReadiness::Staged,
                binary_path: Some(pending.path.clone()),
                sha256: Some(pending.executable_sha256.clone()),
                ..RuntimeStatusResponse::default()
            };
        }
    }
    let Ok(req) = state.agent_request(target_node, reqwest::Method::GET, "/agent/runtime") else {
        return RuntimeStatusResponse::default();
    };
    let Ok(resp) = req.timeout(Duration::from_secs(3)).send().await else {
        return RuntimeStatusResponse::default();
    };
    if !resp.status().is_success() {
        return RuntimeStatusResponse::default();
    }
    let Ok(mut status) = resp.json::<RuntimeStatusResponse>().await else {
        return RuntimeStatusResponse::default();
    };
    status.readiness = if status.installed && status.version.is_some() {
        RuntimeReadiness::Connected
    } else if status.binary_path.is_some() || status.installed {
        status.installed = false;
        status.supports_multi_gpu = false;
        RuntimeReadiness::Unusable
    } else {
        RuntimeReadiness::Missing
    };
    if target_node == "local" && status.sha256.is_none() {
        if let Some(ref bin_path) = status.binary_path {
            status.sha256 = compute_file_sha256(Path::new(bin_path)).ok();
        }
    }
    status
}

/// Fetch local node `GET /agent/runtime`, filling `sha256` locally if missing.
pub async fn fetch_local_runtime_status(state: &GatewayState) -> RuntimeStatusResponse {
    fetch_node_runtime_status(state, "local").await
}

/// Retry only an installation approved and verified in this gateway session.
/// The client cannot supply a path. Check the extracted executable again before pairing.
pub async fn retry_runtime_pairing(State(state): State<GatewayState>) -> Response {
    let mut pending = state.pending_runtime.lock().await;
    let Some(saved) = pending.as_ref() else {
        return json_error_response(StatusCode::CONFLICT, "no_pending_engine", "No saved engine awaits pairing.");
    };
    if compute_file_sha256(Path::new(&saved.path)).ok().as_ref() != Some(&saved.executable_sha256) {
        return json_error_response(StatusCode::CONFLICT, "engine_changed", "The saved engine is missing or has changed. Verify it before reinstalling.");
    }
    if let Err(err) = register_local_runtime(&state, &saved.path).await {
        return gateway_error_response(SwitchboardError::Upstream(format!("Pairing failed: {err}")));
    }
    *pending = None;
    (StatusCode::OK, Json(serde_json::json!({"paired": true}))).into_response()
}

async fn register_local_runtime(state: &GatewayState, binary_path: &str) -> Result<(), String> {
    let req = state
        .agent_request("local", reqwest::Method::POST, "/agent/runtime")
        .map_err(|e| e.to_string())?;
    let resp = req
        .timeout(Duration::from_secs(5))
        .json(&serde_json::json!({ "binary_path": binary_path }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if resp.status().is_success() {
        let reported = resp.json::<RuntimeStatusResponse>().await.map_err(|e| e.to_string())?;
        if !reported.installed || reported.version.as_deref().is_none_or(|v| v.trim().is_empty())
            || reported.binary_path.as_deref().is_none_or(|p| {
                p != binary_path && !matches!((std::fs::canonicalize(p), std::fs::canonicalize(binary_path)),
                    (Ok(a), Ok(b)) if a == b)
            })
        {
            return Err("The agent did not confirm the saved engine and version.".to_string());
        }
        Ok(())
    } else {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Err(format!("HTTP {code}: {body}"))
    }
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

fn bundle_layout(extracted: &Path, relative_binary: &Path) -> (PathBuf, PathBuf) {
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
        return Err(format!("archive entry `{raw_path}` contains control characters"));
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

#[cfg(any(windows, test))]
fn parse_powershell_zip_listing(stdout: &str) -> Result<usize, String> {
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
        .map_err(|_| format!("{label} timed out after {}s", ARCHIVE_TOOL_TIMEOUT.as_secs()))?
        .map_err(|err| format!("failed invoking `{label}`: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("{label} exited with status {}", output.status)
        } else {
            stderr
        });
    }

    String::from_utf8(output.stdout).map_err(|err| format!("non-UTF-8 output from `{label}`: {err}"))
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
            cmd.arg("-zxf")
                .arg(archive_path)
                .arg("-C")
                .arg(extract_dir);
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

fn target_executable_candidates(target: &str) -> &'static [&'static str] {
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

    let entries = std::fs::read_dir(dir)
        .map_err(|err| format!("failed reading extracted directory `{}`: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("failed reading extracted entry: {err}"))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|err| format!("failed inspecting extracted path `{}`: {err}", path.display()))?;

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
            let is_shared_lib =
                file_name.ends_with(".so") || file_name.contains(".so.");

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
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    if url.starts_with("https://") {
        cmd.args([
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--tlsv1.2",
        ]);
    } else {
        cmd.args([
            "--proto",
            "=http,https",
            "--proto-redir",
            "=http,https",
        ]);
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

/// Execute the local binary hash, OS linked-library audit, and optional online
/// release check via OS-native `curl` / `curl.exe`.
pub async fn perform_update_check() -> UpdateCheckResponse {
    perform_update_check_with_release().await.0
}

fn switchboard_candidate(release: Option<&ParsedRelease>, release_url: &str) -> UpdateCandidate {
    build_update_candidate(
        "switchboard",
        "InVRAM Switchboard",
        Some(SWITCHBOARD_VERSION.to_string()),
        release,
        release_url,
        current_platform_target(),
        &resolve_runtime_install_dir(),
        false,
    )
}

async fn perform_update_check_with_release() -> (UpdateCheckResponse, Option<ParsedRelease>) {
    let exe_path = std::env::current_exe().ok();
    let local_binary_sha256 = exe_path
        .as_deref()
        .and_then(|p| compute_file_sha256(p).ok())
        .unwrap_or_else(|| "unavailable".to_string());

    let (linked_libraries, zero_python_verified) = match exe_path.as_deref() {
        Some(path) => audit_linked_libraries(path).await,
        None => (
            vec!["current_exe path unavailable".to_string()],
            false,
        ),
    };

    let update_url = std::env::var("SWITCHBOARD_UPDATE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_UPDATE_URL.to_string());

    let mut latest_version: Option<String> = None;
    let mut update_available = false;
    let mut release_url = PUBLIC_HOME_URL.to_string();
    let mut sha256_sums: BTreeMap<String, String> = BTreeMap::new();
    let mut checked_online = false;
    let mut parsed_release: Option<ParsedRelease> = None;
    let note: String;

    match fetch_release_json_via_curl(&update_url).await {
        Ok(raw_json) => match parse_release_payload(&raw_json) {
            Ok(parsed) => {
                checked_online = true;
                if let Some(ref url) = parsed.release_url {
                    release_url = url.clone();
                }
                let candidate = switchboard_candidate(Some(&parsed), &release_url);
                latest_version = candidate.latest_version;
                update_available = candidate.can_apply;
                note = candidate.note.unwrap_or_else(|| format!(
                    "A compatible update is available for {} (current {SWITCHBOARD_VERSION}, latest {}).",
                    current_platform_target(),
                    latest_version.as_deref().unwrap_or("unknown")
                ));
                sha256_sums = parsed.sha256_sums.clone();
                parsed_release = Some(parsed);
            }
            Err(err) => {
                note = format!(
                    "Release metadata could not be parsed ({err}); see the local checksum and library inspection results below."
                );
            }
        },
        Err(err) => {
            note = format!(
                "Offline or release endpoint unreachable ({err}); see the local checksum and library inspection results below."
            );
        }
    }

    let agent_verify_prompt = build_agent_verify_prompt(
        SWITCHBOARD_VERSION,
        latest_version.as_deref(),
        &release_url,
        &local_binary_sha256,
        &sha256_sums,
        &linked_libraries,
        zero_python_verified,
    );

    (
        UpdateCheckResponse {
            current_version: SWITCHBOARD_VERSION.to_string(),
            latest_version,
            update_available,
            release_url,
            sha256_sums,
            local_binary_sha256,
            linked_libraries,
            zero_python_verified,
            agent_verify_prompt,
            checked_online,
            note,
        },
        parsed_release,
    )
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

#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn inspected_libraries(libs: Vec<String>) -> (Vec<String>, bool) {
    if libs.is_empty() {
        return (vec!["No library information was returned.".to_string()], false);
    }
    let verified = libs.iter().all(|line| {
        let lower = line.to_ascii_lowercase();
        !lower.contains("python") && !lower.contains("not found")
            && (line.contains(" => ") || line.contains(" (0x") || line.contains("(compatibility version"))
    });
    (libs, verified)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn audit_linked_libraries(exe_path: &Path) -> (Vec<String>, bool) {
    let (tool, header) = if cfg!(target_os = "macos") { ("otool", 1) } else { ("ldd", 0) };
    let mut cmd = Command::new(tool);
    if cfg!(target_os = "macos") {
        cmd.arg("-L");
    }
    cmd.arg(exe_path).stdin(Stdio::null()).kill_on_drop(true);
    match tokio::time::timeout(Duration::from_secs(5), cmd.output()).await {
        Ok(Ok(out)) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            inspected_libraries(stdout.lines().skip(header).map(str::trim)
                .filter(|line| !line.is_empty()).map(ToString::to_string).collect())
        }
        Ok(Ok(out)) => {
            let message = String::from_utf8_lossy(&out.stderr);
            (vec![format!("{tool} failed ({}): {}", out.status, message.trim())], false)
        }
        Ok(Err(err)) => (vec![format!("{tool} unavailable: {err}")], false),
        Err(_) => (vec![format!("{tool} timed out after 5s")], false),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
async fn audit_linked_libraries(_exe_path: &Path) -> (Vec<String>, bool) {
    (vec!["Library inspection is unavailable on this platform.".to_string()], false)
}

async fn fetch_release_json_via_curl(url: &str) -> Result<String, String> {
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
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    cmd.args([
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        "8",
        "--max-filesize",
        "10485760",
        "-H",
        "User-Agent: invram-switchboard",
        "-H",
        "Accept: application/vnd.github+json",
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
struct ParsedReleaseAsset {
    name: String,
    download_url: Option<String>,
    sha256: Option<String>,
}

#[derive(Debug, Default)]
struct ParsedRelease {
    latest_version: Option<String>,
    release_url: Option<String>,
    sha256_sums: BTreeMap<String, String>,
    assets: Vec<ParsedReleaseAsset>,
}

fn parse_release_payload(raw_json: &str) -> Result<ParsedRelease, String> {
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
fn build_update_candidate(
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
fn release_file_matches(name: &str, target: &str, platform: &str) -> bool {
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

fn build_manifest_agent_verify_prompt(
    audit: &UpdateCheckResponse,
    runtime: &RuntimeStatusResponse,
    platform_target: &str,
    install_dir: &str,
    candidates: &[UpdateCandidate],
) -> String {
    let mut prompt = format!(
        "Audit this InVRAM Switchboard pre-install security manifest before I click Approve & Update:\n\
         - Platform: {platform_target}\n\
         - Install directory: {install_dir}\n\
         - Switchboard current version: {} (latest: {})\n\
         - Local Switchboard SHA-256: {}\n\
         - Zero-Python dynamic library check: {}\n\
         - Local invram-run runtime status: {:?} (path: {}, version: {}, sha256: {})\n\
         - Download candidates:\n",
        audit.current_version,
        audit.latest_version.as_deref().unwrap_or("offline / not fetched"),
        audit.local_binary_sha256,
        if audit.zero_python_verified { "PASS" } else { "CHECK REQUIRED" },
        runtime.readiness,
        runtime.binary_path.as_deref().unwrap_or("none"),
        runtime.version.as_deref().unwrap_or("unknown"),
        runtime.sha256.as_deref().unwrap_or("none"),
    );

    for cand in candidates {
        prompt.push_str(&format!(
            "  * {} [{}]:\n    - Release URL: {}\n    - Asset: {}\n    - Download URL: {}\n    - Expected SHA-256: {}\n    - Install Path: {}\n",
            cand.display_name,
            cand.target,
            cand.release_url,
            cand.asset_name,
            if cand.download_url.is_empty() {
                "unavailable"
            } else {
                &cand.download_url
            },
            cand.expected_sha256.as_deref().unwrap_or("missing"),
            cand.install_path,
        ));
        for line in &cand.command_preview {
            prompt.push_str(&format!("    - Preview: {line}\n"));
        }
    }

    prompt.push_str(
        "Please verify: (1) every download URL belongs to official InVRAM GitHub Releases, \
         (2) every expected SHA-256 matches the published release checksum, \
         (3) no Python/Node/Electron runtimes are linked, and \
         (4) the command preview only writes inside the expected install directory.",
    );
    prompt
}

// The runtime reports a complete banner, whereas GitHub reports a tag.
fn version_token(raw: &str) -> Option<&str> {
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

fn build_agent_verify_prompt(
    current_version: &str,
    latest_version: Option<&str>,
    release_url: &str,
    local_sha256: &str,
    sha256_sums: &BTreeMap<String, String>,
    linked_libraries: &[String],
    zero_python_verified: bool,
) -> String {
    let mut prompt = format!(
        "Verify my local InVRAM Switchboard binary (pure native Rust, zero telemetry):\n\
         - Current version: {current_version}\n\
         - Latest release reported: {}\n\
         - Release URL: {release_url}\n\
         - Local binary SHA-256: {local_sha256}\n\
         - Zero-Python dynamic library check: {}\n",
        latest_version.unwrap_or("offline / not fetched"),
        if zero_python_verified { "PASS" } else { "CHECK REQUIRED" }
    );

    if !sha256_sums.is_empty() {
        prompt.push_str("- Published release SHA-256 checksums:\n");
        for (asset, hash) in sha256_sums {
            prompt.push_str(&format!("  * {asset}: {hash}\n"));
        }
    }

    prompt.push_str("- Linked libraries reported locally:\n");
    for lib in linked_libraries.iter().take(20) {
        prompt.push_str(&format!("  * {lib}\n"));
    }

    prompt.push_str(
        "Please verify: (1) the local binary SHA-256 matches the published release checksum, \
         (2) no Python, Node, or Electron runtimes are linked, and \
         (3) the release URL belongs to the official InVRAM Switchboard repository.",
    );
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_and_release_parsing_work() {
        let banner = "invram-run 2.0.0 (native C++17/CUDA, zero Python, Patent Pending)";
        assert!(!is_newer_version("v2.0.0", banner));
        assert!(!is_newer_version("v1.9.9", banner));
        assert!(is_newer_version("v2.0.1", banner));
        assert!(is_newer_version("v2.0.0", "invram-run v2.0.0-rc1"));
        assert!(!is_newer_version("v2.0.0", "not a version"));
        assert!(is_newer_version("0.2.0", "0.1.0"));
        assert!(is_newer_version("v1.0.0", "0.9.9"));
        assert!(!is_newer_version("0.1.0", "0.1.0"));
        assert!(!is_newer_version("0.0.9", "0.1.0"));

        let sample = r#"{
            "tag_name": "v0.2.0",
            "html_url": "https://invram.ai/releases/v0.2.0",
            "assets": [
                {
                    "name": "switchboard-linux-x86_64",
                    "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                }
            ],
            "body": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  switchboard-win64.exe\n"
        }"#;
        let parsed = parse_release_payload(sample).expect("parse release");
        assert_eq!(parsed.latest_version.as_deref(), Some("0.2.0"));
        assert_eq!(
            parsed.release_url.as_deref(),
            Some("https://invram.ai/releases/v0.2.0")
        );
        assert_eq!(
            parsed
                .sha256_sums
                .get("switchboard-linux-x86_64")
                .map(String::as_str),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            parsed
                .sha256_sums
                .get("switchboard-win64.exe")
                .map(String::as_str),
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        );
    }

    #[test]
    fn compute_file_sha256_hashes_current_exe() {
        let exe = std::env::current_exe().expect("current exe");
        let digest = compute_file_sha256(&exe).expect("hash exe");
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn runtime_update_url_and_archive_validation_enforce_ord022() {
        assert_eq!(
            DEFAULT_RUNTIME_UPDATE_URL,
            "https://api.github.com/repos/invram-labs/invram-run/releases/latest"
        );
        assert_eq!(
            detect_archive_kind("invram-run-v0.3.2-linux-x86_64.tar.gz"),
            Some(ArchiveKind::TarGz)
        );
        assert_eq!(detect_archive_kind("bundle.TGZ"), Some(ArchiveKind::TarGz));
        assert_eq!(
            detect_archive_kind("invram-run-v0.3.2-windows-x86_64.zip"),
            Some(ArchiveKind::Zip)
        );
        assert_eq!(detect_archive_kind("invram-run-linux-x86_64"), None);

        // Clean relative paths pass.
        for ok in [
            "invram-run/invram-run",
            "invram-run/libinvram_engine.so",
            "invram-run/cubin/sm_89.cubin",
            "invram-run.exe",
        ] {
            assert!(validate_archive_entry_path(ok).is_ok(), "expected ok: {ok}");
        }

        // Unsafe paths rejected.
        for bad in [
            "",
            "/etc/passwd",
            "\\Windows\\System32\\evil.dll",
            "../escape",
            "invram-run/../../escape",
            "invram-run\\..\\escape",
            "C:\\evil.exe",
            "sub/D:/evil.exe",
            "invram-run/bad\x07name",
        ] {
            assert!(
                validate_archive_entry_path(bad).is_err(),
                "expected reject: {bad:?}"
            );
        }

        // GNU & BSD tar listing parsing + symlink/hardlink/device/traversal rejection.
        let gnu_ok = "\
drwxr-xr-x root/root         0 2026-12-27 12:00 invram-run/\n\
-rwxr-xr-x root/root     12345 2026-12-27 12:00 invram-run/invram-run\n\
-rw-r--r-- root/root      4096 2026-12-27 12:00 invram-run/libinvram_engine.so\n";
        assert_eq!(parse_tar_tvf_output(gnu_ok).expect("gnu tar ok"), 3);

        let bsd_ok = "\
drwxr-xr-x  0 root   wheel       0 Dec 27 12:00 invram-run/\n\
-rwxr-xr-x  0 root   wheel   12345 Dec 27 12:00 invram-run/invram-run\n";
        assert_eq!(parse_tar_tvf_output(bsd_ok).expect("bsd tar ok"), 2);

        for bad_tar in [
            "lrwxrwxrwx root/root 0 2026-12-27 12:00 invram-run/bad -> /etc/passwd\n",
            "hrwxr-xr-x root/root 0 2026-12-27 12:00 invram-run/bad link to other\n",
            "prw-r--r-- root/root 0 2026-12-27 12:00 invram-run/fifo\n",
            "crw-r--r-- root/root 1,3 2026-12-27 12:00 invram-run/null\n",
            "brw-r--r-- root/root 8,0 2026-12-27 12:00 invram-run/sda\n",
            "-rwxr-xr-x root/root 10 2026-12-27 12:00 ../zipslip\n",
            "-rwxr-xr-x root/root 10 2026-12-27 12:00 /abs/path\n",
            "",
        ] {
            assert!(
                parse_tar_tvf_output(bad_tar).is_err(),
                "expected tar reject: {bad_tar:?}"
            );
        }

        // `unzip -Z -l` listing parsing + symlink/traversal rejection.
        let unzip_ok = "\
Archive:  bundle.zip\n\
Zip file size: 320 bytes, number of entries: 2\n\
drwxr-xr-x  3.0 unx        0 bx        0 stor 26-Dec-27 12:00 invram-run/\n\
-rwxr-xr-x  3.0 unx     1024 bx      512 defN 26-Dec-27 12:00 invram-run/invram-run\n\
2 files, 1024 bytes uncompressed, 512 bytes compressed:  50.0%\n";
        assert_eq!(parse_unzip_zl_output(unzip_ok).expect("unzip ok"), 2);

        let unzip_symlink = "\
Archive:  evil.zip\n\
lrwxrwxrwx  3.0 unx       11 tx       11 stor 26-Dec-27 12:00 link\n\
1 file, 11 bytes uncompressed, 11 bytes compressed:  0.0%\n";
        assert!(parse_unzip_zl_output(unzip_symlink).is_err());

        let unzip_slip = "\
Archive:  evil.zip\n\
-rw-r--r--  3.0 unx       11 tx       11 stor 26-Dec-27 12:00 ../evil\n\
1 file, 11 bytes uncompressed, 11 bytes compressed:  0.0%\n";
        assert!(parse_unzip_zl_output(unzip_slip).is_err());

        // PowerShell ZipFile listing parsing + symlink/drive rejection.
        assert_eq!(
            parse_powershell_zip_listing("d\tinvram-run/\n-\tinvram-run/invram-run.exe\n")
                .expect("ps ok"),
            2
        );
        assert!(parse_powershell_zip_listing("l\tinvram-run/link\n").is_err());
        assert!(parse_powershell_zip_listing("-\tC:\\Windows\\evil.exe\n").is_err());
    }

    #[test]
    fn official_release_assets_require_product_os_and_architecture() {
        for (target, prefix, win_suffix) in [
            ("switchboard", "invram-switchboard", "-experimental"),
            ("invram_run", "invram-run", ""),
        ] {
            let linux = format!("{prefix}-v2.0.0-linux-x86_64.tar.gz");
            let win = format!("{prefix}-v2.0.0-win64-x86_64{win_suffix}.zip");
            let assets = [
                "LICENSE",
                "README.md",
                "SHA256SUMS.txt",
                "invram-run-notes-linux-x86_64.md",
                &linux,
                &win,
            ]
            .into_iter()
            .map(|name| ParsedReleaseAsset {
                name: name.into(),
                download_url: Some(format!(
                    "https://github.com/invram-labs/{prefix}/releases/download/v2.0.0/{name}"
                )),
                sha256: Some("a".repeat(64)),
            })
            .collect();
            let rel = ParsedRelease {
                assets,
                latest_version: Some("2.0.0".into()),
                ..Default::default()
            };
            let candidate = |platform, current| {
                build_update_candidate(
                    target,
                    prefix,
                    current,
                    Some(&rel),
                    "",
                    platform,
                    Path::new("bin"),
                    true,
                )
            };
            for platform in ["linux-aarch64", "macos-aarch64", "macos-x86_64", "other"] {
                let c = candidate(platform, None);
                assert!(!c.can_apply && !c.update_available && c.command_preview.is_empty());
                assert!(
                    c.asset_name.is_empty()
                        && c.download_url.is_empty()
                        && c.install_path.is_empty()
                );
                assert!(c.note.unwrap().contains("No compatible download"));
            }
            for (os, file) in [("linux-x86_64", linux), ("windows-x86_64", win)] {
                let c = candidate(os, None);
                assert!(c.can_apply);
                assert_eq!(c.asset_name, file);
                let installed = candidate(os, Some("2.0.0".to_owned()));
                assert!(!installed.can_apply && !installed.update_available);
            }
            assert!(!release_file_matches(
                &format!("{prefix}-linux-x86_64.tar.gz"),
                if target == "invram_run" {
                    "switchboard"
                } else {
                    "invram_run"
                },
                "linux-x86_64"
            ));
        }
        assert!(release_file_matches(
            "invram-switchboard-v0.1.0-aarch64-apple-darwin.tar.gz",
            "switchboard",
            "macos-aarch64"
        ));
        assert!(!release_file_matches(
            "invram-run-linux-x86_64.tar.gz.sha256",
            "invram_run",
            "linux-x86_64"
        ));
    }

    #[test]
    fn bundle_layout_strips_only_common_wrappers_and_keeps_companions() {
        let temp = std::env::temp_dir().join(format!("sb-layout-{}", Uuid::new_v4()));
        let root = temp.as_path();
        let inner = root.join("linux-x86_64");
        std::fs::create_dir_all(inner.join("cubin")).unwrap();
        std::fs::write(inner.join("invram-run"), b"runner").unwrap();
        std::fs::write(inner.join("libinvram_engine.so"), b"engine").unwrap();
        let path = Path::new("linux-x86_64/invram-run");
        assert_eq!(
            bundle_layout(root, path),
            (inner.clone(), PathBuf::from("invram-run"))
        );
        assert_eq!(
            bundle_layout(&inner, Path::new("invram-run")),
            (inner, PathBuf::from("invram-run"))
        );
        std::fs::write(root.join("LICENSE"), b"terms").unwrap();
        assert_eq!(
            bundle_layout(root, path),
            (root.to_owned(), path.to_owned())
        );
        remove_dir_all_safe(root, &std::env::temp_dir()).unwrap();
    }

    #[test]
    fn build_update_candidate_shows_bundle_extract_preview_for_archives() {
        let sha = "a".repeat(64);
        let rel = ParsedRelease {
            latest_version: Some("0.3.2".into()),
            release_url: Some("https://github.com/invram-labs/invram-run/releases/tag/v0.3.2".into()),
            sha256_sums: BTreeMap::new(),
            assets: vec![ParsedReleaseAsset {
                name: "invram-run-v0.3.2-linux-x86_64.tar.gz".into(),
                download_url: Some(
                    "https://github.com/invram-labs/invram-run/releases/download/v0.3.2/invram-run-v0.3.2-linux-x86_64.tar.gz".into(),
                ),
                sha256: Some(sha.clone()),
            }],
        };
        let cand = build_update_candidate(
            "invram_run",
            "invram-run Native Runtime",
            Some("0.3.1".into()),
            Some(&rel),
            PUBLIC_HOME_URL,
            "linux-x86_64",
            Path::new("/tmp/sb-bin"),
            false,
        );
        assert!(cand.can_apply);
        assert!(cand.install_path.contains("invram_run-aaaaaaaaaaaa"));
        assert!(cand
            .command_preview
            .iter()
            .any(|line| line.contains("inspect archive entries") && line.contains("extract bundle")));
        assert!(cand
            .command_preview
            .iter()
            .any(|line| line.contains("POST /agent/runtime")));
    }

    #[test]
    fn summary_requires_a_comparable_tag_and_an_installable_build() {
        for tag in ["unknown", "vv1.2.3", "v1.2.3 extra"] {
            let release = parse_release_payload(&serde_json::json!({"tag_name": tag}).to_string()).unwrap();
            let offer = switchboard_candidate(Some(&release), PUBLIC_HOME_URL);
            assert!(!offer.update_available && !offer.can_apply);
            assert!(offer.note.unwrap().contains("Unknown release"));
        }
        let release = ParsedRelease { latest_version: Some("9.0.0".into()), ..Default::default() };
        let offer = switchboard_candidate(Some(&release), PUBLIC_HOME_URL);
        assert!(!offer.update_available && !offer.can_apply);
        assert!(offer.note.unwrap().contains("No compatible download"));
    }

    #[test]
    fn library_inspection_requires_positive_evidence() {
        assert!(!inspected_libraries(vec![]).1);
        for line in ["tool unavailable", "lib.so => not found", "libPython.so => /lib/python.so (0x123)"] {
            assert!(!inspected_libraries(vec![line.to_string()]).1);
        }
        for line in ["libc.so => /lib/libc.so (0x123)", "/usr/lib/libSystem.dylib (compatibility version 1.0)"] {
            assert!(inspected_libraries(vec![line.to_string()]).1);
        }
    }

    #[tokio::test]
    async fn pairing_retry_requires_the_original_verified_file_and_consumes_it_once() {
        use axum::{routing::post, Router};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let agent = Router::new().route("/agent/runtime", post(|Json(body): Json<Value>| async move {
            Json(serde_json::json!({
                "installed": true, "version": "2.0.0", "binary_path": body["binary_path"]
            }))
        }));
        let handle = tokio::spawn(async move { axum::serve(listener, agent).await.unwrap() });
        let state = GatewayState::new_with_profiles_path(crate::GatewayServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            local_agent_url: format!("http://{address}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        }, None);
        let path = std::env::temp_dir().join(format!("pairing-{}", Uuid::new_v4()));
        std::fs::write(&path, b"verified").unwrap();
        *state.pending_runtime.lock().await = Some(PendingRuntime {
            path: path.to_string_lossy().into_owned(),
            executable_sha256: compute_file_sha256(&path).unwrap(),
        });
        let retry = || retry_runtime_pairing(State(state.clone()));
        assert_eq!(fetch_local_runtime_status(&state).await.readiness, RuntimeReadiness::Staged);
        std::fs::write(&path, b"changed").unwrap();
        assert_eq!(retry().await.status(), StatusCode::CONFLICT);
        std::fs::write(&path, b"verified").unwrap();
        assert_eq!(retry().await.status(), StatusCode::OK);
        assert_eq!(retry().await.status(), StatusCode::CONFLICT);
        handle.abort();
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn runtime_status_routes_per_node_id_and_defaults_to_local() {
        use axum::body::Body;
        use axum::http::{header::AUTHORIZATION, HeaderMap, Request};
        use axum::routing::get;
        use axum::Router;
        use http_body_util::BodyExt;
        use serde_json::json;
        use switchboard_core::transport::TransportKind;
        use switchboard_core::ui_api::AddNodeRequest;
        use tokio::net::TcpListener;
        use tower::ServiceExt;

        use crate::{build_gateway_router_with_state, GatewayServerConfig};

        let tmp_bin = std::env::temp_dir().join(format!(
            "sw-runtime-status-test-{}.bin",
            Uuid::new_v4().simple()
        ));
        std::fs::write(&tmp_bin, b"local-invram-run-binary-fixture").expect("write temp bin");
        let expected_local_sha = compute_file_sha256(&tmp_bin).expect("hash temp bin");
        let tmp_bin_str = tmp_bin.to_string_lossy().to_string();

        let local_path_for_local = tmp_bin_str.clone();
        let local_agent = Router::new().route(
            "/agent/runtime",
            get(move || {
                let p = local_path_for_local.clone();
                async move {
                    Json(json!({
                        "installed": true,
                        "binary_path": p,
                        "version": "0.3.1",
                        "sha256": null,
                        "supports_multi_gpu": false
                    }))
                }
            }),
        );
        let local_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind local");
        let local_port = local_listener.local_addr().expect("local addr").port();
        let local_handle = tokio::spawn(async move {
            let _ = axum::serve(local_listener, local_agent).await;
        });

        let remote_token = "remote-runtime-status-token-0123456789";
        let local_path_for_remote = tmp_bin_str.clone();
        let remote_agent = Router::new().route(
            "/agent/runtime",
            get(move |headers: HeaderMap| {
                let p = local_path_for_remote.clone();
                async move {
                    let authed = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        == Some("Bearer remote-runtime-status-token-0123456789");
                    if !authed {
                        return (StatusCode::UNAUTHORIZED, Json(json!({ "installed": false })))
                            .into_response();
                    }
                    (
                        StatusCode::OK,
                        Json(json!({
                            "installed": true,
                            "binary_path": p,
                            "version": "0.3.4",
                            "sha256": null,
                            "supports_multi_gpu": true
                        })),
                    )
                        .into_response()
                }
            }),
        );
        let remote_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind remote");
        let remote_port = remote_listener.local_addr().expect("remote addr").port();
        let remote_handle = tokio::spawn(async move {
            let _ = axum::serve(remote_listener, remote_agent).await;
        });

        let state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            local_agent_url: format!("http://127.0.0.1:{local_port}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });
        let remote_entry = state
            .add_node(AddNodeRequest {
                name: "Remote Multi-GPU Rig".into(),
                transport: TransportKind::Lan,
                endpoint_url: Some(format!("http://127.0.0.1:{remote_port}")),
                bearer_token: Some(remote_token.into()),
                ssh_tunnel: None,
                tailscale_host: None,
            })
            .expect("add remote node");
        let remote_node_id = remote_entry.descriptor.node_id;
        let gw = build_gateway_router_with_state(state);

        // 1. Omitted `node_id` (and blank `node_id`) defaults to `"local"`, filling local disk SHA-256.
        for uri in ["/api/runtime/status", "/api/runtime/status?node_id=%20%20"] {
            let resp = gw
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).expect("req"))
                .await
                .expect("local runtime_status");
            assert_eq!(resp.status(), StatusCode::OK);
            let status: RuntimeStatusResponse = serde_json::from_slice(
                &resp.into_body().collect().await.expect("body").to_bytes(),
            )
            .expect("local json");
            assert!(status.installed);
            assert_eq!(status.version.as_deref(), Some("0.3.1"));
            assert!(!status.supports_multi_gpu);
            assert_eq!(status.sha256.as_deref(), Some(expected_local_sha.as_str()));
        }

        // 2. Explicit `?node_id=<remote>` queries the remote node's `/agent/runtime`
        //    and MUST NOT probe local disk when `sha256` is omitted by the remote agent.
        let remote_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runtime/status?node_id={remote_node_id}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("remote runtime_status");
        assert_eq!(remote_resp.status(), StatusCode::OK);
        let remote_status: RuntimeStatusResponse = serde_json::from_slice(
            &remote_resp
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("remote json");
        assert!(remote_status.installed);
        assert_eq!(remote_status.version.as_deref(), Some("0.3.4"));
        assert!(remote_status.supports_multi_gpu);
        assert_eq!(
            remote_status.sha256, None,
            "remote nodes must never probe local filesystem paths for sha256 fallback"
        );

        local_handle.abort();
        remote_handle.abort();
        let _ = std::fs::remove_file(&tmp_bin);
    }
}
