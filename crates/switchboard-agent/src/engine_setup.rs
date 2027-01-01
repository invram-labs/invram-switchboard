//! An operator requests a review on one node, then approves those exact bytes.
//! The node owns the source, target platform, install directory and one-use receipt.
use axum::{
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Extension, Json,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};
use switchboard_core::ApiErrorResponse;
use tokio::sync::Mutex;
use uuid::Uuid;

use super::{installer::*, AgentRuntimeStatusResponse, AgentState, RegisterRuntimeRequest};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum EngineAction {
    Preview {},
    Install {
        review_id: String,
        expected_sha256: String,
        license_sha256: String,
        user_approved: bool,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EngineReview {
    pub platform: String,
    pub candidate: UpdateCandidate,
    pub license: String,
    pub license_sha256: String,
    pub review_id: String,
}

pub(super) struct Pending {
    opened: Instant,
    current: AgentRuntimeStatusResponse,
    review: EngineReview,
}

// A single agent can be used by its own dashboard and several remote ones.
// Only commits are exclusive. Bound memory even when users leave dialogs open.
pub(super) type SetupSlot = Arc<Mutex<VecDeque<Pending>>>;
const REVIEW_TTL: Duration = Duration::from_secs(600);
const MAX_REVIEWS: usize = 16;

fn failure(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(ApiErrorResponse::new(
            "engine_setup",
            "engine_setup",
            message,
        )),
    )
        .into_response()
}

// Test fixtures can only be enabled by the operator on the target computer.
// A gateway request never supplies the release source, a path, or a command.
fn test_url(url: &str) -> bool {
    url.starts_with("http://") && is_allowed_download_url(url)
}

fn release_source() -> String {
    std::env::var("SWITCHBOARD_RUNTIME_UPDATE_URL")
        .ok()
        .filter(|url| test_url(url))
        .unwrap_or_else(|| DEFAULT_RUNTIME_UPDATE_URL.to_string())
}

fn asset_is_official(url: &str, version: &str, name: &str) -> bool {
    is_valid_asset_name(name)
        && is_allowed_download_url(url)
        && (url
            == format!(
                "https://github.com/invram-labs/invram-run/releases/download/v{version}/{name}"
            )
            || test_url(url))
}

async fn review_engine(current: &AgentRuntimeStatusResponse) -> Result<EngineReview, String> {
    let raw = fetch_release_json_via_curl(&release_source()).await
        .map_err(|e| format!("This computer could not check the official engine release. Check its network and curl installation. {e}"))?;
    let release = parse_release_payload(&raw)?;
    let platform = current_platform_target();
    let candidate = build_update_candidate(
        "invram_run",
        "InVRAM Inference Engine",
        current.version.clone(),
        Some(&release),
        "https://github.com/invram-labs/invram-run/releases",
        platform,
        &resolve_runtime_install_dir(),
        !current.installed,
    );
    let mut review = EngineReview {
        platform: platform.to_owned(),
        candidate,
        license: String::new(),
        license_sha256: String::new(),
        review_id: String::new(),
    };
    if !review.candidate.can_apply {
        return Ok(review);
    }
    let version = review
        .candidate
        .latest_version
        .as_deref()
        .ok_or("Missing engine version.")?;
    if !asset_is_official(
        &review.candidate.download_url,
        version,
        &review.candidate.asset_name,
    ) {
        return Err("The engine package does not match the official release.".into());
    }
    let url = release
        .assets
        .iter()
        .find(|a| a.name == "LICENSE")
        .and_then(|a| a.download_url.as_deref())
        .filter(|url| asset_is_official(url, version, "LICENSE"))
        .ok_or("The official engine license is missing. Installation is unavailable.")?;
    let license = fetch_license_via_curl(url).await?;
    let digest = hex::encode(Sha256::digest(license.as_bytes()));
    if license.trim().is_empty() || release.sha256_sums.get("LICENSE") != Some(&digest) {
        return Err("The engine license could not be verified. Nothing was installed.".into());
    }
    review.license = license;
    review.license_sha256 = digest;
    review.review_id = Uuid::new_v4().to_string();
    Ok(review)
}

pub(super) async fn setup(
    State(state): State<AgentState>,
    Extension(slot): Extension<SetupSlot>,
    headers: HeaderMap,
    Json(action): Json<EngineAction>,
) -> Response {
    // Browsers must use the origin-checked dashboard API, never the node port.
    if headers.contains_key(header::ORIGIN) {
        return failure(
            StatusCode::FORBIDDEN,
            "Use the Switchboard dashboard to install an engine.",
        );
    }
    match action {
        EngineAction::Preview {} => {
            state.refresh_auto_discovery_if_due().await;
            let current = super::collect_runtime_status(&state).await;
            let review = match review_engine(&current).await {
                Ok(r) => r,
                Err(e) => return failure(StatusCode::BAD_GATEWAY, e),
            };
            let response = Json(&review).into_response();
            if review.candidate.can_apply {
                let mut pending = slot.lock().await;
                pending.retain(|item| item.opened.elapsed() < REVIEW_TTL);
                if pending.len() >= MAX_REVIEWS {
                    pending.pop_front();
                }
                pending.push_back(Pending {
                    opened: Instant::now(),
                    current,
                    review,
                });
            }
            response
        }
        EngineAction::Install {
            review_id,
            expected_sha256,
            license_sha256,
            user_approved,
        } => {
            if !user_approved {
                return failure(
                    StatusCode::FORBIDDEN,
                    "Approve the engine download and license first.",
                );
            }
            let Ok(mut pending) = slot.try_lock() else {
                return failure(
                    StatusCode::CONFLICT,
                    "Engine setup is in progress on this computer. Check again after it finishes.",
                );
            };
            let Some(plan) = pending.iter().find(|p| {
                p.opened.elapsed() < REVIEW_TTL
                    && p.review.review_id == review_id
                    && p.review.license_sha256 == license_sha256
                    && p.review.candidate.expected_sha256.as_ref() == Some(&expected_sha256)
            }) else {
                return failure(
                    StatusCode::CONFLICT,
                    "The review expired or changed. Review the download again on this computer.",
                );
            };
            let now = super::collect_runtime_status(&state).await;
            if now.binary_path != plan.current.binary_path || now.version != plan.current.version {
                return failure(
                    StatusCode::CONFLICT,
                    "The installed engine changed. Check for updates again.",
                );
            }
            let candidate = &plan.review.candidate;
            let (path, _) = match install_verified(
                "invram_run",
                &candidate.asset_name,
                &candidate.download_url,
                &expected_sha256,
            )
            .await
            {
                Ok(value) => value,
                Err(e) => return e,
            };
            let actual = super::probe_runtime_version(&path).await;
            if actual.as_deref().and_then(version_token) != candidate.latest_version.as_deref()
                || actual.is_none()
            {
                return failure(StatusCode::UNPROCESSABLE_ENTITY,"The installed engine failed its version check. Check OS support and permissions.");
            }
            pending.clear();
            super::agent_runtime_register(
                State(state),
                Json(RegisterRuntimeRequest {
                    binary_path: path.display().to_string(),
                }),
            )
            .await
        }
    }
}
