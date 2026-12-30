//! Unified error types and HTTP JSON error response payloads.

use http::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical error enumeration shared across all InVRAM Switchboard crates.
#[derive(Debug, Error)]
pub enum SwitchboardError {
    /// Port number violates Switchboard's port reservation or managed worker range.
    #[error("invalid port {port}: {reason}")]
    InvalidPort { port: u16, reason: String },

    /// CLI flag or runtime configuration value failed validation.
    #[error("invalid flag `{flag}`: {reason}")]
    InvalidFlag { flag: String, reason: String },

    /// Path escaped the canonical allow-listed root directory set.
    #[error("path traversal rejected for `{path}`: {reason}")]
    PathTraversal { path: String, reason: String },

    /// SSH tunnel specification failed strict argument-injection validation.
    #[error("invalid SSH target `{target}`: {reason}")]
    InvalidSshTarget { target: String, reason: String },

    /// Missing or invalid authentication credentials.
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    /// Requested slot, node, worker, preset, or resource was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Conflicting state or duplicate resource.
    #[error("conflict: {0}")]
    Conflict(String),

    /// VRAM or resource preflight check rejected the deployment.
    #[error("preflight rejected: {0}")]
    PreflightRejected(String),

    /// Request timed out waiting for a slot hot-swap or Engram reload to finish.
    #[error("grace queue timed out after {timeout_secs}s waiting for slot `{slot}`")]
    GraceQueueTimeout { timeout_secs: u64, slot: String },

    /// Downstream provider or remote Node Agent returned an error.
    #[error("upstream error: {0}")]
    Upstream(String),

    /// Underlying filesystem or network I/O failure.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// Unexpected internal error.
    #[error("internal error: {0}")]
    Internal(String),

    /// Route or feature is intentionally not yet implemented in the current phase.
    #[error("not implemented: {0}")]
    NotImplemented(String),
}

impl SwitchboardError {
    /// Map this error to its canonical HTTP status code.
    #[must_use]
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidPort { .. } | Self::InvalidFlag { .. } | Self::InvalidSshTarget { .. } => {
                StatusCode::BAD_REQUEST
            }
            Self::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            Self::PathTraversal { .. } => StatusCode::FORBIDDEN,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) | Self::PreflightRejected(_) => StatusCode::CONFLICT,
            Self::GraceQueueTimeout { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Upstream(_) => StatusCode::BAD_GATEWAY,
            Self::Io(_) | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
        }
    }

    /// Stable machine-readable error code string.
    #[must_use]
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::InvalidPort { .. } => "invalid_port",
            Self::InvalidFlag { .. } => "invalid_flag",
            Self::PathTraversal { .. } => "path_traversal",
            Self::InvalidSshTarget { .. } => "invalid_ssh_target",
            Self::Unauthorized(_) => "unauthorized",
            Self::NotFound(_) => "not_found",
            Self::Conflict(_) => "conflict",
            Self::PreflightRejected(_) => "preflight_rejected",
            Self::GraceQueueTimeout { .. } => "grace_queue_timeout",
            Self::Upstream(_) => "upstream_error",
            Self::Io(_) => "io_error",
            Self::Internal(_) => "internal_error",
            Self::NotImplemented(_) => "not_implemented",
        }
    }

    /// Convert this error into a typed JSON API error payload.
    #[must_use]
    pub fn to_api_error(&self) -> ApiErrorResponse {
        ApiErrorResponse::new(self.error_code(), self.error_code(), self.to_string())
    }
}

/// Inner body of a JSON API error envelope (OpenAI & Anthropic compatible).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub code: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

/// Standard JSON error envelope returned by Gateway and Node Agent routes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiErrorResponse {
    pub error: ApiErrorBody,
}

impl ApiErrorResponse {
    /// Construct a new typed error response.
    #[must_use]
    pub fn new(
        code: impl Into<String>,
        error_type: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            error: ApiErrorBody {
                code: code.into(),
                error_type: error_type.into(),
                message: message.into(),
            },
        }
    }

    /// Construct a `501 Not Implemented` JSON payload for an unimplemented route.
    #[must_use]
    pub fn not_implemented(route: impl Into<String>) -> Self {
        let route_str = route.into();
        Self::new(
            "not_implemented",
            "not_implemented",
            format!("route `{route_str}` is reserved and not implemented in this phase"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_status_codes_match_security_contract() {
        assert_eq!(
            SwitchboardError::Unauthorized("missing token".into()).status_code(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            SwitchboardError::PathTraversal {
                path: "../secret".into(),
                reason: "outside root".into(),
            }
            .status_code(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            SwitchboardError::InvalidSshTarget {
                target: "-oProxyCommand=x".into(),
                reason: "leading dash".into(),
            }
            .status_code(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            SwitchboardError::NotImplemented("/v1/messages".into()).status_code(),
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[test]
    fn api_error_response_serializes_expected_shape() {
        let payload = ApiErrorResponse::not_implemented("/v1/chat/completions");
        let json = serde_json::to_value(&payload).expect("serialize ApiErrorResponse");
        assert_eq!(json["error"]["code"], "not_implemented");
        assert_eq!(json["error"]["type"], "not_implemented");
        assert!(json["error"]["message"]
            .as_str()
            .expect("message string")
            .contains("/v1/chat/completions"));
    }
}
