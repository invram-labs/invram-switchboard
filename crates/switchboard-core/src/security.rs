//! Security primitives: canonical `PathGuard` containment, constant-time
//! Bearer token comparison, CSPRNG token generation, and loopback detection
//! (`REQ-04`, `REQ-12`).

use std::net::IpAddr;
use std::path::{Path, PathBuf};

use crate::error::SwitchboardError;

/// Canonical directory containment guard enforcing that model and Engram paths
/// resolve strictly inside an explicit allow-list of root directories.
#[derive(Debug, Clone)]
pub struct PathGuard {
    canonical_roots: Vec<PathBuf>,
}

impl PathGuard {
    /// Build a `PathGuard` from a list of allow-listed root directories.
    ///
    /// Existing directories are canonicalized immediately; non-existent roots
    /// are ignored so resolution always fails closed.
    pub fn new(roots: impl IntoIterator<Item = PathBuf>) -> Self {
        let mut canonical_roots = Vec::new();
        for root in roots {
            if let Ok(canon) = std::fs::canonicalize(&root) {
                if canon.is_dir() && !canonical_roots.contains(&canon) {
                    canonical_roots.push(canon);
                }
            }
        }
        Self { canonical_roots }
    }

    /// Return the canonicalized allow-listed root directories.
    #[must_use]
    pub fn roots(&self) -> &[PathBuf] {
        &self.canonical_roots
    }

    /// Resolve `candidate` to its canonical filesystem path and verify it lies
    /// strictly inside at least one allow-listed root directory.
    ///
    /// Rejects `..` traversal, symlink escapes, non-existent paths, NUL bytes,
    /// and prefix tricks (because `Path::starts_with` matches whole path components).
    pub fn resolve_contained(&self, candidate: &Path) -> Result<PathBuf, SwitchboardError> {
        let candidate_display = candidate.display().to_string();

        if self.canonical_roots.is_empty() {
            return Err(SwitchboardError::PathTraversal {
                path: candidate_display,
                reason: "no allow-listed root directories are configured".to_string(),
            });
        }

        if let Some(s) = candidate.to_str() {
            if s.contains('\0') {
                return Err(SwitchboardError::PathTraversal {
                    path: candidate_display,
                    reason: "path contains NUL byte".to_string(),
                });
            }
        }

        let canonical_candidate =
            std::fs::canonicalize(candidate).map_err(|err| SwitchboardError::PathTraversal {
                path: candidate_display.clone(),
                reason: format!("failed to canonicalize path: {err}"),
            })?;

        if self
            .canonical_roots
            .iter()
            .any(|root| canonical_candidate.starts_with(root))
        {
            Ok(canonical_candidate)
        } else {
            Err(SwitchboardError::PathTraversal {
                path: candidate_display,
                reason: "resolved canonical path escapes allow-listed root directories".to_string(),
            })
        }
    }
}

/// Constant-time byte-slice equality check for Bearer token verification.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff: u8 = u8::from(a.len() != b.len());
    for i in 0..max_len {
        let lhs = a.get(i).copied().unwrap_or(0);
        let rhs = b.get(i).copied().unwrap_or(0);
        diff |= lhs ^ rhs;
    }
    std::hint::black_box(diff) == 0
}

/// Generate a cryptographically random 32-byte Bearer token encoded as 64 lowercase hex chars.
pub fn generate_bearer_token_hex() -> Result<String, SwitchboardError> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).map_err(|err| {
        SwitchboardError::Internal(format!("OS CSPRNG failed to generate token: {err}"))
    })?;
    Ok(hex::encode(bytes))
}

/// Returns `true` if `host` refers exclusively to a loopback interface
/// (`localhost`, `127.0.0.0/8`, `::1`, or `[::1]`).
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn path_guard_allows_contained_and_rejects_traversal_and_prefix_trick() {
        let root_dir = TempDir::new().expect("create allowed root");
        let outside_dir = TempDir::new().expect("create outside dir");

        let nested = root_dir.path().join("models");
        fs::create_dir_all(&nested).expect("create nested dir");
        let good_file = nested.join("demo.g8d");
        fs::write(&good_file, b"ok").expect("write good file");

        let outside_file = outside_dir.path().join("secret.bin");
        fs::write(&outside_file, b"secret").expect("write outside file");

        let guard = PathGuard::new([root_dir.path().to_path_buf()]);

        let resolved = guard
            .resolve_contained(&good_file)
            .expect("contained file accepted");
        assert!(resolved.ends_with("demo.g8d"));

        // Direct outside file rejected.
        assert!(guard.resolve_contained(&outside_file).is_err());

        // Traversal via .. rejected.
        let traversal = root_dir
            .path()
            .join("models")
            .join("..")
            .join("..")
            .join(
                outside_dir
                    .path()
                    .file_name()
                    .expect("outside dir name"),
            )
            .join("secret.bin");
        assert!(guard.resolve_contained(&traversal).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn path_guard_rejects_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root_dir = TempDir::new().expect("create allowed root");
        let outside_dir = TempDir::new().expect("create outside dir");
        let outside_file = outside_dir.path().join("secret.bin");
        fs::write(&outside_file, b"secret").expect("write outside file");

        let escape_link = root_dir.path().join("escape.bin");
        symlink(&outside_file, &escape_link).expect("create symlink");

        let guard = PathGuard::new([root_dir.path().to_path_buf()]);
        assert!(guard.resolve_contained(&escape_link).is_err());
    }

    #[test]
    fn constant_time_eq_and_token_generation_and_loopback() {
        assert!(constant_time_eq(b"abcdef", b"abcdef"));
        assert!(!constant_time_eq(b"abcdef", b"abcdeg"));
        assert!(!constant_time_eq(b"abcdef", b"abcde"));
        assert!(constant_time_eq(b"", b""));

        let t1 = generate_bearer_token_hex().expect("token 1");
        let t2 = generate_bearer_token_hex().expect("token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert_ne!(t1, t2);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));

        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.42"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));

        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("::"));
        assert!(!is_loopback_host("192.168.1.50"));
        assert!(!is_loopback_host("gpu-box.ts.net"));
        assert!(!is_loopback_host(""));
    }
}
