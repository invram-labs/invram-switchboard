//! LAN HTTP + Bearer transport validation and endpoint probing (`REQ-23`).

use std::time::{Duration, Instant};

use reqwest::header::AUTHORIZATION;
use switchboard_core::SwitchboardError;

const LAN_PROBE_TIMEOUT: Duration = Duration::from_millis(2000);

/// Validate and normalize a LAN/Tailscale Node Agent base endpoint URL.
///
/// Accepts `http://` or `https://` URLs with a non-empty host (trimming any
/// trailing `/`), and rejects control characters, whitespace, embedded
/// credentials (`user:pass@`), query/fragment suffixes, empty hosts, or
/// unsupported schemes.
pub fn validate_lan_endpoint_url(raw: &str) -> Result<String, SwitchboardError> {
    if raw.is_empty() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must not be empty".to_string(),
        });
    }

    if raw.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must not contain whitespace or control characters".to_string(),
        });
    }

    if raw.contains('?') || raw.contains('#') {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must not contain query parameters or fragments".to_string(),
        });
    }

    let (scheme, rest) = if let Some(after) = strip_ascii_prefix(raw, "http://") {
        ("http", after)
    } else if let Some(after) = strip_ascii_prefix(raw, "https://") {
        ("https", after)
    } else {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must use `http://` or `https://` scheme".to_string(),
        });
    };

    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };

    if authority.is_empty() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must include a non-empty host".to_string(),
        });
    }

    if authority.contains('@') {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL must not embed credentials (`user:pass@`)".to_string(),
        });
    }

    validate_authority(authority)?;

    if path.split('/').any(|seg| seg == "..") {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL path must not contain `..` segments".to_string(),
        });
    }

    let trimmed_path = path.trim_end_matches('/');
    Ok(format!("{scheme}://{authority}{trimmed_path}"))
}

/// Probe a remote Node Agent endpoint (`GET <base_url>/health`) and return
/// round-trip latency in milliseconds.
///
/// When `bearer_token` is supplied, validates header safety and sends
/// `Authorization: Bearer <token>`.
pub async fn probe_agent_endpoint(
    client: &reqwest::Client,
    base_url: &str,
    bearer_token: Option<&str>,
) -> Result<u64, SwitchboardError> {
    let normalized = validate_lan_endpoint_url(base_url)?;
    let url = format!("{normalized}/health");

    let mut req = client.get(&url).timeout(LAN_PROBE_TIMEOUT);
    if let Some(token) = bearer_token.map(str::trim).filter(|t| !t.is_empty()) {
        if token.chars().any(|ch| ch.is_control()) {
            return Err(SwitchboardError::InvalidFlag {
                flag: "bearer_token".to_string(),
                reason: "Bearer token must not contain control characters".to_string(),
            });
        }
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }

    let started = Instant::now();
    let resp = req
        .send()
        .await
        .map_err(|err| SwitchboardError::Upstream(format!("agent probe `{url}` failed: {err}")))?;

    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED {
        return Err(SwitchboardError::Unauthorized(format!(
            "agent `{normalized}` rejected Bearer token (HTTP 401)"
        )));
    }
    if !status.is_success() {
        return Err(SwitchboardError::Upstream(format!(
            "agent `{normalized}` returned HTTP {status}"
        )));
    }

    Ok(started.elapsed().as_millis() as u64)
}

fn strip_ascii_prefix<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    if input.len() < prefix.len() {
        return None;
    }
    let (head, tail) = input.split_at(prefix.len());
    head.eq_ignore_ascii_case(prefix).then_some(tail)
}

fn validate_authority(authority: &str) -> Result<(), SwitchboardError> {
    if authority.starts_with('[') {
        let close = authority.find(']').ok_or_else(|| {
            SwitchboardError::InvalidFlag {
                flag: "endpoint_url".to_string(),
                reason: "IPv6 host is missing closing `]`".to_string(),
            }
        })?;
        let host = &authority[1..close];
        if host.is_empty()
            || !host
                .chars()
                .all(|c| c.is_ascii_hexdigit() || matches!(c, ':' | '.'))
        {
            return Err(SwitchboardError::InvalidFlag {
                flag: "endpoint_url".to_string(),
                reason: "invalid IPv6 host in endpoint URL".to_string(),
            });
        }
        let remainder = &authority[close + 1..];
        if !remainder.is_empty() {
            let port_str = remainder.strip_prefix(':').ok_or_else(|| {
                SwitchboardError::InvalidFlag {
                    flag: "endpoint_url".to_string(),
                    reason: "unexpected characters after IPv6 host".to_string(),
                }
            })?;
            parse_nonzero_port(port_str)?;
        }
        return Ok(());
    }

    let (host, port_opt) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };

    if host.is_empty() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL host must not be empty".to_string(),
        });
    }

    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: format!("endpoint URL host `{host}` contains disallowed characters"),
        });
    }

    if let Some(port_str) = port_opt {
        parse_nonzero_port(port_str)?;
    }

    Ok(())
}

fn parse_nonzero_port(port_str: &str) -> Result<u16, SwitchboardError> {
    let port = port_str.parse::<u16>().map_err(|_| SwitchboardError::InvalidFlag {
        flag: "endpoint_url".to_string(),
        reason: format!("invalid port `{port_str}` in endpoint URL"),
    })?;
    if port == 0 {
        return Err(SwitchboardError::InvalidFlag {
            flag: "endpoint_url".to_string(),
            reason: "endpoint URL port must be non-zero".to_string(),
        });
    }
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    #[test]
    fn validate_lan_endpoint_url_accepts_clean_urls_and_trims_slashes() {
        assert_eq!(
            validate_lan_endpoint_url("http://192.168.1.42:8089/").expect("ok"),
            "http://192.168.1.42:8089"
        );
        assert_eq!(
            validate_lan_endpoint_url("https://gpu-rig.lan:8089///").expect("ok"),
            "https://gpu-rig.lan:8089"
        );
        assert_eq!(
            validate_lan_endpoint_url("http://[::1]:8089").expect("ok"),
            "http://[::1]:8089"
        );
    }

    #[test]
    fn validate_lan_endpoint_url_rejects_bad_schemes_creds_whitespace_and_empty_host() {
        for bad in [
            "",
            "ftp://192.168.1.2:8089",
            "http://",
            "http://:8089",
            "http://user:pass@192.168.1.2:8089",
            "http://192.168.1.2:8089/foo bar",
            "http://192.168.1.2:8089\n",
            "http://192.168.1.2:0",
            "http://192.168.1.2:8089?a=1",
            "http://192.168.1.2:8089#frag",
            "http://192.168.1.2:8089/a/../b",
        ] {
            assert!(
                matches!(
                    validate_lan_endpoint_url(bad),
                    Err(SwitchboardError::InvalidFlag { .. })
                ),
                "expected InvalidFlag for `{bad}`"
            );
        }
    }

    #[tokio::test]
    async fn probe_agent_endpoint_measures_latency_and_forwards_bearer() {
        let app = Router::new().route(
            "/health",
            get(|headers: axum::http::HeaderMap| async move {
                let auth = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                if auth == "Bearer expected-tok" {
                    (axum::http::StatusCode::OK, Json(json!({ "status": "ok" })))
                } else {
                    (
                        axum::http::StatusCode::UNAUTHORIZED,
                        Json(json!({ "error": "unauthorized" })),
                    )
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(0)
            .build()
            .expect("client");
        let base = format!("http://127.0.0.1:{}", addr.port());

        let latency = probe_agent_endpoint(&client, &base, Some("expected-tok"))
            .await
            .expect("probe ok");
        assert!(latency < 2000);

        let err = probe_agent_endpoint(&client, &base, Some("wrong-tok"))
            .await
            .expect_err("probe 401");
        assert!(matches!(err, SwitchboardError::Unauthorized(_)));

        handle.abort();
    }
}
