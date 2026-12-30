//! Cross-platform 3-OS allow-listed native terminal launcher (`REQ-21`).
//!
//! Launches a pre-wired terminal exporting `OPENAI_BASE_URL`,
//! `ANTHROPIC_BASE_URL`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and optional
//! `SWITCHBOARD_SLOT` strictly via `Command::envs` (ZERO shell interpolation).

use std::collections::BTreeMap;
use std::process::Command;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use switchboard_core::routing::SlotAlias;
use switchboard_core::ui_api::{LaunchTerminalRequest, LaunchTerminalResponse};
use switchboard_core::SwitchboardError;

use crate::state::{gateway_error_response, GatewayState};

/// Allow-listed Linux terminal emulators.
pub const LINUX_TERMINALS: &[&str] = &[
    "gnome-terminal",
    "konsole",
    "kitty",
    "alacritty",
    "xterm",
];

/// Allow-listed macOS terminal applications.
pub const MACOS_TERMINALS: &[&str] = &["Terminal.app", "iTerm2"];

/// Allow-listed Windows terminal executables.
pub const WINDOWS_TERMINALS: &[&str] = &["wt.exe", "powershell.exe", "pwsh.exe"];

/// Build the exact pre-wired Switchboard environment variables map.
#[must_use]
pub fn build_exported_env(gateway_port: u16, slot: Option<SlotAlias>) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert(
        "OPENAI_BASE_URL".to_string(),
        format!("http://127.0.0.1:{gateway_port}/v1"),
    );
    env.insert(
        "ANTHROPIC_BASE_URL".to_string(),
        format!("http://127.0.0.1:{gateway_port}"),
    );
    env.insert("OPENAI_API_KEY".to_string(), "invram-local".to_string());
    env.insert("ANTHROPIC_API_KEY".to_string(), "invram-local".to_string());
    if let Some(s) = slot {
        env.insert("SWITCHBOARD_SLOT".to_string(), s.as_str().to_string());
    }
    env
}

/// Validate `preferred_terminal` against the OS allow-list, rejecting any
/// unknown binary or shell metacharacters with `SwitchboardError::InvalidFlag`.
pub fn validate_preferred_terminal(
    os: &str,
    preferred: Option<&str>,
) -> Result<Option<&'static str>, SwitchboardError> {
    let Some(raw) = preferred.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };

    let allow_list: &[&'static str] = match os {
        "linux" => LINUX_TERMINALS,
        "macos" => MACOS_TERMINALS,
        "windows" => WINDOWS_TERMINALS,
        _ => LINUX_TERMINALS,
    };

    for &candidate in allow_list {
        if raw.eq_ignore_ascii_case(candidate) {
            return Ok(Some(candidate));
        }
    }

    Err(SwitchboardError::InvalidFlag {
        flag: "preferred_terminal".to_string(),
        reason: format!(
            "terminal `{raw}` is not in the {os} allow-list ({})",
            allow_list.join(", ")
        ),
    })
}

/// Returns `true` when GUI terminal spawning must be suppressed (unit tests,
/// Cargo integration test harnesses, or explicit `SWITCHBOARD_NO_GUI_TERMINAL=1`).
pub(crate) fn is_gui_terminal_suppressed() -> bool {
    if cfg!(test) {
        return true;
    }
    if std::env::var_os("SWITCHBOARD_NO_GUI_TERMINAL").is_some_and(|v| {
        v.to_str()
            .map(str::trim)
            .is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("true"))
    }) {
        return true;
    }
    std::env::current_exe()
        .ok()
        .is_some_and(|exe| is_cargo_test_exe(&exe))
}

fn is_cargo_test_exe(exe: &std::path::Path) -> bool {
    let stem = exe
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if stem.starts_with("switchboard") || stem.starts_with("invram-switchboard") {
        return false;
    }
    let parent_name = exe
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str());
    if parent_name == Some("deps") {
        return true;
    }
    if parent_name == Some("out") {
        return exe
            .ancestors()
            .skip(2)
            .any(|a| a.file_name().and_then(|n| n.to_str()) == Some("build"));
    }
    false
}

/// `POST /api/launch-terminal` — launch an allow-listed native terminal with
/// pre-wired Switchboard API environment variables (`REQ-21`).
pub async fn launch_terminal(
    State(state): State<GatewayState>,
    Json(req): Json<LaunchTerminalRequest>,
) -> Response {
    let os = std::env::consts::OS;
    let preferred = match validate_preferred_terminal(os, req.preferred_terminal.as_deref()) {
        Ok(val) => val,
        Err(err) => return gateway_error_response(err),
    };

    let exported_env = build_exported_env(state.config.port, req.slot);
    if is_gui_terminal_suppressed() {
        let resp = LaunchTerminalResponse {
            launched: false,
            terminal: preferred.unwrap_or("dry-run").to_string(),
            os: os.to_string(),
            exported_env,
            message: "GUI terminal spawn suppressed during automated test run.".to_string(),
        };
        return (StatusCode::OK, Json(resp)).into_response();
    }

    let resp = launch_native_terminal(preferred, exported_env);
    (StatusCode::OK, Json(resp)).into_response()
}

fn reap_child(mut child: std::process::Child) {
    let _ = std::thread::Builder::new()
        .name("terminal-reaper".to_string())
        .spawn(move || {
            let _ = child.wait();
        });
}

#[cfg(target_os = "linux")]
fn launch_native_terminal(
    preferred: Option<&'static str>,
    exported_env: BTreeMap<String, String>,
) -> LaunchTerminalResponse {
    let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());

    if !has_display {
        return LaunchTerminalResponse {
            launched: false,
            terminal: preferred.unwrap_or("none").to_string(),
            os: "linux".to_string(),
            exported_env,
            message: "No GUI display detected (DISPLAY/WAYLAND_DISPLAY unset); copy and export the provided environment variables in your shell.".to_string(),
        };
    }

    let candidates: Vec<&'static str> = match preferred {
        Some(bin) => vec![bin],
        None => LINUX_TERMINALS.to_vec(),
    };

    for bin in &candidates {
        if !binary_on_path(bin) {
            continue;
        }
        let mut cmd = Command::new(bin);
        cmd.envs(&exported_env);
        match cmd.spawn() {
            Ok(child) => {
                reap_child(child);
                return LaunchTerminalResponse {
                    launched: true,
                    terminal: (*bin).to_string(),
                    os: "linux".to_string(),
                    exported_env,
                    message: format!("Launched `{bin}` with pre-wired Switchboard API environment."),
                };
            }
            Err(err) => {
                tracing::debug!(terminal = bin, error = %err, "failed to launch linux terminal");
            }
        }
    }

    LaunchTerminalResponse {
        launched: false,
        terminal: preferred.unwrap_or("none").to_string(),
        os: "linux".to_string(),
        exported_env,
        message: "No allow-listed Linux terminal emulator was found on PATH; export the provided environment variables in your shell.".to_string(),
    }
}

#[cfg(target_os = "macos")]
fn launch_native_terminal(
    preferred: Option<&'static str>,
    exported_env: BTreeMap<String, String>,
) -> LaunchTerminalResponse {
    let candidates: Vec<&'static str> = match preferred {
        Some(app) => vec![app],
        None => MACOS_TERMINALS.to_vec(),
    };

    for app in &candidates {
        let app_name = match *app {
            "Terminal.app" => "Terminal",
            "iTerm2" => "iTerm",
            other => other,
        };
        let mut cmd = Command::new("open");
        cmd.arg("-n").args(["-a", app_name]).envs(&exported_env);
        for (k, v) in &exported_env {
            cmd.args(["--env", &format!("{k}={v}")]);
        }
        match cmd.spawn() {
            Ok(child) => {
                reap_child(child);
                return LaunchTerminalResponse {
                    launched: true,
                    terminal: (*app).to_string(),
                    os: "macos".to_string(),
                    exported_env,
                    message: format!("Launched `{app}` with pre-wired Switchboard API environment."),
                };
            }
            Err(err) => {
                tracing::debug!(terminal = app, error = %err, "failed to launch macOS terminal");
            }
        }
    }

    LaunchTerminalResponse {
        launched: false,
        terminal: preferred.unwrap_or("none").to_string(),
        os: "macos".to_string(),
        exported_env,
        message: "Could not launch Terminal.app or iTerm2; export the provided environment variables in your shell.".to_string(),
    }
}

#[cfg(windows)]
fn launch_native_terminal(
    preferred: Option<&'static str>,
    exported_env: BTreeMap<String, String>,
) -> LaunchTerminalResponse {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;

    let candidates: Vec<&'static str> = match preferred {
        Some(bin) => vec![bin],
        None => WINDOWS_TERMINALS.to_vec(),
    };

    for bin in &candidates {
        let mut cmd = Command::new(bin);
        cmd.envs(&exported_env);
        if *bin == "wt.exe" {
            cmd.creation_flags(CREATE_NO_WINDOW);
        } else {
            cmd.creation_flags(CREATE_NEW_CONSOLE);
            cmd.arg("-NoExit");
        }
        match cmd.spawn() {
            Ok(child) => {
                reap_child(child);
                return LaunchTerminalResponse {
                    launched: true,
                    terminal: (*bin).to_string(),
                    os: "windows".to_string(),
                    exported_env,
                    message: format!("Launched `{bin}` with pre-wired Switchboard API environment."),
                };
            }
            Err(err) => {
                tracing::debug!(terminal = bin, error = %err, "failed to launch Windows terminal");
            }
        }
    }

    LaunchTerminalResponse {
        launched: false,
        terminal: preferred.unwrap_or("none").to_string(),
        os: "windows".to_string(),
        exported_env,
        message: "Could not launch Windows Terminal or PowerShell; set the provided environment variables in your shell.".to_string(),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn launch_native_terminal(
    preferred: Option<&'static str>,
    exported_env: BTreeMap<String, String>,
) -> LaunchTerminalResponse {
    LaunchTerminalResponse {
        launched: false,
        terminal: preferred.unwrap_or("none").to_string(),
        os: std::env::consts::OS.to_string(),
        exported_env,
        message: "Unsupported OS for native terminal launch; export the provided environment variables manually.".to_string(),
    }
}

#[cfg(target_os = "linux")]
fn binary_on_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| {
        let full = dir.join(bin);
        full.is_file()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_env_contains_exact_openai_and_anthropic_vars() {
        let env = build_exported_env(8088, Some(SlotAlias::Coder));
        assert_eq!(env.get("OPENAI_BASE_URL").map(String::as_str), Some("http://127.0.0.1:8088/v1"));
        assert_eq!(env.get("ANTHROPIC_BASE_URL").map(String::as_str), Some("http://127.0.0.1:8088"));
        assert_eq!(env.get("OPENAI_API_KEY").map(String::as_str), Some("invram-local"));
        assert_eq!(env.get("ANTHROPIC_API_KEY").map(String::as_str), Some("invram-local"));
        assert_eq!(env.get("SWITCHBOARD_SLOT").map(String::as_str), Some("coder"));

        let env_no_slot = build_exported_env(9090, None);
        assert!(!env_no_slot.contains_key("SWITCHBOARD_SLOT"));
        assert_eq!(
            env_no_slot.get("OPENAI_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:9090/v1")
        );
    }

    #[test]
    fn allow_list_accepts_known_terminals_and_rejects_injection() {
        assert_eq!(
            validate_preferred_terminal("linux", Some("kitty")).expect("kitty"),
            Some("kitty")
        );
        assert_eq!(
            validate_preferred_terminal("macos", Some("Terminal.app")).expect("terminal"),
            Some("Terminal.app")
        );
        assert_eq!(
            validate_preferred_terminal("windows", Some("wt.exe")).expect("wt"),
            Some("wt.exe")
        );
        assert_eq!(validate_preferred_terminal("linux", None).expect("none"), None);

        for bad in [
            "bash",
            "sh -c id",
            "gnome-terminal; id",
            "/bin/sh",
            "cmd.exe",
            "xterm && rm -rf /",
        ] {
            assert!(
                validate_preferred_terminal("linux", Some(bad)).is_err(),
                "expected rejection for `{bad}`"
            );
            assert!(
                validate_preferred_terminal("windows", Some(bad)).is_err(),
                "expected rejection for `{bad}`"
            );
        }
    }

    #[tokio::test]
    async fn gui_terminal_spawn_is_suppressed_under_tests() {
        use axum::body::Body;
        use axum::http::{header, Method, Request};
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        assert!(
            is_gui_terminal_suppressed(),
            "is_gui_terminal_suppressed must be true under cfg(test)"
        );
        assert!(is_cargo_test_exe(std::path::Path::new(
            "/repo/target/debug/deps/phase2_features_qa-abcdef0123456789"
        )));
        assert!(is_cargo_test_exe(std::path::Path::new(
            "/repo/target/debug/build/invram-switchboard/abc/out/phase2_features_qa-abc"
        )));
        assert!(!is_cargo_test_exe(std::path::Path::new(
            "/repo/target/release/switchboard"
        )));
        assert!(!is_cargo_test_exe(std::path::Path::new(
            "/repo/target/debug/deps/switchboard-1234"
        )));
        assert!(!is_cargo_test_exe(std::path::Path::new(
            "/repo/target/release/invram-switchboard"
        )));

        let app = crate::build_gateway_router(crate::GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            local_agent_url: "http://127.0.0.1:1".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/launch-terminal")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"slot":"coder"}"#))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let parsed: LaunchTerminalResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("launch terminal json");
        assert!(!parsed.launched);
        assert_eq!(parsed.terminal, "dry-run");
        assert_eq!(
            parsed.exported_env.get("SWITCHBOARD_SLOT").map(String::as_str),
            Some("coder")
        );
    }
}
