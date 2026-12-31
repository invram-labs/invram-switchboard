//! Phase 3 Release Packaging, Metadata Contracts & Env-Gated Live `:8088` Silicon E2E QA
//! (`REQ-30`..`REQ-34`, `ORD-001`..`ORD-017`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use axum::http::{header, StatusCode};
use axum::routing::get;
use axum::{Json, Router};
use invram_switchboard::core::agent_api::{
    AgentStatusResponse, DeployRequest, DeployResponse, PreflightLevel, ProbeRequest,
    ProbeResponse, UnloadResponse, VramPreflightRequest, VramPreflightResponse, WorkerState,
};
use invram_switchboard::core::constants::{
    AGENT_DEFAULT_PORT, GATEWAY_DEFAULT_PORT, MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN,
    UI_CSP_HEADER,
};
use invram_switchboard::core::invram_flags::{EngramMode, EngramSelection};
use invram_switchboard::core::provider::ProviderKind;
use invram_switchboard::core::routing::{SlotAlias, SlotBinding};
use invram_switchboard::core::ui_api::{
    FleetSnapshotResponse, GatewayHealthResponse, UpdateCheckResponse,
};
use invram_switchboard::gateway::api_handlers::{ParkWorkerResponse, ParkedWorkersResponse};
use invram_switchboard::gateway::presets::{ProfileActivateResponse, ProfilePauseResponse};
use invram_switchboard::gateway::updates::RuntimeStatusResponse;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;

struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child }
    }

    fn kill_and_wait(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

fn free_loopback_port() -> u16 {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

async fn spawn_axum(router: Router) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (port, handle)
}

fn extract_anthropic_sse_events(sse_text: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    let mut current_event: Option<String> = None;

    for raw_line in sse_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(ev) = line.strip_prefix("event: ") {
            current_event = Some(ev.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(parsed) = serde_json::from_str::<Value>(data.trim()) {
                let ev_name = current_event
                    .take()
                    .unwrap_or_else(|| parsed["type"].as_str().unwrap_or("").to_string());
                events.push((ev_name, parsed));
            }
        }
    }

    events
}

fn strip_think_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(start) = out.find("<think>") {
        if let Some(rel_end) = out[start + 7..].find("</think>") {
            let end = start + 7 + rel_end + 8;
            out.replace_range(start..end, "");
        } else {
            out.truncate(start);
            break;
        }
    }
    out
}

fn extract_openai_sse_reply_text(sse_text: &str) -> String {
    let mut combined = String::new();
    for raw_line in sse_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let trimmed = data.trim();
        if trimmed == "[DONE]" {
            continue;
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if let Some(piece) = parsed["choices"][0]["delta"]["content"].as_str() {
                combined.push_str(piece);
            }
        }
    }
    strip_think_blocks(&combined)
}

fn extract_anthropic_sse_reply_text(events: &[(String, Value)]) -> String {
    let mut combined = String::new();
    for (name, payload) in events {
        if name == "content_block_delta" && payload["delta"]["type"].as_str() == Some("text_delta")
        {
            if let Some(piece) = payload["delta"]["text"].as_str() {
                combined.push_str(piece);
            }
        }
    }
    strip_think_blocks(&combined)
}

fn extract_anthropic_json_reply_text(resp_json: &Value) -> String {
    let mut combined = String::new();
    if let Some(blocks) = resp_json["content"].as_array() {
        for b in blocks {
            if b["type"].as_str() == Some("text") {
                if let Some(piece) = b["text"].as_str() {
                    combined.push_str(piece);
                }
            }
        }
    }
    strip_think_blocks(&combined)
}

fn write_synthetic_modular_engram(dir: &Path, stem: &str) -> PathBuf {
    let bin_path = dir.join(format!("{stem}.bin"));
    let meta_path = dir.join(format!("{stem}_meta.json"));

    let n: usize = 16;
    let d: usize = 8;
    let mut buf = vec![0u8; 8192];

    for i in 0..n {
        for j in 0..d {
            let val = ((i as i32 + 1) * (j as i32 + 1) - 20) as i8;
            buf[i * d + j] = val as u8;
        }
    }
    // fp16 1.0 = 0x3C00 little-endian at offset 4096
    for i in 0..n {
        let off = 4096 + i * 2;
        buf[off] = 0x00;
        buf[off + 1] = 0x3C;
    }

    fs::write(&bin_path, &buf).expect("write synthetic engram bin");
    let meta = r#"{"format":"modular_engram_v1","mode":"dense_int8","index_mode":"modulo","engram_kind":"coding_bigram","hash_mult":1000003,"dim":8,"n_stored":16,"num_logical_rows":16,"n_groups":1,"sections":{"rows_q":{"offset":0,"nbytes":128},"rows_scale":{"offset":4096,"nbytes":32}}}"#;
    fs::write(&meta_path, meta).expect("write synthetic engram meta");
    bin_path
}

async fn wait_for_health(client: &reqwest::Client, url: &str) {
    for _ in 0..80 {
        if client
            .get(url)
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("timed out waiting for health endpoint: {url}");
}

#[test]
fn release_notices_track_the_lockfile_and_both_archives() {
    use invram_switchboard::gateway::updates::compute_file_sha256;

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let notices = fs::read_to_string(root.join("THIRD-PARTY-NOTICES.txt")).unwrap();
    let digest = compute_file_sha256(&root.join("Cargo.lock")).unwrap();
    assert!(notices.contains(&format!("Cargo.lock SHA-256  {digest}")));
    for credit in [
        "Axum Contributors",
        "Tokio Contributors",
        "Carl Lerche",
        "LICENSE.httprouter",
        "Julien Schmidt",
        "Redistributions in binary form must reproduce",
        "src/spin/LICENSE",
        "LICENSE-UNICODE",
    ] {
        assert!(notices.contains(credit), "missing upstream notice {credit}");
    }
    let workflow = fs::read_to_string(root.join(".github/workflows/release.yml")).unwrap();
    assert!(workflow.contains("cp LICENSE README.md THIRD-PARTY-NOTICES.txt"));
    assert!(workflow.contains(r#"Copy-Item "THIRD-PARTY-NOTICES.txt""#));
    let verifier = fs::read_to_string(root.join(".github/scripts/verify_release.py")).unwrap();
    assert!(verifier.contains("z.read(member) == expected_bytes"));
    assert!(verifier.contains("t.extractfile(member).read() == expected_bytes"));
}

/// Deterministic Phase 3 packaging, license, README receipt-honesty, and 3-OS workflow contract test.
#[test]
fn qa_phase3_packaging_and_release_metadata_contracts() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. Root Cargo.toml metadata (`ORD-017`).
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    assert!(
        cargo_toml.contains("license = \"LicenseRef-InVRAM-Free-Local-Source-Available\""),
        "Cargo.toml must declare non-converting InVRAM license identifier"
    );
    assert!(
        cargo_toml.contains("repository = \"https://github.com/invram-labs/invram-switchboard\""),
        "Cargo.toml must declare public repository URL"
    );

    // 2. Non-Converting LICENSE (`ORD-004`, `ORD-006`, `ORD-017`).
    let license = fs::read_to_string(root.join("LICENSE")).expect("read LICENSE");
    assert!(license.contains("InVRAM Labs Free Local / Source-Available & Binary License"));
    assert!(license.contains("LicenseRef-InVRAM-Free-Local-Source-Available"));
    assert!(license.contains("Patent Pending"));
    assert!(license.contains("https://invram.ai"));
    assert!(license.contains("enterprise@invram.ai"));
    assert!(
        license.contains("NO Apache-2.0") || license.contains("No Apache-2.0"),
        "LICENSE must explicitly disclaim Apache-2.0 patent grants"
    );

    // 3. Public README.md (`ORD-004`, `ORD-006`, `ORD-017`).
    let readme = fs::read_to_string(root.join("README.md")).expect("read README.md");
    assert!(readme.contains("A Harness Before Your Harness"));
    assert!(readme.contains("Patent Pending"));
    assert!(readme.contains("https://invram.ai"));
    assert!(readme.contains("https://huggingface.co/InVRAM-Labs"));
    assert!(readme.contains("enterprise@invram.ai"));
    assert!(
        readme.contains("Experimental"),
        "README.md must explicitly mark cross-compiled Windows build as Experimental"
    );

    // 4. 3-OS GitHub Actions CI & Release workflows (`REQ-34`, `ORD-017`).
    let ci_yml = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read ci.yml");
    assert!(ci_yml.contains("cargo clippy --workspace --all-targets"));
    assert!(ci_yml.contains("cargo test --workspace"));
    assert!(ci_yml.contains("ubuntu-latest"));
    assert!(ci_yml.contains("macos-latest"));
    assert!(ci_yml.contains("windows-latest"));

    let release_yml =
        fs::read_to_string(root.join(".github/workflows/release.yml")).expect("read release.yml");
    for target in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ] {
        assert!(
            release_yml.contains(target),
            "release.yml missing target `{target}`"
        );
    }
    for required in [
        "workflow_dispatch:",
        "contents: read",
        "approved_commit:",
        "approved_manifest_sha256:",
        "approved_notes_sha256:",
        "APPROVED_NOTES:",
        "verify-published:",
        ".github/scripts/verify_release.py verify-published",
    ] {
        assert!(release_yml.contains(required), "missing release check {required}");
    }
    let verifier = fs::read_to_string(root.join(".github/scripts/verify_release.py")).unwrap();
    for required in [
        "verify-draft",
        "SHA256SUMS.txt",
        "Release notes differ from the approved text",
        "Missing Windows experimental warning",
        "head == commit",
        "release[\"draft\"] is draft",
    ] {
        assert!(verifier.contains(required), "missing verifier check {required}");
    }
    for unsafe_publish in ["contents: write", "push:", "action-gh-release", "draft: false"] {
        assert!(!release_yml.contains(unsafe_publish), "release workflow must remain read-only");
    }
    assert!(readme.contains("1.89 or newer"));
    assert!(!readme.contains("Rust 1.80"));
}

/// Env-gated LIVE SILICON Phase 3 E2E test against real compiled `switchboard up` +
/// real `invram-run` on local GPU 0 (`REQ-30`, `REQ-31`, `REQ-32`).
///
/// Activated only when BOTH `SWITCHBOARD_INVRAM_BIN` and
/// `SWITCHBOARD_LIVE_TEST_MODEL_DIR` are set in the environment.
/// Set `SWITCHBOARD_LIVE_BIND_8088=1` to bind canonical `127.0.0.1:8088` and `127.0.0.1:8089`.
#[tokio::test]
async fn qa_phase3_live_silicon_release_e2e_on_8088() {
    let Ok(invram_bin_str) = std::env::var("SWITCHBOARD_INVRAM_BIN") else {
        eprintln!("SKIPPING Phase 3 live silicon E2E (SWITCHBOARD_INVRAM_BIN not set)");
        return;
    };
    let Ok(model_dir_str) = std::env::var("SWITCHBOARD_LIVE_TEST_MODEL_DIR") else {
        eprintln!("SKIPPING Phase 3 live silicon E2E (SWITCHBOARD_LIVE_TEST_MODEL_DIR not set)");
        return;
    };

    let invram_bin = PathBuf::from(&invram_bin_str);
    let model_dir = PathBuf::from(&model_dir_str);
    assert!(invram_bin.is_file(), "invram-run binary missing");
    assert!(model_dir.is_dir(), "live model dir missing");

    let bind_8088 = std::env::var("SWITCHBOARD_LIVE_BIND_8088")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (gw_port, agent_port) = if bind_8088 {
        (GATEWAY_DEFAULT_PORT, AGENT_DEFAULT_PORT)
    } else {
        (free_loopback_port(), free_loopback_port())
    };
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let agent_url = format!("http://127.0.0.1:{agent_port}");

    let engram_dir = TempDir::new().expect("temp engram dir");
    let engram_bin = write_synthetic_modular_engram(engram_dir.path(), "engram_coding_p3");
    let profiles_dir = TempDir::new().expect("temp profiles dir");
    let profiles_path = profiles_dir.path().join("profiles_state.json");

    // Loopback mock GitHub Release endpoint so POST /api/check-updates stays 100% offline-deterministic.
    let mock_update_router = Router::new().route(
        "/releases/latest",
        get(|| async {
            Json(json!({
                "tag_name": "v0.1.0",
                "html_url": "https://github.com/invram-labs/invram-switchboard/releases/tag/v0.1.0",
                "assets": []
            }))
        }),
    );
    let (mock_update_port, _h_mock_update) = spawn_axum(mock_update_router).await;
    let mock_update_url = format!("http://127.0.0.1:{mock_update_port}/releases/latest");

    let switchboard_bin = env!("CARGO_BIN_EXE_switchboard");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(180))
        .build()
        .expect("http client");

    // =========================================================================
    // AC-3 (Uncapped Full-Weight Preflight WITHOUT SWITCHBOARD_INVRAM_MAX_LAYERS)
    // =========================================================================
    let uncapped_agent_port = free_loopback_port();
    let uncapped_agent_url = format!("http://127.0.0.1:{uncapped_agent_port}");
    let mut uncapped_agent = ChildGuard::new(
        Command::new(switchboard_bin)
            .args([
                "agent",
                "--host",
                "127.0.0.1",
                "--port",
                &uncapped_agent_port.to_string(),
                "--model-dir",
                &model_dir.display().to_string(),
                "--engram-dir",
                &engram_dir.path().display().to_string(),
                "--invram-bin",
                &invram_bin.display().to_string(),
            ])
            .env_remove("SWITCHBOARD_INVRAM_MAX_LAYERS")
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn uncapped switchboard agent"),
    );
    wait_for_health(&client, &format!("{uncapped_agent_url}/health")).await;

    let uncapped_status: AgentStatusResponse = client
        .get(format!("{uncapped_agent_url}/agent/status"))
        .send()
        .await
        .expect("uncapped status")
        .json()
        .await
        .expect("uncapped status json");
    assert!(!uncapped_status.gpus.is_empty(), "expected real local GPU");
    let gpu0 = &uncapped_status.gpus[0];
    println!(
        "[PHASE3-QA] GPU0 name=\"{}\" total_mib={} used_mib={} free_mib={}",
        gpu0.name, gpu0.total_vram_mib, gpu0.used_vram_mib, gpu0.free_vram_mib
    );

    let full_preflight: VramPreflightResponse = client
        .post(format!("{uncapped_agent_url}/agent/preflight"))
        .json(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: model_dir.display().to_string(),
            max_seq_len: 4096,
            engram: EngramSelection::File {
                path: engram_bin.clone(),
                mode: EngramMode::Ram,
            },
        })
        .send()
        .await
        .expect("full preflight")
        .json()
        .await
        .expect("full preflight json");

    assert_eq!(full_preflight.engram_gpu_vram_mib, 0);
    assert!(
        !full_preflight.message.starts_with("Incompatible"),
        "live test model pack at `{}` is incompatible with native invram-run: {}",
        model_dir.display(),
        full_preflight.message
    );
    assert!(
        full_preflight.estimated_weights_mib >= 512,
        "expected full-weight .g8d preflight >= 512 MiB without dev cap, got {}",
        full_preflight.estimated_weights_mib
    );
    assert!(
        !full_preflight.message.contains("SWITCHBOARD_INVRAM_MAX_LAYERS"),
        "uncapped preflight must not claim dev cap active: {}",
        full_preflight.message
    );
    if full_preflight.estimated_weights_mib >= 10_000 && gpu0.total_vram_mib <= 9_000 {
        assert_eq!(
            full_preflight.level,
            PreflightLevel::Red,
            "12 GB model pack on 8 GB GPU must report honest Red preflight, got {:?}",
            full_preflight
        );
    }
    let has_max_layers_cap = std::env::var("SWITCHBOARD_INVRAM_MAX_LAYERS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .is_some_and(|n| n > 0);
    let can_copack_two = has_max_layers_cap
        || full_preflight
            .estimated_weights_mib
            .saturating_mul(2)
            .saturating_add(768)
            <= gpu0.free_vram_mib;
    println!(
        "[PHASE3-QA] UNCAPPED_PREFLIGHT level={:?} weights_mib={} kv_mib={} engram_gpu_mib={} projected_total_mib={} gpu_total_mib={} has_max_layers_cap={} can_copack_two={}",
        full_preflight.level,
        full_preflight.estimated_weights_mib,
        full_preflight.estimated_kv_mib,
        full_preflight.engram_gpu_vram_mib,
        full_preflight.projected_total_mib,
        full_preflight.gpu_total_mib,
        has_max_layers_cap,
        can_copack_two
    );
    uncapped_agent.kill_and_wait();

    // =========================================================================
    // Spawn Real Compiled `switchboard up` (:8088 + :8089)
    // =========================================================================
    let mut up_proc = ChildGuard::new(
        Command::new(switchboard_bin)
            .args([
                "up",
                "--host",
                "127.0.0.1",
                "--port",
                &gw_port.to_string(),
                "--agent-host",
                "127.0.0.1",
                "--agent-port",
                &agent_port.to_string(),
                "--grace-timeout-secs",
                "60",
                "--model-dir",
                &model_dir.display().to_string(),
                "--engram-dir",
                &engram_dir.path().display().to_string(),
                "--invram-bin",
                &invram_bin.display().to_string(),
            ])
            .env("SWITCHBOARD_PROFILES_PATH", &profiles_path)
            .env("SWITCHBOARD_UPDATE_URL", &mock_update_url)
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn switchboard up"),
    );

    wait_for_health(&client, &format!("{agent_url}/health")).await;
    wait_for_health(&client, &format!("{gw_url}/health")).await;
    println!(
        "[PHASE3-QA] SWITCHBOARD_UP online gw={} agent={}",
        gw_url, agent_url
    );

    // =========================================================================
    // AC-1 (`REQ-30`): Pure Native Rust / Zero Python / Runtime SHA-256 / Offline UI CSP
    // =========================================================================
    let health_resp = client
        .get(format!("{gw_url}/health"))
        .send()
        .await
        .expect("gateway health");
    assert_eq!(health_resp.status(), StatusCode::OK);
    assert_eq!(
        health_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
    let health: GatewayHealthResponse = health_resp.json().await.expect("health json");
    assert_eq!(health.status, "ok");
    assert!(health.pure_native_rust);
    assert!(!health.python);

    let rt_status: RuntimeStatusResponse = client
        .get(format!("{gw_url}/api/runtime/status"))
        .send()
        .await
        .expect("runtime status")
        .json()
        .await
        .expect("runtime status json");
    assert!(rt_status.installed, "expected paired invram-run installed");
    let rt_sha = rt_status.sha256.as_deref().expect("runtime sha256");
    assert_eq!(rt_sha.len(), 64);
    assert!(rt_sha.chars().all(|c| c.is_ascii_hexdigit()));
    println!(
        "[PHASE3-QA] AC1_RUNTIME installed={} version={:?} sha256={}",
        rt_status.installed, rt_status.version, rt_sha
    );

    let upd_check: UpdateCheckResponse = client
        .post(format!("{gw_url}/api/check-updates"))
        .send()
        .await
        .expect("check updates")
        .json()
        .await
        .expect("check updates json");
    assert_eq!(upd_check.zero_python_verified, cfg!(any(target_os = "linux", target_os = "macos")));
    assert_eq!(upd_check.local_binary_sha256.len(), 64);
    assert!(
        !upd_check
            .linked_libraries
            .iter()
            .any(|lib| lib.to_ascii_lowercase().contains("python")),
        "linked libraries must contain zero Python libs: {:?}",
        upd_check.linked_libraries
    );
    println!(
        "[PHASE3-QA] AC1_UPDATES zero_python_verified={} checked_online={} local_sha256={} ldd_count={}",
        upd_check.zero_python_verified,
        upd_check.checked_online,
        upd_check.local_binary_sha256,
        upd_check.linked_libraries.len()
    );

    let ui_resp = client.get(format!("{gw_url}/ui")).send().await.expect("get /ui");
    assert_eq!(ui_resp.status(), StatusCode::OK);
    assert_eq!(
        ui_resp
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some(UI_CSP_HEADER)
    );
    assert!(ui_resp
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
        .is_none());

    // =========================================================================
    // AC-2 (`REQ-31`, `ORD-035`): Adaptive Single-Worker (8 GB / 12 GB Full Model)
    //                             or 2-Worker Co-Pack, OpenAI SSE+tools+CORS,
    //                             Anthropic 6-event SSE+tools, & Hot-Swap (when co-packed)
    // =========================================================================
    let expected_worker_count: usize = if can_copack_two { 2 } else { 1 };
    let deploy1_resp = client
        .post(format!("{gw_url}/api/deploy"))
        .json(&DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_dir.display().to_string(),
            model_name: "p3-live-worker-1".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: !has_max_layers_cap,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .send()
        .await
        .expect("deploy w1");
    assert_eq!(
        deploy1_resp.status(),
        StatusCode::OK,
        "deploy1 failed: {}",
        deploy1_resp.text().await.unwrap_or_default()
    );
    let w1 = deploy1_resp
        .json::<DeployResponse>()
        .await
        .expect("w1 json")
        .worker;
    assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&w1.port));
    assert_eq!(w1.engram_gpu_vram_mib, 0);
    assert_eq!(w1.state, WorkerState::Healthy);

    let w2_opt = if can_copack_two {
        let deploy2_resp = client
            .post(format!("{gw_url}/api/deploy"))
            .json(&DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: model_dir.display().to_string(),
                model_name: "p3-live-worker-2".to_string(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: Some(SlotAlias::Coder),
                engram: EngramSelection::None,
                max_seq_len: 4096,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: true,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .send()
            .await
            .expect("deploy w2");
        assert_eq!(
            deploy2_resp.status(),
            StatusCode::OK,
            "deploy2 failed: {}",
            deploy2_resp.text().await.unwrap_or_default()
        );
        let w2 = deploy2_resp
            .json::<DeployResponse>()
            .await
            .expect("w2 json")
            .worker;
        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&w2.port));
        assert_ne!(w1.port, w2.port);
        assert_eq!(w2.state, WorkerState::Healthy);
        println!(
            "[PHASE3-QA] AC2_COPACK w1=({}:{} weights={:.1}MiB kv={:.1}MiB) w2=({}:{} weights={:.1}MiB kv={:.1}MiB)",
            w1.worker_id, w1.port, w1.vram_weights_mib, w1.vram_kv_mib,
            w2.worker_id, w2.port, w2.vram_weights_mib, w2.vram_kv_mib
        );
        Some(w2)
    } else {
        println!(
            "[PHASE3-QA] AC2_SINGLE_FULL_MODEL w1=({}:{} weights={:.1}MiB kv={:.1}MiB)",
            w1.worker_id, w1.port, w1.vram_weights_mib, w1.vram_kv_mib
        );
        None
    };

    // Live OpenAI SSE + tools=[] + CORS (+ alphanumeric reply check when uncapped!)
    let oai_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": true,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Return current UTC time",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]
        }))
        .send()
        .await
        .expect("oai sse");
    assert_eq!(oai_resp.status(), StatusCode::OK);
    assert_eq!(
        oai_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
    let oai_sse = oai_resp.text().await.expect("oai sse text");
    assert!(oai_sse.contains("chat.completion.chunk"));
    assert!(oai_sse.contains("data: [DONE]"));
    let oai_reply = extract_openai_sse_reply_text(&oai_sse);
    if !has_max_layers_cap {
        assert!(
            oai_reply.chars().any(|c| c.is_ascii_alphanumeric()),
            "expected alphanumeric OpenAI reply before Pause when uncapped, got {oai_reply:?} (raw SSE: {oai_sse})"
        );
    }
    println!(
        "[PHASE3-QA] AC2_OPENAI_SSE PASS bytes={} reply={:?}",
        oai_sse.len(),
        oai_reply.trim()
    );

    // Live Anthropic /v1/messages 6-event SSE + tools=[] + CORS (+ alphanumeric reply check when uncapped!)
    let anth_resp = client
        .post(format!("{gw_url}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 32,
            "stream": true,
            "tools": [{
                "name": "check_status",
                "description": "Check local cluster health",
                "input_schema": {"type": "object", "properties": {}}
            }],
            "messages": [{"role": "user", "content": "Reply concisely with OK."}]
        }))
        .send()
        .await
        .expect("anthropic sse");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    assert_eq!(
        anth_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
    let anth_sse = anth_resp.text().await.expect("anthropic sse text");
    let anth_events = extract_anthropic_sse_events(&anth_sse);
    let anth_names: Vec<&str> = anth_events.iter().map(|(n, _)| n.as_str()).collect();
    for ev in [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ] {
        assert!(
            anth_names.contains(&ev),
            "live Anthropic SSE missing `{ev}`: {anth_names:?}\n{anth_sse}"
        );
    }
    let anth_reply = extract_anthropic_sse_reply_text(&anth_events);
    if !has_max_layers_cap {
        assert!(
            anth_reply.chars().any(|c| c.is_ascii_alphanumeric()),
            "expected alphanumeric Anthropic reply before Pause when uncapped, got {anth_reply:?} (raw SSE: {anth_sse})"
        );
    }
    println!(
        "[PHASE3-QA] AC2_ANTHROPIC_SSE PASS events={} reply={:?}",
        anth_events.len(),
        anth_reply.trim()
    );

    // Live mid-session hot-swap while an SSE stream is in flight on `:8088` (when co-packed)
    if let Some(ref w2) = w2_opt {
        let c_stream = client.clone();
        let gw_stream = gw_url.clone();
        let inflight_task = tokio::spawn(async move {
            let resp = c_stream
                .post(format!("{gw_stream}/v1/chat/completions"))
                .json(&json!({
                    "model": "default",
                    "stream": true,
                    "max_tokens": 36,
                    "messages": [{"role": "user", "content": "Count from 1 to 12 separated by commas."}]
                }))
                .send()
                .await
                .expect("hot-swap stream");
            let status = resp.status();
            let body = resp.text().await.expect("hot-swap stream body");
            (status, body)
        });

        tokio::time::sleep(Duration::from_millis(50)).await;
        let rebind_resp = client
            .post(format!("{gw_url}/api/routing"))
            .json(&json!({
                "bind_slot": SlotBinding {
                    slot: SlotAlias::Default,
                    node_id: "local".into(),
                    worker_id: w2.worker_id.clone(),
                    model_name: w2.model_name.clone(),
                    fallback_chain: vec![],
                    mode_override: None,
                }
            }))
            .send()
            .await
            .expect("rebind default -> w2");
        assert_eq!(rebind_resp.status(), StatusCode::OK);

        let post_swap: Value = client
            .post(format!("{gw_url}/v1/chat/completions"))
            .json(&json!({
                "model": "default",
                "stream": false,
                "max_tokens": 24,
                "messages": [{"role": "user", "content": "Say yes."}]
            }))
            .send()
            .await
            .expect("post swap req")
            .json()
            .await
            .expect("post swap json");
        assert_eq!(post_swap["model"], w2.model_name);
        if !has_max_layers_cap {
            let swap_reply = strip_think_blocks(
                post_swap["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or(""),
            );
            assert!(
                swap_reply.chars().any(|c| c.is_ascii_alphanumeric()),
                "expected alphanumeric reply on post-swap completion when uncapped, got {swap_reply:?}"
            );
        }

        let (old_status, old_body) = inflight_task.await.expect("join inflight stream");
        assert_eq!(old_status, StatusCode::OK);
        assert!(
            old_body.contains("data: [DONE]"),
            "hot-swapped in-flight stream dropped [DONE]"
        );
        println!(
            "[PHASE3-QA] AC2_HOTSWAP PASS dropped_streams=0 post_swap_model={}",
            w2.model_name
        );

        // Re-bind `default` back to `w1`
        let rebind_back = client
            .post(format!("{gw_url}/api/routing"))
            .json(&json!({
                "bind_slot": SlotBinding {
                    slot: SlotAlias::Default,
                    node_id: "local".into(),
                    worker_id: w1.worker_id.clone(),
                    model_name: w1.model_name.clone(),
                    fallback_chain: vec![],
                    mode_override: None,
                }
            }))
            .send()
            .await
            .expect("rebind back to w1");
        assert_eq!(rebind_back.status(), StatusCode::OK);
    }

    // =========================================================================
    // AC-3a (`REQ-32`): Live Switch Engram (OFF -> RAM + Grace Queue -> NVMe -> OFF)
    // =========================================================================
    let c_sw = client.clone();
    let gw_sw = gw_url.clone();
    let w1_id_sw = w1.worker_id.clone();
    let engram_ram = engram_bin.clone();
    let sw_ram_task = tokio::spawn(async move {
        c_sw.post(format!("{gw_sw}/api/workers/{w1_id_sw}/switch-engram"))
            .json(&json!({
                "engram": {
                    "kind": "file",
                    "path": engram_ram,
                    "mode": "ram"
                }
            }))
            .send()
            .await
            .expect("switch engram ram")
    });

    tokio::time::sleep(Duration::from_millis(150)).await;
    let grace_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Grace queue verification."}]
        }))
        .send()
        .await
        .expect("grace req");
    assert_eq!(
        grace_resp.status(),
        StatusCode::OK,
        "Grace Queue request during Switch Engram must return 200 OK"
    );

    let ram_resp = sw_ram_task.await.expect("join switch ram");
    assert_eq!(ram_resp.status(), StatusCode::OK);
    let w1_ram = ram_resp.json::<DeployResponse>().await.expect("w1_ram").worker;
    assert_eq!(w1_ram.engram_gpu_vram_mib, 0);
    let ram_probe: ProbeResponse = client
        .post(format!("{agent_url}/agent/probe"))
        .json(&ProbeRequest {
            worker_id: w1.worker_id.clone(),
            prompt: None,
        })
        .send()
        .await
        .expect("ram probe")
        .json()
        .await
        .expect("ram probe json");
    assert!(ram_probe.healthy);
    assert!(ram_probe.health_stats.as_ref().is_some_and(|s| s.has_engram));

    let nvme_resp = client
        .post(format!("{gw_url}/api/workers/{}/switch-engram", w1.worker_id))
        .json(&json!({
            "engram": {
                "kind": "file",
                "path": engram_bin,
                "mode": "nvme"
            }
        }))
        .send()
        .await
        .expect("switch engram nvme");
    assert_eq!(nvme_resp.status(), StatusCode::OK);
    let w1_nvme = nvme_resp.json::<DeployResponse>().await.expect("w1_nvme").worker;
    assert_eq!(w1_nvme.engram_gpu_vram_mib, 0);
    let nvme_probe: ProbeResponse = client
        .post(format!("{agent_url}/agent/probe"))
        .json(&ProbeRequest {
            worker_id: w1.worker_id.clone(),
            prompt: None,
        })
        .send()
        .await
        .expect("nvme probe")
        .json()
        .await
        .expect("nvme probe json");
    assert!(nvme_probe.healthy);
    assert!(nvme_probe.health_stats.as_ref().is_some_and(|s| s.has_engram));

    let off_resp = client
        .post(format!("{gw_url}/api/workers/{}/switch-engram", w1.worker_id))
        .json(&json!({ "engram": { "kind": "none" } }))
        .send()
        .await
        .expect("switch engram off");
    assert_eq!(off_resp.status(), StatusCode::OK);
    let off_probe: ProbeResponse = client
        .post(format!("{agent_url}/agent/probe"))
        .json(&ProbeRequest {
            worker_id: w1.worker_id.clone(),
            prompt: None,
        })
        .send()
        .await
        .expect("off probe")
        .json()
        .await
        .expect("off probe json");
    assert!(off_probe.healthy);
    assert!(off_probe.health_stats.as_ref().is_some_and(|s| !s.has_engram));
    println!("[PHASE3-QA] AC3_ENGRAM PASS ram=true nvme=true off=false gpu_vram_mib=0 grace_200=true");

    // =========================================================================
    // AC-3b (`REQ-32`): Live `--park` (0 live GPU workers -> Auto-Wake on /v1/messages)
    // =========================================================================
    let park1: ParkWorkerResponse = client
        .post(format!("{gw_url}/api/workers/{}/park", w1.worker_id))
        .send()
        .await
        .expect("park w1")
        .json()
        .await
        .expect("park w1 json");
    assert_eq!(park1.parked.worker_id, w1.worker_id);

    if let Some(ref w2) = w2_opt {
        let park2: ParkWorkerResponse = client
            .post(format!("{gw_url}/api/workers/{}/park", w2.worker_id))
            .send()
            .await
            .expect("park w2")
            .json()
            .await
            .expect("park w2 json");
        assert_eq!(park2.parked.worker_id, w2.worker_id);
    }

    let fleet_parked: FleetSnapshotResponse = client
        .get(format!("{gw_url}/api/fleet"))
        .send()
        .await
        .expect("fleet parked")
        .json()
        .await
        .expect("fleet parked json");
    let live_count_parked: usize = fleet_parked
        .nodes
        .iter()
        .filter_map(|n| n.status.as_ref())
        .map(|s| s.workers.len())
        .sum();
    assert_eq!(
        live_count_parked, 0,
        "expected 0 live GPU workers when all workers are parked"
    );

    let parked_list: ParkedWorkersResponse = client
        .get(format!("{gw_url}/api/workers/parked"))
        .send()
        .await
        .expect("parked list")
        .json()
        .await
        .expect("parked list json");
    assert_eq!(parked_list.parked_workers.len(), expected_worker_count);

    // Send Anthropic /v1/messages to `default` -> must auto-wake parked `w1` seamlessly and return 200 OK!
    let wake_t0 = Instant::now();
    let autowake_resp = client
        .post(format!("{gw_url}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 24,
            "stream": false,
            "messages": [{"role": "user", "content": "Confirm auto-wake with one word."}]
        }))
        .send()
        .await
        .expect("autowake /v1/messages");
    assert_eq!(
        autowake_resp.status(),
        StatusCode::OK,
        "auto-wake via /v1/messages failed: {}",
        autowake_resp.text().await.unwrap_or_default()
    );
    let autowake_ms = wake_t0.elapsed().as_millis();
    let autowake_json: Value = autowake_resp.json().await.expect("autowake json");
    assert_eq!(autowake_json["type"], "message");
    if !has_max_layers_cap {
        let autowake_reply = extract_anthropic_json_reply_text(&autowake_json);
        assert!(
            autowake_reply.chars().any(|c| c.is_ascii_alphanumeric()),
            "expected alphanumeric reply after auto-wake when uncapped, got {autowake_reply:?}"
        );
    }
    println!(
        "[PHASE3-QA] AC3_PARK_AUTOWAKE PASS parked_live_workers=0 autowake_status=200 elapsed_ms={}",
        autowake_ms
    );

    if let Some(ref w2) = w2_opt {
        // Wake parked `w2` (`coder`) as well and send a quick chat so both slots have live checkpoints.
        let wake2_resp = client
            .post(format!("{gw_url}/api/workers/{}/wake", w2.worker_id))
            .send()
            .await
            .expect("manual wake w2");
        assert_eq!(wake2_resp.status(), StatusCode::OK);
        let coder_chat = client
            .post(format!("{gw_url}/v1/chat/completions"))
            .json(&json!({
                "model": "coder",
                "stream": false,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Remember token ALPHA-42."}]
            }))
            .send()
            .await
            .expect("coder chat before pause");
        assert_eq!(coder_chat.status(), StatusCode::OK);
    }

    // =========================================================================
    // AC-3c (`REQ-32`, `ORD-035`): Live Profile `Pause & Free GPUs -> Resume`
    //                              w/ Real VRAM Drop Check, Silent KV Pre-Warm,
    //                              & Post-Resume Alphanumeric OpenAI + Anthropic Replies
    // =========================================================================
    let status_before_pause: AgentStatusResponse = client
        .get(format!("{agent_url}/agent/status"))
        .send()
        .await
        .expect("agent status before pause")
        .json()
        .await
        .expect("agent status before pause json");
    let used_vram_before_pause = status_before_pause.gpus[0].used_vram_mib;

    let pause_resp: ProfilePauseResponse = client
        .post(format!("{gw_url}/api/profiles/pause"))
        .json(&json!({
            "profile_name": "Phase3 Silicon Session",
            "chat_messages": [{
                "role": "user",
                "content": "Phase 3 live pause checkpoint"
            }]
        }))
        .send()
        .await
        .expect("pause profile")
        .json()
        .await
        .expect("pause profile json");
    assert!(
        pause_resp.errors.is_empty(),
        "pause errors: {:?}",
        pause_resp.errors
    );
    assert_eq!(pause_resp.unloaded_workers.len(), expected_worker_count);
    assert!(pause_resp.checkpoint_saved);
    assert!(!pause_resp.checkpointed_slots.is_empty());
    assert!(pause_resp.state.is_paused);

    let fleet_paused: FleetSnapshotResponse = client
        .get(format!("{gw_url}/api/fleet"))
        .send()
        .await
        .expect("fleet paused")
        .json()
        .await
        .expect("fleet paused json");
    let live_count_paused: usize = fleet_paused
        .nodes
        .iter()
        .filter_map(|n| n.status.as_ref())
        .map(|s| s.workers.len())
        .sum();
    assert_eq!(
        live_count_paused, 0,
        "Pause & Free GPUs must unload all workers"
    );

    let mut used_vram_paused = used_vram_before_pause;
    for _ in 0..30 {
        let st: AgentStatusResponse = client
            .get(format!("{agent_url}/agent/status"))
            .send()
            .await
            .expect("agent status during pause")
            .json()
            .await
            .expect("agent status during pause json");
        used_vram_paused = st.gpus[0].used_vram_mib;
        if used_vram_before_pause.saturating_sub(used_vram_paused) >= 256 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let vram_dropped_mib = used_vram_before_pause.saturating_sub(used_vram_paused);
    if !can_copack_two || !has_max_layers_cap {
        assert!(
            vram_dropped_mib >= 256,
            "expected real GPU0 used_vram_mib to drop by >= 256 MiB after Pause & Free GPUs (before={} MiB, paused={} MiB, drop={} MiB)",
            used_vram_before_pause,
            used_vram_paused,
            vram_dropped_mib
        );
    }

    let resume_resp: ProfileActivateResponse = client
        .post(format!("{gw_url}/api/profiles/resume"))
        .send()
        .await
        .expect("resume profile")
        .json()
        .await
        .expect("resume profile json");
    assert!(
        resume_resp.errors.is_empty(),
        "resume errors: {:?}",
        resume_resp.errors
    );
    assert_eq!(resume_resp.deployed.len(), expected_worker_count);
    assert!(resume_resp.checkpoint_restored);
    assert!(
        !resume_resp.prewarmed_slots.is_empty(),
        "expected silent max_tokens=1 KV pre-warm on Resume, got empty prewarmed_slots"
    );
    assert!(!resume_resp.state.is_paused);

    // Verify post-Resume OpenAI & Anthropic prompts return 200 OK AND alphanumeric useful text when uncapped!
    let post_resume_oai_http = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": false,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Say hello in one word after resume."}]
        }))
        .send()
        .await
        .expect("post-resume OpenAI completion");
    assert_eq!(post_resume_oai_http.status(), StatusCode::OK);
    let post_resume_oai_json: Value = post_resume_oai_http
        .json()
        .await
        .expect("post-resume OpenAI json");
    let post_resume_oai_reply = strip_think_blocks(
        post_resume_oai_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or(""),
    );
    if !has_max_layers_cap {
        assert!(
            post_resume_oai_reply.chars().any(|c| c.is_ascii_alphanumeric()),
            "expected alphanumeric post-Resume OpenAI reply when uncapped, got {post_resume_oai_reply:?} ({post_resume_oai_json})"
        );
    }

    let post_resume_anth_http = client
        .post(format!("{gw_url}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 32,
            "stream": false,
            "messages": [{"role": "user", "content": "Reply with OK after resume."}]
        }))
        .send()
        .await
        .expect("post-resume Anthropic messages");
    assert_eq!(post_resume_anth_http.status(), StatusCode::OK);
    let post_resume_anth_json: Value = post_resume_anth_http
        .json()
        .await
        .expect("post-resume Anthropic json");
    let post_resume_anth_reply = extract_anthropic_json_reply_text(&post_resume_anth_json);
    if !has_max_layers_cap {
        assert!(
            post_resume_anth_reply
                .chars()
                .any(|c| c.is_ascii_alphanumeric()),
            "expected alphanumeric post-Resume Anthropic reply when uncapped, got {post_resume_anth_reply:?} ({post_resume_anth_json})"
        );
    }

    println!(
        "[PHASE3-QA] AC3_PAUSE_RESUME PASS unloaded={} redeployed={} vram_drop_mib={} prewarmed_slots={:?} prewarm_ms={} post_oai={:?} post_anth={:?}",
        pause_resp.unloaded_workers.len(),
        resume_resp.deployed.len(),
        vram_dropped_mib,
        resume_resp.prewarmed_slots,
        resume_resp.prewarm_ms,
        post_resume_oai_reply.trim(),
        post_resume_anth_reply.trim()
    );

    // =========================================================================
    // AC-3d (`REQ-32`, `ORD-035`): Surgical Unload (when co-packed) & Clean Final Unload
    // =========================================================================
    let resumed_default = resume_resp
        .deployed
        .iter()
        .find(|w| w.slot == Some(SlotAlias::Default))
        .expect("resumed default worker");

    if can_copack_two {
        let resumed_coder = resume_resp
            .deployed
            .iter()
            .find(|w| w.slot == Some(SlotAlias::Coder))
            .expect("resumed coder worker");

        let unload_coder: UnloadResponse = client
            .post(format!(
                "{gw_url}/api/workers/{}/unload",
                resumed_coder.worker_id
            ))
            .send()
            .await
            .expect("surgical unload coder")
            .json()
            .await
            .expect("unload coder json");
        assert!(unload_coder.unloaded);
        assert!(
            unload_coder.released_vram_mib.unwrap_or(0) > 0,
            "expected positive released_vram_mib on surgical unload, got {:?}",
            unload_coder.released_vram_mib
        );

        let sibling_probe: ProbeResponse = client
            .post(format!("{agent_url}/agent/probe"))
            .json(&ProbeRequest {
                worker_id: resumed_default.worker_id.clone(),
                prompt: Some("Ping".to_string()),
            })
            .send()
            .await
            .expect("sibling probe")
            .json()
            .await
            .expect("sibling probe json");
        assert!(
            sibling_probe.healthy,
            "sibling default worker must stay Healthy after surgical unload"
        );
        println!(
            "[PHASE3-QA] AC3_SURGICAL_UNLOAD PASS released_vram_mib={:?} sibling_healthy=true",
            unload_coder.released_vram_mib
        );
    }

    // Cleanly unload the final worker before shutting down `switchboard up`.
    let unload_default: UnloadResponse = client
        .post(format!(
            "{gw_url}/api/workers/{}/unload",
            resumed_default.worker_id
        ))
        .send()
        .await
        .expect("clean unload default")
        .json()
        .await
        .expect("unload default json");
    assert!(unload_default.unloaded);

    up_proc.kill_and_wait();
}

// =============================================================================
// ORD-021: Single-Workstation Multi-GPU Pooled Model Loading Integration QA
// =============================================================================

#[cfg(unix)]
fn ord021_mock_two_gpus() -> Vec<invram_switchboard::core::agent_api::GpuTelemetry> {
    use invram_switchboard::core::agent_api::GpuTelemetry;
    vec![
        GpuTelemetry {
            index: 0,
            name: "Mock Workstation GPU 0".to_string(),
            total_vram_mib: 12_288,
            used_vram_mib: 512,
            free_vram_mib: 11_776,
            temperature_c: Some(41),
            power_watts: Some(32.0),
            util_pct: Some(5),
            is_unified_memory: false,
        },
        GpuTelemetry {
            index: 1,
            name: "Mock Workstation GPU 1".to_string(),
            total_vram_mib: 12_288,
            used_vram_mib: 512,
            free_vram_mib: 11_776,
            temperature_c: Some(43),
            power_watts: Some(34.0),
            util_pct: Some(4),
            is_unified_memory: false,
        },
    ]
}

#[cfg(unix)]
fn ord021_shared_port_pool() -> std::sync::Arc<invram_switchboard::agent::port_pool::ManagedPortPool>
{
    use invram_switchboard::agent::port_pool::ManagedPortPool;
    use std::sync::{Arc, OnceLock};

    static POOL: OnceLock<Arc<ManagedPortPool>> = OnceLock::new();
    Arc::clone(POOL.get_or_init(|| Arc::new(ManagedPortPool::new())))
}

#[cfg(unix)]
fn ord021_env_lock() -> &'static tokio::sync::Mutex<()> {
    use std::sync::OnceLock;
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

#[cfg(unix)]
fn write_synthetic_g8d_file(path: &Path, payload_nbytes: u64) {
    let header_json = json!({
        "format_version": 1,
        "tensors": {
            "layers.0.weight": { "nbytes": payload_nbytes },
            "embed_tokens.weight": { "nbytes": 268_435_456u64 }
        }
    })
    .to_string();
    let hdr_bytes = header_json.as_bytes();
    let mut buf = Vec::with_capacity(16 + hdr_bytes.len());
    buf.extend_from_slice(b"G8D1");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr_bytes);
    fs::write(path, buf).expect("write synthetic G8D1 file");
}

/// ORD-021 Test 1: Single-Workstation Multi-GPU Pooled Preflight.
/// 2-GPU mock node (`2x 12288 MiB`, `512 MiB` used each) -> 18 GB GGUF evaluates
/// `Red` on single GPU `[0]` and `Green` (`gpu_total_mib == 24576`, `gpu_indices == [0, 1]`)
/// when pooled across `[0, 1]`; out-of-range `[0, 9]` returns `404`.
#[tokio::test]
async fn qa_ord021_single_workstation_multi_gpu_pooled_preflight() {
    use axum::body::Body;
    use axum::http::{Method, Request};
    use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
    use tower::ServiceExt;

    let models_dir = TempDir::new().expect("models dir");
    let gguf_path = models_dir.path().join("qwen32b-18gb.gguf");
    {
        let file = fs::File::create(&gguf_path).expect("create sparse gguf");
        file.set_len(18u64 * 1024 * 1024 * 1024)
            .expect("set 18 GiB sparse length");
    }

    // Cross-platform pooled preflight evaluation check (2x 12288 MiB, 512 MiB used each, 18 GiB GGUF).
    let weights_mib = fs::metadata(&gguf_path)
        .expect("gguf meta")
        .len()
        .div_ceil(1024 * 1024);
    assert_eq!(weights_mib, 18_432);
    let single_eval = VramPreflightResponse::evaluate(0, 12_288, 512, weights_mib, 64, vec![]);
    assert_eq!(single_eval.level, PreflightLevel::Red);
    assert_eq!(single_eval.gpu_total_mib, 12_288);
    assert!(single_eval.gpu_indices.is_empty());

    let pooled_eval = VramPreflightResponse::evaluate_pooled(
        &[0, 1],
        24_576,
        1_024,
        11_776,
        weights_mib,
        64,
        vec![],
    );
    assert_eq!(pooled_eval.level, PreflightLevel::Green);
    assert_eq!(pooled_eval.gpu_total_mib, 24_576);
    assert_eq!(pooled_eval.gpu_indices, vec![0, 1]);
    assert_eq!(pooled_eval.engram_gpu_vram_mib, 0);

    // Real Node Agent HTTP router rejects out-of-range GPU ordinal `[0, 9]` with 404 Not Found.
    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![models_dir.path().to_path_buf()],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build agent router");

    let oob_resp = agent_router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/agent/preflight")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&VramPreflightRequest {
                        gpu_index: 0,
                        gpu_indices: vec![0, 9],
                        model_path: gguf_path.display().to_string(),
                        max_seq_len: 8192,
                        engram: EngramSelection::None,
                    })
                    .expect("ser oob preflight"),
                ))
                .expect("oob req"),
        )
        .await
        .expect("oob preflight resp");
    assert_eq!(
        oob_resp.status(),
        StatusCode::NOT_FOUND,
        "out-of-range GPU list [0, 9] must return 404 Not Found"
    );

    // 2-GPU mock node provider preflight on Unix with real 18 GiB file:
    // single GPU [0] -> Red, pooled [0, 1] -> Green (24576 MiB), out-of-range [0, 9] -> 404 NotFound.
    #[cfg(unix)]
    {
        use invram_switchboard::agent::providers::invram_native::InvramNativeProvider;
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::core::SwitchboardError;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::Arc;

        let bin_dir = TempDir::new().expect("bin dir");
        let mock_bin = bin_dir.path().join("mock-invram-v033");
        fs::write(
            &mock_bin,
            "#!/bin/sh\necho \"Usage: invram-run serve --model <path> --devices <csv>\"\nexit 0\n",
        )
        .expect("write mock v033");
        fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).expect("chmod mock");

        let guards = AgentPathGuards::new(
            vec![models_dir.path().to_path_buf()],
            vec![],
            Some(&mock_bin),
        );
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin),
            Arc::new(ord021_mock_two_gpus),
        )
        .expect("provider");

        let pf_single = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![],
                model_path: gguf_path.display().to_string(),
                max_seq_len: 8192,
                engram: EngramSelection::None,
            })
            .expect("single preflight");
        assert_eq!(pf_single.level, PreflightLevel::Red);
        assert_eq!(pf_single.gpu_total_mib, 12_288);
        assert!(pf_single.gpu_indices.is_empty());

        let pf_pooled = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                model_path: gguf_path.display().to_string(),
                max_seq_len: 8192,
                engram: EngramSelection::None,
            })
            .expect("pooled preflight");
        assert_eq!(pf_pooled.level, PreflightLevel::Green);
        assert_eq!(pf_pooled.gpu_total_mib, 24_576);
        assert_eq!(pf_pooled.gpu_indices, vec![0, 1]);
        assert_eq!(pf_pooled.engram_gpu_vram_mib, 0);

        let pf_oob = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 9],
                model_path: gguf_path.display().to_string(),
                max_seq_len: 8192,
                engram: EngramSelection::None,
            })
            .expect_err("out-of-range GPU [0, 9] must fail");
        assert!(matches!(pf_oob, SwitchboardError::NotFound(_)));
        assert_eq!(pf_oob.status_code(), StatusCode::NOT_FOUND);
    }
}

/// ORD-021 Test 2: Managed `LlamaCppProvider` Multi-GPU Spawn.
/// Mock `llama-server` script records `argv` & `CUDA_VISIBLE_DEVICES`; deploying across
/// `gpu_indices: [0, 1]` passes `-ngl 999`, `--split-mode layer`, `--tensor-split`,
/// `--main-gpu 0`, and `CUDA_VISIBLE_DEVICES=0,1`, returning `WorkerInfo.gpu_indices == [0, 1]`.
#[tokio::test]
async fn qa_ord021_managed_llamacpp_multi_gpu_spawn() {
    #[cfg(unix)]
    {
        use invram_switchboard::agent::providers::llama_cpp::LlamaCppProvider;
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::core::provider::ModelProvider;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        let _serial = ord021_env_lock().lock().await;

        let tmp = TempDir::new().expect("tmp dir");
        let models_dir = tmp.path().join("models");
        let capture_dir = tmp.path().join("capture");
        fs::create_dir_all(&models_dir).expect("mkdir models");
        fs::create_dir_all(&capture_dir).expect("mkdir capture");

        let gguf_file = models_dir.join("pooled-llama.gguf");
        fs::write(&gguf_file, vec![0u8; 4096]).expect("write mock gguf");

        let mock_llama = tmp.path().join("mock-llama-server");
        let script = format!(
            "#!/bin/sh\n\
             printf 'CUDA_VISIBLE_DEVICES=%s\\n' \"$CUDA_VISIBLE_DEVICES\" > \"{cap}/.env_$$.tmp\"\n\
             mv \"{cap}/.env_$$.tmp\" \"{cap}/env_$$.txt\"\n\
             printf '%s\\n' \"$@\" > \"{cap}/.argv_$$.tmp\"\n\
             mv \"{cap}/.argv_$$.tmp\" \"{cap}/argv_$$.txt\"\n\
             exec sleep 60\n",
            cap = capture_dir.display()
        );
        fs::write(&mock_llama, script).expect("write mock llama-server");
        fs::set_permissions(&mock_llama, fs::Permissions::from_mode(0o755))
            .expect("chmod mock llama-server");

        let recorded_argv: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_cuda_env: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let server_handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let cap_w = capture_dir.clone();
        let argv_w = Arc::clone(&recorded_argv);
        let env_w = Arc::clone(&recorded_cuda_env);
        let handles_w = Arc::clone(&server_handles);
        let stop_w = Arc::clone(&stop);
        let watcher = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = fs::read_dir(&cap_w) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if !name.starts_with("argv_") || !seen.insert(name.clone()) {
                            continue;
                        }
                        if let Ok(content) = fs::read_to_string(entry.path()) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let env_path = cap_w.join(name.replacen("argv_", "env_", 1));
                            if let Ok(env_txt) = fs::read_to_string(&env_path) {
                                if let Some(val) =
                                    env_txt.trim().strip_prefix("CUDA_VISIBLE_DEVICES=")
                                {
                                    *env_w.lock().expect("lock") = Some(val.to_string());
                                }
                            }
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            *argv_w.lock().expect("lock") = args;
                            if let Some(p) = port {
                                if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new()
                                            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
                                            .route("/v1/models", get(|| async { Json(json!({"object": "list", "data": [{"id": "pooled-llama"}]})) }));
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });

        let guards = AgentPathGuards::new(vec![models_dir.clone()], vec![], None);
        let provider = LlamaCppProvider::with_options_and_telemetry(
            guards,
            ord021_shared_port_pool(),
            None,
            Some(mock_llama),
            Arc::new(ord021_mock_two_gpus),
        )
        .expect("build llama provider");

        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::LlamaCpp,
                model_path: gguf_file.display().to_string(),
                model_name: "pooled-llama-32b".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: Some(SlotAlias::Default),
                engram: EngramSelection::None,
                max_seq_len: 16_384,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("deploy pooled llama.cpp worker");

        assert_eq!(worker.provider, ProviderKind::LlamaCpp);
        assert_eq!(worker.gpu_index, 0);
        assert_eq!(worker.gpu_indices, vec![0, 1]);
        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&worker.port));
        assert_eq!(worker.state, WorkerState::Healthy);

        let args = recorded_argv.lock().expect("lock").clone();
        assert!(
            args.windows(2).any(|w| w == ["-ngl", "999"]),
            "expected `-ngl 999` in argv: {args:?}"
        );
        assert!(
            args.windows(2).any(|w| w == ["--split-mode", "layer"]),
            "expected `--split-mode layer` in argv: {args:?}"
        );
        let tensor_split = args
            .windows(2)
            .find(|w| w[0] == "--tensor-split")
            .map(|w| w[1].clone())
            .expect("expected `--tensor-split` in argv");
        assert!(
            tensor_split.contains(','),
            "expected multi-GPU CSV weights for --tensor-split, got `{tensor_split}`"
        );
        assert!(
            args.windows(2).any(|w| w == ["--main-gpu", "0"]),
            "expected `--main-gpu 0` in argv: {args:?}"
        );
        assert_eq!(
            recorded_cuda_env.lock().expect("lock").as_deref(),
            Some("0,1"),
            "expected CUDA_VISIBLE_DEVICES=0,1"
        );

        let unload = provider
            .unload(&worker.worker_id)
            .await
            .expect("unload llama worker");
        assert!(unload.unloaded);
        assert_eq!(provider.worker_count(), 0);

        stop.store(true, Ordering::SeqCst);
        let _ = watcher.await;
        for h in server_handles.lock().expect("lock").drain(..) {
            h.abort();
        }
    }
}

/// ORD-021 Test 3: Managed `VllmProvider` Local Safetensors Multi-GPU Spawn + `PathGuard`.
/// Outside directory rejected with `403`; allow-listed directory with mock `SWITCHBOARD_VLLM_BIN`
/// spawns `vllm serve ... --tensor-parallel-size 2` with `CUDA_VISIBLE_DEVICES=0,1` on
/// `18100..=18199` and cleans up child + port lease on unload.
#[tokio::test]
async fn qa_ord021_managed_vllm_local_safetensors_multi_gpu_and_path_guard() {
    #[cfg(unix)]
    {
        use axum::body::Body;
        use axum::http::{Method, Request};
        use invram_switchboard::agent::port_pool::ManagedPortPool;
        use invram_switchboard::agent::providers::vllm::VllmProvider;
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
        use invram_switchboard::core::provider::ModelProvider;
        use invram_switchboard::core::SwitchboardError;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use tower::ServiceExt;

        let _env_guard = ord021_env_lock().lock().await;

        let tmp = TempDir::new().expect("tmp dir");
        let allowed_root = tmp.path().join("allowed_models");
        let allowed_model_dir = allowed_root.join("qwen-safetensors");
        let outside_model_dir = tmp.path().join("outside_models").join("escaped-safetensors");
        let capture_dir = tmp.path().join("capture");
        fs::create_dir_all(&allowed_model_dir).expect("mkdir allowed model");
        fs::create_dir_all(&outside_model_dir).expect("mkdir outside model");
        fs::create_dir_all(&capture_dir).expect("mkdir capture");

        fs::write(allowed_model_dir.join("config.json"), r#"{"model_type":"qwen2"}"#)
            .expect("write config");
        fs::write(allowed_model_dir.join("model.safetensors"), vec![0u8; 4096])
            .expect("write safetensors");
        fs::write(outside_model_dir.join("config.json"), r#"{"model_type":"qwen2"}"#)
            .expect("write outside config");
        fs::write(outside_model_dir.join("model.safetensors"), vec![0u8; 4096])
            .expect("write outside safetensors");

        let mock_vllm = tmp.path().join("mock-vllm");
        let script = format!(
            "#!/bin/sh\n\
             printf 'CUDA_VISIBLE_DEVICES=%s\\n' \"$CUDA_VISIBLE_DEVICES\" > \"{cap}/.env_$$.tmp\"\n\
             mv \"{cap}/.env_$$.tmp\" \"{cap}/env_$$.txt\"\n\
             printf '%s\\n' \"$@\" > \"{cap}/.argv_$$.tmp\"\n\
             mv \"{cap}/.argv_$$.tmp\" \"{cap}/argv_$$.txt\"\n\
             exec sleep 60\n",
            cap = capture_dir.display()
        );
        fs::write(&mock_vllm, script).expect("write mock vllm");
        fs::set_permissions(&mock_vllm, fs::Permissions::from_mode(0o755))
            .expect("chmod mock vllm");

        // 1. Verify real `build_agent_router` honoring `SWITCHBOARD_VLLM_BIN` rejects outside directory with 403.
        let prev_vllm_bin = std::env::var_os("SWITCHBOARD_VLLM_BIN");
        std::env::set_var("SWITCHBOARD_VLLM_BIN", &mock_vllm);
        let agent_router = build_agent_router(AgentServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![allowed_root.clone()],
            engram_dirs: vec![],
            invram_bin: None,
        })
        .expect("build agent router with SWITCHBOARD_VLLM_BIN");
        match prev_vllm_bin {
            Some(v) => std::env::set_var("SWITCHBOARD_VLLM_BIN", v),
            None => std::env::remove_var("SWITCHBOARD_VLLM_BIN"),
        }

        let forbidden_resp = agent_router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::Vllm,
                            model_path: outside_model_dir.display().to_string(),
                            model_name: "escaped-vllm".to_string(),
                            gpu_index: 0,
                            gpu_indices: vec![0, 1],
                            slot: None,
                            engram: EngramSelection::None,
                            max_seq_len: 8192,
                            mtp: false,
                            mtp_k: None,
                            mtp_vocab_limit: None,
                            no_think: false,
                            cubin_dir: None,
                            allow_multi_model: true,
                        })
                        .expect("ser deploy"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("forbidden deploy resp");
        assert_eq!(
            forbidden_resp.status(),
            StatusCode::FORBIDDEN,
            "outside safetensors directory must be rejected with 403 PathGuard"
        );

        // 2. Managed VllmProvider with 2-GPU mock telemetry + watcher serving `/v1/models`.
        let recorded_argv: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_cuda_env: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let server_handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let cap_w = capture_dir.clone();
        let argv_w = Arc::clone(&recorded_argv);
        let env_w = Arc::clone(&recorded_cuda_env);
        let handles_w = Arc::clone(&server_handles);
        let stop_w = Arc::clone(&stop);
        let watcher = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = fs::read_dir(&cap_w) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if !name.starts_with("argv_") || !seen.insert(name.clone()) {
                            continue;
                        }
                        if let Ok(content) = fs::read_to_string(entry.path()) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let env_path = cap_w.join(name.replacen("argv_", "env_", 1));
                            if let Ok(env_txt) = fs::read_to_string(&env_path) {
                                if let Some(val) =
                                    env_txt.trim().strip_prefix("CUDA_VISIBLE_DEVICES=")
                                {
                                    *env_w.lock().expect("lock") = Some(val.to_string());
                                }
                            }
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            *argv_w.lock().expect("lock") = args;
                            if let Some(p) = port {
                                if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new().route(
                                            "/v1/models",
                                            get(|| async {
                                                Json(json!({
                                                    "object": "list",
                                                    "data": [{"id": "qwen-safetensors"}]
                                                }))
                                            }),
                                        );
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });

        let guards = AgentPathGuards::new(vec![allowed_root.clone()], vec![], None);
        let pool = Arc::new(ManagedPortPool::new());
        let provider = VllmProvider::with_base_url("http://127.0.0.1:1".to_string())
            .expect("vllm base")
            .with_managed_runtime(guards, Arc::clone(&pool), Some(mock_vllm))
            .with_gpu_telemetry(Arc::new(ord021_mock_two_gpus));

        // Direct provider PathGuard check for outside dir -> 403 PathTraversal.
        let outside_err = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: outside_model_dir.display().to_string(),
                model_name: "escaped-vllm".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: None,
                engram: EngramSelection::None,
                max_seq_len: 8192,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect_err("outside dir must fail with PathTraversal");
        assert!(matches!(outside_err, SwitchboardError::PathTraversal { .. }));
        assert_eq!(outside_err.status_code(), StatusCode::FORBIDDEN);

        // Allow-listed safetensors directory spawns `vllm serve ... --tensor-parallel-size 2` with CUDA_VISIBLE_DEVICES=0,1.
        let worker = provider
            .deploy(DeployRequest {
                provider: ProviderKind::Vllm,
                model_path: allowed_model_dir.display().to_string(),
                model_name: "qwen-safetensors".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: Some(SlotAlias::Default),
                engram: EngramSelection::None,
                max_seq_len: 16_384,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("deploy managed multi-GPU vLLM");

        let leased_port = worker.port;
        let _child_pid = worker.pid.expect("managed vLLM worker pid");
        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&leased_port));
        assert_eq!(worker.gpu_index, 0);
        assert_eq!(worker.gpu_indices, vec![0, 1]);
        assert_eq!(worker.state, WorkerState::Healthy);
        assert_eq!(pool.reserved_count(), 1);

        let args = recorded_argv.lock().expect("lock").clone();
        assert_eq!(args.first().map(String::as_str), Some("serve"));
        assert!(
            args.windows(2)
                .any(|w| w == ["--tensor-parallel-size", "2"]),
            "expected `--tensor-parallel-size 2` in argv: {args:?}"
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--port", &leased_port.to_string()]),
            "expected `--port {leased_port}` in argv: {args:?}"
        );
        assert_eq!(
            recorded_cuda_env.lock().expect("lock").as_deref(),
            Some("0,1"),
            "expected CUDA_VISIBLE_DEVICES=0,1"
        );

        // Unload cleans up child process AND releases the managed port lease.
        let unload = provider
            .unload(&worker.worker_id)
            .await
            .expect("unload managed vLLM");
        assert!(unload.unloaded);
        assert_eq!(provider.worker_count(), 0);
        assert_eq!(
            pool.reserved_count(),
            0,
            "managed vLLM unload must release port lease"
        );

        #[cfg(target_os = "linux")]
        {
            let mut dead = false;
            for _ in 0..30 {
                if !Path::new(&format!("/proc/{_child_pid}")).exists() {
                    dead = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            assert!(
                dead,
                "managed vLLM child pid {_child_pid} must terminate on unload"
            );
        }

        stop.store(true, Ordering::SeqCst);
        let _ = watcher.await;
        for h in server_handles.lock().expect("lock").drain(..) {
            h.abort();
        }
    }
}

/// ORD-021 Test 4: `InvramNativeProvider` Forward-Compatible `--devices` Gate.
/// Mock `v0.3.1` binary (no `--devices` in `--help`) rejects multi-GPU `.g8d` deploy with `400`
/// (`InvalidFlag`) while `preflight` returns explanatory `Red`; mock `v0.3.3` binary (`--help`
/// includes `--devices`) deploys `.g8d` with `--devices 0,1` (zero `--device` flag collision)
/// and returns `WorkerInfo.gpu_indices == [0, 1]`.
#[tokio::test]
async fn qa_ord021_invram_native_forward_compatible_devices_gate() {
    #[cfg(unix)]
    {
        use axum::body::Body;
        use axum::http::{Method, Request};
        use http_body_util::BodyExt;
        use invram_switchboard::agent::providers::invram_native::{
            DeployError, InvramNativeProvider,
        };
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::agent::{
            build_agent_router, AgentRuntimeStatusResponse, AgentServerConfig,
        };
        use invram_switchboard::core::provider::ModelProvider;
        use invram_switchboard::core::SwitchboardError;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use tower::ServiceExt;

        let _serial = ord021_env_lock().lock().await;

        let tmp = TempDir::new().expect("tmp dir");
        let models_dir = tmp.path().join("models");
        let capture_dir = tmp.path().join("capture");
        fs::create_dir_all(&models_dir).expect("mkdir models");
        fs::create_dir_all(&capture_dir).expect("mkdir capture");

        let g8d_file = models_dir.join("qwen-mock.g8d");
        write_synthetic_g8d_file(&g8d_file, 1_073_741_824); // 1 GiB

        // Mock v0.3.1 binary: `--help` lists `--device` ONLY (no `--devices`).
        let mock_v031 = tmp.path().join("invram-run-v031");
        fs::write(
            &mock_v031,
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then echo \"invram-run 0.3.1\"; exit 0; fi\n\
             if [ \"$1\" = \"--help\" ] || [ \"$2\" = \"--help\" ]; then\n\
               echo \"Usage: invram-run serve --model <path> --device <id> --host 127.0.0.1 --port <port>\"\n\
               exit 0\n\
             fi\n\
             exit 2\n",
        )
        .expect("write mock v031");
        fs::set_permissions(&mock_v031, fs::Permissions::from_mode(0o755))
            .expect("chmod mock v031");

        // Mock v0.3.3 binary: `--help` includes `--devices <csv>` and `serve` records argv.
        let mock_v033 = tmp.path().join("invram-run-v033");
        let v033_script = format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then echo \"invram-run 0.3.3\"; exit 0; fi\n\
             if [ \"$1\" = \"--help\" ] || [ \"$2\" = \"--help\" ]; then\n\
               echo \"Usage: invram-run serve --model <path> --device <id> --devices <csv> --host 127.0.0.1 --port <port>\"\n\
               exit 0\n\
             fi\n\
             printf '%s\\n' \"$@\" > \"{cap}/.argv_$$.tmp\"\n\
             mv \"{cap}/.argv_$$.tmp\" \"{cap}/argv_$$.txt\"\n\
             exec sleep 60\n",
            cap = capture_dir.display()
        );
        fs::write(&mock_v033, v033_script).expect("write mock v033");
        fs::set_permissions(&mock_v033, fs::Permissions::from_mode(0o755))
            .expect("chmod mock v033");

        // Verify GET /agent/runtime reports supports_multi_gpu=false for v0.3.1 and true for v0.3.3,
        // and POST /agent/deploy on v0.3.1 returns HTTP 400 Bad Request for multi-GPU .g8d.
        let agent_v031 = build_agent_router(AgentServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![models_dir.clone()],
            engram_dirs: vec![],
            invram_bin: Some(mock_v031.clone()),
        })
        .expect("agent v031");
        let rt_v031_resp = agent_v031
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/agent/runtime")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("rt v031");
        assert_eq!(rt_v031_resp.status(), StatusCode::OK);
        let rt_v031: AgentRuntimeStatusResponse = serde_json::from_slice(
            &rt_v031_resp
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes(),
        )
        .expect("parse rt v031");
        assert!(rt_v031.installed);
        assert!(!rt_v031.supports_multi_gpu);

        let dep_v031_http = agent_v031
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&DeployRequest {
                            provider: ProviderKind::InvramNative,
                            model_path: g8d_file.display().to_string(),
                            model_name: "g8d-multi".to_string(),
                            gpu_index: 0,
                            gpu_indices: vec![0, 1],
                            slot: Some(SlotAlias::Default),
                            engram: EngramSelection::None,
                            max_seq_len: 8192,
                            mtp: false,
                            mtp_k: None,
                            mtp_vocab_limit: None,
                            no_think: false,
                            cubin_dir: None,
                            allow_multi_model: true,
                        })
                        .expect("ser"),
                    ))
                    .expect("req"),
            )
            .await
            .expect("http deploy v031");
        assert_eq!(
            dep_v031_http.status(),
            StatusCode::BAD_REQUEST,
            "v0.3.1 agent must reject multi-GPU .g8d deploy with 400 Bad Request"
        );

        let agent_v033 = build_agent_router(AgentServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![models_dir.clone()],
            engram_dirs: vec![],
            invram_bin: Some(mock_v033.clone()),
        })
        .expect("agent v033");
        let rt_v033_resp = agent_v033
            .oneshot(
                Request::builder()
                    .uri("/agent/runtime")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("rt v033");
        let rt_v033: AgentRuntimeStatusResponse = serde_json::from_slice(
            &rt_v033_resp
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes(),
        )
        .expect("parse rt v033");
        assert!(rt_v033.installed);
        assert!(rt_v033.supports_multi_gpu);

        // Provider-level 2-GPU test: v0.3.1 preflight Red + 400 InvalidFlag -> hot-swap to v0.3.3 ->
        // preflight Green + live deploy with `--devices 0,1` and ZERO `--device` collision.
        let guards = AgentPathGuards::new(vec![models_dir.clone()], vec![], Some(&mock_v031));
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_v031),
            Arc::new(ord021_mock_two_gpus),
        )
        .expect("build invram provider");

        assert!(!provider.supports_multi_gpu_devices());
        let pf_v031 = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                model_path: g8d_file.display().to_string(),
                max_seq_len: 8192,
                engram: EngramSelection::None,
            })
            .expect("v031 preflight");
        assert_eq!(pf_v031.level, PreflightLevel::Red);
        assert!(
            pf_v031.message.contains("v0.3.3") || pf_v031.message.contains("--device"),
            "v0.3.1 multi-GPU preflight must explain upgrade / alternatives: {}",
            pf_v031.message
        );

        let prep_err = provider
            .prepare_deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: g8d_file.display().to_string(),
                model_name: "g8d-multi".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: Some(SlotAlias::Default),
                engram: EngramSelection::None,
                max_seq_len: 8192,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .expect_err("v0.3.1 prepare_deploy must fail");
        match prep_err {
            DeployError::Other(SwitchboardError::InvalidFlag { ref flag, .. }) => {
                assert_eq!(flag, "gpu_indices");
            }
            other => panic!("expected InvalidFlag(gpu_indices), got {other:?}"),
        }

        // Switch binary to mock v0.3.3 (clears probe cache) and spin up watcher for `/health`.
        let recorded_argv: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let server_handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let cap_w = capture_dir.clone();
        let argv_w = Arc::clone(&recorded_argv);
        let handles_w = Arc::clone(&server_handles);
        let stop_w = Arc::clone(&stop);
        let watcher = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = fs::read_dir(&cap_w) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if !name.starts_with("argv_") || !seen.insert(name) {
                            continue;
                        }
                        if let Ok(content) = fs::read_to_string(entry.path()) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            *argv_w.lock().expect("lock") = args;
                            if let Some(p) = port {
                                if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new().route(
                                            "/health",
                                            get(|| async {
                                                Json(json!({
                                                    "status": "ok",
                                                    "vram_weights_mib": 1024.0,
                                                    "vram_kv_mib": 32.0,
                                                    "uva_host_mib": 0.0,
                                                    "has_mtp": false,
                                                    "has_engram": false,
                                                    "queue_depth": 0
                                                }))
                                            }),
                                        );
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });

        provider.set_configured_bin(Some(mock_v033));
        assert!(provider.supports_multi_gpu_devices());

        let pf_v033 = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                model_path: g8d_file.display().to_string(),
                max_seq_len: 8192,
                engram: EngramSelection::None,
            })
            .expect("v033 preflight");
        assert_eq!(pf_v033.level, PreflightLevel::Green);
        assert_eq!(pf_v033.gpu_indices, vec![0, 1]);
        assert_eq!(pf_v033.gpu_total_mib, 24_576);

        let deployed = provider
            .deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: g8d_file.display().to_string(),
                model_name: "g8d-multi".to_string(),
                gpu_index: 0,
                gpu_indices: vec![0, 1],
                slot: Some(SlotAlias::Default),
                engram: EngramSelection::None,
                max_seq_len: 8192,
                mtp: false,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("deploy v0.3.3 multi-GPU .g8d");
        assert_eq!(deployed.gpu_index, 0);
        assert_eq!(deployed.gpu_indices, vec![0, 1]);
        assert_eq!(deployed.state, WorkerState::Healthy);

        let args = recorded_argv.lock().expect("lock").clone();
        assert!(
            args.windows(2).any(|w| w == ["--devices", "0,1"]),
            "expected `--devices 0,1` in v0.3.3 argv: {args:?}"
        );
        assert!(
            !args.iter().any(|a| a == "--device"),
            "v0.3.3 multi-GPU argv must NOT also emit `--device` (zero flag collision): {args:?}"
        );

        let _ = provider.unload_worker(&deployed.worker_id).await;
        stop.store(true, Ordering::SeqCst);
        let _ = watcher.await;
        for h in server_handles.lock().expect("lock").drain(..) {
            h.abort();
        }
    }
}

/// ORD-021 Test 5: End-to-End Gateway + CLI `--gpus 0,1 --json` + MCP + Profile Roundtrip.
/// Verifies `switchboard preflight ... --gpus 0,1 --json`, `switchboard load ... --gpus 0,1 --json`,
/// `switchboard mcp` `tools/list` (`gpus` property present on `switchboard_preflight_model` &
/// `switchboard_load_model`), and `Save Profile -> Pause -> Resume` preserving `gpu_indices: [0, 1]`.
#[tokio::test]
async fn qa_ord021_e2e_gateway_cli_gpus_mcp_and_profile_roundtrip() {
    use axum::routing::post;
    use invram_switchboard::core::agent_api::{
        compact_gpu_indices_field, normalize_gpu_indices, GpuTelemetry, HostTelemetry,
        UnloadRequest, WorkerInfo,
    };
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    let deployed_requests: Arc<Mutex<Vec<DeployRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let live_workers: Arc<Mutex<Vec<WorkerInfo>>> = Arc::new(Mutex::new(Vec::new()));
    let worker_seq = Arc::new(AtomicUsize::new(1));

    let lw_status = Arc::clone(&live_workers);
    let lw_deploy = Arc::clone(&live_workers);
    let lw_unload = Arc::clone(&live_workers);
    let dep_req_rec = Arc::clone(&deployed_requests);
    let seq_c = Arc::clone(&worker_seq);

    let mock_two_gpu_agent = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let workers = lw_status.lock().expect("lock").clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "local".to_string(),
                        version: "0.1.0".to_string(),
                        host: HostTelemetry {
                            os: "linux".to_string(),
                            arch: "x86_64".to_string(),
                            hostname: "dual-gpu-rig".to_string(),
                            cpu_cores: 16,
                            ram_total_mib: 65_536,
                            ram_free_mib: 40_000,
                        },
                        gpus: vec![
                            GpuTelemetry {
                                index: 0,
                                name: "Dual Rig GPU 0".to_string(),
                                total_vram_mib: 12_288,
                                used_vram_mib: 512,
                                free_vram_mib: 11_776,
                                temperature_c: Some(40),
                                power_watts: Some(30.0),
                                util_pct: Some(2),
                                is_unified_memory: false,
                            },
                            GpuTelemetry {
                                index: 1,
                                name: "Dual Rig GPU 1".to_string(),
                                total_vram_mib: 12_288,
                                used_vram_mib: 512,
                                free_vram_mib: 11_776,
                                temperature_c: Some(41),
                                power_watts: Some(31.0),
                                util_pct: Some(2),
                                is_unified_memory: false,
                            },
                        ],
                        workers,
                        uptime_secs: 100,
                    })
                }
            }),
        )
        .route(
            "/agent/inventory",
            get(|| async {
                Json(json!({
                    "models": [{
                        "id": "qwen-32b-gguf",
                        "name": "Qwen2.5-32B-Q4_K_M",
                        "path": "/models/Qwen2.5-32B-Q4_K_M.gguf",
                        "provider": "llama_cpp",
                        "size_bytes": 19_327_352_832u64,
                        "estimated_vram_mib": 18_432,
                        "supports_engram": false,
                        "supports_vision": false,
                        "supports_tools": true
                    }],
                    "engrams": [],
                    "available_providers": ["llama_cpp", "invram_native"]
                }))
            }),
        )
        .route(
            "/agent/preflight",
            post(|Json(req): Json<VramPreflightRequest>| async move {
                let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)
                    .unwrap_or_else(|_| vec![req.gpu_index]);
                let resp = if indices.len() > 1 {
                    VramPreflightResponse::evaluate_pooled(
                        &indices,
                        12_288 * (indices.len() as u64),
                        512 * (indices.len() as u64),
                        11_776,
                        18_432,
                        64,
                        vec![],
                    )
                } else {
                    VramPreflightResponse::evaluate(indices[0], 12_288, 512, 18_432, 64, vec![])
                };
                Json(resp)
            }),
        )
        .route(
            "/agent/deploy",
            post(move |Json(req): Json<DeployRequest>| {
                let lw = Arc::clone(&lw_deploy);
                let rec = Arc::clone(&dep_req_rec);
                let seq = seq_c.fetch_add(1, Ordering::SeqCst);
                async move {
                    rec.lock().expect("lock").push(req.clone());
                    let indices = normalize_gpu_indices(req.gpu_index, &req.gpu_indices)
                        .unwrap_or_else(|_| vec![req.gpu_index]);
                    let worker = WorkerInfo {
                        worker_id: format!("w-pooled-{seq}"),
                        provider: req.provider,
                        model_name: req.model_name,
                        model_path: req.model_path,
                        slot: req.slot,
                        gpu_index: indices[0],
                        gpu_indices: compact_gpu_indices_field(&indices),
                        host: "127.0.0.1".to_string(),
                        port: 18_100 + (seq as u16),
                        pid: Some(50_000 + seq as u32),
                        state: WorkerState::Healthy,
                        engram: req.engram,
                        engram_gpu_vram_mib: 0,
                        max_seq_len: req.max_seq_len,
                        mtp_enabled: req.mtp,
                        thinking_enabled: !req.no_think,
                        capabilities: ProviderCapabilities {
                            supports_vision: false,
                            supports_tools: true,
                            supports_engram: false,
                            supports_mtp: false,
                            max_seq_len: req.max_seq_len,
                        },
                        vram_weights_mib: 18_432.0,
                        vram_kv_mib: 64.0,
                        uva_host_mib: 0.0,
                        queue_depth: 0,
                        in_flight: 0,
                        tok_per_sec: Some(42.0),
                        ttft_ms: Some(35.0),
                        started_at_ms: 1_700_000_000,
                        last_error: None,
                    };
                    lw.lock().expect("lock").push(worker.clone());
                    Json(DeployResponse { worker })
                }
            }),
        )
        .route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let lw = Arc::clone(&lw_unload);
                async move {
                    lw.lock()
                        .expect("lock")
                        .retain(|w| w.worker_id != req.worker_id);
                    Json(UnloadResponse {
                        worker_id: req.worker_id,
                        unloaded: true,
                        released_vram_mib: Some(18_496),
                    })
                }
            }),
        );

    let (agent_port, _h_agent) = spawn_axum(mock_two_gpu_agent).await;
    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: format!("http://127.0.0.1:{agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let bin = env!("CARGO_BIN_EXE_switchboard");

    let run_cli_json = |args: Vec<String>| {
        let bin_path = bin.to_string();
        tokio::task::spawn_blocking(move || {
            let output = Command::new(&bin_path)
                .args(&args)
                .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
                .env("RUST_LOG", "debug")
                .output()
                .expect("run switchboard CLI");
            let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            assert!(
                output.status.success(),
                "CLI `{args:?}` failed with {:?}\nstdout: {stdout}\nstderr: {stderr}",
                output.status.code()
            );
            serde_json::from_str::<Value>(&stdout)
                .unwrap_or_else(|e| panic!("CLI `{args:?}` emitted non-JSON stdout ({e}):\n{stdout}"))
        })
    };

    // 1. CLI `switchboard preflight ... --gpus 0,1 --json` -> Green, gpu_total_mib == 24576, gpu_indices == [0, 1].
    let pf_out = run_cli_json(vec![
        "preflight".into(),
        "Qwen2.5-32B-Q4_K_M".into(),
        "--gpus".into(),
        "0,1".into(),
        "--ctx".into(),
        "8192".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join preflight CLI");
    assert_eq!(pf_out["ok"], true);
    assert_eq!(pf_out["preflight"]["level"], "green");
    assert_eq!(pf_out["preflight"]["gpu_total_mib"], 24_576);
    assert_eq!(pf_out["preflight"]["gpu_indices"], json!([0, 1]));

    // 2. CLI `switchboard load ... --gpus 0,1 --json` -> deploys pooled worker with gpu_indices == [0, 1].
    let load_out = run_cli_json(vec![
        "load".into(),
        "Qwen2.5-32B-Q4_K_M".into(),
        "--provider".into(),
        "llama_cpp".into(),
        "--gpus".into(),
        "0,1".into(),
        "--role".into(),
        "default".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join load CLI");
    assert_eq!(load_out["ok"], true);
    assert_eq!(load_out["worker"]["gpu_index"], 0);
    assert_eq!(load_out["worker"]["gpu_indices"], json!([0, 1]));
    {
        let reqs = deployed_requests.lock().expect("lock");
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].gpu_indices, vec![0, 1]);
    }

    // 3. `switchboard mcp` `tools/list` exposes `gpus` property on both
    //    `switchboard_preflight_model` and `switchboard_load_model`.
    let mcp_stdout = {
        let bin_path = bin.to_string();
        let url = gw_url.clone();
        tokio::task::spawn_blocking(move || {
            let mut child = Command::new(&bin_path)
                .args(["mcp", "--url", &url])
                .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
                .env("RUST_LOG", "debug")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn switchboard mcp");
            {
                let mut stdin = child.stdin.take().expect("mcp stdin");
                let reqs = concat!(
                    "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
                    "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n"
                );
                stdin.write_all(reqs.as_bytes()).expect("write mcp stdin");
                stdin.flush().expect("flush mcp stdin");
            }
            let out = child.wait_with_output().expect("wait mcp");
            assert!(out.status.success(), "mcp failed: {:?}", out.status.code());
            String::from_utf8(out.stdout).expect("mcp stdout utf8")
        })
        .await
        .expect("join mcp")
    };
    let mcp_lines: Vec<&str> = mcp_stdout.lines().collect();
    assert_eq!(mcp_lines.len(), 2);
    let tools_resp: Value = serde_json::from_str(mcp_lines[1]).expect("parse tools/list");
    let tools = tools_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    for tool_name in ["switchboard_preflight_model", "switchboard_load_model"] {
        let tool = tools
            .iter()
            .find(|t| t["name"] == tool_name)
            .unwrap_or_else(|| panic!("MCP tools/list missing `{tool_name}`"));
        assert!(
            tool["inputSchema"]["properties"]["gpus"].is_object(),
            "MCP tool `{tool_name}` must expose `gpus` property in inputSchema: {tool}"
        );
    }

    // 4. `Save Profile -> Pause -> Resume` roundtrip preserves `gpu_indices: [0, 1]`.
    let save_out = run_cli_json(vec![
        "profile".into(),
        "save".into(),
        "Dual GPU Rig".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join profile save");
    assert_eq!(save_out["ok"], true);
    assert_eq!(
        save_out["profiles_and_settings"]["profiles"][0]["preset"]["slots"][0]["gpu_indices"],
        json!([0, 1]),
        "saved profile must preserve gpu_indices: [0, 1]: {save_out}"
    );

    let pause_out = run_cli_json(vec![
        "pause".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join pause");
    assert_eq!(pause_out["ok"], true);
    assert_eq!(
        pause_out["pause"]["unloaded_workers"]
            .as_array()
            .expect("unloaded array")
            .len(),
        1
    );

    let resume_out = run_cli_json(vec![
        "resume".into(),
        "--json".into(),
        "--url".into(),
        gw_url.clone(),
    ])
    .await
    .expect("join resume");
    assert_eq!(resume_out["ok"], true);
    assert_eq!(
        resume_out["resume"]["deployed"][0]["gpu_indices"],
        json!([0, 1]),
        "resumed worker must preserve gpu_indices: [0, 1]: {resume_out}"
    );
    {
        let reqs = deployed_requests.lock().expect("lock");
        assert_eq!(
            reqs.len(),
            2,
            "expected initial deploy + resume redeploy"
        );
        assert_eq!(
            reqs[1].gpu_indices,
            vec![0, 1],
            "Resume must re-deploy with gpu_indices == [0, 1]"
        );
    }
}

// =============================================================================
// ORD-022 & ORD-023: Archive Updater, `--max-seq-len auto`, & Calibrated Cascade
// =============================================================================

/// ORD-022 Test 1: Verified `.tar.gz` Archive Updater Extraction + Zip-Slip/Symlink Rejection.
/// Asserts `DEFAULT_RUNTIME_UPDATE_URL` points to `invram-labs/invram-run`, verifies SHA-256 +
/// clean `.tar.gz` extraction keeping companion `.so` and `cubin/` beside `invram-run` + hot
/// registration via `POST /agent/runtime`, and rejects malicious `../escape` and symlink `.tar.gz`
/// archives with HTTP `422` and zero escaped files written.
#[tokio::test]
async fn qa_ord022_verified_targz_archive_updater_and_zipslip_rejection() {
    use invram_switchboard::gateway::updates::DEFAULT_RUNTIME_UPDATE_URL;

    assert_eq!(
        DEFAULT_RUNTIME_UPDATE_URL,
        "https://api.github.com/repos/invram-labs/invram-run/releases/latest",
        "DEFAULT_RUNTIME_UPDATE_URL must point strictly to invram-labs/invram-run"
    );

    #[cfg(unix)]
    {
        use invram_switchboard::gateway::state::GatewayState;
        use invram_switchboard::gateway::updates::{
            compute_file_sha256, ApplyUpdateResponse, RuntimeStatusResponse,
        };
        use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
        use invram_switchboard::EMBEDDED_UI_HTML;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::{Arc, Mutex};

        struct EnvRestore {
            allow_loopback: Option<String>,
            install_dir: Option<String>,
        }
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                match &self.allow_loopback {
                    Some(v) => std::env::set_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", v),
                    None => std::env::remove_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST"),
                }
                match &self.install_dir {
                    Some(v) => std::env::set_var("SWITCHBOARD_RUNTIME_INSTALL_DIR", v),
                    None => std::env::remove_var("SWITCHBOARD_RUNTIME_INSTALL_DIR"),
                }
            }
        }

        let _serial = ord021_env_lock().lock().await;
        let _env_guard = EnvRestore {
            allow_loopback: std::env::var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST").ok(),
            install_dir: std::env::var("SWITCHBOARD_RUNTIME_INSTALL_DIR").ok(),
        };

        let tmp = TempDir::new().expect("tempdir");
        let stage_good = tmp.path().join("stage_good");
        let good_root = stage_good.join("linux-x86_64");
        let good_cubin = good_root.join("cubin");
        fs::create_dir_all(&good_cubin).expect("mkdir good bundle");

        let bin_src = good_root.join("invram-run");
        fs::write(&bin_src, "#!/bin/sh\necho \"invram-run 0.3.3\"\n").expect("write invram-run");
        fs::set_permissions(&bin_src, fs::Permissions::from_mode(0o755)).expect("chmod invram-run");
        fs::write(good_root.join("libinvram_engine.so"), b"ELF-MOCK-SO-BYTES")
            .expect("write mock so");
        fs::write(good_cubin.join("test.cubin"), b"CUBIN-MOCK-BYTES").expect("write mock cubin");

        let good_archive = tmp.path().join("invram-run-v0.3.3-linux-x86_64.tar.gz");
        let tar_good = Command::new("tar")
            .args([
                "-czf",
                &good_archive.display().to_string(),
                "-C",
                &stage_good.display().to_string(),
                "linux-x86_64",
            ])
            .status()
            .expect("create good tar.gz");
        assert!(tar_good.success(), "tar good bundle failed");
        let good_bytes = fs::read(&good_archive).expect("read good tar.gz");
        let good_sha = compute_file_sha256(&good_archive).expect("sha256 good");

        // Malicious archive #1: Zip-Slip `../escape.txt` built via pure-Rust ustar block + gzip.
        let zipslip_archive = tmp.path().join("invram-run-zipslip.tar.gz");
        {
            let mut tar_buf = vec![0u8; 512 * 3];
            let entry_name = b"../escape.txt";
            let payload = b"escaped";
            tar_buf[0..entry_name.len()].copy_from_slice(entry_name);
            tar_buf[100..108].copy_from_slice(b"0000644\0");
            tar_buf[108..116].copy_from_slice(b"0000000\0");
            tar_buf[116..124].copy_from_slice(b"0000000\0");
            tar_buf[124..136].copy_from_slice(b"00000000007\0");
            tar_buf[136..148].copy_from_slice(b"14700000000\0");
            tar_buf[148..156].copy_from_slice(b"        ");
            tar_buf[156] = b'0';
            tar_buf[257..263].copy_from_slice(b"ustar\0");
            tar_buf[263..265].copy_from_slice(b"00");
            let cksum: u32 = tar_buf[0..512].iter().map(|&b| u32::from(b)).sum();
            let cksum_str = format!("{cksum:06o}\0 ");
            tar_buf[148..156].copy_from_slice(cksum_str.as_bytes());
            tar_buf[512..512 + payload.len()].copy_from_slice(payload);

            let raw_tar = tmp.path().join("zipslip.tar");
            fs::write(&raw_tar, &tar_buf).expect("write raw zipslip tar");
            let gz_out = Command::new("gzip")
                .args(["-c", &raw_tar.display().to_string()])
                .output()
                .expect("gzip zipslip tar");
            assert!(gz_out.status.success(), "gzip zipslip tar failed");
            fs::write(&zipslip_archive, &gz_out.stdout).expect("write zipslip tar.gz");
        }
        let zipslip_bytes = fs::read(&zipslip_archive).expect("read zipslip tar.gz");
        let zipslip_sha = compute_file_sha256(&zipslip_archive).expect("sha256 zipslip");

        // Malicious archive #2: Symlink entry `linux-x86_64/evil_link -> /etc/passwd`.
        let stage_sym = tmp.path().join("stage_sym");
        let sym_root = stage_sym.join("linux-x86_64");
        fs::create_dir_all(&sym_root).expect("mkdir sym stage");
        fs::write(sym_root.join("invram-run"), "#!/bin/sh\necho ok\n").expect("write sym bin");
        std::os::unix::fs::symlink("/etc/passwd", sym_root.join("evil_link"))
            .expect("create symlink");
        let sym_archive = tmp.path().join("invram-run-symlink.tar.gz");
        let tar_sym = Command::new("tar")
            .args([
                "-czf",
                &sym_archive.display().to_string(),
                "-C",
                &stage_sym.display().to_string(),
                "linux-x86_64",
            ])
            .status()
            .expect("create symlink tar.gz");
        assert!(tar_sym.success(), "tar symlink bundle failed");
        let sym_bytes = fs::read(&sym_archive).expect("read sym tar.gz");
        let sym_sha = compute_file_sha256(&sym_archive).expect("sha256 sym");

        // Mock loopback release file server serving good, zipslip, and symlink archives.
        let good_b = good_bytes.clone();
        let slip_b = zipslip_bytes.clone();
        let sym_b = sym_bytes.clone();
        let release_router = Router::new()
            .route(
                "/good.tar.gz",
                get(move || {
                    let b = good_b.clone();
                    async move { (StatusCode::OK, b) }
                }),
            )
            .route(
                "/zipslip.tar.gz",
                get(move || {
                    let b = slip_b.clone();
                    async move { (StatusCode::OK, b) }
                }),
            )
            .route(
                "/symlink.tar.gz",
                get(move || {
                    let b = sym_b.clone();
                    async move { (StatusCode::OK, b) }
                }),
            );
        let (rel_port, _h_rel) = spawn_axum(release_router).await;

        // Mock local agent capturing POST /agent/runtime hot-registration.
        let registered_paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reg_c = Arc::clone(&registered_paths);
        let agent_router = Router::new()
            .route(
                "/agent/runtime",
                get(|| async {
                    Json(RuntimeStatusResponse {
                        readiness: switchboard_gateway::updates::RuntimeReadiness::Missing,
                        installed: false,
                        binary_path: None,
                        version: None,
                        sha256: None,
                        supports_multi_gpu: false,
                    })
                })
                .post(move |Json(payload): Json<Value>| {
                    let reg = Arc::clone(&reg_c);
                    async move {
                        let bin_path = payload["binary_path"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string();
                        reg.lock().expect("lock").push(bin_path.clone());
                        Json(RuntimeStatusResponse {
                            readiness: switchboard_gateway::updates::RuntimeReadiness::Connected,
                            installed: true,
                            binary_path: Some(bin_path),
                            version: Some("invram-run 0.3.3".to_string()),
                            sha256: None,
                            supports_multi_gpu: true,
                        })
                    }
                }),
            );
        let (agent_port, _h_agent) = spawn_axum(agent_router).await;

        let install_parent = tmp.path().join("install_parent");
        let install_dir = install_parent.join("bin");
        fs::create_dir_all(&install_dir).expect("mkdir install_dir");
        std::env::set_var("SWITCHBOARD_ALLOW_LOOPBACK_UPDATE_TEST", "1");
        std::env::set_var("SWITCHBOARD_RUNTIME_INSTALL_DIR", &install_dir);

        let state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            local_agent_url: format!("http://127.0.0.1:{agent_port}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: EMBEDDED_UI_HTML,
        });
        let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
        let client = reqwest::Client::new();

        // 1. Valid `.tar.gz` bundle passes SHA-256, extracts cleanly, preserves companion `.so` +
        //    `cubin/test.cubin`, and hot-registers `invram-run` via `POST /agent/runtime`.
        let ok_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
            .json(&json!({
                "target": "invram_run",
                "download_url": format!("http://127.0.0.1:{rel_port}/good.tar.gz"),
                "asset_name": format!("invram-run-v0.3.3-{}.tar.gz", invram_switchboard::gateway::updates::current_platform_target()),
                "expected_sha256": good_sha,
                "user_approved": true
            }))
            .send()
            .await
            .expect("apply good tar.gz");
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let applied: ApplyUpdateResponse = ok_resp.json().await.expect("parse apply resp");
        assert!(applied.hot_registered, "expected hot_registered=true");
        assert_eq!(applied.verified_sha256, good_sha);
        let installed_bin = PathBuf::from(&applied.installed_path);
        assert!(installed_bin.is_file(), "installed invram-run must exist");
        let bundle_bin_dir = installed_bin.parent().expect("bin parent dir");
        assert!(
            bundle_bin_dir.join("libinvram_engine.so").is_file(),
            "companion libinvram_engine.so must remain beside invram-run"
        );
        assert!(
            bundle_bin_dir.join("cubin").join("test.cubin").is_file(),
            "companion cubin/test.cubin must remain beside invram-run"
        );
        assert_eq!(
            *registered_paths.lock().expect("lock"),
            vec![applied.installed_path.clone()],
            "POST /agent/runtime must receive exact extracted invram-run path"
        );

        // 2. Zip-Slip `../escape.txt` archive is rejected with HTTP 422 and zero escaped files.
        let slip_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
            .json(&json!({
                "target": "invram_run",
                "download_url": format!("http://127.0.0.1:{rel_port}/zipslip.tar.gz"),
                "asset_name": format!("invram-run-v0.3.3-{}.tar.gz", invram_switchboard::gateway::updates::current_platform_target()),
                "expected_sha256": zipslip_sha,
                "user_approved": true
            }))
            .send()
            .await
            .expect("apply zipslip tar.gz");
        assert_eq!(
            slip_resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "Zip-Slip archive must be rejected with 422"
        );
        let slip_body: Value = slip_resp.json().await.expect("zipslip json");
        assert_eq!(slip_body["error"]["code"], "invalid_archive");
        assert!(!install_parent.join("escape.txt").exists());
        assert!(!install_dir.join("escape.txt").exists());

        // 3. Symlink entry archive is rejected with HTTP 422 and zero escaped files/symlinks.
        let sym_resp = client
            .post(format!("http://127.0.0.1:{gw_port}/api/updates/apply"))
            .json(&json!({
                "target": "invram_run",
                "download_url": format!("http://127.0.0.1:{rel_port}/symlink.tar.gz"),
                "asset_name": format!("invram-run-v0.3.3-{}.tar.gz", invram_switchboard::gateway::updates::current_platform_target()),
                "expected_sha256": sym_sha,
                "user_approved": true
            }))
            .send()
            .await
            .expect("apply symlink tar.gz");
        assert_eq!(
            sym_resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "Symlink archive must be rejected with 422"
        );
        let sym_body: Value = sym_resp.json().await.expect("sym json");
        assert_eq!(sym_body["error"]["code"], "invalid_archive");
        assert_eq!(
            registered_paths.lock().expect("lock").len(),
            1,
            "malicious archives must never invoke POST /agent/runtime"
        );
    }
}

/// ORD-022 Test 2: End-to-End `--max-seq-len auto` (`--ctx auto`).
/// Verifies `InvramRunConfig` with `max_seq_len = 0` emits `--max-seq-len auto` while `1024`/`2048`
/// remain rejected, tight `12 GB` GPU (`11.1 GiB` `.g8d` weights) passes `auto` preflight cleanly,
/// and a mock `invram-run` booted with `auto` reporting `"max_seq_len": 16384` on `/health` updates
/// live `WorkerInfo.max_seq_len == 16384`.
#[tokio::test]
async fn qa_ord022_end_to_end_max_seq_len_auto() {
    use invram_switchboard::core::constants::MAX_SEQ_LEN_AUTO;
    use invram_switchboard::core::invram_flags::InvramRunConfig;
    use invram_switchboard::core::SwitchboardError;

    // 1. InvramRunConfig max_seq_len = 0 -> `--max-seq-len auto`; 1024 & 2048 still rejected.
    let mut cfg = InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18_100, "demo-auto");
    cfg.max_seq_len = MAX_SEQ_LEN_AUTO;
    let argv = cfg.to_serve_args().expect("build argv with auto");
    assert!(
        argv.windows(2).any(|w| w == ["--max-seq-len", "auto"]),
        "max_seq_len=0 must emit `--max-seq-len auto`, got {argv:?}"
    );
    for invalid_len in [1024u32, 2048] {
        cfg.max_seq_len = invalid_len;
        let err = cfg.to_serve_args().expect_err("1024/2048 must still be rejected");
        assert!(
            matches!(err, SwitchboardError::InvalidFlag { ref flag, .. } if flag == "--max-seq-len"),
            "expected InvalidFlag(--max-seq-len) for {invalid_len}, got {err:?}"
        );
    }

    #[cfg(unix)]
    {
        use invram_switchboard::agent::providers::invram_native::InvramNativeProvider;
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::core::agent_api::GpuTelemetry;
        use invram_switchboard::core::provider::ModelProvider;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        let _serial = ord021_env_lock().lock().await;

        let tmp = TempDir::new().expect("tempdir");
        let models_dir = tmp.path().join("models");
        let capture_dir = tmp.path().join("capture");
        fs::create_dir_all(&models_dir).expect("mkdir models");
        fs::create_dir_all(&capture_dir).expect("mkdir capture");

        // Tight 12 GB GPU (12288 MiB total, 384 MiB used) with 11.1 GiB (11366 MiB) `.g8d` weights.
        let g8d_tight = models_dir.join("qwen-35b-12gb.g8d");
        let weights_bytes: u64 = 11_366 * 1024 * 1024; // 11.1 GiB
        write_synthetic_g8d_file(&g8d_tight, weights_bytes);

        let mock_bin = tmp.path().join("invram-run-auto");
        let script = format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then echo \"invram-run 0.3.3\"; exit 0; fi\n\
             if [ \"$1\" = \"--help\" ] || [ \"$2\" = \"--help\" ]; then echo \"Usage: invram-run serve --max-seq-len auto\"; exit 0; fi\n\
             printf '%s\\n' \"$@\" > \"{cap}/.argv_$$.tmp\"\n\
             mv \"{cap}/.argv_$$.tmp\" \"{cap}/argv_$$.txt\"\n\
             exec sleep 60\n",
            cap = capture_dir.display()
        );
        fs::write(&mock_bin, script).expect("write mock invram-run");
        fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755))
            .expect("chmod mock invram-run");

        let tight_12gb_gpu = || {
            vec![GpuTelemetry {
                index: 0,
                name: "Mock 12GB Tight GPU".to_string(),
                total_vram_mib: 12_288,
                used_vram_mib: 384,
                free_vram_mib: 11_904,
                temperature_c: Some(42),
                power_watts: Some(30.0),
                util_pct: Some(3),
                is_unified_memory: false,
            }]
        };
        let guards = AgentPathGuards::new(vec![models_dir.clone()], vec![], Some(&mock_bin));
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            Some(mock_bin),
            Arc::new(tight_12gb_gpu),
        )
        .expect("provider");

        // 2. Tight 12 GB GPU passes `auto` preflight cleanly with 32 MiB KV floor (not Red).
        let pf = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: g8d_tight.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("auto preflight");
        assert_eq!(pf.estimated_kv_mib, 32, "auto KV preflight must use 32 MiB floor");
        assert_ne!(
            pf.level,
            PreflightLevel::Red,
            "11.1 GiB .g8d on 12 GB GPU must pass auto preflight cleanly: {pf:?}"
        );
        assert!(pf.message.contains("--max-seq-len auto"));

        // 3. Mock invram-run booted with `--max-seq-len auto` reporting `"max_seq_len": 16384`
        //    on `/health` updates live `WorkerInfo.max_seq_len == 16384`.
        let recorded_argv: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let server_handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let cap_w = capture_dir.clone();
        let argv_w = Arc::clone(&recorded_argv);
        let handles_w = Arc::clone(&server_handles);
        let stop_w = Arc::clone(&stop);
        let watcher = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = fs::read_dir(&cap_w) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if !name.starts_with("argv_") || !seen.insert(name) {
                            continue;
                        }
                        if let Ok(content) = fs::read_to_string(entry.path()) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            *argv_w.lock().expect("lock") = args;
                            if let Some(p) = port {
                                if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new().route(
                                            "/health",
                                            get(|| async {
                                                Json(json!({
                                                    "status": "ok",
                                                    "max_seq_len": 16384,
                                                    "vram_weights_mib": 11366.0,
                                                    "vram_kv_mib": 64.0,
                                                    "uva_host_mib": 0.0,
                                                    "has_mtp": true,
                                                    "has_engram": false,
                                                    "queue_depth": 0
                                                }))
                                            }),
                                        );
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });

        let deployed = provider
            .deploy(DeployRequest {
                provider: ProviderKind::InvramNative,
                model_path: g8d_tight.display().to_string(),
                model_name: "qwen-auto-ctx".to_string(),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                slot: Some(SlotAlias::Default),
                engram: EngramSelection::None,
                max_seq_len: MAX_SEQ_LEN_AUTO,
                mtp: true,
                mtp_k: None,
                mtp_vocab_limit: None,
                no_think: false,
                cubin_dir: None,
                allow_multi_model: true,
            })
            .await
            .expect("deploy with --max-seq-len auto");
        assert_eq!(deployed.state, WorkerState::Healthy);
        assert_eq!(
            deployed.max_seq_len, 16_384,
            "live WorkerInfo.max_seq_len must sync from /health max_seq_len"
        );
        assert_eq!(deployed.capabilities.max_seq_len, 16_384);
        let args = recorded_argv.lock().expect("lock").clone();
        assert!(
            args.windows(2).any(|w| w == ["--max-seq-len", "auto"]),
            "spawned invram-run must receive `--max-seq-len auto`: {args:?}"
        );

        let _ = provider.unload_worker(&deployed.worker_id).await;
        stop.store(true, Ordering::SeqCst);
        let _ = watcher.await;
        for h in server_handles.lock().expect("lock").drain(..) {
            h.abort();
        }
    }
}

/// ORD-023 Test 3: Built-In `<50 us` Calibrated Cascade Routing + Zero-JSON-Error Sanitizer.
/// Easy turn (`"What is 2+2?"`) scores `p >= 0.85` in `<5 ms` and routes to `fast` local `8 GB`
/// worker; hard turn (strict nested `json_schema` or multi-step distributed architecture prompt)
/// scores `p < 0.85` in `<5 ms` and auto-escalates to `planner` `48 GB` remote worker;
/// markdown-fenced `<think>...</think>\n```json\n{"ok":true}\n```` response on
/// `response_format: json_object` is cleanly unwrapped to valid JSON `{"ok":true}`.
#[tokio::test]
async fn qa_ord023_calibrated_cascade_routing_and_zero_json_error_sanitizer() {
    use axum::routing::post;
    use invram_switchboard::core::agent_api::{GpuTelemetry, HostTelemetry, WorkerInfo};
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::transport::TransportKind;
    use invram_switchboard::core::ui_api::{AddNodeRequest, NodeFleetEntry, RoutingStateResponse};
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    // Local 8 GB fast worker: returns raw wrapped `<think>...</think>\n```json\n{"ok":true}\n````
    // when requested with `response_format`, otherwise `"handled-by:fast-local-8gb"`.
    let fast_worker_router = Router::new().route(
        "/v1/chat/completions",
        post(|Json(req): Json<Value>| async move {
            let content = if req.get("response_format").is_some() {
                "<think>Checking schema fields carefully.</think>\n```json\n{\"ok\":true}\n```"
            } else {
                "handled-by:fast-local-8gb"
            };
            Json(json!({
                "id": "chatcmpl-fast",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "fast-local-8gb",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_worker_router).await;

    // Remote 48 GB planner node (served via LAN remote agent proxy `/agent/workers/:id/proxy/...`).
    let remote_planner_worker = WorkerInfo {
        worker_id: "w-planner-48gb".to_string(),
        provider: ProviderKind::InvramNative,
        model_name: "planner-remote-48gb".to_string(),
        model_path: "/models/planner-70b.g8d".to_string(),
        slot: Some(SlotAlias::Planner),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port: 18_110,
        pid: Some(42_001),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 65_536,
        mtp_enabled: true,
        thinking_enabled: true,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len: 65_536,
        },
        vram_weights_mib: 32_768.0,
        vram_kv_mib: 128.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(65.0),
        ttft_ms: Some(22.0),
        started_at_ms: 1_700_000_000,
        last_error: None,
    };
    let remote_w_clone = remote_planner_worker.clone();
    let remote_agent_router = Router::new()
        .route(
            "/agent/status",
            get(move || {
                let w = remote_w_clone.clone();
                async move {
                    Json(AgentStatusResponse {
                        node_id: "remote-48gb".to_string(),
                        version: "0.1.0".to_string(),
                        host: HostTelemetry {
                            os: "linux".to_string(),
                            arch: "x86_64".to_string(),
                            hostname: "rig-48gb".to_string(),
                            cpu_cores: 32,
                            ram_total_mib: 131_072,
                            ram_free_mib: 96_000,
                        },
                        gpus: vec![GpuTelemetry {
                            index: 0,
                            name: "Remote 48GB GPU".to_string(),
                            total_vram_mib: 49_152,
                            used_vram_mib: 32_896,
                            free_vram_mib: 16_256,
                            temperature_c: Some(46),
                            power_watts: Some(85.0),
                            util_pct: Some(10),
                            is_unified_memory: false,
                        }],
                        workers: vec![w],
                        uptime_secs: 200,
                    })
                }
            }),
        )
        .route(
            "/agent/workers/:worker_id/proxy/v1/chat/completions",
            post(|Json(req): Json<Value>| async move {
                let content = if req.get("response_format").is_some() {
                    "<think>Validating strict JSON schema response.</think>\n```json\n{\"ok\":true}\n```"
                } else {
                    "handled-by:planner-remote-48gb"
                };
                Json(json!({
                    "id": "chatcmpl-planner",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "planner-remote-48gb",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 16, "total_tokens": 56}
                }))
            }),
        );
    let (remote_agent_port, _h_remote) = spawn_axum(remote_agent_router).await;

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    let local_fast = WorkerInfo {
        worker_id: "w-fast-8gb".to_string(),
        provider: ProviderKind::InvramNative,
        model_name: "fast-local-8gb".to_string(),
        model_path: "/models/fast-8gb.g8d".to_string(),
        slot: Some(SlotAlias::Fast),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port: fast_port,
        pid: Some(41_001),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32_768,
        mtp_enabled: true,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len: 32_768,
        },
        vram_weights_mib: 4_096.0,
        vram_kv_mib: 32.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(120.0),
        ttft_ms: Some(9.0),
        started_at_ms: 1_700_000_000,
        last_error: None,
    };
    state.register_worker("local", &local_fast, true);
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(), // 0.85
                cascade_max_latency_ms: 5,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: None,
                ..SmartRoutingConfig::default()
            }),
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-fast-8gb".into(),
                model_name: "fast-local-8gb".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("configure calibrated cascade");

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state.clone())).await;
    let client = reqwest::Client::new();

    // Register remote 48 GB LAN node so its `w-planner-48gb` worker & Planner slot are online.
    let add_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/api/nodes"))
        .json(&AddNodeRequest {
            name: "Remote 48GB Rig".into(),
            transport: TransportKind::Lan,
            endpoint_url: Some(format!("http://127.0.0.1:{remote_agent_port}")),
            tailscale_host: None,
            ssh_tunnel: None,
            bearer_token: None,
        })
        .send()
        .await
        .expect("add remote 48gb node");
    assert_eq!(add_resp.status(), StatusCode::OK);
    let remote_entry: NodeFleetEntry = add_resp.json().await.expect("parse remote node");
    assert!(remote_entry.online);

    // 1. Easy turn ("What is 2+2?") -> p >= 0.85 in <5 ms -> routes to local 8 GB fast worker.
    let easy_resp: Value = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .send()
        .await
        .expect("easy chat")
        .json()
        .await
        .expect("easy json");
    assert_eq!(
        easy_resp["choices"][0]["message"]["content"],
        "handled-by:fast-local-8gb"
    );

    // 2. Hard turn A (strict nested json_schema) -> p < 0.85 in <5 ms -> escalates to remote 48 GB
    //    planner AND sanitizer unwraps `<think>...</think>\n```json\n{"ok":true}\n```` -> `{"ok":true}`.
    let hard_schema_resp: Value = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Produce a strict nested audit plan for distributed consensus migration."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "migration_plan",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "phases": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "step": {"type": "string"},
                                        "invariants": {
                                            "type": "object",
                                            "properties": {"quorum": {"type": "integer"}}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }))
        .send()
        .await
        .expect("hard schema chat")
        .json()
        .await
        .expect("hard schema json");
    assert_eq!(hard_schema_resp["model"], "planner-remote-48gb");
    assert_eq!(
        hard_schema_resp["choices"][0]["message"]["content"],
        "{\"ok\":true}",
        "Zero-JSON-Error sanitizer must strip <think> and markdown ```json fences"
    );

    // 3. Hard turn B (multi-step distributed architecture prompt) -> p < 0.85 -> escalates to remote 48 GB planner.
    let hard_arch_resp: Value = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{
                "role": "user",
                "content": "Design a multi-step distributed architecture proof for linearizable Raft state-machine replication with Byzantine root-cause deadlock analysis, formal invariants, and step-by-step security trade-offs across 5 regions."
            }]
        }))
        .send()
        .await
        .expect("hard arch chat")
        .json()
        .await
        .expect("hard arch json");
    assert_eq!(
        hard_arch_resp["choices"][0]["message"]["content"],
        "handled-by:planner-remote-48gb"
    );

    // 4. Explicit `response_format: { type: "json_object" }` on fast local worker also unwraps cleanly.
    let json_obj_resp: Value = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Return ok."}],
            "response_format": {"type": "json_object"}
        }))
        .send()
        .await
        .expect("json_object chat")
        .json()
        .await
        .expect("json_object json");
    let raw_content = json_obj_resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("string content");
    assert_eq!(raw_content, "{\"ok\":true}");
    let parsed_inner: Value = serde_json::from_str(raw_content).expect("valid unwrapped JSON");
    assert_eq!(parsed_inner["ok"], true);

    // 5. Verify routing feed recorded CalibratedCascade scores & <5 ms latencies.
    let routing: RoutingStateResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .send()
        .await
        .expect("get routing")
        .json()
        .await
        .expect("parse routing");
    let cascade_entries: Vec<_> = routing
        .feed
        .iter()
        .filter(|e| e.decision.rule_id == SmartRuleId::CalibratedCascade)
        .collect();
    assert!(
        cascade_entries.len() >= 3,
        "expected >= 3 CalibratedCascade feed entries, got {}",
        cascade_entries.len()
    );
    assert!(
        cascade_entries.iter().any(|e| {
            e.decision.target_worker_id == "w-fast-8gb"
                && e.decision.cascade_confidence.is_some_and(|p| p.as_f64() >= 0.85)
                && e.decision.cascade_latency_us.is_some_and(|us| us < 5_000)
        }),
        "missing fast local CalibratedCascade entry (p >= 0.85, <5 ms)"
    );
    assert!(
        cascade_entries.iter().any(|e| {
            e.decision.target_worker_id == "w-planner-48gb"
                && e.decision.cascade_confidence.is_some_and(|p| p.as_f64() < 0.85)
                && e.decision.cascade_latency_us.is_some_and(|us| us < 5_000)
        }),
        "missing escalated remote CalibratedCascade entry (p < 0.85, <5 ms)"
    );
}

/// ORD-023 Test 4: Attached External `<5 ms` Classifier Node + Timeout Fail-Open + CLI Roundtrip.
/// Mock external classifier returning `{"p": 0.42}` escalates to heavy worker; slow/hung classifier
/// (`50 ms` > `5 ms` budget) or malformed non-JSON classifier fails open cleanly to the built-in
/// calibrated scorer with `200 OK` and `0` client errors; CLI
/// `switchboard mode --cascade on --cascade-threshold 0.85 --json` roundtrips cleanly.
#[tokio::test]
async fn qa_ord023_external_classifier_fail_open_and_cli_roundtrip() {
    use axum::routing::post;
    use invram_switchboard::core::agent_api::WorkerInfo;
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::ui_api::RoutingStateResponse;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let fast_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-fast",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "fast-local",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fast-local"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10}
            }))
        }),
    );
    let heavy_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-heavy",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "heavy-planner",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "heavy-planner"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_router).await;
    let (heavy_port, _h_heavy) = spawn_axum(heavy_router).await;

    let classifier_router = Router::new()
        .route("/low", post(|| async { Json(json!({ "p": 0.42 })) }))
        .route(
            "/slow",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                Json(json!({ "p": 0.10 }))
            }),
        )
        .route(
            "/malformed",
            post(|| async { (StatusCode::OK, "not-valid-json {{{") }),
        );
    let (cls_port, _h_cls) = spawn_axum(classifier_router).await;

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    let mk_worker = |id: &str, name: &str, port: u16, slot: SlotAlias, weights_mib: f64| WorkerInfo {
        worker_id: id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: name.to_string(),
        model_path: format!("/models/{name}.g8d"),
        slot: Some(slot),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(43_000),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32_768,
        mtp_enabled: false,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: false,
            max_seq_len: 32_768,
        },
        vram_weights_mib: weights_mib,
        vram_kv_mib: 32.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(90.0),
        ttft_ms: Some(10.0),
        started_at_ms: 1_700_000_000,
        last_error: None,
    };
    state.register_worker(
        "local",
        &mk_worker("w-fast", "fast-local", fast_port, SlotAlias::Fast, 4_096.0),
        true,
    );
    state.register_worker(
        "local",
        &mk_worker(
            "w-heavy",
            "heavy-planner",
            heavy_port,
            SlotAlias::Planner,
            24_576.0,
        ),
        true,
    );
    state
        .update_routing(
            None,
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-fast".into(),
                model_name: "fast-local".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("bind default");

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state.clone())).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::new();

    // 1. External classifier returning `{"p": 0.42}` escalates an easy prompt to heavy worker.
    //    Use 50 ms budget on `/low` so loopback TCP jitter in CI never flakes the positive test.
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(),
                cascade_max_latency_ms: 50,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/low")),
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("set /low external classifier");

    let low_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .send()
        .await
        .expect("low classifier chat");
    assert_eq!(low_resp.status(), StatusCode::OK);
    let low_body: Value = low_resp.json().await.expect("low json");
    assert_eq!(
        low_body["choices"][0]["message"]["content"], "heavy-planner",
        "external classifier p=0.42 must escalate easy prompt to heavy worker"
    );

    let routing_after_low: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing")
        .json()
        .await
        .expect("routing json");
    let latest_low = routing_after_low.feed.first().expect("latest feed entry");
    assert_eq!(latest_low.decision.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(
        latest_low
            .decision
            .cascade_confidence
            .map(ConfidenceThreshold::as_milli),
        Some(420)
    );

    // 2. Slow/hung external classifier (50 ms > 5 ms budget) fails open cleanly to built-in scorer.
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(),
                cascade_max_latency_ms: 5,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/slow")),
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("set /slow external classifier");

    let slow_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .send()
        .await
        .expect("slow classifier chat");
    assert_eq!(slow_resp.status(), StatusCode::OK);
    let slow_body: Value = slow_resp.json().await.expect("slow json");
    assert_eq!(
        slow_body["choices"][0]["message"]["content"], "fast-local",
        "timed-out external classifier must fail open cleanly to built-in scorer"
    );

    // 3. Malformed non-JSON external classifier fails open cleanly to built-in scorer (200 OK).
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(),
                cascade_max_latency_ms: 25,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/malformed")),
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("set /malformed external classifier");

    let bad_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .send()
        .await
        .expect("malformed classifier chat");
    assert_eq!(bad_resp.status(), StatusCode::OK);
    let bad_body: Value = bad_resp.json().await.expect("malformed json");
    assert_eq!(
        bad_body["choices"][0]["message"]["content"], "fast-local",
        "malformed external classifier must fail open cleanly to built-in scorer"
    );

    // 4. CLI roundtrip: `switchboard mode --cascade on --cascade-threshold 0.85 --json`.
    let bin = env!("CARGO_BIN_EXE_switchboard").to_string();
    let cli_url = gw_url.clone();
    let mode_out: Value = tokio::task::spawn_blocking(move || {
        let output = Command::new(&bin)
            .args([
                "mode",
                "--cascade",
                "on",
                "--cascade-threshold",
                "0.85",
                "--cascade-max-ms",
                "5",
                "--cascade-url",
                "none",
                "--json",
                "--url",
                &cli_url,
            ])
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("RUST_LOG", "debug")
            .output()
            .expect("run switchboard mode CLI");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard mode failed with {:?}\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        serde_json::from_str::<Value>(&stdout)
            .unwrap_or_else(|e| panic!("non-JSON stdout ({e}):\n{stdout}"))
    })
    .await
    .expect("join mode CLI");

    assert_eq!(mode_out["ok"], true);
    assert_eq!(
        mode_out["routing"]["config"]["enable_calibrated_cascade"],
        true
    );
    assert_eq!(
        mode_out["routing"]["config"]["cascade_confidence_threshold"],
        0.85
    );
    assert_eq!(mode_out["routing"]["config"]["cascade_max_latency_ms"], 5);
    assert!(mode_out["routing"]["config"]["cascade_classifier_url"].is_null());
}

/// ORD-024 Test 1: Built-In Two-Stop Single-Pass Calibrated Cascade Early-Exit vs Murky Deep Check.
/// Verifies Stop 1 (`33%` early exit on `"What is 2+2?"`), Stop 2 (`50%` murky deep check staying on
/// Fast worker for benign `json_object` and short fenced Rust snippet with `coding_engram_recommended`,
/// escalating to Heavy worker on genuinely hard distributed consensus proof), and UTF-8 safety.
#[tokio::test]
async fn qa_ord024_two_stop_built_in_early_exit_vs_murky_deep_check() {
    use axum::routing::post;
    use invram_switchboard::core::agent_api::WorkerInfo;
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::ui_api::RoutingStateResponse;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let fast_router = Router::new().route(
        "/v1/chat/completions",
        post(|Json(req): Json<Value>| async move {
            let content = if req.get("response_format").is_some() {
                "{\"greeting\":\"hello\"}"
            } else {
                "handled-by:fast-8gb"
            };
            Json(json!({
                "id": "chatcmpl-fast-w10",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "fast-local-8gb",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}
            }))
        }),
    );
    let heavy_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-heavy-w10",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "heavy-48gb",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "handled-by:heavy-48gb"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 24, "completion_tokens": 16, "total_tokens": 40}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_router).await;
    let (heavy_port, _h_heavy) = spawn_axum(heavy_router).await;

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    let mk_worker = |id: &str, name: &str, port: u16, slot: SlotAlias, weights_mib: f64| WorkerInfo {
        worker_id: id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: name.to_string(),
        model_path: format!("/models/{name}.g8d"),
        slot: Some(slot),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(44_000),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32_768,
        mtp_enabled: true,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len: 32_768,
        },
        vram_weights_mib: weights_mib,
        vram_kv_mib: 32.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(110.0),
        ttft_ms: Some(9.0),
        started_at_ms: 1_700_000_000,
        last_error: None,
    };

    state.register_worker(
        "local",
        &mk_worker("w-fast-8gb", "fast-local-8gb", fast_port, SlotAlias::Fast, 8_192.0),
        true,
    );
    state.register_worker(
        "local",
        &mk_worker(
            "w-heavy-48gb",
            "heavy-48gb",
            heavy_port,
            SlotAlias::Planner,
            49_152.0,
        ),
        true,
    );
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(), // 0.85
                cascade_max_latency_ms: 5,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: None,
                cascade_two_stop_enabled: true,
                cascade_stop1_depth_pct: 33,
                cascade_stop2_depth_pct: 50,
                ..SmartRoutingConfig::default()
            }),
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-fast-8gb".into(),
                model_name: "fast-local-8gb".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("configure two-stop cascade");

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::new();

    // 1. Easy clear turn ("What is 2+2?") -> Stop 1 (33%), p >= 0.85, early-exit to Fast worker.
    let easy_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .send()
        .await
        .expect("easy turn")
        .json()
        .await
        .expect("easy json");
    assert_eq!(easy_resp["choices"][0]["message"]["content"], "handled-by:fast-8gb");

    let feed1: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 1")
        .json()
        .await
        .expect("routing 1 json");
    let d1 = &feed1.feed.last().expect("feed1 entry").decision;
    assert_eq!(d1.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d1.target_worker_id, "w-fast-8gb");
    assert_eq!(d1.cascade_stop_reached, Some(1));
    assert_eq!(d1.cascade_tap_depth_pct, Some(33));
    assert!(d1.cascade_confidence.is_some_and(|p| p.as_f64() >= 0.85));
    assert!(
        d1.reason.contains("early-exit"),
        "expected Stop 1 early-exit reason, got: {}",
        d1.reason
    );

    // 2a. Benign murky turn (json_object greeting) -> Stop 2 (50%), p >= 0.85, kept on Fast worker.
    let benign_json_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Return a short JSON greeting"}]
        }))
        .send()
        .await
        .expect("benign json turn")
        .json()
        .await
        .expect("benign json body");
    assert_eq!(
        benign_json_resp["choices"][0]["message"]["content"],
        "{\"greeting\":\"hello\"}"
    );
    let feed2a: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 2a")
        .json()
        .await
        .expect("routing 2a json");
    let d2a = &feed2a.feed.last().expect("feed2a entry").decision;
    assert_eq!(d2a.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d2a.target_worker_id, "w-fast-8gb");
    assert_eq!(d2a.cascade_stop_reached, Some(2));
    assert_eq!(d2a.cascade_tap_depth_pct, Some(50));
    assert!(d2a.cascade_confidence.is_some_and(|p| p.as_f64() >= 0.85));

    // 2b. Benign murky turn (short ```rust``` function prompt) -> Stop 2 (50%), p >= 0.85,
    //     kept on Fast worker, AND cascade_coding_engram_recommended == Some(true).
    let benign_code_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{
                "role": "user",
                "content": "Explain what this short function returns:\n```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```"
            }]
        }))
        .send()
        .await
        .expect("benign code turn")
        .json()
        .await
        .expect("benign code body");
    assert_eq!(
        benign_code_resp["choices"][0]["message"]["content"],
        "handled-by:fast-8gb"
    );
    let feed2b: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 2b")
        .json()
        .await
        .expect("routing 2b json");
    let d2b = &feed2b.feed.last().expect("feed2b entry").decision;
    assert_eq!(d2b.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d2b.target_worker_id, "w-fast-8gb");
    assert_eq!(d2b.cascade_stop_reached, Some(2));
    assert_eq!(d2b.cascade_tap_depth_pct, Some(50));
    assert!(d2b.cascade_confidence.is_some_and(|p| p.as_f64() >= 0.85));
    assert_eq!(d2b.cascade_coding_engram_recommended, Some(true));

    // 3. Genuinely hard murky turn -> Stop 2 (50%), p < 0.85, escalated to Heavy worker.
    let hard_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{
                "role": "user",
                "content": "Design a distributed consensus protocol and prove deadlock freedom across partitions"
            }]
        }))
        .send()
        .await
        .expect("hard turn")
        .json()
        .await
        .expect("hard body");
    assert_eq!(
        hard_resp["choices"][0]["message"]["content"],
        "handled-by:heavy-48gb"
    );
    let feed3: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 3")
        .json()
        .await
        .expect("routing 3 json");
    let d3 = &feed3.feed.last().expect("feed3 entry").decision;
    assert_eq!(d3.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d3.target_worker_id, "w-heavy-48gb");
    assert_eq!(d3.cascade_stop_reached, Some(2));
    assert_eq!(d3.cascade_tap_depth_pct, Some(50));
    assert!(d3.cascade_confidence.is_some_and(|p| p.as_f64() < 0.85));

    // 4. Multi-byte UTF-8 prompt -> zero panics and 200 OK.
    let utf8_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "你好世界 🚀🎉✨ ééé"}]
        }))
        .send()
        .await
        .expect("utf8 turn");
    assert_eq!(utf8_resp.status(), StatusCode::OK);
    let utf8_body: Value = utf8_resp.json().await.expect("utf8 json");
    assert_eq!(
        utf8_body["choices"][0]["message"]["content"],
        "handled-by:fast-8gb"
    );
}

/// ORD-024 Test 2: Single-Pass GPU Classifier Wire Contract, `T_cal >= 1.0` Calibration Floor Guard,
/// Depth Clamping (`15..=33`, `34..=67`), CLI `switchboard mode`, & MCP `switchboard_set_global_mode`.
#[tokio::test]
async fn qa_ord024_single_pass_gpu_classifier_two_stop_wire_contract_and_tcal_guard() {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    use axum::routing::post;
    use invram_switchboard::core::agent_api::WorkerInfo;
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::ui_api::RoutingStateResponse;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let fast_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-fast-gpu",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "fast-local",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fast-local"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            }))
        }),
    );
    let heavy_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-heavy-gpu",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "heavy-planner",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "heavy-planner"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_router).await;
    let (heavy_port, _h_heavy) = spawn_axum(heavy_router).await;

    let captured_stop1: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_overconf: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_s1 = Arc::clone(&captured_stop1);
    let cap_oc = Arc::clone(&captured_overconf);

    let classifier_router = Router::new()
        .route(
            "/stop1",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_s1);
                async move {
                    cap.lock().expect("lock stop1").push(body);
                    Json(json!({
                        "p": 0.93,
                        "stop_reached": 1,
                        "tap_depth_pct": 25,
                        "tap_layer": 9
                    }))
                }
            }),
        )
        .route(
            "/overconfident",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_oc);
                async move {
                    cap.lock().expect("lock overconfident").push(body);
                    Json(json!({
                        "p": 0.90,
                        "temperature_cal": 0.25,
                        "stop_reached": 2,
                        "tap_depth_pct": 50,
                        "tap_layer": 14,
                        "coding_engram_recommended": true
                    }))
                }
            }),
        );
    let (cls_port, _h_cls) = spawn_axum(classifier_router).await;

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    let mk_worker = |id: &str, name: &str, port: u16, slot: SlotAlias, weights_mib: f64| WorkerInfo {
        worker_id: id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: name.to_string(),
        model_path: format!("/models/{name}.g8d"),
        slot: Some(slot),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(45_000),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32_768,
        mtp_enabled: false,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: false,
            max_seq_len: 32_768,
        },
        vram_weights_mib: weights_mib,
        vram_kv_mib: 32.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(95.0),
        ttft_ms: Some(10.0),
        started_at_ms: 1_700_000_000,
        last_error: None,
    };

    state.register_worker(
        "local",
        &mk_worker("w-fast", "fast-local", fast_port, SlotAlias::Fast, 8_192.0),
        true,
    );
    state.register_worker(
        "local",
        &mk_worker(
            "w-heavy",
            "heavy-planner",
            heavy_port,
            SlotAlias::Planner,
            49_152.0,
        ),
        true,
    );
    state
        .update_routing(
            None,
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-fast".into(),
                model_name: "fast-local".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("bind default");

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state.clone())).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::new();

    // 1. Endpoint `/stop1`: verify single-pass wire payload in ONE POST & Stop 1 Fast routing.
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(), // 0.85
                cascade_max_latency_ms: 50,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/stop1")),
                cascade_two_stop_enabled: true,
                cascade_stop1_depth_pct: 25,
                cascade_stop2_depth_pct: 50,
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("configure /stop1");

    let s1_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is the capital of France?"}]
        }))
        .send()
        .await
        .expect("stop1 chat")
        .json()
        .await
        .expect("stop1 json");
    assert_eq!(s1_resp["choices"][0]["message"]["content"], "fast-local");

    {
        let reqs = captured_stop1.lock().expect("lock stop1");
        assert_eq!(reqs.len(), 1, "single-pass classifier must receive exactly 1 HTTP POST");
        let payload = &reqs[0];
        assert_eq!(payload["threshold"], 0.85);
        assert_eq!(payload["two_stop"]["enabled"], true);
        assert_eq!(payload["two_stop"]["stop1_depth_pct"], 25);
        assert_eq!(payload["two_stop"]["stop2_depth_pct"], 50);
        assert_eq!(payload["two_stop"]["max_depth_pct"], 67);
        assert_eq!(payload["two_stop"]["early_exit_if_confident"], true);
        assert_eq!(payload["two_stop"]["min_calibration_temp"], 1.0);
    }

    let r_s1: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing s1")
        .json()
        .await
        .expect("routing s1 json");
    let d_s1 = &r_s1.feed.last().expect("s1 feed").decision;
    assert_eq!(d_s1.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d_s1.target_worker_id, "w-fast");
    assert_eq!(d_s1.cascade_stop_reached, Some(1));
    assert_eq!(d_s1.cascade_tap_depth_pct, Some(25));
    assert_eq!(d_s1.cascade_tap_layer, Some(9));
    assert_eq!(
        d_s1.cascade_confidence.map(ConfidenceThreshold::as_milli),
        Some(930)
    );

    // 2. Endpoint `/overconfident`: p=0.90 at T_cal=0.25 must be softened back to T_cal>=1.0 (~0.634)
    //    and escalate to Heavy worker with Stop 2 metadata + coding_engram_recommended=true.
    state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(), // 0.85
                cascade_max_latency_ms: 50,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(format!("http://127.0.0.1:{cls_port}/overconfident")),
                cascade_two_stop_enabled: true,
                cascade_stop1_depth_pct: 25,
                cascade_stop2_depth_pct: 50,
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("configure /overconfident");

    let oc_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Refactor this lock-free queue safely."}]
        }))
        .send()
        .await
        .expect("overconfident chat")
        .json()
        .await
        .expect("overconfident json");
    assert_eq!(
        oc_resp["choices"][0]["message"]["content"], "heavy-planner",
        "T_cal >= 1.0 calibration floor must soften p=0.90 @ T=0.25 (~0.634 < 0.85) and escalate"
    );

    {
        let reqs = captured_overconf.lock().expect("lock overconfident");
        assert_eq!(reqs.len(), 1, "expected 1 POST to /overconfident");
    }

    let r_oc: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing oc")
        .json()
        .await
        .expect("routing oc json");
    let d_oc = &r_oc.feed.last().expect("oc feed").decision;
    assert_eq!(d_oc.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d_oc.target_worker_id, "w-heavy");
    assert_eq!(d_oc.cascade_stop_reached, Some(2));
    assert_eq!(d_oc.cascade_tap_depth_pct, Some(50));
    assert_eq!(d_oc.cascade_tap_layer, Some(14));
    assert_eq!(d_oc.cascade_coding_engram_recommended, Some(true));
    let softened_milli = d_oc
        .cascade_confidence
        .expect("softened confidence")
        .as_milli();
    assert!(
        (630..=638).contains(&softened_milli),
        "expected softened confidence ~634 milli (0.634), got {softened_milli}"
    );

    // 3. Depth clamping via `update_routing`: stop1=5 -> 15, stop2=95 -> 67.
    let clamped = state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_two_stop_enabled: true,
                cascade_stop1_depth_pct: 5,
                cascade_stop2_depth_pct: 95,
                ..SmartRoutingConfig::default()
            }),
            None,
        )
        .expect("clamped update_routing");
    assert_eq!(clamped.config.cascade_stop1_depth_pct, 15);
    assert_eq!(clamped.config.cascade_stop2_depth_pct, 67);

    // 4. CLI roundtrip: `switchboard mode --cascade-two-stop on --cascade-stop1-pct 25 --cascade-stop2-pct 50 --json`.
    let bin = env!("CARGO_BIN_EXE_switchboard").to_string();
    let cli_url = gw_url.clone();
    let bin_cli = bin.clone();
    let cli_out: Value = tokio::task::spawn_blocking(move || {
        let output = Command::new(&bin_cli)
            .args([
                "mode",
                "--cascade-two-stop",
                "on",
                "--cascade-stop1-pct",
                "25",
                "--cascade-stop2-pct",
                "50",
                "--json",
                "--url",
                &cli_url,
            ])
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("RUST_LOG", "debug")
            .output()
            .expect("run switchboard mode CLI");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard mode CLI failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        serde_json::from_str::<Value>(&stdout)
            .unwrap_or_else(|e| panic!("non-JSON stdout ({e}):\n{stdout}"))
    })
    .await
    .expect("join CLI");
    assert_eq!(cli_out["ok"], true);
    assert_eq!(cli_out["routing"]["config"]["cascade_two_stop_enabled"], true);
    assert_eq!(cli_out["routing"]["config"]["cascade_stop1_depth_pct"], 25);
    assert_eq!(cli_out["routing"]["config"]["cascade_stop2_depth_pct"], 50);

    // 5. MCP roundtrip: `switchboard_set_global_mode` + alias `switchboard_set_mode` over live `switchboard mcp`.
    let mcp_url = gw_url.clone();
    let mcp_lines: Vec<Value> = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(&bin)
            .args(["mcp", "--url", &mcp_url])
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn switchboard mcp");
        {
            let mut stdin = child.stdin.take().expect("mcp stdin");
            let msgs = [
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "qa-w10", "version": "1.0"}}
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "switchboard_set_global_mode",
                        "arguments": {
                            "cascade": true,
                            "cascade_two_stop": true,
                            "cascade_stop1_pct": 20,
                            "cascade_stop2_pct": 60
                        }
                    }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "switchboard_set_mode",
                        "arguments": {
                            "cascade_two_stop": false,
                            "cascade_stop1_pct": 30,
                            "cascade_stop2_pct": 55
                        }
                    }
                }),
            ];
            for msg in msgs {
                writeln!(stdin, "{msg}").expect("write mcp msg");
            }
            stdin.flush().expect("flush mcp stdin");
        }
        let output = child.wait_with_output().expect("wait mcp");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 mcp stdout");
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard mcp failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        stdout
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<Value>(l).expect("parse mcp jsonrpc line"))
            .collect()
    })
    .await
    .expect("join MCP");

    assert_eq!(mcp_lines.len(), 3, "expected 3 MCP JSON-RPC responses");
    assert_eq!(mcp_lines[1]["id"], 2);
    assert_eq!(mcp_lines[1]["result"]["isError"], false);
    let mcp_r1: Value = serde_json::from_str(
        mcp_lines[1]["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp text 1"),
    )
    .expect("parse mcp text 1");
    assert_eq!(mcp_r1["ok"], true);
    assert_eq!(mcp_r1["routing"]["config"]["cascade_two_stop_enabled"], true);
    assert_eq!(mcp_r1["routing"]["config"]["cascade_stop1_depth_pct"], 20);
    assert_eq!(mcp_r1["routing"]["config"]["cascade_stop2_depth_pct"], 60);

    assert_eq!(mcp_lines[2]["id"], 3);
    assert_eq!(mcp_lines[2]["result"]["isError"], false);
    let mcp_r2: Value = serde_json::from_str(
        mcp_lines[2]["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp text 2"),
    )
    .expect("parse mcp text 2");
    assert_eq!(mcp_r2["ok"], true);
    assert_eq!(mcp_r2["routing"]["config"]["cascade_two_stop_enabled"], false);
    assert_eq!(mcp_r2["routing"]["config"]["cascade_stop1_depth_pct"], 30);
    assert_eq!(mcp_r2["routing"]["config"]["cascade_stop2_depth_pct"], 55);
}

fn assert_valid_png_256(bytes: &[u8], label: &str) {
    assert!(
        bytes.len() > 33,
        "{label}: PNG too short ({} bytes)",
        bytes.len()
    );
    assert_eq!(
        &bytes[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "{label}: missing PNG magic signature"
    );
    let ihdr_len = u32::from_be_bytes(bytes[8..12].try_into().expect("ihdr len"));
    assert_eq!(ihdr_len, 13, "{label}: IHDR chunk length must be 13");
    assert_eq!(&bytes[12..16], b"IHDR", "{label}: first chunk must be IHDR");
    let width = u32::from_be_bytes(bytes[16..20].try_into().expect("png width"));
    let height = u32::from_be_bytes(bytes[20..24].try_into().expect("png height"));
    assert_eq!(width, 256, "{label}: PNG width must be 256");
    assert_eq!(height, 256, "{label}: PNG height must be 256");
    assert!(
        bytes.ends_with(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]),
        "{label}: PNG must end with valid IEND chunk"
    );
}

/// ORD-025 Test 1: Desktop App assets (`/icon.svg`, `/icon-256.png`, `/favicon.ico`,
/// `/manifest.webmanifest`), `/ui` `manifest-src 'self'` CSP, cross-origin CSRF `403`
/// guards on `/api/app/quit` & `/api/app/install`, and isolated `install-app` /
/// `uninstall-app` lifecycle under `--root <tempdir>`.
#[tokio::test]
async fn qa_ord025_desktop_app_assets_manifest_install_and_security() {
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(15))
        .build()
        .expect("http client");

    // 1. GET /icon.svg
    let svg_resp = client
        .get(format!("{gw_url}/icon.svg"))
        .send()
        .await
        .expect("get /icon.svg");
    assert_eq!(svg_resp.status(), StatusCode::OK);
    let svg_ct = svg_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        svg_ct.contains("image/svg+xml"),
        "expected image/svg+xml, got `{svg_ct}`"
    );
    let svg_body = svg_resp.text().await.expect("svg text");
    assert!(svg_body.contains("<svg"), "SVG body missing `<svg`");

    // 2. GET /icon-256.png
    let png_resp = client
        .get(format!("{gw_url}/icon-256.png"))
        .send()
        .await
        .expect("get /icon-256.png");
    assert_eq!(png_resp.status(), StatusCode::OK);
    let png_ct = png_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        png_ct.contains("image/png"),
        "expected image/png, got `{png_ct}`"
    );
    let png_bytes = png_resp.bytes().await.expect("png bytes");
    assert_valid_png_256(&png_bytes, "GET /icon-256.png");

    // 3. GET /favicon.ico
    let ico_resp = client
        .get(format!("{gw_url}/favicon.ico"))
        .send()
        .await
        .expect("get /favicon.ico");
    assert_eq!(ico_resp.status(), StatusCode::OK);
    let ico_bytes = ico_resp.bytes().await.expect("favicon bytes");
    assert!(
        ico_bytes.len() > 22 && ico_bytes[0..6] == [0, 0, 1, 0, 1, 0],
        "favicon.ico must carry a valid ICONDIR header"
    );

    // 4. GET /manifest.webmanifest
    let manifest_resp = client
        .get(format!("{gw_url}/manifest.webmanifest"))
        .send()
        .await
        .expect("get /manifest.webmanifest");
    assert_eq!(manifest_resp.status(), StatusCode::OK);
    let manifest_json: Value = manifest_resp.json().await.expect("manifest json");
    assert_eq!(manifest_json["display"], "standalone");
    assert_eq!(manifest_json["start_url"], "/ui");

    // 5. GET /ui Content-Security-Policy includes `manifest-src 'self'`
    let ui_resp = client
        .get(format!("{gw_url}/ui"))
        .send()
        .await
        .expect("get /ui");
    assert_eq!(ui_resp.status(), StatusCode::OK);
    let csp = ui_resp
        .headers()
        .get(header::CONTENT_SECURITY_POLICY)
        .and_then(|v| v.to_str().ok())
        .expect("UI CSP header");
    assert!(
        csp.contains("manifest-src 'self'"),
        "UI CSP missing `manifest-src 'self'`: {csp}"
    );

    // 6. Cross-origin CSRF protection on POST /api/app/quit & POST /api/app/install
    for path in ["/api/app/quit", "/api/app/install"] {
        let resp = client
            .post(format!("{gw_url}{path}"))
            .header(header::ORIGIN, "https://evil.example")
            .send()
            .await
            .expect("cross-origin app control request");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "POST {path} must reject cross-origin requests with 403"
        );
        let body: Value = resp.json().await.expect("403 json");
        assert_eq!(body["error"]["code"], "forbidden_origin");
    }

    // 7. Isolated `switchboard install-app --root <tempdir> --json` & `uninstall-app`
    let install_root = TempDir::new().expect("temp install root");
    let state_dir = install_root.path().join("state");
    let root_path = install_root.path().to_path_buf();
    let state_path = state_dir.clone();
    let bin = env!("CARGO_BIN_EXE_switchboard").to_string();

    let (install_json, uninstall_json) = tokio::task::spawn_blocking(move || {
        let install_out = Command::new(&bin)
            .args([
                "install-app",
                "--root",
                &root_path.display().to_string(),
                "--json",
            ])
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("SWITCHBOARD_STATE_DIR", &state_path)
            .output()
            .expect("run switchboard install-app");
        let install_stdout = String::from_utf8(install_out.stdout).expect("install stdout utf8");
        let install_stderr = String::from_utf8_lossy(&install_out.stderr).to_string();
        assert!(
            install_out.status.success(),
            "install-app failed ({:?})\nstdout: {install_stdout}\nstderr: {install_stderr}",
            install_out.status.code()
        );
        let install_parsed: Value = serde_json::from_str(&install_stdout)
            .unwrap_or_else(|e| panic!("install-app non-JSON ({e}):\n{install_stdout}"));

        // Verify Linux FreeDesktop install artifacts inside isolated tempdir root.
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use std::os::unix::fs::PermissionsExt;

            let installed_bin = root_path
                .join(".local")
                .join("bin")
                .join("invram-switchboard");
            let desktop_file = root_path
                .join(".local")
                .join("share")
                .join("applications")
                .join("invram-switchboard.desktop");
            let svg_icon = root_path
                .join(".local")
                .join("share")
                .join("icons")
                .join("hicolor")
                .join("scalable")
                .join("apps")
                .join("invram-switchboard.svg");
            let png_icon = root_path
                .join(".local")
                .join("share")
                .join("icons")
                .join("hicolor")
                .join("256x256")
                .join("apps")
                .join("invram-switchboard.png");

            assert!(installed_bin.is_file(), "installed binary missing");
            let bin_mode = fs::metadata(&installed_bin)
                .expect("installed bin metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(bin_mode, 0o755, "installed binary must be mode 0755");

            assert!(desktop_file.is_file(), ".desktop launcher missing");
            let desktop_txt = fs::read_to_string(&desktop_file).expect("read .desktop");
            assert!(
                desktop_txt.contains("StartupWMClass=invram-switchboard"),
                ".desktop missing StartupWMClass"
            );
            assert!(
                desktop_txt.contains("Terminal=false"),
                ".desktop missing Terminal=false"
            );
            let expected_exec = format!("Exec=\"{}\" app", installed_bin.display());
            assert!(
                desktop_txt.contains(&expected_exec),
                ".desktop Exec mismatch; expected `{expected_exec}` in:\n{desktop_txt}"
            );

            assert!(svg_icon.is_file(), "installed .svg icon missing");
            let installed_svg = fs::read_to_string(&svg_icon).expect("read installed svg");
            assert!(installed_svg.contains("<svg"));

            assert!(png_icon.is_file(), "installed .png icon missing");
            let installed_png = fs::read(&png_icon).expect("read installed png");
            assert_valid_png_256(&installed_png, "installed 256x256 PNG icon");
        }

        let uninstall_out = Command::new(&bin)
            .args([
                "uninstall-app",
                "--root",
                &root_path.display().to_string(),
                "--json",
            ])
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("SWITCHBOARD_STATE_DIR", &state_path)
            .output()
            .expect("run switchboard uninstall-app");
        let uninstall_stdout =
            String::from_utf8(uninstall_out.stdout).expect("uninstall stdout utf8");
        let uninstall_stderr = String::from_utf8_lossy(&uninstall_out.stderr).to_string();
        assert!(
            uninstall_out.status.success(),
            "uninstall-app failed ({:?})\nstdout: {uninstall_stdout}\nstderr: {uninstall_stderr}",
            uninstall_out.status.code()
        );
        let uninstall_parsed: Value = serde_json::from_str(&uninstall_stdout)
            .unwrap_or_else(|e| panic!("uninstall-app non-JSON ({e}):\n{uninstall_stdout}"));

        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let desktop_file = root_path
                .join(".local")
                .join("share")
                .join("applications")
                .join("invram-switchboard.desktop");
            let installed_bin = root_path
                .join(".local")
                .join("bin")
                .join("invram-switchboard");
            assert!(
                !desktop_file.exists(),
                ".desktop launcher must be removed by uninstall-app"
            );
            assert!(
                !installed_bin.exists(),
                "installed binary must be removed by uninstall-app"
            );
        }

        (install_parsed, uninstall_parsed)
    })
    .await
    .expect("join install/uninstall task");

    assert_eq!(install_json["ok"], true);
    assert_eq!(install_json["installed"], true);
    assert_eq!(uninstall_json["ok"], true);
    assert_eq!(uninstall_json["installed"], false);
}

struct BackgroundDaemonGuard {
    bin: String,
    gw_url: String,
    state_dir: PathBuf,
    armed: bool,
}

impl Drop for BackgroundDaemonGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let _ = Command::new(&self.bin)
            .args(["stop", "--url", &self.gw_url])
            .env("SWITCHBOARD_STATE_DIR", &self.state_dir)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// ORD-025 Test 2: Non-blocking `switchboard start`, idempotent second `start` reuse,
/// `switchboard logs --lines 20`, and graceful `switchboard stop` on ephemeral ports.
#[tokio::test]
async fn qa_ord025_background_daemon_start_reuse_logs_and_graceful_stop() {
    let gw_port = free_loopback_port();
    let mut agent_port = free_loopback_port();
    while agent_port == gw_port {
        agent_port = free_loopback_port();
    }
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    let tmp_state = TempDir::new().expect("temp daemon state dir");
    let state_dir = tmp_state.path().to_path_buf();
    let profiles_path = state_dir.join("profiles_state.json");
    let bin = env!("CARGO_BIN_EXE_switchboard").to_string();

    let mut guard = BackgroundDaemonGuard {
        bin: bin.clone(),
        gw_url: gw_url.clone(),
        state_dir: state_dir.clone(),
        armed: true,
    };

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    // 1. First `switchboard start` -> exits 0 quickly (non-blocking), writes PID & log, /health 200 OK.
    let bin1 = bin.clone();
    let state1 = state_dir.clone();
    let prof1 = profiles_path.clone();
    let (start1_elapsed, start1_stdout) = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let output = Command::new(&bin1)
            .args([
                "start",
                "--host",
                "127.0.0.1",
                "--port",
                &gw_port.to_string(),
                "--agent-host",
                "127.0.0.1",
                "--agent-port",
                &agent_port.to_string(),
            ])
            .env("SWITCHBOARD_STATE_DIR", &state1)
            .env("SWITCHBOARD_PROFILES_PATH", &prof1)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .output()
            .expect("run switchboard start #1");
        let elapsed = started.elapsed();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard start #1 failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        (elapsed, stdout)
    })
    .await
    .expect("join start #1");

    assert!(
        start1_elapsed < Duration::from_secs(10),
        "switchboard start must return non-blocking quickly, took {:?}",
        start1_elapsed
    );
    assert!(
        start1_stdout.contains("started in the background"),
        "unexpected start #1 stdout:\n{start1_stdout}"
    );

    let health1 = client
        .get(format!("{gw_url}/health"))
        .send()
        .await
        .expect("health after start #1");
    assert_eq!(health1.status(), StatusCode::OK);

    let pid_file = state_dir.join("switchboard.pid");
    let log_file = state_dir.join("switchboard.log");
    assert!(pid_file.is_file(), "switchboard.pid must exist in state dir");
    assert!(log_file.is_file(), "switchboard.log must exist in state dir");
    let first_pid: u32 = fs::read_to_string(&pid_file)
        .expect("read switchboard.pid")
        .trim()
        .parse()
        .expect("parse switchboard.pid");
    assert!(first_pid > 0);

    // 2. Second `switchboard start` -> idempotent reuse (exit 0, same PID, still healthy).
    let bin2 = bin.clone();
    let state2 = state_dir.clone();
    let prof2 = profiles_path.clone();
    let start2_stdout = tokio::task::spawn_blocking(move || {
        let output = Command::new(&bin2)
            .args([
                "start",
                "--host",
                "127.0.0.1",
                "--port",
                &gw_port.to_string(),
                "--agent-host",
                "127.0.0.1",
                "--agent-port",
                &agent_port.to_string(),
            ])
            .env("SWITCHBOARD_STATE_DIR", &state2)
            .env("SWITCHBOARD_PROFILES_PATH", &prof2)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .output()
            .expect("run switchboard start #2");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard start #2 failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        stdout
    })
    .await
    .expect("join start #2");

    assert!(
        start2_stdout.contains("already running"),
        "expected idempotent reuse message, got:\n{start2_stdout}"
    );
    let second_pid: u32 = fs::read_to_string(&pid_file)
        .expect("read switchboard.pid after reuse")
        .trim()
        .parse()
        .expect("parse second pid");
    assert_eq!(second_pid, first_pid, "idempotent start must reuse the same daemon PID");

    let health2 = client
        .get(format!("{gw_url}/health"))
        .send()
        .await
        .expect("health after start #2");
    assert_eq!(health2.status(), StatusCode::OK);

    // 3. `switchboard logs --lines 20` -> exit 0 and non-empty log output.
    let bin3 = bin.clone();
    let state3 = state_dir.clone();
    let logs_stdout = tokio::task::spawn_blocking(move || {
        let output = Command::new(&bin3)
            .args(["logs", "--lines", "20"])
            .env("SWITCHBOARD_STATE_DIR", &state3)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .output()
            .expect("run switchboard logs");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard logs failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        stdout
    })
    .await
    .expect("join logs");

    assert!(
        !logs_stdout.trim().is_empty(),
        "switchboard logs output must be non-empty"
    );
    assert!(
        !logs_stdout.contains("No Switchboard daemon logs yet"),
        "expected real daemon log lines, got:\n{logs_stdout}"
    );

    // 4. `switchboard stop --url http://127.0.0.1:<gw_port>` -> exit 0 and /health unreachable.
    let bin4 = bin.clone();
    let state4 = state_dir.clone();
    let stop_url = gw_url.clone();
    let stop_stdout = tokio::task::spawn_blocking(move || {
        let output = Command::new(&bin4)
            .args(["stop", "--url", &stop_url])
            .env("SWITCHBOARD_STATE_DIR", &state4)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .output()
            .expect("run switchboard stop");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "switchboard stop failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
        stdout
    })
    .await
    .expect("join stop");
    assert!(
        stop_stdout.to_ascii_lowercase().contains("stopped"),
        "unexpected stop stdout:\n{stop_stdout}"
    );

    let mut unreachable = false;
    for _ in 0..40 {
        if client.get(format!("{gw_url}/health")).send().await.is_err() {
            unreachable = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        unreachable,
        "gateway /health at {gw_url} must become unreachable after `switchboard stop`"
    );
    guard.armed = false;
}

/// ORD-026 Test: Verify `GET /ui` HTML contains zero browser password-manager popup
/// triggers (`type="password"`, `.type = 'password'`, `.type = "password"`), masks
/// `#node-bearer-token` via `.input-secret-masked` (`-webkit-text-security: disc`)
/// with `autocomplete="off"` on `#add-node-form` and `#node-bearer-token`, and that
/// `switchboard_gateway::desktop_app::seed_chromium_app_preferences` disables
/// `credentials_enable_service` and `profile.password_manager_enabled` on both fresh
/// and pre-existing `Default/Preferences` JSON files.
#[tokio::test]
async fn qa_ord026_no_browser_password_popup_triggers() {
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_gateway::desktop_app::seed_chromium_app_preferences;
    use switchboard_gateway::state::GatewayState;
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(15))
        .build()
        .expect("http client");

    // 1. Live GET /ui HTML inspection
    let ui_resp = client
        .get(format!("{gw_url}/ui"))
        .send()
        .await
        .expect("get /ui");
    assert_eq!(ui_resp.status(), StatusCode::OK);
    let html = ui_resp.text().await.expect("read /ui html");

    for forbidden in [
        "type=\"password\"",
        "type='password'",
        ".type = 'password'",
        ".type = \"password\"",
        ".type='password'",
        ".type=\"password\"",
    ] {
        assert_eq!(
            html.matches(forbidden).count(),
            0,
            "GET /ui HTML must contain 0 occurrences of `{forbidden}`"
        );
    }

    assert!(
        html.contains(".input-secret-masked"),
        "GET /ui HTML must define `.input-secret-masked`"
    );
    assert!(
        html.contains("-webkit-text-security: disc"),
        "GET /ui HTML must mask secret inputs with `-webkit-text-security: disc`"
    );

    let extract_tag = |marker: &str| -> String {
        let start = html
            .find(marker)
            .unwrap_or_else(|| panic!("GET /ui HTML missing `{marker}`"));
        let rest = &html[start..];
        let end = rest
            .find('>')
            .unwrap_or_else(|| panic!("unterminated HTML tag starting with `{marker}`"));
        rest[..=end].to_string()
    };

    let add_node_form_tag = extract_tag("<form id=\"add-node-form\"");
    assert!(
        add_node_form_tag.contains("autocomplete=\"off\""),
        "#add-node-form must include autocomplete=\"off\", got: {add_node_form_tag}"
    );

    let bearer_input_tag = extract_tag("<input id=\"node-bearer-token\"");
    assert!(
        bearer_input_tag.contains("type=\"text\""),
        "#node-bearer-token must keep type=\"text\", got: {bearer_input_tag}"
    );
    assert!(
        bearer_input_tag.contains("input-secret-masked"),
        "#node-bearer-token must include class `input-secret-masked`, got: {bearer_input_tag}"
    );
    assert!(
        bearer_input_tag.contains("autocomplete=\"off\""),
        "#node-bearer-token must include autocomplete=\"off\", got: {bearer_input_tag}"
    );

    // 2a. seed_chromium_app_preferences on a fresh profile directory
    let fresh_profile = TempDir::new().expect("fresh profile tempdir");
    seed_chromium_app_preferences(fresh_profile.path())
        .expect("seed_chromium_app_preferences on fresh profile");
    let fresh_prefs_path = fresh_profile.path().join("Default").join("Preferences");
    assert!(
        fresh_prefs_path.is_file(),
        "Default/Preferences must be created on fresh profile"
    );
    let fresh_json: Value = serde_json::from_str(
        &fs::read_to_string(&fresh_prefs_path).expect("read fresh Default/Preferences"),
    )
    .expect("parse fresh Default/Preferences JSON");
    assert_eq!(fresh_json["credentials_enable_service"], json!(false));
    assert_eq!(fresh_json["credentials_enable_autosignin"], json!(false));
    assert_eq!(
        fresh_json["profile"]["password_manager_enabled"],
        json!(false)
    );
    assert_eq!(
        fresh_json["profile"]["password_manager_leak_detection"],
        json!(false)
    );
    assert_eq!(fresh_json["autofill"]["profile_enabled"], json!(false));
    assert_eq!(fresh_json["autofill"]["credit_card_enabled"], json!(false));
    assert_eq!(fresh_json["translate"]["enabled"], json!(false));

    // 2b. seed_chromium_app_preferences on a pre-existing Default/Preferences file
    let existing_profile = TempDir::new().expect("existing profile tempdir");
    let existing_default = existing_profile.path().join("Default");
    fs::create_dir_all(&existing_default).expect("create existing Default dir");
    let existing_prefs_path = existing_default.join("Preferences");
    let pre_existing = json!({
        "credentials_enable_service": true,
        "custom_window_marker": "preserve-me",
        "profile": {
            "name": "InVRAM Switchboard",
            "password_manager_enabled": true
        },
        "autofill": {
            "profile_enabled": true
        }
    });
    fs::write(
        &existing_prefs_path,
        serde_json::to_vec_pretty(&pre_existing).expect("serialize pre-existing prefs"),
    )
    .expect("write pre-existing Default/Preferences");

    seed_chromium_app_preferences(existing_profile.path())
        .expect("seed_chromium_app_preferences on pre-existing profile");
    let merged_json: Value = serde_json::from_str(
        &fs::read_to_string(&existing_prefs_path).expect("read merged Default/Preferences"),
    )
    .expect("parse merged Default/Preferences JSON");
    assert_eq!(merged_json["credentials_enable_service"], json!(false));
    assert_eq!(
        merged_json["profile"]["password_manager_enabled"],
        json!(false)
    );
    assert_eq!(merged_json["autofill"]["profile_enabled"], json!(false));
    assert_eq!(
        merged_json["custom_window_marker"],
        json!("preserve-me"),
        "unrelated top-level keys must be preserved"
    );
    assert_eq!(
        merged_json["profile"]["name"],
        json!("InVRAM Switchboard"),
        "unrelated nested profile keys must be preserved"
    );
}

fn ord028_env_lock() -> &'static tokio::sync::Mutex<()> {
    use std::sync::OnceLock;
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn ord028_safe_tempdir(prefix: &str) -> TempDir {
    tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .expect("create tempdir")
}

fn write_ord028_synthetic_g8d(path: &Path, payload_nbytes: u64) {
    let header_json = json!({
        "format_version": 1,
        "tensors": {
            "layers.0.weight": { "nbytes": payload_nbytes },
            "embed_tokens.weight": { "nbytes": 67_108_864u64 }
        }
    })
    .to_string();
    let hdr_bytes = header_json.as_bytes();
    let mut buf = Vec::with_capacity(16 + hdr_bytes.len());
    buf.extend_from_slice(b"G8D1");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr_bytes);
    fs::write(path, buf).expect("write synthetic G8D1 file");
}

struct ScopedEnvRestore {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl ScopedEnvRestore {
    fn capture(keys: &[&'static str]) -> Self {
        let saved = keys
            .iter()
            .map(|&k| (k, std::env::var_os(k)))
            .collect();
        Self { saved }
    }
}

impl Drop for ScopedEnvRestore {
    fn drop(&mut self) {
        for (key, val) in &self.saved {
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

/// ORD-028 Test 1: Native `invram-run` auto-discovery skips `<64 KiB` wrapper scripts,
/// large non-native scripts, and `*venv*` / restricted directories while selecting the
/// newest valid `>=64 KiB` native ELF/Mach-O/PE `invram-run` executable.
#[test]
fn qa_ord028_native_invram_run_auto_discovery() {
    use switchboard_agent::security::{discover_invram_binary_in_roots, AgentPathGuards};

    let base = ord028_safe_tempdir("sb-qa028-bin-");
    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let native_magic: &[u8] = if cfg!(target_os = "macos") {
        &[0xCF, 0xFA, 0xED, 0xFE]
    } else if cfg!(windows) {
        b"MZ\x90\x00"
    } else {
        &[0x7F, b'E', b'L', b'F']
    };

    // 1. Small `<64 KiB` wrapper script -> skipped.
    let small_wrap_dir = base.path().join("small_wrapper");
    fs::create_dir_all(&small_wrap_dir).expect("small_wrap_dir");
    let mut small_script = b"#!/bin/sh\nexec real-invram \"$@\"\n".to_vec();
    small_script.resize(4_096, b'#');
    fs::write(small_wrap_dir.join(bin_name), &small_script).expect("write small wrapper");

    // 2. Large `>=64 KiB` non-native wrapper script (wrong magic) -> skipped.
    let big_wrap_dir = base.path().join("big_wrapper");
    fs::create_dir_all(&big_wrap_dir).expect("big_wrap_dir");
    let mut big_script = b"#!/usr/bin/env sh\n".to_vec();
    big_script.resize(70_000, b'#');
    fs::write(big_wrap_dir.join(bin_name), &big_script).expect("write big wrapper");

    // 3. Small `<64 KiB` native-magic stub -> skipped.
    let tiny_elf_dir = base.path().join("tiny_native");
    fs::create_dir_all(&tiny_elf_dir).expect("tiny_elf_dir");
    let mut tiny_native = native_magic.to_vec();
    tiny_native.resize(16_384, 0);
    fs::write(tiny_elf_dir.join(bin_name), &tiny_native).expect("write tiny native");

    // 4. Valid `>=64 KiB` native binaries inside `*venv*` and protected `.ssh`/`.git` dirs -> skipped.
    let mut valid_native = native_magic.to_vec();
    valid_native.resize(72_000, 0);

    for excluded in [
        base.path().join("local_venv").join("bin"),
        base.path().join(".ssh").join("bin"),
        base.path().join(".git").join("bin"),
    ] {
        fs::create_dir_all(&excluded).expect("create excluded dir");
        fs::write(excluded.join(bin_name), &valid_native).expect("write excluded native bin");
    }

    assert_eq!(
        discover_invram_binary_in_roots(&[base.path().to_path_buf()]),
        None,
        "wrappers, <64 KiB stubs, *venv*, and protected .ssh/.git dirs must all be skipped"
    );

    // 5. Two valid `>=64 KiB` native binaries -> picks newest mtime and registers cubin dirs.
    let older_dir = base.path().join("release_old").join("bin");
    let newer_dir = base.path().join("release_new").join("build").join("bin");
    let sibling_cubin = base.path().join("release_new").join("engine").join("cubin");
    fs::create_dir_all(&older_dir).expect("older_dir");
    fs::create_dir_all(&newer_dir).expect("newer_dir");
    fs::create_dir_all(&sibling_cubin).expect("sibling_cubin");

    let older_bin = older_dir.join(bin_name);
    fs::write(&older_bin, &valid_native).expect("write older_bin");
    std::thread::sleep(Duration::from_millis(35));
    let newer_bin = newer_dir.join(bin_name);
    fs::write(&newer_bin, &valid_native).expect("write newer_bin");

    let discovered = discover_invram_binary_in_roots(&[base.path().to_path_buf()])
        .expect("must discover valid >=64 KiB native invram-run binary");
    assert_eq!(
        discovered,
        fs::canonicalize(&newer_bin).expect("canon newer_bin"),
        "must prefer newest modified native invram-run binary"
    );

    let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
    guards.register_invram_binary_cubin_dirs(&discovered);
    assert!(
        guards
            .cubin_roots()
            .contains(&fs::canonicalize(&sibling_cubin).expect("canon sibling_cubin")),
        "register_invram_binary_cubin_dirs must register ../../engine/cubin"
    );
}

/// ORD-028 Test 2: Saved `.g8d`/`.gguf` & symlink auto-discovery inside safe roots,
/// rejection of symlink targets outside safe roots or in restricted paths, and
/// `SWITCHBOARD_STRICT_MODEL_DIRS=1` completely disabling live auto-discovery.
#[tokio::test]
async fn qa_ord028_model_and_symlink_auto_discovery_and_strict_mode() {
    use switchboard_agent::discover_model_dirs_in_roots;
    use switchboard_agent::security::AgentPathGuards;
    use switchboard_agent::AgentModelDirsResponse;
    use switchboard_core::agent_api::AgentInventoryResponse;

    let scan_root = ord028_safe_tempdir("sb-qa028-scan-");
    let safe_store = ord028_safe_tempdir("sb-qa028-safe-");
    let outside_store = ord028_safe_tempdir("sb-qa028-outside-");

    // Nested `.g8d` and `.gguf` folders inside scan_root.
    let nested_g8d_dir = scan_root.path().join("packs").join("alpha_g8d");
    let nested_gguf_dir = scan_root.path().join("packs").join("beta_gguf");
    fs::create_dir_all(&nested_g8d_dir).expect("nested_g8d_dir");
    fs::create_dir_all(&nested_gguf_dir).expect("nested_gguf_dir");
    write_ord028_synthetic_g8d(&nested_g8d_dir.join("alpha.g8d"), 536_870_912);
    fs::write(nested_gguf_dir.join("beta.gguf"), b"GGUF\x03\x00\x00\x00").expect("write gguf");

    // Protected `.ssh` and `.git` subtrees inside scan_root -> must never be discovered.
    let protected_ssh_dir = scan_root.path().join(".ssh");
    let protected_git_dir = scan_root.path().join(".git");
    fs::create_dir_all(&protected_ssh_dir).expect("protected_ssh_dir");
    fs::create_dir_all(&protected_git_dir).expect("protected_git_dir");
    write_ord028_synthetic_g8d(&protected_ssh_dir.join("hidden.g8d"), 268_435_456);
    fs::write(protected_git_dir.join("hidden.gguf"), b"GGUF\x03\x00\x00\x00")
        .expect("write hidden gguf");

    #[cfg(unix)]
    let (safe_target_dir, link_safe_dir, outside_target_dir, link_outside_dir, link_restr_dir) = {
        use std::os::unix::fs::symlink;

        let safe_target = safe_store.path().join("vault_pack");
        fs::create_dir_all(&safe_target).expect("safe_target");
        let safe_g8d = safe_target.join("linked_ok.g8d");
        write_ord028_synthetic_g8d(&safe_g8d, 536_870_912);

        let link_safe = scan_root.path().join("symlink_safe");
        fs::create_dir_all(&link_safe).expect("link_safe");
        symlink(&safe_g8d, link_safe.join("linked_ok.g8d")).expect("symlink safe g8d");

        let outside_target = outside_store.path().join("escaped_pack");
        fs::create_dir_all(&outside_target).expect("outside_target");
        let outside_g8d = outside_target.join("escaped.g8d");
        write_ord028_synthetic_g8d(&outside_g8d, 536_870_912);

        let link_outside = scan_root.path().join("symlink_outside");
        fs::create_dir_all(&link_outside).expect("link_outside");
        symlink(&outside_g8d, link_outside.join("escaped.g8d")).expect("symlink outside g8d");

        let restr_target = safe_store.path().join(".ssh");
        fs::create_dir_all(&restr_target).expect("restr_target");
        let restr_g8d = restr_target.join("secret.g8d");
        write_ord028_synthetic_g8d(&restr_g8d, 536_870_912);

        let link_restr = scan_root.path().join("symlink_protected");
        fs::create_dir_all(&link_restr).expect("link_restr");
        symlink(&restr_g8d, link_restr.join("secret.g8d")).expect("symlink protected g8d");

        (safe_target, link_safe, outside_target, link_outside, link_restr)
    };
    #[cfg(not(unix))]
    let _ = &outside_store;

    let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
    discover_model_dirs_in_roots(
        &[scan_root.path().to_path_buf()],
        &[
            scan_root.path().to_path_buf(),
            safe_store.path().to_path_buf(),
        ],
        &guards,
    );

    let roots = guards.model_roots();
    assert!(
        roots.contains(&fs::canonicalize(&nested_g8d_dir).expect("canon g8d")),
        "nested .g8d folder must be auto-discovered"
    );
    assert!(
        roots.contains(&fs::canonicalize(&nested_gguf_dir).expect("canon gguf")),
        "nested .gguf folder must be auto-discovered"
    );
    assert!(
        !roots.contains(&fs::canonicalize(&protected_ssh_dir).expect("canon .ssh")),
        "protected .ssh folder must be excluded"
    );
    assert!(
        !roots.contains(&fs::canonicalize(&protected_git_dir).expect("canon .git")),
        "protected .git folder must be excluded"
    );

    #[cfg(unix)]
    {
        assert!(
            roots.contains(&fs::canonicalize(&link_safe_dir).expect("canon link_safe")),
            "folder containing safe symlinked .g8d must be discovered"
        );
        assert!(
            roots.contains(&fs::canonicalize(&safe_target_dir).expect("canon safe_target")),
            "canonical target parent of safe symlinked .g8d must be registered"
        );
        assert!(
            !roots.contains(&fs::canonicalize(&outside_target_dir).expect("canon outside_target")),
            "symlink target outside safe_target_roots must be rejected"
        );
        assert!(
            !roots.contains(&fs::canonicalize(&link_outside_dir).expect("canon link_outside")),
            "directory with only outside-root symlink must not qualify"
        );
        assert!(
            !roots.contains(&fs::canonicalize(&link_restr_dir).expect("canon link_restr")),
            "directory with symlink pointing into restricted path must not qualify"
        );
    }

    // Verify `SWITCHBOARD_STRICT_MODEL_DIRS=1` disables auto-discovery completely on a real agent subprocess,
    // whereas default (`SWITCHBOARD_STRICT_MODEL_DIRS` unset) auto-discovers `$HOME/models/...`.
    let fake_home = ord028_safe_tempdir("sb-qa028-home-");
    let home_pack = fake_home.path().join("models").join("coldstart_pack");
    fs::create_dir_all(&home_pack).expect("create fake_home models pack");
    write_ord028_synthetic_g8d(&home_pack.join("coldstart.g8d"), 536_870_912);
    fs::write(home_pack.join("tokenizer.json"), b"{}").expect("write tokenizer.json");
    let canon_home_pack = fs::canonicalize(&home_pack)
        .expect("canon home_pack")
        .display()
        .to_string();

    let state_strict = ord028_safe_tempdir("sb-qa028-ststrict-");
    let state_live = ord028_safe_tempdir("sb-qa028-stlive-");
    let switchboard_bin = env!("CARGO_BIN_EXE_switchboard");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    // A) Strict mode (`SWITCHBOARD_STRICT_MODEL_DIRS=1`, zero `--model-dir` flags) -> 0 auto-discovered dirs/models.
    let strict_port = free_loopback_port();
    let strict_url = format!("http://127.0.0.1:{strict_port}");
    let mut strict_agent = ChildGuard::new(
        Command::new(switchboard_bin)
            .args([
                "agent",
                "--host",
                "127.0.0.1",
                "--port",
                &strict_port.to_string(),
            ])
            .env("HOME", fake_home.path())
            .env("USERPROFILE", fake_home.path())
            .env("SWITCHBOARD_STATE_DIR", state_strict.path())
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn strict agent"),
    );
    wait_for_health(&client, &format!("{strict_url}/health")).await;

    let strict_dirs: AgentModelDirsResponse = client
        .get(format!("{strict_url}/agent/model-dirs"))
        .send()
        .await
        .expect("get strict model-dirs")
        .json()
        .await
        .expect("strict model-dirs json");
    assert!(
        strict_dirs.model_dirs.is_empty(),
        "SWITCHBOARD_STRICT_MODEL_DIRS=1 must disable model dir auto-discovery, got {:?}",
        strict_dirs.model_dirs
    );
    let strict_inv: AgentInventoryResponse = client
        .get(format!("{strict_url}/agent/inventory"))
        .send()
        .await
        .expect("get strict inventory")
        .json()
        .await
        .expect("strict inventory json");
    assert!(
        !strict_inv
            .models
            .iter()
            .any(|m| m.path.contains("coldstart")),
        "SWITCHBOARD_STRICT_MODEL_DIRS=1 must not auto-discover $HOME/models packs"
    );
    strict_agent.kill_and_wait();

    // B) Default live mode (`SWITCHBOARD_STRICT_MODEL_DIRS` unset, zero `--model-dir` flags) -> discovers `coldstart_pack`.
    let live_port = free_loopback_port();
    let live_url = format!("http://127.0.0.1:{live_port}");
    let mut live_agent = ChildGuard::new(
        Command::new(switchboard_bin)
            .args([
                "agent",
                "--host",
                "127.0.0.1",
                "--port",
                &live_port.to_string(),
            ])
            .env("HOME", fake_home.path())
            .env("USERPROFILE", fake_home.path())
            .env("SWITCHBOARD_STATE_DIR", state_live.path())
            .env_remove("SWITCHBOARD_STRICT_MODEL_DIRS")
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn live auto-discovery agent"),
    );
    wait_for_health(&client, &format!("{live_url}/health")).await;

    let live_dirs: AgentModelDirsResponse = client
        .get(format!("{live_url}/agent/model-dirs"))
        .send()
        .await
        .expect("get live model-dirs")
        .json()
        .await
        .expect("live model-dirs json");
    assert!(
        live_dirs
            .model_dirs
            .iter()
            .any(|d| d == &canon_home_pack || canon_home_pack.starts_with(d)),
        "default zero-CLI agent must auto-discover $HOME/models pack, got {:?}",
        live_dirs.model_dirs
    );
    let live_inv: AgentInventoryResponse = client
        .get(format!("{live_url}/agent/inventory"))
        .send()
        .await
        .expect("get live inventory")
        .json()
        .await
        .expect("live inventory json");
    assert!(
        live_inv
            .models
            .iter()
            .any(|m| m.path.contains("coldstart")),
        "default zero-CLI agent inventory must include coldstart .g8d model, got {:?}",
        live_inv.models
    );
    live_agent.kill_and_wait();
}

/// ORD-028 Test 3: Dynamic `"Add Model Folder"` API across `GET/POST /agent/model-dirs`
/// and Gateway `GET/POST /api/nodes/:node_id/model-dirs` registers valid folders at runtime
/// (immediately surfacing `.g8d` models in inventory + persisting `model_dirs.json`) and
/// rejects `/`, `/etc`, `/proc`, and restricted folders with `403`.
#[tokio::test]
async fn qa_ord028_dynamic_add_model_folder_agent_and_gateway_api() {
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_agent::{
        build_agent_router, AddModelDirResponse, AgentModelDirsResponse, AgentServerConfig,
    };
    use switchboard_core::agent_api::AgentInventoryResponse;
    use switchboard_gateway::state::GatewayState;
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_STATE_DIR", "SWITCHBOARD_EXCLUDED_DIRS"]);
    let tmp_state = ord028_safe_tempdir("sb-qa028-mdirstate-");
    std::env::set_var("SWITCHBOARD_STATE_DIR", tmp_state.path());
    std::env::remove_var("SWITCHBOARD_EXCLUDED_DIRS");

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: Vec::new(),
        engram_dirs: Vec::new(),
        invram_bin: None,
    })
    .expect("build agent router");
    let (agent_port, _h_agent) = spawn_axum(agent_router).await;
    let agent_url = format!("http://127.0.0.1:{agent_port}");

    let gw_state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: agent_url.clone(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(gw_state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    // 1. Forbidden system roots (`/`, `/etc`, `/proc`) & protected `.ssh` / `.git` -> 403 on both Agent and Gateway.
    let dot_ssh_root = tmp_state.path().join(".ssh");
    let dot_git_root = tmp_state.path().join(".git");
    fs::create_dir_all(&dot_ssh_root).expect("create .ssh");
    fs::create_dir_all(&dot_git_root).expect("create .git");
    let dot_ssh_str = dot_ssh_root.display().to_string();
    let dot_git_str = dot_git_root.display().to_string();

    for forbidden_path in [
        "/",
        "/etc",
        "/proc",
        dot_ssh_str.as_str(),
        dot_git_str.as_str(),
    ] {
        let agent_resp = client
            .post(format!("{agent_url}/agent/model-dirs"))
            .json(&json!({ "path": forbidden_path }))
            .send()
            .await
            .expect("post agent model-dirs forbidden");
        assert_eq!(
            agent_resp.status(),
            StatusCode::FORBIDDEN,
            "POST /agent/model-dirs must reject `{forbidden_path}` with 403"
        );

        let gw_resp = client
            .post(format!("{gw_url}/api/nodes/local/model-dirs"))
            .json(&json!({ "path": forbidden_path }))
            .send()
            .await
            .expect("post gateway model-dirs forbidden");
        assert_eq!(
            gw_resp.status(),
            StatusCode::FORBIDDEN,
            "POST /api/nodes/local/model-dirs must reject `{forbidden_path}` with 403"
        );
    }

    // 1b. Ordinary `Shared/Models` and `Local/Models` directories return 200 OK by default (`ORD-033`).
    let shared_models_dir = tmp_state.path().join("Shared").join("Models");
    let local_models_dir = tmp_state.path().join("Local").join("Models");
    fs::create_dir_all(&shared_models_dir).expect("create Shared/Models");
    fs::create_dir_all(&local_models_dir).expect("create Local/Models");
    for ordinary_dir in [&shared_models_dir, &local_models_dir] {
        let ord_resp = client
            .post(format!("{gw_url}/api/nodes/local/model-dirs"))
            .json(&json!({ "path": ordinary_dir.display().to_string() }))
            .send()
            .await
            .expect("post Shared/Local Models dir");
        assert_eq!(
            ord_resp.status(),
            StatusCode::OK,
            "ordinary folder `{}` must be accepted with 200 OK",
            ordinary_dir.display()
        );
    }

    // 1c. `SWITCHBOARD_EXCLUDED_DIRS` exact & `prefix*` / `*suffix` glob exclusion (`ORD-033`).
    let excl_exact = tmp_state.path().join("qa_exact_blocked");
    let excl_pref = tmp_state.path().join("qa_pref_private");
    let excl_suf = tmp_state.path().join("team_qa_suf");
    let excl_allowed = tmp_state.path().join("qa_allowed_models");
    for d in [&excl_exact, &excl_pref, &excl_suf, &excl_allowed] {
        fs::create_dir_all(d).expect("create excl test dir");
    }
    std::env::set_var(
        "SWITCHBOARD_EXCLUDED_DIRS",
        "qa_exact_blocked, qa_pref_*, *_qa_suf",
    );
    for blocked_dir in [&excl_exact, &excl_pref, &excl_suf] {
        let blocked_resp = client
            .post(format!("{gw_url}/api/nodes/local/model-dirs"))
            .json(&json!({ "path": blocked_dir.display().to_string() }))
            .send()
            .await
            .expect("post excluded dir");
        assert_eq!(
            blocked_resp.status(),
            StatusCode::FORBIDDEN,
            "SWITCHBOARD_EXCLUDED_DIRS must reject `{}` with 403",
            blocked_dir.display()
        );
        let err_body = blocked_resp.text().await.expect("excluded err body");
        assert!(
            err_body.contains("SWITCHBOARD_EXCLUDED_DIRS"),
            "403 error message must cite SWITCHBOARD_EXCLUDED_DIRS, got: {err_body}"
        );
    }
    let allowed_under_policy = client
        .post(format!("{gw_url}/api/nodes/local/model-dirs"))
        .json(&json!({ "path": excl_allowed.display().to_string() }))
        .send()
        .await
        .expect("post allowed dir under SWITCHBOARD_EXCLUDED_DIRS");
    assert_eq!(allowed_under_policy.status(), StatusCode::OK);
    std::env::remove_var("SWITCHBOARD_EXCLUDED_DIRS");

    // Cross-origin CSRF guard on Gateway `/api/nodes/local/model-dirs`.
    let csrf_resp = client
        .post(format!("{gw_url}/api/nodes/local/model-dirs"))
        .header(header::ORIGIN, "https://evil.example")
        .json(&json!({ "path": "/tmp" }))
        .send()
        .await
        .expect("csrf check");
    assert_eq!(csrf_resp.status(), StatusCode::FORBIDDEN);

    // 2. Register valid folder #1 directly via `POST /agent/model-dirs`.
    let folder1 = ord028_safe_tempdir("sb-qa028-dyn1-");
    write_ord028_synthetic_g8d(&folder1.path().join("dyn_one.g8d"), 536_870_912);
    let canon1 = fs::canonicalize(folder1.path())
        .expect("canon1")
        .display()
        .to_string();

    let add1_resp = client
        .post(format!("{agent_url}/agent/model-dirs"))
        .json(&json!({ "path": folder1.path().display().to_string() }))
        .send()
        .await
        .expect("post agent valid dir");
    assert_eq!(add1_resp.status(), StatusCode::OK);
    let add1: AddModelDirResponse = add1_resp.json().await.expect("add1 json");
    assert_eq!(add1.added, canon1);
    assert!(add1.model_dirs.contains(&canon1));
    assert!(add1.discovered_models >= 1);

    // 3. Register valid folder #2 through Gateway `POST /api/nodes/local/model-dirs`.
    let folder2 = ord028_safe_tempdir("sb-qa028-dyn2-");
    write_ord028_synthetic_g8d(&folder2.path().join("dyn_two.g8d"), 536_870_912);
    let canon2 = fs::canonicalize(folder2.path())
        .expect("canon2")
        .display()
        .to_string();

    let add2_resp = client
        .post(format!("{gw_url}/api/nodes/local/model-dirs"))
        .json(&json!({ "path": folder2.path().display().to_string() }))
        .send()
        .await
        .expect("post gateway valid dir");
    assert_eq!(add2_resp.status(), StatusCode::OK);
    let add2: AddModelDirResponse = add2_resp.json().await.expect("add2 json");
    assert_eq!(add2.added, canon2);
    assert!(add2.discovered_models >= 2);

    // 4. Verify `GET /agent/model-dirs`, `GET /api/nodes/local/model-dirs`, live inventory, and persisted `model_dirs.json`.
    let agent_dirs: AgentModelDirsResponse = client
        .get(format!("{agent_url}/agent/model-dirs"))
        .send()
        .await
        .expect("get agent model-dirs")
        .json()
        .await
        .expect("agent dirs json");
    let gw_dirs: AgentModelDirsResponse = client
        .get(format!("{gw_url}/api/nodes/local/model-dirs"))
        .send()
        .await
        .expect("get gw model-dirs")
        .json()
        .await
        .expect("gw dirs json");
    assert_eq!(agent_dirs, gw_dirs);
    assert!(gw_dirs.model_dirs.contains(&canon1));
    assert!(gw_dirs.model_dirs.contains(&canon2));

    let inv: AgentInventoryResponse = client
        .get(format!("{gw_url}/api/nodes/local/inventory"))
        .send()
        .await
        .expect("get node inventory")
        .json()
        .await
        .expect("node inventory json");
    assert!(
        inv.models.iter().any(|m| m.path.contains("dyn_one.g8d")),
        "inventory must immediately discover dyn_one.g8d"
    );
    assert!(
        inv.models.iter().any(|m| m.path.contains("dyn_two.g8d")),
        "inventory must immediately discover dyn_two.g8d"
    );

    let _ = &tmp_state;
    drop(_restore);
    drop(_lock);

    // 5. Verify live daemon mode (`HOME=<tempdir>`, `SWITCHBOARD_STATE_DIR=<tempdir>`) persists `model_dirs.json` (`0600`).
    let persist_home = ord028_safe_tempdir("sb-qa028-phome-");
    let persist_state = ord028_safe_tempdir("sb-qa028-pstate-");
    let persist_port = free_loopback_port();
    let persist_url = format!("http://127.0.0.1:{persist_port}");
    let mut persist_agent = ChildGuard::new(
        Command::new(env!("CARGO_BIN_EXE_switchboard"))
            .args([
                "agent",
                "--host",
                "127.0.0.1",
                "--port",
                &persist_port.to_string(),
            ])
            .env("HOME", persist_home.path())
            .env("USERPROFILE", persist_home.path())
            .env("SWITCHBOARD_STATE_DIR", persist_state.path())
            .env_remove("SWITCHBOARD_STRICT_MODEL_DIRS")
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn isolated live agent for model_dirs.json check"),
    );
    wait_for_health(&client, &format!("{persist_url}/health")).await;

    let persist_resp = client
        .post(format!("{persist_url}/agent/model-dirs"))
        .json(&json!({ "path": folder1.path().display().to_string() }))
        .send()
        .await
        .expect("post model-dirs on live subprocess agent");
    assert_eq!(persist_resp.status(), StatusCode::OK);

    let persisted_file = persist_state.path().join("model_dirs.json");
    assert!(
        persisted_file.is_file(),
        "model_dirs.json must be persisted in SWITCHBOARD_STATE_DIR"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&persisted_file)
            .expect("model_dirs.json metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "model_dirs.json must enforce 0600 permissions");
    }
    persist_agent.kill_and_wait();
}

/// ORD-028 Test 4: Node Upsert / Deduplication — repeated `POST /api/nodes` calls with
/// the same endpoint URL or offline name/host update in place and prune duplicate offline
/// entries (`1` remote node, not `2`).
#[tokio::test]
async fn qa_ord028_node_upsert_and_offline_duplicate_pruning() {
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_core::ui_api::NodeFleetEntry;
    use switchboard_gateway::state::GatewayState;
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    let dead_port_1 = free_loopback_port();
    let dead_port_2 = free_loopback_port();

    // 1. Add remote node #1, then re-POST the same endpoint URL with trailing slash & updated name/token.
    let first: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "box-alpha",
            "transport": "lan",
            "endpoint_url": format!("http://127.0.0.1:{dead_port_1}"),
            "bearer_token": "tok-initial-000000000000000000000000"
        }))
        .send()
        .await
        .expect("post node 1")
        .json()
        .await
        .expect("node 1 json");

    let second: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "box-alpha-renamed",
            "transport": "lan",
            "endpoint_url": format!("http://127.0.0.1:{dead_port_1}/"),
            "bearer_token": "tok-updated-111111111111111111111111"
        }))
        .send()
        .await
        .expect("re-post same URL")
        .json()
        .await
        .expect("node 1 upsert json");

    assert_eq!(
        second.descriptor.node_id, first.descriptor.node_id,
        "same endpoint URL must upsert in place and preserve node_id"
    );
    assert_eq!(second.descriptor.name, "box-alpha-renamed");

    let list_after_url_upsert: Vec<NodeFleetEntry> = client
        .get(format!("{gw_url}/api/nodes"))
        .send()
        .await
        .expect("list nodes")
        .json()
        .await
        .expect("list nodes json");
    let remote_nodes: Vec<&NodeFleetEntry> = list_after_url_upsert
        .iter()
        .filter(|n| n.descriptor.node_id != "local")
        .collect();
    assert_eq!(
        remote_nodes.len(),
        1,
        "repeated POST /api/nodes for same URL must leave 1 remote node, not 2"
    );

    // 2. Re-POST matching offline node name case-insensitively on a new endpoint -> updates in place (still 1 remote node).
    let third: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "BOX-ALPHA-RENAMED",
            "transport": "lan",
            "endpoint_url": format!("http://127.0.0.1:{dead_port_2}"),
            "bearer_token": "tok-updated-222222222222222222222222"
        }))
        .send()
        .await
        .expect("re-post matching offline name")
        .json()
        .await
        .expect("node offline-name upsert json");
    assert_eq!(third.descriptor.node_id, first.descriptor.node_id);

    // 3. Create a second distinct offline card, then POST a request that matches BOTH (name of #1, URL of #2) -> prunes duplicate offline card!
    let dead_port_3 = free_loopback_port();
    let _extra_offline: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "stale-dup-card",
            "transport": "lan",
            "endpoint_url": format!("http://127.0.0.1:{dead_port_3}")
        }))
        .send()
        .await
        .expect("post extra offline card")
        .json()
        .await
        .expect("extra offline json");

    let _merged: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "box-alpha-renamed",
            "transport": "lan",
            "endpoint_url": format!("http://127.0.0.1:{dead_port_3}")
        }))
        .send()
        .await
        .expect("post merging request")
        .json()
        .await
        .expect("merged json");

    let final_list: Vec<NodeFleetEntry> = client
        .get(format!("{gw_url}/api/nodes"))
        .send()
        .await
        .expect("final list nodes")
        .json()
        .await
        .expect("final list json");
    let final_remotes: Vec<&NodeFleetEntry> = final_list
        .iter()
        .filter(|n| n.descriptor.node_id != "local")
        .collect();
    assert_eq!(
        final_remotes.len(),
        1,
        "duplicate offline entry must be pruned down to 1 remote node, got {final_remotes:?}"
    );
}

/// ORD-028 Test 5: 1-Click Peer Discovery (`parse_ssh_config_hosts` & `GET /api/peers/discover`)
/// skips wildcards, `github.com`, loopback, and flag tokens while returning real host aliases;
/// `POST /api/nodes/bootstrap-ssh` rejects flag injection (`-oProxyCommand=id` -> `400`) and
/// succeeds end-to-end against a mock `SWITCHBOARD_SSH_BIN` script + loopback agent (`200 OK`,
/// `node.online == true`, `gpu_count`, `discovered_models_count`).
#[tokio::test]
async fn qa_ord028_peer_discovery_and_ssh_auto_bootstrap_e2e() {
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_agent::transports::ssh::parse_ssh_config_hosts;
    use switchboard_gateway::api_handlers::PeersDiscoveryResponse;
    use switchboard_gateway::state::GatewayState;
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&[
        "SWITCHBOARD_SSH_CONFIG",
        "SWITCHBOARD_SSH_BIN",
        "SWITCHBOARD_BOOTSTRAP_SOURCE_BIN",
        "SWITCHBOARD_TAILSCALE_BIN",
    ]);

    let tmp = ord028_safe_tempdir("sb-qa028-sshboot-");
    let ssh_cfg_path = tmp.path().join("ssh_config");
    let sample_ssh_cfg = "\
Host *
    ServerAliveInterval 30

Host *.corp !excluded-box
    User admin

Host github.com
    HostName ssh.github.com
    User git

Host gitlab.com
    User git

Host local-loop
    HostName 127.0.0.1

Host -oProxyCommand=id
    HostName 10.0.0.55

Host gpu-node-one
    HostName 10.42.0.10
    User ops
    Port 2222

Host gpu-node-two
    User ubuntu
";
    fs::write(&ssh_cfg_path, sample_ssh_cfg).expect("write sample ssh_config");

    // 1. Direct parser check.
    let parsed_hosts = parse_ssh_config_hosts(sample_ssh_cfg);
    assert_eq!(parsed_hosts.len(), 2);
    assert_eq!(parsed_hosts[0].alias, "gpu-node-one");
    assert_eq!(parsed_hosts[0].host_name.as_deref(), Some("10.42.0.10"));
    assert_eq!(parsed_hosts[0].user.as_deref(), Some("ops"));
    assert_eq!(parsed_hosts[0].port, 2222);
    assert_eq!(parsed_hosts[1].alias, "gpu-node-two");
    assert_eq!(parsed_hosts[1].port, 22);

    std::env::set_var("SWITCHBOARD_SSH_CONFIG", &ssh_cfg_path);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mock_ts = tmp.path().join("mock-tailscale.sh");
        fs::write(&mock_ts, "#!/bin/sh\nprintf '{\"Peer\":{}}\\n'\nexit 0\n")
            .expect("write mock tailscale");
        fs::set_permissions(&mock_ts, fs::Permissions::from_mode(0o755))
            .expect("chmod mock tailscale");
        std::env::set_var("SWITCHBOARD_TAILSCALE_BIN", &mock_ts);
    }
    #[cfg(not(unix))]
    std::env::set_var(
        "SWITCHBOARD_TAILSCALE_BIN",
        tmp.path().join("nonexistent-tailscale-bin"),
    );

    let gw_state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(gw_state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(15))
        .build()
        .expect("http client");

    // 2. `GET /api/peers/discover` returns the 2 real SSH aliases and skips wildcards & github.com.
    let peers_resp: PeersDiscoveryResponse = client
        .get(format!("{gw_url}/api/peers/discover"))
        .send()
        .await
        .expect("get /api/peers/discover")
        .json()
        .await
        .expect("peers discovery json");
    assert_eq!(peers_resp.ssh_config_count, 2);
    let peer_names: Vec<&str> = peers_resp.peers.iter().map(|p| p.name.as_str()).collect();
    assert!(peer_names.contains(&"gpu-node-one"));
    assert!(peer_names.contains(&"gpu-node-two"));
    assert!(!peer_names.contains(&"github.com"));
    assert!(!peer_names.contains(&"*"));
    assert!(!peer_names.contains(&"-oProxyCommand=id"));

    // 3. `POST /api/nodes/bootstrap-ssh` rejects SSH flag & shell metacharacter injection with 400 (and cross-origin with 403).
    for bad_target in [
        "-oProxyCommand=id",
        "ssh -oProxyCommand=id ops@gpu-node-one",
        "ops@gpu-node-one; id",
        "ops@gpu-node-one $(whoami)",
    ] {
        let bad_resp = client
            .post(format!("{gw_url}/api/nodes/bootstrap-ssh"))
            .json(&json!({ "target": bad_target }))
            .send()
            .await
            .expect("post bad bootstrap-ssh");
        assert_eq!(
            bad_resp.status(),
            StatusCode::BAD_REQUEST,
            "bootstrap-ssh must reject `{bad_target}` with 400 Bad Request"
        );
    }

    let csrf_resp = client
        .post(format!("{gw_url}/api/nodes/bootstrap-ssh"))
        .header(header::ORIGIN, "https://evil.example")
        .json(&json!({ "target": "gpu-node-one" }))
        .send()
        .await
        .expect("bootstrap-ssh csrf check");
    assert_eq!(csrf_resp.status(), StatusCode::FORBIDDEN);

    // 4. End-to-end `POST /api/nodes/bootstrap-ssh` against a mock `SWITCHBOARD_SSH_BIN` + loopback agent.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        use switchboard_agent::{build_agent_router, AgentServerConfig};
        use switchboard_gateway::api_handlers::BootstrapSshResponse;

        // Spawn a real loopback Agent with 1 synthetic `.g8d` model to represent the remote GPU node.
        let remote_models_dir = ord028_safe_tempdir("sb-qa028-remmodels-");
        write_ord028_synthetic_g8d(&remote_models_dir.path().join("remote_pack.g8d"), 536_870_912);
        let remote_agent_router = build_agent_router(AgentServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: None,
            token_file: None,
            model_dirs: vec![remote_models_dir.path().to_path_buf()],
            engram_dirs: Vec::new(),
            invram_bin: None,
        })
        .expect("build remote agent router");
        let (remote_agent_port, _h_remote_agent) = spawn_axum(remote_agent_router).await;

        let mock_src_bin = tmp.path().join("mock_local_switchboard_bin");
        let mock_src_bytes = b"MOCK_SWITCHBOARD_BINARY_PAYLOAD_ORD028";
        fs::write(&mock_src_bin, mock_src_bytes).expect("write mock source bin");
        std::env::set_var("SWITCHBOARD_BOOTSTRAP_SOURCE_BIN", &mock_src_bin);

        let uploaded_bin_path = tmp.path().join("uploaded_remote_bin");
        let launched_cmd_path = tmp.path().join("launched_remote_cmd.txt");
        let tunnel_port_file = tmp.path().join("tunnel_local_port.txt");
        let mock_ssh_script = tmp.path().join("mock-ssh.sh");

        let script_body = format!(
            "#!/bin/sh\n\
             IS_TUNNEL=0\n\
             FWD_SPEC=\"\"\n\
             PREV=\"\"\n\
             LAST_ARG=\"\"\n\
             for arg in \"$@\"; do\n\
               if [ \"$PREV\" = \"-L\" ]; then\n\
                 FWD_SPEC=\"$arg\"\n\
               fi\n\
               if [ \"$arg\" = \"-N\" ]; then\n\
                 IS_TUNNEL=1\n\
               fi\n\
               PREV=\"$arg\"\n\
               LAST_ARG=\"$arg\"\n\
             done\n\
             if [ \"$IS_TUNNEL\" = \"1\" ]; then\n\
               LOCAL_PORT=$(printf '%s' \"$FWD_SPEC\" | cut -d: -f2)\n\
               printf '%s' \"$LOCAL_PORT\" > \"{}\"\n\
               sleep 30\n\
               exit 0\n\
             fi\n\
             case \"$LAST_ARG\" in\n\
               *SB_OS=*)\n\
                 printf 'SB_OS={}\\nSB_ARCH={}\\nSB_SHA256=missing\\nSB_ALT=none\\n'\n\
                 exit 0\n\
                 ;;\n\
               *'cat > \"$TMP\"'*)\n\
                 cat > \"{}\"\n\
                 exit 0\n\
                 ;;\n\
               *'agent --daemon'*)\n\
                 printf '%s' \"$LAST_ARG\" > \"{}\"\n\
                 exit 0\n\
                 ;;\n\
               *)\n\
                 echo \"unexpected mock ssh command: $LAST_ARG\" >&2\n\
                 exit 1\n\
                 ;;\n\
             esac\n",
            tunnel_port_file.display(),
            std::env::consts::OS,
            std::env::consts::ARCH,
            uploaded_bin_path.display(),
            launched_cmd_path.display(),
        );
        fs::write(&mock_ssh_script, script_body).expect("write mock-ssh.sh");
        fs::set_permissions(&mock_ssh_script, fs::Permissions::from_mode(0o755))
            .expect("chmod mock-ssh.sh");
        std::env::set_var("SWITCHBOARD_SSH_BIN", &mock_ssh_script);

        // Pure-Rust loopback TCP forwarder simulating the `-N -L` SSH port forward into `remote_agent_port`.
        let port_watch_path = tunnel_port_file.clone();
        let forwarder_task = tokio::spawn(async move {
            let local_port: u16 = loop {
                if let Ok(txt) = fs::read_to_string(&port_watch_path) {
                    if let Ok(p) = txt.trim().parse::<u16>() {
                        if p > 0 {
                            break p;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            };

            let listener = TcpListener::bind(("127.0.0.1", local_port))
                .await
                .expect("bind simulated SSH local tunnel port");
            while let Ok((mut inbound, _)) = listener.accept().await {
                tokio::spawn(async move {
                    if let Ok(mut outbound) =
                        tokio::net::TcpStream::connect(("127.0.0.1", remote_agent_port)).await
                    {
                        let _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await;
                    }
                });
            }
        });

        let boot_resp = client
            .post(format!("{gw_url}/api/nodes/bootstrap-ssh"))
            .json(&json!({
                "target": "ops@gpu-node-one:2222",
                "remote_agent_port": remote_agent_port,
                "name": "GPU Node One"
            }))
            .send()
            .await
            .expect("post valid bootstrap-ssh");
        let boot_status = boot_resp.status();
        let boot_text = boot_resp.text().await.expect("bootstrap-ssh body");
        assert_eq!(
            boot_status,
            StatusCode::OK,
            "bootstrap-ssh E2E failed ({boot_status}): {boot_text}"
        );
        let boot: BootstrapSshResponse =
            serde_json::from_str(&boot_text).expect("parse BootstrapSshResponse");

        assert!(boot.binary_pushed, "missing remote binary must stream local binary over SSH stdin");
        assert_eq!(
            fs::read(&uploaded_bin_path).expect("read streamed binary"),
            mock_src_bytes
        );
        let launched_cmd = fs::read_to_string(&launched_cmd_path).expect("read launched cmd");
        assert!(
            launched_cmd.contains(&format!(
                "agent --daemon --host 127.0.0.1 --port {remote_agent_port}"
            )),
            "unexpected Step C launch command: {launched_cmd}"
        );
        assert!(boot.node.online, "bootstrapped SSH node must be online");
        assert_eq!(boot.node.descriptor.name, "GPU Node One");
        assert_eq!(
            boot.gpu_count,
            boot.node
                .status
                .as_ref()
                .map(|s| s.gpus.len())
                .unwrap_or(0)
        );
        assert!(
            boot.discovered_models_count >= 1,
            "expected >=1 discovered model on bootstrapped node, got {}",
            boot.discovered_models_count
        );

        // Cleanly tear down the SSH tunnel node and forwarder task.
        let del_resp = client
            .delete(format!("{gw_url}/api/nodes/{}", boot.node.descriptor.node_id))
            .send()
            .await
            .expect("delete bootstrapped node");
        assert_eq!(del_resp.status(), StatusCode::OK);
        forwarder_task.abort();
    }
}

struct BackgroundAgentDaemonGuard {
    bin: String,
    state_dir: PathBuf,
    armed: bool,
}

impl Drop for BackgroundAgentDaemonGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let _ = Command::new(&self.bin)
            .args(["agent", "--stop"])
            .env("SWITCHBOARD_STATE_DIR", &self.state_dir)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// ORD-028 Test 6: Detached Background Agent (`switchboard agent --daemon` +
/// idempotent reuse + `switchboard agent --stop`) using an isolated `SWITCHBOARD_STATE_DIR`.
#[tokio::test]
async fn qa_ord028_detached_background_agent_daemon_and_stop() {
    let agent_port = free_loopback_port();
    let agent_url = format!("http://127.0.0.1:{agent_port}");
    let tmp_state = ord028_safe_tempdir("sb-qa028-agdaemon-");
    let tmp_models = ord028_safe_tempdir("sb-qa028-agmodels-");
    let state_dir = tmp_state.path().to_path_buf();
    let models_dir = tmp_models.path().to_path_buf();
    let bin = env!("CARGO_BIN_EXE_switchboard").to_string();

    let mut guard = BackgroundAgentDaemonGuard {
        bin: bin.clone(),
        state_dir: state_dir.clone(),
        armed: true,
    };

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    // 1. `switchboard agent --daemon` detaches quickly, writes `agent.pid` & `agent.log`, and serves `/health`.
    let bin1 = bin.clone();
    let state1 = state_dir.clone();
    let models1 = models_dir.clone();
    let (elapsed1, stdout1) = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let out = Command::new(&bin1)
            .args([
                "agent",
                "--daemon",
                "--host",
                "127.0.0.1",
                "--port",
                &agent_port.to_string(),
                "--model-dir",
                &models1.display().to_string(),
            ])
            .env("SWITCHBOARD_STATE_DIR", &state1)
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .output()
            .expect("run switchboard agent --daemon #1");
        let elapsed = started.elapsed();
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(
            out.status.success(),
            "agent --daemon #1 failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            out.status.code()
        );
        (elapsed, stdout)
    })
    .await
    .expect("join agent --daemon #1");

    assert!(
        elapsed1 < Duration::from_secs(10),
        "agent --daemon must return non-blocking quickly, took {:?}",
        elapsed1
    );
    assert!(
        stdout1.contains("started in the background"),
        "unexpected agent --daemon stdout:\n{stdout1}"
    );

    let health_resp = client
        .get(format!("{agent_url}/health"))
        .send()
        .await
        .expect("GET /health on detached agent");
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_json: Value = health_resp.json().await.expect("agent health json");
    assert_eq!(health_json["status"], "ok");

    let pid_file = state_dir.join("agent.pid");
    let log_file = state_dir.join("agent.log");
    assert!(pid_file.is_file(), "agent.pid must exist in SWITCHBOARD_STATE_DIR");
    assert!(log_file.is_file(), "agent.log must exist in SWITCHBOARD_STATE_DIR");
    let pid1: u32 = fs::read_to_string(&pid_file)
        .expect("read agent.pid")
        .trim()
        .parse()
        .expect("parse agent.pid");
    assert!(pid1 > 0);

    // 2. Second `switchboard agent --daemon` on same host/port reuses running agent PID cleanly.
    let bin2 = bin.clone();
    let state2 = state_dir.clone();
    let stdout2 = tokio::task::spawn_blocking(move || {
        let out = Command::new(&bin2)
            .args([
                "agent",
                "--daemon",
                "--host",
                "127.0.0.1",
                "--port",
                &agent_port.to_string(),
            ])
            .env("SWITCHBOARD_STATE_DIR", &state2)
            .env("SWITCHBOARD_STRICT_MODEL_DIRS", "1")
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .output()
            .expect("run switchboard agent --daemon #2");
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(
            out.status.success(),
            "agent --daemon #2 failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            out.status.code()
        );
        stdout
    })
    .await
    .expect("join agent --daemon #2");
    assert!(
        stdout2.contains("already running"),
        "expected idempotent reuse on second agent --daemon, got:\n{stdout2}"
    );
    let pid2: u32 = fs::read_to_string(&pid_file)
        .expect("read agent.pid #2")
        .trim()
        .parse()
        .expect("parse pid2");
    assert_eq!(pid2, pid1);

    // 3. `switchboard agent --stop` stops detached agent cleanly and `/health` becomes unreachable.
    let bin3 = bin.clone();
    let state3 = state_dir.clone();
    let stop_stdout = tokio::task::spawn_blocking(move || {
        let out = Command::new(&bin3)
            .args(["agent", "--stop"])
            .env("SWITCHBOARD_STATE_DIR", &state3)
            .env("SWITCHBOARD_NO_GUI_APP", "1")
            .env("SWITCHBOARD_NO_GUI_TERMINAL", "1")
            .output()
            .expect("run switchboard agent --stop");
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(
            out.status.success(),
            "agent --stop failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
            out.status.code()
        );
        stdout
    })
    .await
    .expect("join agent --stop");
    assert!(
        stop_stdout.to_ascii_lowercase().contains("stopped"),
        "unexpected agent --stop stdout:\n{stop_stdout}"
    );

    let mut unreachable = false;
    for _ in 0..40 {
        if client.get(format!("{agent_url}/health")).send().await.is_err() {
            unreachable = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        unreachable,
        "detached agent /health at {agent_url} must become unreachable after `switchboard agent --stop`"
    );
    guard.armed = false;
}

// =============================================================================
// ORD-029: Per-Node Runtime Capability Status & Model-Size-Aware Non-.g8d KV Scaling
// =============================================================================

/// ORD-029 Test 1: Per-Node Runtime Capability Status (`GET /api/runtime/status?node_id=<remote>`).
/// Spins up a Gateway with a mock `local` agent (`supports_multi_gpu: false`, `version: "0.3.1"`)
/// and a registered Bearer-authenticated remote node (`supports_multi_gpu: true`, `version: "0.3.4"`),
/// verifying `GET /api/runtime/status` returns `local` (`false`) while
/// `GET /api/runtime/status?node_id=<remote>` returns the remote node (`true`, `"0.3.4"`).
#[tokio::test]
async fn qa_ord029_per_node_runtime_capability_status() {
    use axum::http::HeaderMap;
    use invram_switchboard::core::transport::TransportKind;
    use invram_switchboard::core::ui_api::NodeFleetEntry;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::updates::{compute_file_sha256, RuntimeStatusResponse};
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let tmp = ord028_safe_tempdir("sb-qa029-rtstatus-");
    let local_bin_path = tmp.path().join("mock-local-invram-run");
    fs::write(&local_bin_path, b"mock-local-invram-run-v031-payload").expect("write mock bin");
    let expected_local_sha = compute_file_sha256(&local_bin_path).expect("sha256 mock bin");
    let shared_path_str = local_bin_path.display().to_string();

    let local_path_clone = shared_path_str.clone();
    let mock_local_agent = Router::new().route(
        "/agent/runtime",
        get(move || {
            let bin_p = local_path_clone.clone();
            async move {
                Json(json!({
                    "installed": true,
                    "binary_path": bin_p,
                    "version": "0.3.1",
                    "sha256": null,
                    "supports_multi_gpu": false
                }))
            }
        }),
    );
    let (local_agent_port, _h_local) = spawn_axum(mock_local_agent).await;

    let remote_token = "tok-ord029-remote-0123456789abcdef";
    let expected_auth = format!("Bearer {remote_token}");
    let remote_path_clone = shared_path_str.clone();
    let mock_remote_agent = Router::new().route(
        "/agent/runtime",
        get(move |headers: HeaderMap| {
            let bin_p = remote_path_clone.clone();
            let auth_hdr = expected_auth.clone();
            async move {
                let authed = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    == Some(auth_hdr.as_str());
                if !authed {
                    return (
                        StatusCode::UNAUTHORIZED,
                        Json(json!({ "installed": false, "supports_multi_gpu": false })),
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "installed": true,
                        "binary_path": bin_p,
                        "version": "0.3.4",
                        "sha256": null,
                        "supports_multi_gpu": true
                    })),
                )
            }
        }),
    );
    let (remote_agent_port, _h_remote) = spawn_axum(mock_remote_agent).await;

    let gw_state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: format!("http://127.0.0.1:{local_agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(gw_state)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    // Register remote multi-GPU node via `POST /api/nodes`.
    let added_remote: NodeFleetEntry = client
        .post(format!("{gw_url}/api/nodes"))
        .json(&json!({
            "name": "remote-dual-gpu-rig",
            "transport": TransportKind::Lan,
            "endpoint_url": format!("http://127.0.0.1:{remote_agent_port}"),
            "bearer_token": remote_token
        }))
        .send()
        .await
        .expect("POST /api/nodes")
        .json()
        .await
        .expect("parse NodeFleetEntry");
    let remote_node_id = added_remote.descriptor.node_id;
    assert_ne!(remote_node_id, "local");

    // 1. Default `GET /api/runtime/status` (and explicit `?node_id=local`) returns local (`false`, `"0.3.1"`).
    for url in [
        format!("{gw_url}/api/runtime/status"),
        format!("{gw_url}/api/runtime/status?node_id=local"),
        format!("{gw_url}/api/runtime/status?node_id="),
    ] {
        let local_rt: RuntimeStatusResponse = client
            .get(&url)
            .send()
            .await
            .expect("GET local runtime status")
            .json()
            .await
            .expect("parse local RuntimeStatusResponse");
        assert!(local_rt.installed);
        assert!(!local_rt.supports_multi_gpu);
        assert_eq!(local_rt.version.as_deref(), Some("0.3.1"));
        assert_eq!(
            local_rt.sha256.as_deref(),
            Some(expected_local_sha.as_str()),
            "local node runtime status must populate local disk sha256 fallback"
        );
    }

    // 2. `GET /api/runtime/status?node_id=<remote>` queries remote node (`true`, `"0.3.4"`) and never hashes local FS.
    let remote_rt: RuntimeStatusResponse = client
        .get(format!(
            "{gw_url}/api/runtime/status?node_id={remote_node_id}"
        ))
        .send()
        .await
        .expect("GET remote runtime status")
        .json()
        .await
        .expect("parse remote RuntimeStatusResponse");
    assert!(remote_rt.installed);
    assert!(
        remote_rt.supports_multi_gpu,
        "remote v0.3.4 node must report supports_multi_gpu == true"
    );
    assert_eq!(remote_rt.version.as_deref(), Some("0.3.4"));
    assert_eq!(
        remote_rt.sha256, None,
        "remote node runtime status must never fall back to local disk hashing"
    );

    // 3. Unknown `node_id` fails closed cleanly to uninstalled default without 500 error.
    let missing_rt: RuntimeStatusResponse = client
        .get(format!("{gw_url}/api/runtime/status?node_id=unknown-node-xyz"))
        .send()
        .await
        .expect("GET unknown node runtime status")
        .json()
        .await
        .expect("parse unknown RuntimeStatusResponse");
    assert!(!missing_rt.installed);
    assert!(!missing_rt.supports_multi_gpu);

    // 4. `/api/runtime/status` never emits wildcard CORS headers and blocks DNS-rebinding `Host` (`403`).
    let cors_resp = client
        .get(format!(
            "{gw_url}/api/runtime/status?node_id={remote_node_id}"
        ))
        .header(header::ORIGIN, "https://evil.example")
        .send()
        .await
        .expect("cross-origin GET /api/runtime/status");
    assert!(
        cors_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none(),
        "/api/runtime/status must never emit Access-Control-Allow-Origin"
    );

    let rebind_resp = client
        .get(format!(
            "{gw_url}/api/runtime/status?node_id={remote_node_id}"
        ))
        .header(header::HOST, "evil.example:8088")
        .send()
        .await
        .expect("DNS-rebind GET /api/runtime/status");
    assert_eq!(rebind_resp.status(), StatusCode::FORBIDDEN);
}

/// ORD-029 Test 2: Model-Size-Aware Non-`.g8d` KV Scaling vs Unchanged `.g8d` KV Tiers.
/// Verifies non-`.g8d` `POST /agent/preflight` scales `estimated_kv_mib` monotonically across
/// `max_seq_len` (`4096` < `32768` < `262144`) AND across model weight size (`2 GiB` < `16 GiB`),
/// while `.g8d` `estimate_kv_cache_mib` (`32..=192 MiB`) and `.g8d` `POST /agent/preflight` remain unchanged.
#[tokio::test]
async fn qa_ord029_model_size_aware_non_g8d_kv_scaling_and_g8d_unchanged() {
    use switchboard_agent::inventory::estimate_kv_cache_mib;
    use switchboard_agent::{
        build_agent_router, estimate_external_kv_cache_mib, platform, AgentServerConfig,
    };

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    // 1. Verify `.g8d` `estimate_kv_cache_mib` tiers (`32..=192 MiB`) remain 100% untouched.
    assert_eq!(estimate_kv_cache_mib(0, None), 32);
    assert_eq!(estimate_kv_cache_mib(4096, None), 32);
    assert_eq!(estimate_kv_cache_mib(16_384, None), 64);
    assert_eq!(estimate_kv_cache_mib(32_768, None), 96);
    assert_eq!(estimate_kv_cache_mib(65_536, None), 128);
    assert_eq!(estimate_kv_cache_mib(262_144, None), 160);
    assert_eq!(estimate_kv_cache_mib(1_048_576, None), 192);

    // 2. Verify `estimate_external_kv_cache_mib` scales monotonically across both `max_seq_len` and weight size.
    let kv_2g_4k = estimate_external_kv_cache_mib(2_048, 4_096);
    let kv_2g_32k = estimate_external_kv_cache_mib(2_048, 32_768);
    let kv_2g_256k = estimate_external_kv_cache_mib(2_048, 262_144);
    assert!(
        kv_2g_4k < kv_2g_32k && kv_2g_32k < kv_2g_256k,
        "2 GiB external KV must grow strictly across 4K < 32K < 256K: {kv_2g_4k}, {kv_2g_32k}, {kv_2g_256k}"
    );

    let kv_16g_4k = estimate_external_kv_cache_mib(16_384, 4_096);
    let kv_16g_32k = estimate_external_kv_cache_mib(16_384, 32_768);
    let kv_16g_256k = estimate_external_kv_cache_mib(16_384, 262_144);
    assert!(
        kv_16g_4k < kv_16g_32k && kv_16g_32k < kv_16g_256k,
        "16 GiB external KV must grow strictly across 4K < 32K < 256K: {kv_16g_4k}, {kv_16g_32k}, {kv_16g_256k}"
    );
    assert!(kv_2g_4k < kv_16g_4k, "4K KV must scale 2 GiB < 16 GiB");
    assert!(kv_2g_32k < kv_16g_32k, "32K KV must scale 2 GiB < 16 GiB");
    assert!(kv_2g_256k < kv_16g_256k, "256K KV must scale 2 GiB < 16 GiB");

    // 3. Exercise live `POST /agent/preflight` with sparse 2 GiB & 16 GiB `.gguf` files
    //    plus synthetic 2 GiB & 16 GiB `.g8d` files inside an isolated TempDir.
    let models_dir = ord028_safe_tempdir("sb-qa029-kvmodels-");
    let gguf_2gib = models_dir.path().join("coder-2gib.gguf");
    let gguf_16gib = models_dir.path().join("coder-16gib.gguf");
    fs::File::create(&gguf_2gib)
        .expect("create 2gib gguf")
        .set_len(2 * 1024 * 1024 * 1024)
        .expect("set_len 2gib gguf");
    fs::File::create(&gguf_16gib)
        .expect("create 16gib gguf")
        .set_len(16 * 1024 * 1024 * 1024)
        .expect("set_len 16gib gguf");

    let g8d_2gib = models_dir.path().join("native-2gib.g8d");
    let g8d_16gib = models_dir.path().join("native-16gib.g8d");
    write_ord028_synthetic_g8d(&g8d_2gib, 2 * 1024 * 1024 * 1024);
    write_ord028_synthetic_g8d(&g8d_16gib, 16 * 1024 * 1024 * 1024);

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![models_dir.path().to_path_buf()],
        engram_dirs: Vec::new(),
        invram_bin: None,
    })
    .expect("build agent router");
    let (agent_port, _h_agent) = spawn_axum(agent_router).await;
    let agent_url = format!("http://127.0.0.1:{agent_port}");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    let call_preflight = |model_path: String, max_seq_len: u32| {
        let c = client.clone();
        let url = format!("{agent_url}/agent/preflight");
        async move {
            let resp = c
                .post(url)
                .json(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    model_path,
                    max_seq_len,
                    engram: EngramSelection::None,
                })
                .send()
                .await
                .expect("POST /agent/preflight");
            assert_eq!(resp.status(), StatusCode::OK);
            resp.json::<VramPreflightResponse>()
                .await
                .expect("parse VramPreflightResponse")
        }
    };

    // Only query live `/agent/preflight` GPU 0 when the host exposes at least 1 GPU (true on local silicon).
    if !platform::collect_gpu_telemetry().is_empty() {
        let pf_2g_4k = call_preflight(gguf_2gib.display().to_string(), 4_096).await;
        let pf_2g_32k = call_preflight(gguf_2gib.display().to_string(), 32_768).await;
        let pf_2g_256k = call_preflight(gguf_2gib.display().to_string(), 262_144).await;
        assert_eq!(pf_2g_4k.estimated_weights_mib, 2_048);
        assert!(
            pf_2g_4k.estimated_kv_mib < pf_2g_32k.estimated_kv_mib
                && pf_2g_32k.estimated_kv_mib < pf_2g_256k.estimated_kv_mib,
            "2 GiB GGUF /agent/preflight KV must grow across 4K < 32K < 256K: {} < {} < {}",
            pf_2g_4k.estimated_kv_mib,
            pf_2g_32k.estimated_kv_mib,
            pf_2g_256k.estimated_kv_mib
        );

        let pf_16g_4k = call_preflight(gguf_16gib.display().to_string(), 4_096).await;
        let pf_16g_32k = call_preflight(gguf_16gib.display().to_string(), 32_768).await;
        let pf_16g_256k = call_preflight(gguf_16gib.display().to_string(), 262_144).await;
        assert_eq!(pf_16g_4k.estimated_weights_mib, 16_384);
        assert!(
            pf_16g_4k.estimated_kv_mib < pf_16g_32k.estimated_kv_mib
                && pf_16g_32k.estimated_kv_mib < pf_16g_256k.estimated_kv_mib,
            "16 GiB GGUF /agent/preflight KV must grow across 4K < 32K < 256K: {} < {} < {}",
            pf_16g_4k.estimated_kv_mib,
            pf_16g_32k.estimated_kv_mib,
            pf_16g_256k.estimated_kv_mib
        );

        // Weight-size monotonicity (`2 GiB < 16 GiB`) at every tested context length.
        assert!(
            pf_2g_4k.estimated_kv_mib < pf_16g_4k.estimated_kv_mib,
            "GGUF /agent/preflight 4K KV must scale 2 GiB ({}) < 16 GiB ({})",
            pf_2g_4k.estimated_kv_mib,
            pf_16g_4k.estimated_kv_mib
        );
        assert!(
            pf_2g_32k.estimated_kv_mib < pf_16g_32k.estimated_kv_mib,
            "GGUF /agent/preflight 32K KV must scale 2 GiB ({}) < 16 GiB ({})",
            pf_2g_32k.estimated_kv_mib,
            pf_16g_32k.estimated_kv_mib
        );
        assert!(
            pf_2g_256k.estimated_kv_mib < pf_16g_256k.estimated_kv_mib,
            "GGUF /agent/preflight 256K KV must scale 2 GiB ({}) < 16 GiB ({})",
            pf_2g_256k.estimated_kv_mib,
            pf_16g_256k.estimated_kv_mib
        );

        // `.g8d` `/agent/preflight` stays strictly inside `32..=192 MiB` regardless of 2 GiB vs 16 GiB weights.
        for &(seq, expected_g8d_kv) in &[
            (0u32, 32u64),
            (4_096, 32),
            (32_768, 96),
            (262_144, 160),
            (1_048_576, 192),
        ] {
            let pf_g8d_2g = call_preflight(g8d_2gib.display().to_string(), seq).await;
            let pf_g8d_16g = call_preflight(g8d_16gib.display().to_string(), seq).await;
            assert_eq!(pf_g8d_2g.estimated_kv_mib, expected_g8d_kv);
            assert_eq!(pf_g8d_16g.estimated_kv_mib, expected_g8d_kv);
            assert!((32..=192).contains(&pf_g8d_16g.estimated_kv_mib));
        }
    }
}

// =============================================================================
// ORD-030: 12 GB `.g8d` on 12 GB RTX 3060 Elastic Fit vs Oversize `422`,
//          & Per-Root Budget Starvation Immunity in `invram-run` Discovery
// =============================================================================

/// ORD-030 Test 1: Tier-matched `11,821 MiB` `.g8d` pack on a `12,288 MiB` RTX 3060 GPU
/// at both `4 MiB` active used (NVML v2 idle) and `1,200 MiB` background desktop used
/// returns `PreflightLevel::Amber` (`200 OK`) and succeeds in `prepare_deploy` (`0` `422` block),
/// whereas an oversize `26,700 MiB` `.g8d` pack on the same `12,288 MiB` GPU (and a `<= 4,096 MiB`
/// mock GPU) still returns `PreflightLevel::Red` (`422` `DeployError::PreflightRed`).
#[tokio::test]
async fn qa_ord030_rtx3060_12gb_g8d_elastic_fit_vs_oversize_422() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use switchboard_agent::providers::invram_native::{DeployError, InvramNativeProvider};
    use switchboard_agent::security::AgentPathGuards;
    use switchboard_core::agent_api::GpuTelemetry;

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    let tmp = ord028_safe_tempdir("sb-qa030-3060-");
    let g8d_11821 = tmp.path().join("flagship-12gb.g8d");
    let g8d_26700 = tmp.path().join("oversize-27gb.g8d");
    let g8d_4200 = tmp.path().join("small-4200mib.g8d");
    write_ord028_synthetic_g8d(&g8d_11821, 11_821 * 1024 * 1024);
    write_ord028_synthetic_g8d(&g8d_26700, 26_700 * 1024 * 1024);
    write_ord028_synthetic_g8d(&g8d_4200, 4_200 * 1024 * 1024);

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let mock_bin = tmp.path().join(bin_name);
    fs::write(&mock_bin, b"mock-invram-run-ord030").expect("write mock invram-run");

    let guards = AgentPathGuards::new(
        vec![tmp.path().to_path_buf()],
        Vec::new(),
        Some(&mock_bin),
    );

    let total_mib = Arc::new(AtomicU64::new(12_288));
    let used_mib = Arc::new(AtomicU64::new(4));
    let total_for_cb = Arc::clone(&total_mib);
    let used_for_cb = Arc::clone(&used_mib);

    let provider = InvramNativeProvider::with_gpu_telemetry(
        guards,
        Some(mock_bin),
        Arc::new(move || {
            let total = total_for_cb.load(Ordering::SeqCst);
            let used = used_for_cb.load(Ordering::SeqCst).min(total);
            vec![GpuTelemetry {
                index: 0,
                name: "NVIDIA GeForce RTX 3060".to_string(),
                total_vram_mib: total,
                used_vram_mib: used,
                free_vram_mib: total.saturating_sub(used),
                temperature_c: Some(41),
                power_watts: Some(18.0),
                util_pct: Some(2),
                is_unified_memory: false,
            }]
        }),
    )
    .expect("construct InvramNativeProvider::with_gpu_telemetry");

    let make_deploy_req = |model_path: &Path, max_seq_len: u32| DeployRequest {
        provider: ProviderKind::InvramNative,
        model_path: model_path.display().to_string(),
        model_name: "ord030-rtx3060-test".to_string(),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        slot: Some(SlotAlias::Default),
        engram: EngramSelection::None,
        max_seq_len,
        mtp: true,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: false,
        cubin_dir: None,
        allow_multi_model: true,
    };

    // 1. `11,821 MiB` `.g8d` on `12,288 MiB` RTX 3060 at `4 MiB` active used (NVML v2 idle)
    //    AND at `1,200 MiB` desktop background used -> `PreflightLevel::Amber` & `prepare_deploy` Ok!
    for &(bg_used_mib, expect_spill) in &[(4u64, false), (1_200u64, true)] {
        used_mib.store(bg_used_mib, Ordering::SeqCst);

        let pf = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: g8d_11821.display().to_string(),
                max_seq_len: 32_768,
                engram: EngramSelection::None,
            })
            .expect("preflight 11,821 MiB .g8d on 12,288 MiB GPU");

        assert_eq!(pf.gpu_total_mib, 12_288);
        assert_eq!(pf.currently_used_mib, bg_used_mib);
        assert_eq!(pf.estimated_weights_mib, 11_821);
        assert_eq!(pf.estimated_kv_mib, 96);
        assert_eq!(pf.engram_gpu_vram_mib, 0);
        assert_eq!(
            pf.level,
            PreflightLevel::Amber,
            "11,821 MiB .g8d on 12,288 MiB RTX 3060 @ {bg_used_mib} MiB used must be Amber, got {pf:?}"
        );
        if expect_spill {
            assert!(
                pf.projected_free_mib < 0,
                "1,200 MiB used + 11,821 MiB + 96 MiB must exceed 12,288 MiB raw total"
            );
            assert!(
                pf.message.contains("elastic host-RAM spill"),
                "expected elastic host-RAM spill message at 1,200 MiB used, got: {}",
                pf.message
            );
        } else {
            assert!(pf.projected_free_mib > 0);
        }

        let prepared = provider
            .prepare_deploy(make_deploy_req(&g8d_11821, 32_768))
            .unwrap_or_else(|err| {
                panic!(
                    "prepare_deploy must NOT return 422 for 11,821 MiB .g8d on 12,288 MiB GPU @ {bg_used_mib} MiB used: {err:?}"
                )
            });
        assert_eq!(prepared.preflight.level, PreflightLevel::Amber);

        // 2. Oversize `26,700 MiB` `.g8d` on the exact same `12,288 MiB` GPU -> strictly `Red` (`422`).
        let pf_oversize = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: g8d_26700.display().to_string(),
                max_seq_len: 4_096,
                engram: EngramSelection::None,
            })
            .expect("preflight 26,700 MiB .g8d on 12,288 MiB GPU");
        assert_eq!(pf_oversize.estimated_weights_mib, 26_700);
        assert_eq!(
            pf_oversize.level,
            PreflightLevel::Red,
            "oversize 26,700 MiB .g8d on 12,288 MiB GPU @ {bg_used_mib} MiB used must stay Red"
        );

        let err_oversize = provider
            .prepare_deploy(make_deploy_req(&g8d_26700, 4_096))
            .expect_err("oversize 26,700 MiB .g8d must be blocked with 422 PreflightRed");
        match err_oversize {
            DeployError::PreflightRed(red_pf) => {
                assert_eq!(red_pf.level, PreflightLevel::Red);
                assert_eq!(red_pf.estimated_weights_mib, 26_700);
            }
            other => panic!("expected DeployError::PreflightRed for 26,700 MiB .g8d, got {other:?}"),
        }
    }

    // 3. `<= 4,096 MiB` mock GPU guard: overflow stays strictly `PreflightLevel::Red` (`422`).
    total_mib.store(4_096, Ordering::SeqCst);
    used_mib.store(64, Ordering::SeqCst);
    let pf_small_gpu = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: g8d_4200.display().to_string(),
            max_seq_len: 4_096,
            engram: EngramSelection::None,
        })
        .expect("preflight on 4,096 MiB mock GPU");
    assert_eq!(pf_small_gpu.level, PreflightLevel::Red);
    assert!(matches!(
        provider.prepare_deploy(make_deploy_req(&g8d_4200, 4_096)),
        Err(DeployError::PreflightRed(_))
    ));
}

/// ORD-030 Test 2: Per-Root Budget Starvation Immunity in `discover_invram_binary_in_roots`.
/// Verifies a first root containing 750+ subdirectories (exceeding the per-root walk cap)
/// cannot starve a subsequent `models_dir` root containing a valid `>=64 KiB` native `invram-run`.
#[test]
fn qa_ord030_per_root_budget_starvation_immunity() {
    use switchboard_agent::security::discover_invram_binary_in_roots;

    let huge_dir_750_subdirs = ord028_safe_tempdir("sb-qa030-huge750-");
    let models_dir_with_native_invram_run = ord028_safe_tempdir("sb-qa030-modelsbin-");

    // Populate `huge_dir_750_subdirs` with 750 top-level subdirectories (plus 100 nested child
    // directories = 851 total directories so root #1 alone exhausts the 800-dir per-root cap).
    for idx in 0..750usize {
        let sub = huge_dir_750_subdirs.path().join(format!("proj_{idx:03}"));
        if idx < 100 {
            fs::create_dir_all(sub.join("nested")).expect("create nested subdir");
        } else {
            fs::create_dir(&sub).expect("create subdir");
        }
    }

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let native_magic: &[u8] = if cfg!(target_os = "macos") {
        &[0xCF, 0xFA, 0xED, 0xFE]
    } else if cfg!(windows) {
        b"MZ\x90\x00"
    } else {
        &[0x7F, b'E', b'L', b'F']
    };
    let mut valid_native = native_magic.to_vec();
    valid_native.resize(72_000, 0);

    let bin_dir = models_dir_with_native_invram_run
        .path()
        .join("runtime")
        .join("bin");
    fs::create_dir_all(&bin_dir).expect("create models_dir/runtime/bin");
    let target_bin = bin_dir.join(bin_name);
    fs::write(&target_bin, &valid_native).expect("write native invram-run");

    let discovered = discover_invram_binary_in_roots(&[
        huge_dir_750_subdirs.path().to_path_buf(),
        models_dir_with_native_invram_run.path().to_path_buf(),
    ])
    .expect("models_dir invram-run must be discovered despite preceding 750+ subdir root");

    assert_eq!(
        discovered,
        fs::canonicalize(&target_bin).expect("canonicalize target_bin"),
        "per-root walk budget must prevent huge first root from starving models_dir invram-run"
    );
}

// =============================================================================
// ORD-031: Feature-Freeze Stabilization & Codex Review Closure
//   1. `free_vram_mib`-anchored 8/12/24 GB preflight accounting (Codex High #1)
//   2. Single-GPU-only `.g8d` elastic spill guard (Codex High #2)
//   3. `https://` classifier rejection & non-silent `http://` fallback provenance (Codex Medium #3)
//   4. Live host GPU telemetry preflight invariant (Zero early-return on GPU host)
// =============================================================================

/// ORD-031 Test 1 (Closes Codex High #1):
/// - Exact Codex reproduction: `GpuTelemetry { index: 1, total_vram_mib: 12_288, used_vram_mib: 4, free_vram_mib: 11_895, .. }`
///   with `11,943 MiB` weights + `32 MiB` KV (`11,975 MiB`) -> `projected_free_mib == -80` (NEVER `+309`!);
///   non-`.g8d` (`.gguf`) preflight returns `PreflightLevel::Red` (`-80 MiB` deficit).
/// - Live RTX 3060 dogfood case (`total=12_288, used=4, free=11_906`, `11,821 MiB` `.g8d` + `32 MiB` KV) ->
///   `projected_free_mib == 53`, single-GPU `.g8d` returns `PreflightLevel::Amber`, and `prepare_deploy` returns `Ok(...)` (not `422`).
/// - 8 GB (`total=8_192, used=6, free=7_890`) and 24 GB (`total=24_576, used=12, free=24_120`) tiers confirming
///   `projected_free_mib == (free_vram_mib as i64) - ((estimated_weights_mib + estimated_kv_mib) as i64)`
///   across both `.g8d` and `.gguf`.
#[tokio::test]
async fn qa_ord031_free_vram_anchored_8_12_24gb_tiers() {
    use std::sync::{Arc, Mutex};
    use switchboard_agent::estimate_external_kv_cache_mib;
    use switchboard_agent::providers::invram_native::InvramNativeProvider;
    use switchboard_agent::security::AgentPathGuards;
    use switchboard_core::agent_api::GpuTelemetry;
    use switchboard_core::constants::MAX_SEQ_LEN_AUTO;

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    let tmp = ord028_safe_tempdir("sb-qa031-tiers-");
    let g8d_codex_11943 = tmp.path().join("codex-repro-11943mib.g8d");
    let g8d_rtx3060_11821 = tmp.path().join("flagship-3060-11821mib.g8d");
    let g8d_tier_4096 = tmp.path().join("tier-check-4096mib.g8d");
    write_ord028_synthetic_g8d(&g8d_codex_11943, 11_943 * 1024 * 1024);
    write_ord028_synthetic_g8d(&g8d_rtx3060_11821, 11_821 * 1024 * 1024);
    write_ord028_synthetic_g8d(&g8d_tier_4096, 4_096 * 1024 * 1024);

    // Sparse `.gguf` files for non-`.g8d` preflight accounting checks:
    // - `11,596 MiB` weights + `estimate_external_kv_cache_mib(11_596, 4_096) == 379 MiB` KV = `11,975 MiB` total.
    // - `4,096 MiB` weights for 8 GB / 12 GB / 24 GB tier sweep.
    let gguf_codex_11596 = tmp.path().join("codex-repro-11596mib.gguf");
    let gguf_tier_4096 = tmp.path().join("tier-check-4096mib.gguf");
    fs::File::create(&gguf_codex_11596)
        .expect("create sparse codex gguf")
        .set_len(11_596 * 1024 * 1024)
        .expect("set_len codex gguf");
    fs::File::create(&gguf_tier_4096)
        .expect("create sparse tier gguf")
        .set_len(4_096 * 1024 * 1024)
        .expect("set_len tier gguf");

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let mock_bin = tmp.path().join(bin_name);
    fs::write(&mock_bin, b"mock-invram-run-ord031-tiers").expect("write mock invram-run");

    let guards = AgentPathGuards::new(
        vec![tmp.path().to_path_buf()],
        Vec::new(),
        Some(&mock_bin),
    );

    let mk_gpu = |index: u32, name: &str, total: u64, used: u64, free: u64| GpuTelemetry {
        index,
        name: name.to_string(),
        total_vram_mib: total,
        used_vram_mib: used,
        free_vram_mib: free,
        temperature_c: Some(41),
        power_watts: Some(19.0),
        util_pct: Some(2),
        is_unified_memory: false,
    };

    let codex_gpu = mk_gpu(1, "Mock 12GB GPU (Codex Repro)", 12_288, 4, 11_895);
    let rtx3060_dogfood_gpu = mk_gpu(0, "NVIDIA GeForce RTX 3060", 12_288, 4, 11_906);
    let tier_8gb_gpu = mk_gpu(0, "Mock 8GB Tier GPU", 8_192, 6, 7_890);
    let tier_24gb_gpu = mk_gpu(2, "Mock 24GB Tier GPU", 24_576, 12, 24_120);

    let gpus_slot = Arc::new(Mutex::new(vec![codex_gpu.clone()]));
    let gpus_for_cb = Arc::clone(&gpus_slot);

    let provider = InvramNativeProvider::with_gpu_telemetry(
        guards,
        Some(mock_bin),
        Arc::new(move || gpus_for_cb.lock().expect("lock gpus").clone()),
    )
    .expect("construct InvramNativeProvider::with_gpu_telemetry");

    // 1. Exact Codex reproduction (`index=1, total=12_288, used=4, free=11_895`,
    //    `11,943 MiB` weights + `32 MiB` KV = `11,975 MiB`):
    //    `currently_used_mib == 393` (`12_288 - 11_895`), `projected_free_mib == -80` (NEVER `+309`!).
    let pf_codex_g8d = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 1,
            gpu_indices: Vec::new(),
            model_path: g8d_codex_11943.display().to_string(),
            max_seq_len: 4_096,
            engram: EngramSelection::None,
        })
        .expect("preflight codex 11,943 MiB .g8d");
    assert_eq!(pf_codex_g8d.gpu_total_mib, 12_288);
    assert_eq!(pf_codex_g8d.currently_used_mib, 393);
    assert_eq!(pf_codex_g8d.estimated_weights_mib, 11_943);
    assert_eq!(pf_codex_g8d.estimated_kv_mib, 32);
    assert_eq!(pf_codex_g8d.projected_total_mib, 12_368);
    assert_eq!(
        pf_codex_g8d.projected_free_mib, -80,
        "driver reservation (389 MiB) must never be counted as free VRAM (must be -80, NEVER +309)"
    );
    assert_ne!(pf_codex_g8d.projected_free_mib, 309);

    // Non-`.g8d` (`.gguf`) preflight at `11,975 MiB` total (`11,943 + 32` direct AND `11,596 + 379` sparse `.gguf`)
    // MUST return `PreflightLevel::Red` with `-80 MiB` deficit!
    let pf_codex_gguf_exact = VramPreflightResponse::evaluate(
        codex_gpu.index,
        codex_gpu.total_vram_mib,
        pf_codex_g8d.currently_used_mib,
        11_943,
        32,
        Vec::new(),
    );
    assert_eq!(pf_codex_gguf_exact.level, PreflightLevel::Red);
    assert_eq!(pf_codex_gguf_exact.projected_free_mib, -80);

    let codex_gguf_weights_mib = fs::metadata(&gguf_codex_11596)
        .expect("codex gguf metadata")
        .len()
        .div_ceil(1024 * 1024);
    let codex_gguf_kv_mib = estimate_external_kv_cache_mib(codex_gguf_weights_mib, 4_096);
    assert_eq!(codex_gguf_weights_mib + codex_gguf_kv_mib, 11_975);
    let pf_codex_gguf_file = VramPreflightResponse::evaluate(
        codex_gpu.index,
        codex_gpu.total_vram_mib,
        pf_codex_g8d.currently_used_mib,
        codex_gguf_weights_mib,
        codex_gguf_kv_mib,
        Vec::new(),
    );
    assert_eq!(pf_codex_gguf_file.level, PreflightLevel::Red);
    assert_eq!(pf_codex_gguf_file.projected_free_mib, -80);

    // 2. Live RTX 3060 dogfood case (`total=12_288, used=4, free=11_906`, `11,821 MiB` `.g8d` + `32 MiB` KV):
    //    `projected_free_mib == 53`, single-GPU `.g8d` returns `PreflightLevel::Amber`, and `prepare_deploy` -> `Ok(...)`!
    *gpus_slot.lock().expect("lock gpus") = vec![rtx3060_dogfood_gpu.clone()];
    let pf_dogfood = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: g8d_rtx3060_11821.display().to_string(),
            max_seq_len: MAX_SEQ_LEN_AUTO,
            engram: EngramSelection::None,
        })
        .expect("preflight RTX 3060 11,821 MiB .g8d");
    assert_eq!(pf_dogfood.currently_used_mib, 382);
    assert_eq!(pf_dogfood.estimated_weights_mib, 11_821);
    assert_eq!(pf_dogfood.estimated_kv_mib, 32);
    assert_eq!(pf_dogfood.projected_total_mib, 12_235);
    assert_eq!(pf_dogfood.projected_free_mib, 53);
    assert_eq!(pf_dogfood.level, PreflightLevel::Amber);

    let prepared_dogfood = provider
        .prepare_deploy(DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: g8d_rtx3060_11821.display().to_string(),
            model_name: "rtx3060-12gb-dogfood".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: MAX_SEQ_LEN_AUTO,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .expect("prepare_deploy must succeed (not 422) for 11,821 MiB .g8d on 12 GB RTX 3060");
    assert_eq!(prepared_dogfood.preflight.level, PreflightLevel::Amber);
    assert_eq!(prepared_dogfood.preflight.projected_free_mib, 53);

    // 3. 8 GB (`total=8_192, used=6, free=7_890`), 12 GB (`total=12_288, used=4, free=11_895`),
    //    and 24 GB (`total=24_576, used=12, free=24_120`) tier invariant across both `.g8d` and `.gguf`.
    let tier_gpus = vec![
        tier_8gb_gpu,
        codex_gpu,
        tier_24gb_gpu,
    ];
    *gpus_slot.lock().expect("lock gpus") = tier_gpus.clone();

    let tier_gguf_weights_mib = fs::metadata(&gguf_tier_4096)
        .expect("tier gguf metadata")
        .len()
        .div_ceil(1024 * 1024);
    assert_eq!(tier_gguf_weights_mib, 4_096);
    let tier_gguf_kv_mib = estimate_external_kv_cache_mib(tier_gguf_weights_mib, 4_096);

    for gpu in &tier_gpus {
        let pf_g8d = provider
            .preflight(&VramPreflightRequest {
                gpu_index: gpu.index,
                gpu_indices: Vec::new(),
                model_path: g8d_tier_4096.display().to_string(),
                max_seq_len: 4_096,
                engram: EngramSelection::None,
            })
            .expect("tier .g8d preflight");
        assert_eq!(
            pf_g8d.gpu_total_mib - pf_g8d.currently_used_mib,
            gpu.free_vram_mib,
            "tier {} .g8d must anchor unavailable VRAM strictly to free_vram_mib",
            gpu.name
        );
        assert_eq!(
            pf_g8d.projected_free_mib,
            (gpu.free_vram_mib as i64)
                - ((pf_g8d.estimated_weights_mib + pf_g8d.estimated_kv_mib) as i64),
            "tier {} .g8d projected_free_mib mismatch",
            gpu.name
        );

        let pf_gguf = VramPreflightResponse::evaluate(
            gpu.index,
            gpu.total_vram_mib,
            pf_g8d.currently_used_mib,
            tier_gguf_weights_mib,
            tier_gguf_kv_mib,
            Vec::new(),
        );
        assert_eq!(
            pf_gguf.gpu_total_mib - pf_gguf.currently_used_mib,
            gpu.free_vram_mib,
            "tier {} .gguf must anchor unavailable VRAM strictly to free_vram_mib",
            gpu.name
        );
        assert_eq!(
            pf_gguf.projected_free_mib,
            (gpu.free_vram_mib as i64)
                - ((pf_gguf.estimated_weights_mib + pf_gguf.estimated_kv_mib) as i64),
            "tier {} .gguf projected_free_mib mismatch",
            gpu.name
        );
    }
}

/// ORD-031 Test 2 (Closes Codex High #2):
/// 2-GPU node (`GPU 0: total=24_576, used=576, free=24_000`; `GPU 1: total=12_288, used=12_160, free=128`)
/// with pooled `.g8d` request `gpu_indices: [0, 1]` (`weights=16_384, kv=32`, mock `invram-run --devices` capable) ->
/// `preflight` MUST return `PreflightLevel::Red` (NOT promoted to `Amber`!) and `prepare_deploy` / `deploy`
/// MUST fail with `PreflightRed` / `HTTP 422`.
#[tokio::test]
async fn qa_ord031_multigpu_elastic_spill_never_overrides_256mib_safety() {
    use std::sync::Arc;
    use switchboard_agent::providers::invram_native::InvramNativeProvider;
    use switchboard_agent::security::AgentPathGuards;
    use switchboard_core::agent_api::GpuTelemetry;

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    let tmp = ord028_safe_tempdir("sb-qa031-mgpu-");
    let g8d_16384 = tmp.path().join("pooled-16384mib.g8d");
    write_ord028_synthetic_g8d(&g8d_16384, 16_384 * 1024 * 1024);

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let mock_bin = tmp.path().join(bin_name);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::write(
            &mock_bin,
            "#!/bin/sh\nif [ \"$1\" = \"--help\" ] || [ \"$2\" = \"--help\" ]; then\n  echo \"Usage: invram-run serve --device N --devices 0,1\"\n  exit 0\nfi\nexit 1\n",
        )
        .expect("write --devices capable mock invram-run");
        fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755))
            .expect("chmod mock invram-run");
    }
    #[cfg(not(unix))]
    {
        fs::write(&mock_bin, b"mock-invram-run").expect("write mock invram-run");
    }

    let guards = AgentPathGuards::new(
        vec![tmp.path().to_path_buf()],
        Vec::new(),
        Some(&mock_bin),
    );
    let provider = InvramNativeProvider::with_gpu_telemetry(
        guards,
        Some(mock_bin),
        Arc::new(|| {
            vec![
                GpuTelemetry {
                    index: 0,
                    name: "Mock 24GB GPU 0".to_string(),
                    total_vram_mib: 24_576,
                    used_vram_mib: 576,
                    free_vram_mib: 24_000,
                    temperature_c: Some(42),
                    power_watts: Some(32.0),
                    util_pct: Some(4),
                    is_unified_memory: false,
                },
                GpuTelemetry {
                    index: 1,
                    name: "Mock 12GB Saturated GPU 1".to_string(),
                    total_vram_mib: 12_288,
                    used_vram_mib: 12_160,
                    free_vram_mib: 128,
                    temperature_c: Some(63),
                    power_watts: Some(98.0),
                    util_pct: Some(44),
                    is_unified_memory: false,
                },
            ]
        }),
    )
    .expect("construct InvramNativeProvider");

    #[cfg(unix)]
    assert!(
        provider.supports_multi_gpu_devices(),
        "mock invram-run must report --devices capability so pooled preflight exercises evaluate_pooled"
    );

    let pf = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: vec![0, 1],
            model_path: g8d_16384.display().to_string(),
            max_seq_len: 4_096,
            engram: EngramSelection::None,
        })
        .expect("pooled [0, 1] preflight");

    assert_eq!(pf.gpu_indices, vec![0, 1]);
    assert_eq!(pf.gpu_total_mib, 36_864);
    assert_eq!(pf.currently_used_mib, 12_736);
    assert_eq!(pf.estimated_weights_mib, 16_384);
    assert_eq!(pf.estimated_kv_mib, 32);
    assert_eq!(pf.projected_free_mib, 7_712);
    assert_eq!(
        pf.level,
        PreflightLevel::Red,
        "pooled .g8d with GPU 1 free_vram_mib=128 (<256 MiB safety floor) MUST stay Red, never promoted to Amber: {pf:?}"
    );
    assert!(
        !pf.message.contains("elastic host-RAM spill"),
        "multi-GPU pooled preflight must never emit single-GPU elastic spill promotion: {}",
        pf.message
    );

    #[cfg(unix)]
    {
        use switchboard_agent::providers::invram_native::DeployError;
        use switchboard_core::provider::ModelProvider;
        use switchboard_core::SwitchboardError;

        let make_req = || DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: g8d_16384.display().to_string(),
            model_name: "ord031-pooled-safety".to_string(),
            gpu_index: 0,
            gpu_indices: vec![0, 1],
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: 4_096,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        };

        let err = provider
            .prepare_deploy(make_req())
            .expect_err("prepare_deploy must reject pooled .g8d when GPU 1 has only 128 MiB free");
        match err {
            DeployError::PreflightRed(red_pf) => {
                assert_eq!(red_pf.level, PreflightLevel::Red);
                assert_eq!(red_pf.gpu_indices, vec![0, 1]);
            }
            other => panic!("expected DeployError::PreflightRed, got {other:?}"),
        }

        let deploy_err = ModelProvider::deploy(&provider, make_req())
            .await
            .expect_err("ModelProvider::deploy must reject Red pooled preflight");
        assert!(matches!(
            deploy_err,
            SwitchboardError::PreflightRejected(_)
        ));
    }
}

/// ORD-031 Test 3 (Closes Codex Medium #3):
/// - `POST /api/routing` with `cascade_classifier_url: "https://classifier.example.com/score"`
///   returns `HTTP 400 Bad Request` mentioning `http://`.
/// - `POST /v1/chat/completions` when `cascade_classifier_url` points to a dead/closed
///   `http://127.0.0.1:<unused_port>/score` still returns `200 OK` fail-open AND
///   `GET /api/routing` `feed[0].decision.reason` contains
///   `"built-in heuristic fallback (external classifier unavailable)"` (never silent!).
/// - Default built-in cascade routing (`cascade_classifier_url: None`) tags
///   `feed[0].decision.reason` with `"built-in heuristic scorer"` (not `"calibrated scorer"`).
#[tokio::test]
async fn qa_ord031_https_classifier_rejected_and_http_fallback_provenance() {
    use axum::routing::post;
    use invram_switchboard::core::agent_api::WorkerInfo;
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::ui_api::RoutingStateResponse;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    let fast_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-ord031-fast",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "fast-local",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fast-ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_router).await;

    let build_cascade_gw = || async {
        let state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            local_agent_url: "http://127.0.0.1:1".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: EMBEDDED_UI_HTML,
        });
        let worker = WorkerInfo {
            worker_id: "w-ord031-fast".to_string(),
            provider: ProviderKind::InvramNative,
            model_name: "fast-local".to_string(),
            model_path: "/models/fast-local.g8d".to_string(),
            slot: Some(SlotAlias::Fast),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: fast_port,
            pid: Some(55_101),
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len: 32_768,
            mtp_enabled: true,
            thinking_enabled: false,
            capabilities: ProviderCapabilities {
                supports_vision: false,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: true,
                max_seq_len: 32_768,
            },
            vram_weights_mib: 4_096.0,
            vram_kv_mib: 32.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: Some(115.0),
            ttft_ms: Some(8.0),
            started_at_ms: 1_700_000_000,
            last_error: None,
        };
        state.register_worker("local", &worker, true);
        state
            .update_routing(
                None,
                Some(SlotBinding {
                    slot: SlotAlias::Default,
                    node_id: "local".into(),
                    worker_id: "w-ord031-fast".into(),
                    model_name: "fast-local".into(),
                    fallback_chain: vec![],
                    mode_override: None,
                }),
            )
            .expect("bind default slot");
        let (gw_port, handle) = spawn_axum(build_gateway_router_with_state(state)).await;
        (format!("http://127.0.0.1:{gw_port}"), handle)
    };

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    let (gw_url, _h_gw1) = build_cascade_gw().await;

    // 1. `POST /api/routing` with `https://classifier.example.com/score` -> `400 Bad Request` mentioning `http://`.
    let https_cfg = SmartRoutingConfig {
        global_mode: RoutingMode::Smart,
        enable_calibrated_cascade: true,
        cascade_confidence_threshold: ConfidenceThreshold::default(),
        cascade_max_latency_ms: 10,
        cascade_classifier_url: Some("https://classifier.example.com/score".to_string()),
        ..SmartRoutingConfig::default()
    };
    let https_resp = client
        .post(format!("{gw_url}/api/routing"))
        .json(&json!({ "config": https_cfg }))
        .send()
        .await
        .expect("POST /api/routing with https classifier URL");
    assert_eq!(
        https_resp.status(),
        StatusCode::BAD_REQUEST,
        "https:// cascade_classifier_url must be rejected with HTTP 400"
    );
    let https_err_body = https_resp.text().await.expect("read 400 body");
    assert!(
        https_err_body.contains("http://"),
        "400 response for https:// classifier URL must direct user to http://, got: {https_err_body}"
    );

    // 2. Dead/closed `http://127.0.0.1:<unused_port>/score` -> `POST /v1/chat/completions` returns `200 OK`
    //    fail-open AND `GET /api/routing` `feed[0].decision.reason` records non-silent fallback provenance!
    let closed_port = free_loopback_port();
    let dead_http_cfg = SmartRoutingConfig {
        global_mode: RoutingMode::Smart,
        enable_calibrated_cascade: true,
        cascade_confidence_threshold: ConfidenceThreshold::default(),
        cascade_max_latency_ms: 25,
        cascade_classifier_url: Some(format!("http://127.0.0.1:{closed_port}/score")),
        ..SmartRoutingConfig::default()
    };
    let set_dead_resp = client
        .post(format!("{gw_url}/api/routing"))
        .json(&json!({ "config": dead_http_cfg }))
        .send()
        .await
        .expect("POST /api/routing with http:// dead port");
    assert_eq!(set_dead_resp.status(), StatusCode::OK);

    let chat_fallback_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 2 + 2?"}]
        }))
        .send()
        .await
        .expect("chat completion with dead external classifier");
    assert_eq!(chat_fallback_resp.status(), StatusCode::OK);
    let chat_fallback_json: Value = chat_fallback_resp.json().await.expect("chat fallback json");
    assert_eq!(
        chat_fallback_json["choices"][0]["message"]["content"],
        "fast-ok"
    );

    let routing_after_fallback: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("GET /api/routing after fallback")
        .json()
        .await
        .expect("parse RoutingStateResponse");
    assert_eq!(routing_after_fallback.feed.len(), 1);
    assert_eq!(
        routing_after_fallback.feed[0].decision.rule_id,
        SmartRuleId::CalibratedCascade
    );
    assert!(
        routing_after_fallback.feed[0]
            .decision
            .reason
            .contains("built-in heuristic fallback (external classifier unavailable)"),
        "fallback reason must explicitly record external classifier unavailability, got: {}",
        routing_after_fallback.feed[0].decision.reason
    );

    // 3. Default built-in cascade routing (`cascade_classifier_url: None`) tags `feed[0].decision.reason`
    //    with `"built-in heuristic scorer"` (and NEVER `"calibrated scorer"`).
    let (gw_builtin_url, _h_gw2) = build_cascade_gw().await;
    let builtin_cfg = SmartRoutingConfig {
        global_mode: RoutingMode::Smart,
        enable_calibrated_cascade: true,
        cascade_confidence_threshold: ConfidenceThreshold::default(),
        cascade_max_latency_ms: 5,
        cascade_classifier_url: None,
        ..SmartRoutingConfig::default()
    };
    let set_builtin_resp = client
        .post(format!("{gw_builtin_url}/api/routing"))
        .json(&json!({ "config": builtin_cfg }))
        .send()
        .await
        .expect("POST /api/routing with built-in cascade");
    assert_eq!(set_builtin_resp.status(), StatusCode::OK);

    let chat_builtin_resp = client
        .post(format!("{gw_builtin_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "What is 3 + 3?"}]
        }))
        .send()
        .await
        .expect("chat completion with built-in heuristic scorer");
    assert_eq!(chat_builtin_resp.status(), StatusCode::OK);

    let routing_builtin: RoutingStateResponse = client
        .get(format!("{gw_builtin_url}/api/routing"))
        .send()
        .await
        .expect("GET /api/routing built-in")
        .json()
        .await
        .expect("parse built-in RoutingStateResponse");
    assert_eq!(routing_builtin.feed.len(), 1);
    let builtin_reason = &routing_builtin.feed[0].decision.reason;
    assert!(
        builtin_reason.contains("built-in heuristic scorer"),
        "default built-in cascade must tag reason with `built-in heuristic scorer`, got: {builtin_reason}"
    );
    assert!(
        !builtin_reason.contains("calibrated scorer"),
        "default built-in cascade must not claim legacy `calibrated scorer`, got: {builtin_reason}"
    );
}

/// ORD-031 Test 4 (Live Silicon Verification — ZERO early-return on GPU host!):
/// - Calls real `invram_switchboard::agent::platform::collect_gpu_telemetry()` on this machine
///   (no `SWITCHBOARD_INVRAM_BIN` env gate!) and asserts `>= 1` real GPU is detected on Linux NVIDIA hosts.
/// - Runs real `POST /agent/preflight` against live GPU telemetry for both a synthetic `.g8d`
///   and a `.gguf` file and asserts:
///   * `gpu.total_vram_mib >= gpu.used_vram_mib + gpu.free_vram_mib`
///   * `pf.gpu_total_mib - pf.currently_used_mib == gpu.free_vram_mib`
///   * `pf.projected_free_mib == (gpu.free_vram_mib as i64) - ((pf.estimated_weights_mib + pf.estimated_kv_mib) as i64)`
#[tokio::test]
async fn qa_ord031_live_host_gpu_telemetry_preflight_invariant() {
    use invram_switchboard::agent::platform::collect_gpu_telemetry;
    use invram_switchboard::agent::{build_agent_router, AgentServerConfig};

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    let gpus = collect_gpu_telemetry();
    let is_linux_nvidia_host = cfg!(target_os = "linux")
        && (Path::new("/proc/driver/nvidia/version").exists()
            || Path::new("/dev/nvidiactl").exists());
    if is_linux_nvidia_host {
        assert!(
            !gpus.is_empty(),
            "Linux NVIDIA workstation must detect >= 1 real GPU via collect_gpu_telemetry() without env gates"
        );
    } else if gpus.is_empty() {
        // Non-GPU headless CI runner (e.g., GitHub Actions ubuntu-latest without NVIDIA driver).
        return;
    }

    let models_dir = ord028_safe_tempdir("sb-qa031-livegpu-");
    let synth_g8d = models_dir.path().join("live-check-1024mib.g8d");
    let synth_gguf = models_dir.path().join("live-check-1024mib.gguf");
    write_ord028_synthetic_g8d(&synth_g8d, 1024 * 1024 * 1024);
    fs::File::create(&synth_gguf)
        .expect("create sparse live-check gguf")
        .set_len(1024 * 1024 * 1024)
        .expect("set_len live-check gguf");

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![models_dir.path().to_path_buf()],
        engram_dirs: Vec::new(),
        invram_bin: None,
    })
    .expect("build live agent router");
    let (agent_port, _h_agent) = spawn_axum(agent_router).await;
    let preflight_url = format!("http://127.0.0.1:{agent_port}/agent/preflight");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");

    for initial_gpu in &gpus {
        assert!(
            initial_gpu.total_vram_mib
                >= initial_gpu
                    .used_vram_mib
                    .saturating_add(initial_gpu.free_vram_mib),
            "GPU {} ({}) violated total ({}) >= used ({}) + free ({})",
            initial_gpu.index,
            initial_gpu.name,
            initial_gpu.total_vram_mib,
            initial_gpu.used_vram_mib,
            initial_gpu.free_vram_mib
        );

        for model_file in [&synth_g8d, &synth_gguf] {
            let mut matched_pair = None;
            for _attempt in 0..8 {
                let before = collect_gpu_telemetry()
                    .into_iter()
                    .find(|g| g.index == initial_gpu.index)
                    .expect("GPU index disappeared mid-test");
                let resp = client
                    .post(&preflight_url)
                    .json(&VramPreflightRequest {
                        gpu_index: initial_gpu.index,
                        gpu_indices: Vec::new(),
                        model_path: model_file.display().to_string(),
                        max_seq_len: 4_096,
                        engram: EngramSelection::None,
                    })
                    .send()
                    .await
                    .expect("POST /agent/preflight on live GPU");
                assert_eq!(resp.status(), StatusCode::OK);
                let pf: VramPreflightResponse =
                    resp.json().await.expect("parse VramPreflightResponse");
                let after = collect_gpu_telemetry()
                    .into_iter()
                    .find(|g| g.index == initial_gpu.index)
                    .expect("GPU index disappeared post-preflight");

                if before.free_vram_mib == after.free_vram_mib
                    && before.total_vram_mib == after.total_vram_mib
                {
                    matched_pair = Some((before, pf));
                    break;
                }
                // Even if background desktop compositor shifted free_vram_mib during the call,
                // if `pf` equals either `before` or `after`, lock onto that exact reading.
                let free_observed = pf.gpu_total_mib.saturating_sub(pf.currently_used_mib);
                if free_observed == before.free_vram_mib {
                    matched_pair = Some((before, pf));
                    break;
                }
                if free_observed == after.free_vram_mib {
                    matched_pair = Some((after, pf));
                    break;
                }
            }

            let (gpu, pf) = matched_pair.expect(
                "live /agent/preflight free VRAM must match bracketed collect_gpu_telemetry() reading",
            );
            assert!(
                gpu.total_vram_mib >= gpu.used_vram_mib + gpu.free_vram_mib,
                "live GPU {} violated total >= used + free: {gpu:?}",
                gpu.index
            );
            assert_eq!(
                pf.gpu_total_mib - pf.currently_used_mib,
                gpu.free_vram_mib,
                "live /agent/preflight on {} ({}) must report exact free_vram_mib (0 MiB driver-reserve discrepancy)",
                gpu.name,
                model_file.display()
            );
            assert_eq!(
                pf.projected_free_mib,
                (gpu.free_vram_mib as i64)
                    - ((pf.estimated_weights_mib + pf.estimated_kv_mib) as i64),
                "live /agent/preflight projected_free_mib must equal free_vram_mib - (weights + kv) with 0 MiB discrepancy"
            );
        }
    }
}

/// ORD-032 Regression Test (Permanent Codex `switchboard_followup.rs` 3-case regression + pack controls):
/// 1. `zero_free_mib_must_not_restore_driver_reserved_memory`: when `total_vram_mib = 8188` and
///    driver reserve is `389 MiB` (`used_vram_mib = 8188 - 389 - free`), transitioning from
///    `free_vram_mib = 1` (`1 - needed`) to `free_vram_mib = 0` MUST yield `-needed` (never restoring
///    the `389 MiB` driver reservation).
/// 2. `independent_files_in_one_folder_should_be_separately_selectable`: unrelated `.g8d` files
///    (`Compass-3B.g8d`, `Compass-7B.g8d`, `Compass-32B.g8d`) in the same folder without shard
///    suffixes or a pack tokenizer stay separately selectable (`[512, 3200, 14500]`), matching
///    one-folder-per-model (`control_one_folder_per_model_is_discovered_correctly`).
/// 3. Genuine multi-shard `.g8d` packs (`-00001-of-00002` / `-00002-of-00002`) and single-`.g8d`
///    + `tokenizer.json` directories still collapse into a single pack entry without duplication.
#[tokio::test]
async fn qa_ord032_zero_free_vram_and_independent_g8d_folder_discovery() {
    use invram_switchboard::agent::inventory::scan_inventory;
    use invram_switchboard::agent::providers::invram_native::InvramNativeProvider;
    use invram_switchboard::agent::security::AgentPathGuards;
    use invram_switchboard::core::agent_api::GpuTelemetry;
    use std::sync::Arc;

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    // 1. Explicit `free_vram_mib == 0` must never restore the 389 MiB driver reserve.
    let zero_root = ord028_safe_tempdir("sb-qa032-zerofree-");
    let small_model = zero_root.path().join("small.g8d");
    write_ord028_synthetic_g8d(&small_model, 256 * 1024 * 1024);

    let margin = |free: u64| {
        let guards = AgentPathGuards::new(vec![zero_root.path().to_path_buf()], vec![], None);
        let provider = InvramNativeProvider::with_gpu_telemetry(
            guards,
            None,
            Arc::new(move || {
                vec![GpuTelemetry {
                    index: 0,
                    name: "8 GiB example".into(),
                    total_vram_mib: 8188,
                    used_vram_mib: 8188 - 389 - free,
                    free_vram_mib: free,
                    temperature_c: None,
                    power_watts: None,
                    util_pct: None,
                    is_unified_memory: false,
                }]
            }),
        )
        .expect("provider with synthetic telemetry");
        let pf = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: vec![],
                model_path: small_model.display().to_string(),
                max_seq_len: 4096,
                engram: EngramSelection::None,
            })
            .expect("preflight");
        assert_eq!(
            pf.gpu_total_mib.saturating_sub(pf.currently_used_mib),
            free,
            "currently_used_mib must reflect exact free_vram_mib={free} without restoring driver reserve"
        );
        (
            pf.projected_free_mib,
            (pf.estimated_weights_mib + pf.estimated_kv_mib) as i64,
        )
    };

    let (one, needed) = margin(1);
    let (zero, same_needed) = margin(0);
    assert_eq!(needed, same_needed);
    assert_eq!(one, 1 - needed);
    assert_eq!(
        zero, -needed,
        "At 1 MiB free the margin was {one} MiB. At 0 MiB free it rose to {zero} MiB."
    );

    // 2. Independent `.g8d` files in one shared folder vs one folder per model.
    let independent_inventory = |separate_folders: bool| -> Vec<u64> {
        let root = ord028_safe_tempdir("sb-qa032-indep-");
        for (stem, mib) in [
            ("Compass-3B", 512_u64),
            ("Compass-7B", 3200_u64),
            ("Compass-32B", 14500_u64),
        ] {
            let dir = if separate_folders {
                root.path().join(stem)
            } else {
                root.path().to_path_buf()
            };
            fs::create_dir_all(&dir).expect("mkdir model dir");
            write_ord028_synthetic_g8d(&dir.join(format!("{stem}.g8d")), mib * 1024 * 1024);
        }
        let guards = AgentPathGuards::new(vec![root.path().to_path_buf()], vec![], None);
        let mut sizes: Vec<u64> = scan_inventory(&guards, None, None)
            .models
            .into_iter()
            .map(|item| item.estimated_vram_mib)
            .collect();
        sizes.sort_unstable();
        sizes
    };

    assert_eq!(
        independent_inventory(false),
        vec![512, 3200, 14500],
        "Unrelated models in the same library were treated as one sharded pack"
    );
    assert_eq!(independent_inventory(true), vec![512, 3200, 14500]);

    // 3. Controls: multi-shard `.g8d` pack and single `.g8d` + `tokenizer.json` pack deduplicate cleanly.
    let pack_root = ord028_safe_tempdir("sb-qa032-packs-");
    let sharded_dir = pack_root.path().join("Compass-Sharded");
    fs::create_dir_all(&sharded_dir).expect("mkdir sharded_dir");
    write_ord028_synthetic_g8d(
        &sharded_dir.join("compass-00001-of-00002.g8d"),
        2048 * 1024 * 1024,
    );
    write_ord028_synthetic_g8d(
        &sharded_dir.join("compass-00002-of-00002.g8d"),
        2048 * 1024 * 1024,
    );

    let tok_pack_dir = pack_root.path().join("Compass-Pack");
    fs::create_dir_all(&tok_pack_dir).expect("mkdir tok_pack_dir");
    write_ord028_synthetic_g8d(&tok_pack_dir.join("model.g8d"), 1024 * 1024 * 1024);
    fs::write(tok_pack_dir.join("tokenizer.json"), b"{}").expect("write tokenizer.json");

    let pack_guards = AgentPathGuards::new(vec![pack_root.path().to_path_buf()], vec![], None);
    let mut pack_sizes: Vec<u64> = scan_inventory(&pack_guards, None, None)
        .models
        .into_iter()
        .map(|item| item.estimated_vram_mib)
        .collect();
    pack_sizes.sort_unstable();
    assert_eq!(
        pack_sizes,
        vec![1024, 4096],
        "Genuine tokenizer pack and multi-shard pack must each collapse into 1 deduplicated entry"
    );
}

/// ORD-033 Permanent Regression Test:
/// 1. Pause Model A -> register fresh Model B without Resume -> `is_paused == false` immediately
///    AND persists across reload from disk while `paused_profile_name == Some(...)` remains restorable.
/// 2. `Shared/Models` and `Local/Models` accepted by `AgentPathGuards::add_model_dir`.
/// 3. `POST /v1/chat/completions` with `X-Switchboard-Internal: builtin-chat` increments
///    `builtin_chat_requests` (`total_external_requests == 0`), whereas external
///    `POST /v1/chat/completions` (`protocol = "openai"`) and external `POST /v1/messages`
///    (`protocol = "anthropic"`) record distinct `GET /api/client-activity` events.
#[tokio::test]
async fn qa_ord033_pause_fresh_load_shared_models_and_client_activity() {
    use axum::routing::post;
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_agent::security::AgentPathGuards;
    use switchboard_core::agent_api::{WorkerInfo, WorkerState};
    use switchboard_core::provider::{ProviderCapabilities, ProviderKind};
    use switchboard_core::routing::SlotAlias;
    use switchboard_gateway::presets::ProfilesStateResponse;
    use switchboard_gateway::state::{ClientActivityResponse, GatewayState};
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let make_healthy_worker = |worker_id: &str, model_name: &str, port: u16| -> WorkerInfo {
        let max_seq_len = 4096;
        WorkerInfo {
            worker_id: worker_id.to_string(),
            provider: ProviderKind::InvramNative,
            model_name: model_name.to_string(),
            model_path: format!("/models/{model_name}.g8d"),
            slot: Some(SlotAlias::Default),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port,
            pid: Some(4242),
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len,
            mtp_enabled: true,
            thinking_enabled: true,
            capabilities: ProviderCapabilities {
                supports_vision: false,
                supports_tools: true,
                supports_engram: true,
                supports_mtp: true,
                max_seq_len,
            },
            vram_weights_mib: 4096.0,
            vram_kv_mib: 256.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight: 0,
            tok_per_sec: Some(110.0),
            ttft_ms: Some(30.0),
            started_at_ms: 1,
            last_error: None,
        }
    };

    // 1. `Shared/Models` and `Local/Models` accepted by `AgentPathGuards::add_model_dir`.
    let folder_root = ord028_safe_tempdir("sb-qa033-dirs-");
    let local_models = folder_root.path().join("Local/Models");
    let shared_models = folder_root.path().join("Shared/Models");
    for dir in [&local_models, &shared_models] {
        fs::create_dir_all(dir).expect("mkdir Shared/Local Models");
    }
    let guards = AgentPathGuards::new(Vec::new(), Vec::new(), None);
    guards
        .add_model_dir(&local_models)
        .expect("Local/Models must be accepted by default");
    guards
        .add_model_dir(&shared_models)
        .expect("Shared/Models must be accepted by default");

    // 2. Pause Model A -> register fresh Model B without Resume -> `is_paused == false`
    //    (persisting across disk reload!) while `paused_profile_name == Some(...)` stays restorable.
    let persist_dir = ord028_safe_tempdir("sb-qa033-persist-");
    let profiles_path = persist_dir.path().join("profiles_state.json");
    let gw_cfg = GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 2,
        ui_html: EMBEDDED_UI_HTML,
    };

    let mock_worker = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let model = body["model"].as_str().unwrap_or("Model-B").to_string();
            Json(json!({
                "id": "chatcmpl-ord033",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "ord033-live-ok" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12 }
            }))
        }),
    );
    let (worker_port, _h_worker) = spawn_axum(mock_worker).await;

    let state = GatewayState::new_with_profiles_path(gw_cfg.clone(), Some(profiles_path.clone()));
    let worker_a = make_healthy_worker("worker-a", "Model-A", worker_port);
    state.register_worker("local", &worker_a, true);
    let (_, _, _, unloaded_ids) =
        state.prepare_pause_snapshot(Some("Prior setup".to_string()), None);
    assert_eq!(unloaded_ids, vec![worker_a.worker_id.clone()]);
    state.remove_worker(&worker_a.worker_id);
    state.finalize_pause_state();
    assert!(state.has_no_workers());
    assert!(state.profiles_state().is_paused);
    assert_eq!(
        state.profiles_state().paused_profile_name.as_deref(),
        Some("Prior setup")
    );
    assert!(state.paused_session_snapshot().is_some());

    // Fresh load of Model B WITHOUT Resume clears `is_paused` immediately while retaining saved session.
    let worker_b = make_healthy_worker("worker-b", "Model-B", worker_port);
    state.register_worker("local", &worker_b, true);
    assert!(!state.has_no_workers());
    assert!(
        !state.profiles_state().is_paused,
        "fresh worker registration after pause must clear global is_paused"
    );
    assert_eq!(
        state.profiles_state().paused_profile_name.as_deref(),
        Some("Prior setup"),
        "saved paused_profile_name must remain restorable after fresh load"
    );
    assert!(state.paused_session_snapshot().is_some());

    // Reload a brand-new GatewayState from `profiles_path` on disk -> `is_paused == false` persisted!
    let reloaded = GatewayState::new_with_profiles_path(gw_cfg, Some(profiles_path));
    assert!(
        !reloaded.profiles_state().is_paused,
        "cleared is_paused=false must persist across disk reload"
    );
    assert_eq!(
        reloaded.profiles_state().paused_profile_name.as_deref(),
        Some("Prior setup"),
        "paused_profile_name must survive disk reload for explicit Restore"
    );
    assert!(reloaded.paused_session_snapshot().is_some());
    reloaded.register_worker("local", &worker_b, true);

    // 3. Built-in Chat (`X-Switchboard-Internal: builtin-chat`) vs external OpenAI & Anthropic activity.
    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(reloaded)).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    let prof_http: ProfilesStateResponse = client
        .get(format!("{gw_url}/api/profiles"))
        .send()
        .await
        .expect("GET /api/profiles")
        .json()
        .await
        .expect("parse ProfilesStateResponse");
    assert!(!prof_http.is_paused);
    assert_eq!(prof_http.paused_profile_name.as_deref(), Some("Prior setup"));

    // 3a. Built-in Chat request -> increments `builtin_chat_requests`, `total_external_requests == 0`.
    let builtin_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Switchboard-Internal", "builtin-chat")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Hello from built-in playground"}]
        }))
        .send()
        .await
        .expect("builtin POST /v1/chat/completions");
    assert_eq!(builtin_resp.status(), StatusCode::OK);

    let act_after_builtin: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity after builtin")
        .json()
        .await
        .expect("parse ClientActivityResponse");
    assert_eq!(act_after_builtin.builtin_chat_requests, 1);
    assert_eq!(act_after_builtin.total_external_requests, 0);
    assert_eq!(act_after_builtin.latest_seq, 0);
    assert!(act_after_builtin.events.is_empty());

    // 3b. External OpenAI `POST /v1/chat/completions` -> records `protocol = "openai"`.
    let ext_oai_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header(header::USER_AGENT, "OpenWebUI/0.5")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Hello from external OpenAI app"}]
        }))
        .send()
        .await
        .expect("external POST /v1/chat/completions");
    assert_eq!(ext_oai_resp.status(), StatusCode::OK);

    let act_after_oai: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity after openai")
        .json()
        .await
        .expect("parse ClientActivityResponse");
    assert_eq!(act_after_oai.builtin_chat_requests, 1);
    assert_eq!(act_after_oai.total_external_requests, 1);
    assert_eq!(act_after_oai.latest_seq, 1);
    assert_eq!(act_after_oai.events.len(), 1);
    assert_eq!(act_after_oai.events[0].protocol, "openai");
    assert_eq!(act_after_oai.events[0].endpoint, "/v1/chat/completions");

    // 3c. External Anthropic `POST /v1/messages` -> records distinct `protocol = "anthropic"` event.
    let ext_anth_resp = client
        .post(format!("{gw_url}/v1/messages"))
        .header(header::USER_AGENT, "claude-cli/1.0")
        .json(&json!({
            "model": "switchboard",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello from external Anthropic app"}]
        }))
        .send()
        .await
        .expect("external POST /v1/messages");
    assert_eq!(ext_anth_resp.status(), StatusCode::OK);

    let act_after_anth: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity after anthropic")
        .json()
        .await
        .expect("parse ClientActivityResponse");
    assert_eq!(act_after_anth.builtin_chat_requests, 1);
    assert_eq!(act_after_anth.total_external_requests, 2);
    assert_eq!(act_after_anth.latest_seq, 2);
    assert_eq!(act_after_anth.events.len(), 2);
    assert_eq!(act_after_anth.events[0].protocol, "openai");
    assert_eq!(act_after_anth.events[1].protocol, "anthropic");
    assert_eq!(act_after_anth.events[1].endpoint, "/v1/messages");
    assert_eq!(
        act_after_anth.events[1].client_hint.as_deref(),
        Some("claude-code")
    );
    assert!(act_after_anth.events[1].seq > act_after_anth.events[0].seq);
}

/// ORD-034 Permanent Regression Test:
/// 1. With `0` workers registered, verifies all 4 negative cases from `switchboard_connection_review.sh`:
///    - `POST /v1/chat/completions` (`X-Title: Open WebUI`) -> `404`, `http_status == 404`,
///      `is_chat_completion == true`, `no_worker_available == true`, `client_hint == Some("open-webui")`.
///    - `GET /v1/models` (`User-Agent: Local QA`) -> `200`, `http_status == 200`,
///      `is_chat_completion == false`, `client_hint == None`.
///    - `POST /v1/embeddings` -> `404`, `http_status == 404`,
///      `is_chat_completion == false`, `no_worker_available == true`.
///    - `POST /v1/messages/count_tokens` -> `200`, `http_status == 200`, `protocol == "anthropic"`,
///      `is_chat_completion == false`, `client_hint == None`.
/// 2. Registers a mock healthy worker and verifies:
///    - Anonymous `POST /v1/chat/completions` (`Authorization: Bearer switchboard`, `User-Agent: Local QA`)
///      -> `200`, `is_chat_completion == true`, `client_hint == None`.
///    - `POST /v1/chat/completions` (`X-Title: Open WebUI`) -> `200`, `is_chat_completion == true`,
///      `no_worker_available == false`, `client_hint == Some("open-webui")`.
///    - `POST /v1/chat/completions` (`Authorization: Bearer switchboard-cursor`) -> `200`,
///      `client_hint == Some("cursor")`.
///    - `POST /v1/messages` (`x-api-key: switchboard-claude`) -> `200`, `protocol == "anthropic"`,
///      `is_chat_completion == true`, `client_hint == Some("claude-code")`.
///    - Built-in Chat (`X-Switchboard-Internal: builtin-chat`) increments `builtin_chat_requests` ONLY
///      (`0` external events added).
///    - Zero raw API key strings (`switchboard-cursor`, `switchboard-claude`) appear anywhere in
///      serialized `GET /api/client-activity` JSON.
#[tokio::test]
async fn qa_ord034_attributable_app_verification_and_outcome_gates() {
    use std::sync::{Arc, Mutex};

    use axum::routing::post;
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_core::agent_api::{HostTelemetry, WorkerInfo, WorkerState};
    use switchboard_core::provider::{ProviderCapabilities, ProviderKind};
    use switchboard_core::routing::SlotAlias;
    use switchboard_gateway::state::{ClientActivityResponse, GatewayState};
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let agent_workers: Arc<Mutex<Vec<WorkerInfo>>> = Arc::new(Mutex::new(Vec::new()));
    let agent_workers_status = Arc::clone(&agent_workers);
    let mock_agent = Router::new().route(
        "/agent/status",
        get(move || {
            let workers = agent_workers_status.lock().expect("lock").clone();
            async move {
                Json(AgentStatusResponse {
                    node_id: "local".to_string(),
                    version: "0.1.0".to_string(),
                    host: HostTelemetry {
                        os: "linux".to_string(),
                        arch: "x86_64".to_string(),
                        hostname: "ord034-qa-rig".to_string(),
                        cpu_cores: 8,
                        ram_total_mib: 32_768,
                        ram_free_mib: 24_000,
                    },
                    gpus: Vec::new(),
                    workers,
                    uptime_secs: 1,
                })
            }
        }),
    );
    let (mock_agent_port, _h_mock_agent) = spawn_axum(mock_agent).await;

    let persist_dir = ord028_safe_tempdir("sb-qa034-persist-");
    let profiles_path = persist_dir.path().join("profiles_state.json");
    let gw_cfg = GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: format!("http://127.0.0.1:{mock_agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 1,
        ui_html: EMBEDDED_UI_HTML,
    };

    let state = GatewayState::new_with_profiles_path(gw_cfg, Some(profiles_path));
    assert!(state.has_no_workers());

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state.clone())).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    let empty_prompt = json!({
        "model": "switchboard",
        "messages": [{"role": "user", "content": "Empty worker test"}]
    });

    // =========================================================================
    // Part A: 0 workers registered -> all 4 negative cases from switchboard_connection_review.sh
    // =========================================================================
    // 1. POST /v1/chat/completions (X-Title: Open WebUI) -> 404
    let r_neg1 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Title", "Open WebUI")
        .json(&empty_prompt)
        .send()
        .await
        .expect("neg1 POST /v1/chat/completions");
    assert_eq!(r_neg1.status(), StatusCode::NOT_FOUND);

    // 2. GET /v1/models (User-Agent: Local QA) -> 200
    let r_neg2 = client
        .get(format!("{gw_url}/v1/models"))
        .header(header::USER_AGENT, "Local QA")
        .send()
        .await
        .expect("neg2 GET /v1/models");
    assert_eq!(r_neg2.status(), StatusCode::OK);

    // 3. POST /v1/embeddings -> 404
    let r_neg3 = client
        .post(format!("{gw_url}/v1/embeddings"))
        .json(&json!({
            "model": "switchboard",
            "input": "local check"
        }))
        .send()
        .await
        .expect("neg3 POST /v1/embeddings");
    assert_eq!(r_neg3.status(), StatusCode::NOT_FOUND);

    // 4. POST /v1/messages/count_tokens -> 200
    let r_neg4 = client
        .post(format!("{gw_url}/v1/messages/count_tokens"))
        .json(&empty_prompt)
        .send()
        .await
        .expect("neg4 POST /v1/messages/count_tokens");
    assert_eq!(r_neg4.status(), StatusCode::OK);

    let act_neg: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity after 4 negative cases")
        .json()
        .await
        .expect("parse ClientActivityResponse after 4 negative cases");
    assert_eq!(act_neg.builtin_chat_requests, 0);
    assert_eq!(act_neg.total_external_requests, 4);
    assert_eq!(act_neg.latest_seq, 4);
    assert_eq!(act_neg.events.len(), 4);

    let ev0 = &act_neg.events[0];
    assert_eq!(ev0.endpoint, "/v1/chat/completions");
    assert_eq!(ev0.protocol, "openai");
    assert_eq!(ev0.http_status, 404);
    assert!(ev0.is_chat_completion);
    assert!(ev0.no_worker_available);
    assert_eq!(ev0.client_hint.as_deref(), Some("open-webui"));

    let ev1 = &act_neg.events[1];
    assert_eq!(ev1.endpoint, "/v1/models");
    assert_eq!(ev1.protocol, "openai");
    assert_eq!(ev1.http_status, 200);
    assert!(!ev1.is_chat_completion);
    assert_eq!(ev1.client_hint, None);

    let ev2 = &act_neg.events[2];
    assert_eq!(ev2.endpoint, "/v1/embeddings");
    assert_eq!(ev2.protocol, "openai");
    assert_eq!(ev2.http_status, 404);
    assert!(!ev2.is_chat_completion);
    assert!(ev2.no_worker_available);
    assert_eq!(ev2.client_hint, None);

    let ev3 = &act_neg.events[3];
    assert_eq!(ev3.endpoint, "/v1/messages/count_tokens");
    assert_eq!(ev3.protocol, "anthropic");
    assert_eq!(ev3.http_status, 200);
    assert!(!ev3.is_chat_completion);
    assert_eq!(ev3.client_hint, None);

    // =========================================================================
    // Part B: Register mock healthy worker -> verify positive & anonymous attribution gates
    // =========================================================================
    let mock_worker = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let model = body["model"].as_str().unwrap_or("Model-QA").to_string();
            Json(json!({
                "id": "chatcmpl-ord034",
                "object": "chat.completion",
                "created": 1_700_000_034,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "ord034-live-ok" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12 }
            }))
        }),
    );
    let (worker_port, _h_worker) = spawn_axum(mock_worker).await;

    let max_seq_len = 4096;
    let healthy_worker = WorkerInfo {
        worker_id: "worker-ord034".to_string(),
        provider: ProviderKind::InvramNative,
        model_name: "Model-ORD034".to_string(),
        model_path: "/models/Model-ORD034.g8d".to_string(),
        slot: Some(SlotAlias::Default),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port: worker_port,
        pid: Some(4242),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len,
        mtp_enabled: true,
        thinking_enabled: true,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len,
        },
        vram_weights_mib: 4096.0,
        vram_kv_mib: 256.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(110.0),
        ttft_ms: Some(30.0),
        started_at_ms: 1,
        last_error: None,
    };
    agent_workers
        .lock()
        .expect("lock")
        .push(healthy_worker.clone());
    state.register_worker("local", &healthy_worker, true);
    assert!(!state.has_no_workers());

    // 1. Anonymous POST /v1/chat/completions (Authorization: Bearer switchboard, User-Agent: Local QA) -> 200, client_hint == None
    let r_pos1 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer switchboard")
        .header(header::USER_AGENT, "Local QA")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Anonymous completion"}]
        }))
        .send()
        .await
        .expect("pos1 anonymous POST /v1/chat/completions");
    assert_eq!(r_pos1.status(), StatusCode::OK);

    // 2. POST /v1/chat/completions (X-Title: Open WebUI) -> 200, client_hint == Some("open-webui")
    let r_pos2 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Title", "Open WebUI")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Open WebUI completion"}]
        }))
        .send()
        .await
        .expect("pos2 Open WebUI POST /v1/chat/completions");
    assert_eq!(r_pos2.status(), StatusCode::OK);

    // 3. POST /v1/chat/completions (Authorization: Bearer switchboard-cursor) -> 200, client_hint == Some("cursor")
    let r_pos3 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer switchboard-cursor")
        .header(header::USER_AGENT, "GenericHttpClient/1.0")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Cursor completion"}]
        }))
        .send()
        .await
        .expect("pos3 Cursor POST /v1/chat/completions");
    assert_eq!(r_pos3.status(), StatusCode::OK);

    // 4. POST /v1/messages (x-api-key: switchboard-claude) -> 200, protocol == "anthropic", client_hint == Some("claude-code")
    let r_pos4 = client
        .post(format!("{gw_url}/v1/messages"))
        .header("x-api-key", "switchboard-claude")
        .header(header::USER_AGENT, "GenericHttpClient/1.0")
        .json(&json!({
            "model": "switchboard",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Claude Code completion"}]
        }))
        .send()
        .await
        .expect("pos4 Claude Code POST /v1/messages");
    assert_eq!(r_pos4.status(), StatusCode::OK);

    // 5. Built-in Chat (X-Switchboard-Internal: builtin-chat) increments builtin_chat_requests ONLY (0 external events added)
    let r_builtin = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Switchboard-Internal", "builtin-chat")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Built-in playground check"}]
        }))
        .send()
        .await
        .expect("builtin POST /v1/chat/completions");
    assert_eq!(r_builtin.status(), StatusCode::OK);

    // 6. Inspect raw serialized GET /api/client-activity JSON + typed response
    let act_raw_text = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity final")
        .text()
        .await
        .expect("read /api/client-activity body");

    let act_lower = act_raw_text.to_ascii_lowercase();
    assert!(
        !act_lower.contains("switchboard-cursor"),
        "raw API key `switchboard-cursor` leaked in /api/client-activity: {act_raw_text}"
    );
    assert!(
        !act_lower.contains("switchboard-claude"),
        "raw API key `switchboard-claude` leaked in /api/client-activity: {act_raw_text}"
    );

    let act_final: ClientActivityResponse =
        serde_json::from_str(&act_raw_text).expect("parse final ClientActivityResponse");
    assert_eq!(act_final.builtin_chat_requests, 1);
    assert_eq!(act_final.total_external_requests, 8);
    assert_eq!(act_final.latest_seq, 8);
    assert_eq!(act_final.events.len(), 8);

    let ev4 = &act_final.events[4];
    assert_eq!(ev4.endpoint, "/v1/chat/completions");
    assert_eq!(ev4.protocol, "openai");
    assert_eq!(ev4.http_status, 200);
    assert!(ev4.is_chat_completion);
    assert!(!ev4.no_worker_available);
    assert_eq!(ev4.client_hint, None);

    let ev5 = &act_final.events[5];
    assert_eq!(ev5.endpoint, "/v1/chat/completions");
    assert_eq!(ev5.protocol, "openai");
    assert_eq!(ev5.http_status, 200);
    assert!(ev5.is_chat_completion);
    assert!(!ev5.no_worker_available);
    assert_eq!(ev5.client_hint.as_deref(), Some("open-webui"));

    let ev6 = &act_final.events[6];
    assert_eq!(ev6.endpoint, "/v1/chat/completions");
    assert_eq!(ev6.protocol, "openai");
    assert_eq!(ev6.http_status, 200);
    assert!(ev6.is_chat_completion);
    assert!(!ev6.no_worker_available);
    assert_eq!(ev6.client_hint.as_deref(), Some("cursor"));

    let ev7 = &act_final.events[7];
    assert_eq!(ev7.endpoint, "/v1/messages");
    assert_eq!(ev7.protocol, "anthropic");
    assert_eq!(ev7.http_status, 200);
    assert!(ev7.is_chat_completion);
    assert!(!ev7.no_worker_available);
    assert_eq!(ev7.client_hint.as_deref(), Some("claude-code"));
}

/// ORD-035 Permanent Regression Test:
/// 1. Pre-Deploy Runner Model-Format Compatibility Gate on a simulated `8,188 MiB` RTX 4060
///    (`897 MiB` used, `6,903 MiB` free):
///    a. Legacy `G8D\0` pack (`[b'G', b'8', b'D', 0, 1, 0, 0, 0]` + JSON header, `8,831 MiB` weights,
///       exact `Qwen4-35B-8GB-v1.2.g8d` repro!) -> `GET /agent/inventory` sets `supports_engram == false`
///       (while sibling valid `G8D1` pack keeps `supports_engram == true`); `POST /agent/preflight`
///       returns `PreflightLevel::Red` with `"Incompatible legacy pre-v0.3.0"` (NOT `Amber` elastic spill!);
///       `POST /agent/deploy` returns `HTTP 422` (`PreflightRed`) BEFORE spawning `invram-run` (NOT `502`!).
///    b. `G8D1` with unsupported `"__codebook__/vq1_legacy_test"` key -> `Red` & `422`.
///    c. Truncated `G8D1`, Git LFS pointer `.g8d` (`version https://git-lfs.github.com/spec/v1`),
///       misnamed `GGUF` `.g8d`, and `.safetensors`-only dir -> `Red` & `422`.
///    d. Valid `G8D1` (`4,200 MiB` with `"__codebook__/vq1_g4d_256"`) -> `Green`!
/// 2. Callout 1 Latest-Matching-Chat & Stopped-Model `Connect My Apps` attribution sequence + UI contracts.
#[tokio::test]
async fn qa_ord035_runner_format_compatibility_and_latest_app_status() {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    use axum::routing::post;
    use invram_switchboard::agent::platform::collect_gpu_telemetry;
    use invram_switchboard::agent::providers::invram_native::{
        DeployError, InvramNativeProvider,
    };
    use invram_switchboard::agent::security::AgentPathGuards;
    use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
    use invram_switchboard::core::agent_api::{
        AgentInventoryResponse, GpuTelemetry, HostTelemetry, WorkerInfo,
    };
    use invram_switchboard::core::constants::MAX_SEQ_LEN_AUTO;
    use invram_switchboard::core::provider::{ModelProvider, ProviderCapabilities};
    use invram_switchboard::EMBEDDED_UI_HTML;
    use switchboard_gateway::state::{ClientActivityResponse, GatewayState};
    use switchboard_gateway::{build_gateway_router_with_state, GatewayServerConfig};

    let _lock = ord028_env_lock().lock().await;
    let _restore = ScopedEnvRestore::capture(&["SWITCHBOARD_INVRAM_MAX_LAYERS"]);
    std::env::remove_var("SWITCHBOARD_INVRAM_MAX_LAYERS");

    // =========================================================================
    // Part 1: Runner Format Compatibility Gate on 8,188 MiB RTX 4060
    //         (897 MiB used, 6,903 MiB free -> 388 MiB driver reservation)
    // =========================================================================
    let models_dir = ord028_safe_tempdir("sb-qa035-models-");
    let bin_dir = ord028_safe_tempdir("sb-qa035-bin-");
    let spawned_marker = bin_dir.path().join("invram_run_was_spawned.marker");

    let bin_name = if cfg!(windows) {
        "invram-run.exe"
    } else {
        "invram-run"
    };
    let spy_invram_bin = bin_dir.path().join(bin_name);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = format!(
            "#!/bin/sh\necho spawned > \"{}\"\nexit 1\n",
            spawned_marker.display()
        );
        fs::write(&spy_invram_bin, script).expect("write spy invram-run");
        fs::set_permissions(&spy_invram_bin, fs::Permissions::from_mode(0o755))
            .expect("chmod spy invram-run");
    }
    #[cfg(not(unix))]
    {
        fs::write(&spy_invram_bin, b"mock-invram-run-spy").expect("write spy invram-run");
    }

    let write_g8d1_pack = |path: &Path, hdr_json: &str| {
        let hdr_bytes = hdr_json.as_bytes();
        let mut buf = Vec::with_capacity(16 + hdr_bytes.len());
        buf.extend_from_slice(b"G8D1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr_bytes);
        fs::write(path, buf).expect("write synthetic G8D1 pack");
    };

    // (a) Legacy `G8D\0` pack (`[b'G', b'8', b'D', 0, 1, 0, 0, 0]` + JSON header, `8,831 MiB` weights,
    //     exact `Qwen4-35B-8GB-v1.2.g8d` repro!).
    let legacy_g8d0 = models_dir.path().join("Qwen4-35B-8GB-v1.2.g8d");
    {
        let legacy_hdr = br#"{"format_version":0,"tensors":{"blk.0.weight":{"nbytes":9259999232}}}"#;
        let mut f = fs::File::create(&legacy_g8d0).expect("create Qwen4-35B-8GB-v1.2.g8d");
        f.write_all(&[b'G', b'8', b'D', 0, 1, 0, 0, 0])
            .expect("write G8D\\0 magic + version");
        f.write_all(&(legacy_hdr.len() as u64).to_le_bytes())
            .expect("write legacy header len");
        f.write_all(legacy_hdr).expect("write legacy json header");
        f.set_len(8_831 * 1024 * 1024)
            .expect("set sparse 8,831 MiB length");
    }

    // (b) `G8D1` with unsupported `"__codebook__/vq1_legacy_test"` key.
    let legacy_codebook_g8d1 = models_dir.path().join("unsupported-codebook.g8d");
    write_g8d1_pack(
        &legacy_codebook_g8d1,
        r#"{"format_version":1,"tensors":{"__codebook__/vq1_legacy_test":{"nbytes":4096},"blk.0.weight":{"nbytes":1073741824}}}"#,
    );

    // (c) Truncated `G8D1`, Git LFS pointer `.g8d`, misnamed `GGUF` `.g8d`, and `.safetensors`-only dir.
    let truncated_g8d1 = models_dir.path().join("truncated-pack.g8d");
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"G8D1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&512u64.to_le_bytes());
        buf.extend_from_slice(b"{\"format_version\":1,\"tensors\":{");
        fs::write(&truncated_g8d1, buf).expect("write truncated G8D1");
    }

    let lfs_pointer_g8d = models_dir.path().join("lfs-pointer-pack.g8d");
    fs::write(
        &lfs_pointer_g8d,
        b"version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nsize 9259999232\n",
    )
    .expect("write git lfs pointer .g8d");

    let misnamed_gguf_g8d = models_dir.path().join("misnamed-gguf.g8d");
    fs::write(&misnamed_gguf_g8d, b"GGUF\x03\x00\x00\x00synthetic_gguf_header")
        .expect("write misnamed GGUF .g8d");

    let safetensors_only_dir = models_dir.path().join("safetensors-only-pack");
    fs::create_dir_all(&safetensors_only_dir).expect("mkdir safetensors-only-pack");
    fs::write(
        safetensors_only_dir.join("config.json"),
        r#"{"model_type":"qwen2"}"#,
    )
    .expect("write config.json");
    fs::write(
        safetensors_only_dir.join("model.safetensors"),
        vec![0u8; 4096],
    )
    .expect("write model.safetensors");

    // (d) Valid `G8D1` (`4,200 MiB` with `"__codebook__/vq1_g4d_256"`).
    let valid_g8d1 = models_dir.path().join("Qwen-Compatible-8GB-v0.3.g8d");
    let valid_payload_bytes: u64 = 4_200 * 1024 * 1024 - 2048;
    write_g8d1_pack(
        &valid_g8d1,
        &format!(
            r#"{{"format_version":1,"tensors":{{"__codebook__/vq1_g4d_256":{{"nbytes":2048}},"blk.0.weight":{{"nbytes":{valid_payload_bytes}}}}}}}"#
        ),
    );

    let simulated_rtx4060 = GpuTelemetry {
        index: 0,
        name: "NVIDIA GeForce RTX 4060".to_string(),
        total_vram_mib: 8_188,
        used_vram_mib: 897,
        free_vram_mib: 6_903,
        temperature_c: Some(42),
        power_watts: Some(19.0),
        util_pct: Some(2),
        is_unified_memory: false,
    };

    let guards = AgentPathGuards::new(
        vec![models_dir.path().to_path_buf()],
        Vec::new(),
        Some(&spy_invram_bin),
    );
    let provider = InvramNativeProvider::with_gpu_telemetry(
        guards,
        Some(spy_invram_bin.clone()),
        Arc::new(move || vec![simulated_rtx4060.clone()]),
    )
    .expect("construct InvramNativeProvider on simulated 8,188 MiB RTX 4060");

    // Check `discover_models` AND real HTTP `GET /agent/inventory`:
    let discovered = provider
        .discover_models()
        .await
        .expect("provider discover_models");
    let disc_legacy = discovered
        .iter()
        .find(|m| m.name == "Qwen4-35B-8GB-v1.2")
        .expect("Qwen4-35B-8GB-v1.2 discovered");
    assert!(
        !disc_legacy.supports_engram,
        "legacy G8D\\0 pack must have supports_engram == false"
    );
    let disc_valid = discovered
        .iter()
        .find(|m| m.name == "Qwen-Compatible-8GB-v0.3")
        .expect("Qwen-Compatible-8GB-v0.3 discovered");
    assert!(
        disc_valid.supports_engram,
        "valid G8D1 pack must retain supports_engram == true"
    );

    let agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![models_dir.path().to_path_buf()],
        engram_dirs: Vec::new(),
        invram_bin: Some(spy_invram_bin.clone()),
    })
    .expect("build agent router for ORD-035");
    let (agent_port, _h_agent) = spawn_axum(agent_router).await;
    let agent_url = format!("http://127.0.0.1:{agent_port}");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    let inv_http: AgentInventoryResponse = client
        .get(format!("{agent_url}/agent/inventory"))
        .send()
        .await
        .expect("GET /agent/inventory")
        .json()
        .await
        .expect("parse AgentInventoryResponse");
    let inv_legacy = inv_http
        .models
        .iter()
        .find(|m| m.name == "Qwen4-35B-8GB-v1.2")
        .expect("Qwen4-35B-8GB-v1.2 in /agent/inventory");
    assert_eq!(inv_legacy.provider, ProviderKind::InvramNative);
    assert_eq!(inv_legacy.estimated_vram_mib, 8_831);
    assert!(
        !inv_legacy.supports_engram,
        "GET /agent/inventory must set supports_engram == false on legacy G8D\\0 pack"
    );
    let inv_valid = inv_http
        .models
        .iter()
        .find(|m| m.name == "Qwen-Compatible-8GB-v0.3")
        .expect("Qwen-Compatible-8GB-v0.3 in /agent/inventory");
    assert_eq!(inv_valid.provider, ProviderKind::InvramNative);
    assert_eq!(inv_valid.estimated_vram_mib, 4_200);
    assert!(
        inv_valid.supports_engram,
        "GET /agent/inventory must keep supports_engram == true on sibling valid G8D1 pack"
    );

    let make_deploy_req = |model_path: &Path| DeployRequest {
        provider: ProviderKind::InvramNative,
        model_path: model_path.display().to_string(),
        model_name: "ord035-compat-check".to_string(),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        slot: Some(SlotAlias::Default),
        engram: EngramSelection::None,
        max_seq_len: MAX_SEQ_LEN_AUTO,
        mtp: true,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: false,
        cubin_dir: None,
        allow_multi_model: true,
    };

    // Deterministic simulated 8,188 MiB RTX 4060 (`897 MiB` used, `6,903 MiB` free) checks:
    // (a) Legacy `G8D\0` 8,831 MiB -> Red ("Incompatible legacy pre-v0.3.0", NOT Amber spill!) & PreflightRed!
    let pf_a = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: legacy_g8d0.display().to_string(),
            max_seq_len: MAX_SEQ_LEN_AUTO,
            engram: EngramSelection::None,
        })
        .expect("preflight legacy G8D\\0 on simulated RTX 4060");
    assert_eq!(pf_a.gpu_total_mib, 8_188);
    assert_eq!(pf_a.currently_used_mib, 8_188 - 6_903);
    assert_eq!(pf_a.estimated_weights_mib, 8_831);
    assert_eq!(
        pf_a.level,
        PreflightLevel::Red,
        "legacy G8D\\0 8,831 MiB on 8,188 MiB RTX 4060 must be Red (NOT Amber elastic spill!): {pf_a:?}"
    );
    assert!(
        pf_a.message.contains("Incompatible legacy pre-v0.3.0"),
        "expected `Incompatible legacy pre-v0.3.0`, got: {}",
        pf_a.message
    );
    match provider.prepare_deploy(make_deploy_req(&legacy_g8d0)) {
        Err(DeployError::PreflightRed(red)) => {
            assert_eq!(red.level, PreflightLevel::Red);
            assert!(red.message.contains("Incompatible legacy pre-v0.3.0"));
        }
        other => panic!("expected DeployError::PreflightRed for legacy G8D\\0, got {other:?}"),
    }

    // (b) `G8D1` with `"__codebook__/vq1_legacy_test"` & (c) Truncated `G8D1`, LFS pointer,
    //     misnamed `GGUF` `.g8d`, and `.safetensors`-only dir -> all Red & PreflightRed!
    let incompatible_cases: [(&Path, &str, bool); 6] = [
        (&legacy_g8d0, "Incompatible legacy pre-v0.3.0", true),
        (&legacy_codebook_g8d1, "Incompatible legacy pre-v0.3.0", true),
        (&truncated_g8d1, "Corrupt or truncated G8D1 header", true),
        (&lfs_pointer_g8d, "Incomplete download:", true),
        (&misnamed_gguf_g8d, "Incompatible format:", true),
        (
            &safetensors_only_dir,
            "Incompatible pre-v0.3.0 Safetensors directory",
            false,
        ),
    ];

    for (bad_path, expected_msg_substr, _is_g8d_ext) in incompatible_cases {
        let pf = provider
            .preflight(&VramPreflightRequest {
                gpu_index: 0,
                gpu_indices: Vec::new(),
                model_path: bad_path.display().to_string(),
                max_seq_len: MAX_SEQ_LEN_AUTO,
                engram: EngramSelection::None,
            })
            .expect("simulated RTX 4060 preflight");
        assert_eq!(
            pf.level,
            PreflightLevel::Red,
            "expected Red preflight for {}: {pf:?}",
            bad_path.display()
        );
        assert!(
            pf.message.contains(expected_msg_substr),
            "expected `{expected_msg_substr}` in preflight message for {}, got: {}",
            bad_path.display(),
            pf.message
        );
        match provider.prepare_deploy(make_deploy_req(bad_path)) {
            Err(DeployError::PreflightRed(red)) => {
                assert_eq!(red.level, PreflightLevel::Red);
                assert!(red.message.contains(expected_msg_substr));
            }
            other => panic!(
                "expected DeployError::PreflightRed for {}, got {other:?}",
                bad_path.display()
            ),
        }
    }

    // (d) Valid `G8D1` (`4,200 MiB` with `"__codebook__/vq1_g4d_256"`) -> `Green`!
    let pf_valid = provider
        .preflight(&VramPreflightRequest {
            gpu_index: 0,
            gpu_indices: Vec::new(),
            model_path: valid_g8d1.display().to_string(),
            max_seq_len: MAX_SEQ_LEN_AUTO,
            engram: EngramSelection::None,
        })
        .expect("preflight valid 4,200 MiB G8D1 on simulated RTX 4060");
    assert_eq!(pf_valid.estimated_weights_mib, 4_200);
    assert_eq!(pf_valid.estimated_kv_mib, 32);
    assert_eq!(pf_valid.projected_free_mib, 6_903 - (4_200 + 32));
    assert_eq!(
        pf_valid.level,
        PreflightLevel::Green,
        "valid 4,200 MiB G8D1 with __codebook__/vq1_g4d_256 on 6,903 MiB free RTX 4060 must be Green: {pf_valid:?}"
    );
    let prepared_valid = provider
        .prepare_deploy(make_deploy_req(&valid_g8d1))
        .expect("valid G8D1 must pass prepare_deploy without 422");
    assert_eq!(prepared_valid.preflight.level, PreflightLevel::Green);

    // Live HTTP `/agent/preflight` + `/agent/deploy` (`HTTP 422` BEFORE spawning `invram-run`, NOT `502`!)
    // on GPU-equipped hosts (always active on this Linux RTX 4060 workstation even under CUDA_VISIBLE_DEVICES=-1).
    let live_gpus = collect_gpu_telemetry();
    let is_linux_nvidia_host = cfg!(target_os = "linux")
        && (Path::new("/proc/driver/nvidia/version").exists()
            || Path::new("/dev/nvidiactl").exists());
    if is_linux_nvidia_host {
        assert!(
            !live_gpus.is_empty(),
            "Linux NVIDIA workstation must expose >= 1 GPU via NVML for HTTP /agent/preflight & /agent/deploy 422 checks"
        );
    }
    if !live_gpus.is_empty() {
        for (bad_path, expected_msg_substr, is_g8d_ext) in incompatible_cases {
            if is_g8d_ext {
                let pf_http_resp = client
                    .post(format!("{agent_url}/agent/preflight"))
                    .json(&VramPreflightRequest {
                        gpu_index: 0,
                        gpu_indices: Vec::new(),
                        model_path: bad_path.display().to_string(),
                        max_seq_len: MAX_SEQ_LEN_AUTO,
                        engram: EngramSelection::None,
                    })
                    .send()
                    .await
                    .expect("POST /agent/preflight incompatible pack");
                assert_eq!(pf_http_resp.status(), StatusCode::OK);
                let pf_http: VramPreflightResponse = pf_http_resp
                    .json()
                    .await
                    .expect("parse incompatible VramPreflightResponse");
                assert_eq!(
                    pf_http.level,
                    PreflightLevel::Red,
                    "POST /agent/preflight must return Red for {}: {pf_http:?}",
                    bad_path.display()
                );
                assert!(
                    pf_http.message.contains(expected_msg_substr),
                    "POST /agent/preflight message for {} missing `{expected_msg_substr}`: {}",
                    bad_path.display(),
                    pf_http.message
                );
            }

            let deploy_http_resp = client
                .post(format!("{agent_url}/agent/deploy"))
                .json(&make_deploy_req(bad_path))
                .send()
                .await
                .expect("POST /agent/deploy incompatible pack");
            assert_eq!(
                deploy_http_resp.status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "POST /agent/deploy must return HTTP 422 (NOT 502!) before spawning invram-run for {}",
                bad_path.display()
            );
            let deploy_err_json: Value = deploy_http_resp
                .json()
                .await
                .expect("parse 422 PreflightRed JSON");
            assert_eq!(deploy_err_json["error"]["code"], "preflight_rejected");
            assert_eq!(deploy_err_json["preflight"]["level"], "red");
            assert!(
                deploy_err_json["preflight"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(expected_msg_substr),
                "422 body for {} missing `{expected_msg_substr}`: {deploy_err_json}",
                bad_path.display()
            );
            assert!(
                !spawned_marker.exists(),
                "invram-run MUST NOT be spawned when pre-deploy compatibility gate rejects {}",
                bad_path.display()
            );
        }

        if live_gpus[0].free_vram_mib >= 4_800 {
            let pf_valid_http: VramPreflightResponse = client
                .post(format!("{agent_url}/agent/preflight"))
                .json(&VramPreflightRequest {
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    model_path: valid_g8d1.display().to_string(),
                    max_seq_len: MAX_SEQ_LEN_AUTO,
                    engram: EngramSelection::None,
                })
                .send()
                .await
                .expect("POST /agent/preflight valid G8D1")
                .json()
                .await
                .expect("parse valid VramPreflightResponse");
            assert_eq!(pf_valid_http.level, PreflightLevel::Green);
        }
    }
    assert!(
        !spawned_marker.exists(),
        "spy invram-run binary must have 0 spawn attempts across all ORD-035 preflight/422 checks"
    );

    // =========================================================================
    // Part 2: Callout 1 Latest-Matching-Chat & Stopped-Model Status Lifecycle
    //         + Callout 2 & Incompatible Format Embedded UI Invariants
    // =========================================================================
    assert!(
        EMBEDDED_UI_HTML.contains("previously-verified")
            && EMBEDDED_UI_HTML.contains("App previously verified. Load a model to send a prompt.")
            && EMBEDDED_UI_HTML.contains("Choose Add Folder to find local models.")
            && EMBEDDED_UI_HTML.contains("Legacy v0.2 format")
            && EMBEDDED_UI_HTML.contains("Incompatible Format")
            && EMBEDDED_UI_HTML.contains("Browse Compatible Packs on Hugging Face"),
        "EMBEDDED_UI_HTML missing required ORD-035 copy or status state hooks"
    );

    let agent_workers: Arc<Mutex<Vec<WorkerInfo>>> = Arc::new(Mutex::new(Vec::new()));
    let agent_workers_status = Arc::clone(&agent_workers);
    let mock_agent = Router::new().route(
        "/agent/status",
        get(move || {
            let workers = agent_workers_status.lock().expect("lock").clone();
            async move {
                Json(AgentStatusResponse {
                    node_id: "local".to_string(),
                    version: "0.1.0".to_string(),
                    host: HostTelemetry {
                        os: "linux".to_string(),
                        arch: "x86_64".to_string(),
                        hostname: "ord035-qa-rig".to_string(),
                        cpu_cores: 8,
                        ram_total_mib: 32_768,
                        ram_free_mib: 24_000,
                    },
                    gpus: Vec::new(),
                    workers,
                    uptime_secs: 1,
                })
            }
        }),
    );
    let (mock_agent_port, _h_mock_agent) = spawn_axum(mock_agent).await;

    let mock_worker = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let model = body["model"].as_str().unwrap_or("Model-ORD035").to_string();
            Json(json!({
                "id": "chatcmpl-ord035",
                "object": "chat.completion",
                "created": 1_700_000_035,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "ord035-verified-ok" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12 }
            }))
        }),
    );
    let (worker_port, _h_worker) = spawn_axum(mock_worker).await;

    let persist_dir = ord028_safe_tempdir("sb-qa035-persist-");
    let profiles_path = persist_dir.path().join("profiles_state.json");
    let state = GatewayState::new_with_profiles_path(
        GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            local_agent_url: format!("http://127.0.0.1:{mock_agent_port}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 1,
            ui_html: EMBEDDED_UI_HTML,
        },
        Some(profiles_path),
    );

    let healthy_worker = WorkerInfo {
        worker_id: "worker-ord035".to_string(),
        provider: ProviderKind::Ollama,
        model_name: "Model-ORD035".to_string(),
        model_path: format!("http://127.0.0.1:{worker_port}"),
        slot: Some(SlotAlias::Default),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port: worker_port,
        pid: None,
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 8192,
        mtp_enabled: false,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: false,
            supports_mtp: false,
            max_seq_len: 8192,
        },
        vram_weights_mib: 0.0,
        vram_kv_mib: 0.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(120.0),
        ttft_ms: Some(15.0),
        started_at_ms: 1,
        last_error: None,
    };
    agent_workers
        .lock()
        .expect("lock")
        .push(healthy_worker.clone());
    state.register_worker("local", &healthy_worker, true);

    let (gw_port, _h_gw) = spawn_axum(build_gateway_router_with_state(state.clone())).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    // 1. Open WebUI `POST /v1/chat/completions` (`X-Title: Open WebUI`) -> 200 OK
    let r1 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Title", "Open WebUI")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Verify Open WebUI"}]
        }))
        .send()
        .await
        .expect("Open WebUI 200 chat");
    assert_eq!(r1.status(), StatusCode::OK);

    // 2. Unrelated `GET /v1/models` (`User-Agent: Local QA`) -> 200 and `POST /v1/embeddings` -> 404
    let r2 = client
        .get(format!("{gw_url}/v1/models"))
        .header(header::USER_AGENT, "Local QA")
        .send()
        .await
        .expect("unrelated GET /v1/models");
    assert_eq!(r2.status(), StatusCode::OK);

    let r3 = client
        .post(format!("{gw_url}/v1/embeddings"))
        .json(&json!({ "model": "switchboard", "input": "continue embed check" }))
        .send()
        .await
        .expect("unrelated POST /v1/embeddings");
    assert_eq!(r3.status(), StatusCode::NOT_FOUND);

    // 3. Stop/Pause model -> Open WebUI `POST /v1/chat/completions` -> 404 (`no_worker_available == true`)
    agent_workers.lock().expect("lock").clear();
    let (_, _, _, _) = state.prepare_pause_snapshot(Some("ORD035 Pause".to_string()), None);
    state.remove_worker(&healthy_worker.worker_id);
    state.finalize_pause_state();
    assert!(state.has_no_workers());

    let r4 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Title", "Open WebUI")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Prompt while paused"}]
        }))
        .send()
        .await
        .expect("Open WebUI 404 chat while paused");
    assert_eq!(r4.status(), StatusCode::NOT_FOUND);

    let act_paused: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity while paused")
        .json()
        .await
        .expect("parse paused ClientActivityResponse");
    assert_eq!(act_paused.events.len(), 4);
    let latest_owui_paused = act_paused
        .events
        .iter()
        .filter(|e| e.is_chat_completion && e.client_hint.as_deref() == Some("open-webui"))
        .max_by_key(|e| e.seq)
        .expect("latest Open WebUI chat event while paused");
    assert_eq!(latest_owui_paused.http_status, 404);
    assert!(latest_owui_paused.no_worker_available);

    // 4. Resume worker -> Open WebUI `POST /v1/chat/completions` -> 200 OK supersedes 404!
    agent_workers
        .lock()
        .expect("lock")
        .push(healthy_worker.clone());
    state.register_worker("local", &healthy_worker, true);
    assert!(!state.has_no_workers());

    let r5 = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .header("X-Title", "Open WebUI")
        .json(&json!({
            "model": "switchboard",
            "messages": [{"role": "user", "content": "Prompt after resume"}]
        }))
        .send()
        .await
        .expect("Open WebUI 200 chat after resume");
    assert_eq!(r5.status(), StatusCode::OK);

    let act_resumed: ClientActivityResponse = client
        .get(format!("{gw_url}/api/client-activity"))
        .send()
        .await
        .expect("GET /api/client-activity after resume")
        .json()
        .await
        .expect("parse resumed ClientActivityResponse");
    assert_eq!(act_resumed.events.len(), 5);
    let latest_owui_resumed = act_resumed
        .events
        .iter()
        .filter(|e| e.is_chat_completion && e.client_hint.as_deref() == Some("open-webui"))
        .max_by_key(|e| e.seq)
        .expect("latest Open WebUI chat event after resume");
    assert_eq!(latest_owui_resumed.http_status, 200);
    assert!(!latest_owui_resumed.no_worker_available);
}

/// ORD-036 Permanent Regression Test:
/// 1. Native `invram-run v0.3.6` Mid-Layer `POST /v1/decision` Wire Parity:
///    - Inspects Switchboard's `two_stop` JSON request (`stop1_depth_pct == 33`, `stop2_depth_pct == 50`,
///      `max_depth_pct == 67`, `early_exit_if_confident == true`, `min_calibration_temp == 1.0`) and
///      returns the exact `v0.3.6` superset JSON (`confidence: 0.942`, `stop_reached: 1`, `tap_depth_pct: 33`,
///      `tap_layer: 12`, `coding_engram: true`, `route`, `route_probs`, `complexity`, `span`, `latency_ms`)
///      -> verifies Fast Tier routing and `RouteDecision` metadata.
///    - Verifies Heavy Tier escalation on `confidence: 0.41, escalate: true, stop_reached: 2, tap_depth_pct: 50`,
///      `temperature_cal: 0.25` triggering `temp_floor_clamped == true` (`T_cal>=1.0 floor`), and
///      `tap_depth_pct: 85` clamped to `<= 67`.
/// 2. Single-Port Worker Proxy Allow-List:
///    - `POST /agent/workers/:id/proxy/v1/decision` returns `200 OK` with Bearer auth,
///      `401 Unauthorized` without Bearer auth, and `403 Forbidden` on `GET /v1/decision`.
/// 3. `EngramMode::Auto` (`"auto"`) via `/api/agent/act` (`load_model` & `switch_engram`):
///    - Emits `--engram <path> --engram-mode auto` and preserves `0 MiB` GPU VRAM overhead.
#[tokio::test]
async fn qa_ord036_midlayer_decision_wire_parity_and_engram_mode_auto() {
    use std::sync::{Arc, Mutex};

    use axum::routing::post;
    use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
    use invram_switchboard::core::agent_api::WorkerInfo;
    use invram_switchboard::core::invram_flags::InvramRunConfig;
    use invram_switchboard::core::provider::ProviderCapabilities;
    use invram_switchboard::core::routing::{
        ConfidenceThreshold, RoutingMode, SmartRoutingConfig, SmartRuleId,
    };
    use invram_switchboard::core::ui_api::RoutingStateResponse;
    use invram_switchboard::gateway::state::GatewayState;
    use invram_switchboard::gateway::{build_gateway_router_with_state, GatewayServerConfig};
    use invram_switchboard::EMBEDDED_UI_HTML;

    // =========================================================================
    // Part 1: Mid-Layer `POST /v1/decision` Wire Parity (`v0.3.6` Superset JSON,
    //         Stop-2 Escalation, `T_cal >= 1.0` Floor Clamp, & `<= 67%` Clamp)
    // =========================================================================
    let v036_superset_stop1 = json!({
        "confidence": 0.942,
        "escalate": false,
        "temperature_cal": 1.04,
        "stop_reached": 1,
        "tap_depth_pct": 33,
        "tap_layer": 12,
        "coding_engram": true,
        "route": "CODER_27B",
        "route_probs": [0.942, 0.038, 0.015, 0.005],
        "complexity": {"mu": 0.61, "ci90": [0.49, 0.73]},
        "span": {"start_tok": 4, "end_tok": 7, "text": "cuModuleLoadDataEx"},
        "latency_ms": 5.42
    });

    let captured_decision_reqs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let active_decision_reply: Arc<Mutex<Value>> =
        Arc::new(Mutex::new(v036_superset_stop1.clone()));

    let cap_reqs = Arc::clone(&captured_decision_reqs);
    let reply_ref = Arc::clone(&active_decision_reply);
    let mock_decision_router = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "native-decision-worker", "object": "model"}]
                }))
            }),
        )
        .route(
            "/v1/decision",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_reqs);
                let rep = Arc::clone(&reply_ref);
                async move {
                    cap.lock().expect("lock captured decision reqs").push(body);
                    let current = rep.lock().expect("lock active decision reply").clone();
                    Json(current)
                }
            }),
        );
    let (decision_port, _h_decision) = spawn_axum(mock_decision_router).await;
    let decision_url = format!("http://127.0.0.1:{decision_port}/v1/decision");

    let fast_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-ord036-fast",
                "object": "chat.completion",
                "created": 1_700_000_036,
                "model": "fast-native-8gb",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fast-tier-ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            }))
        }),
    );
    let heavy_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-ord036-heavy",
                "object": "chat.completion",
                "created": 1_700_000_036,
                "model": "heavy-planner-48gb",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "heavy-tier-ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
            }))
        }),
    );
    let (fast_port, _h_fast) = spawn_axum(fast_router).await;
    let (heavy_port, _h_heavy) = spawn_axum(heavy_router).await;

    let cascade_state = GatewayState::new(GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        local_agent_url: "http://127.0.0.1:1".to_string(),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    let mk_worker = |id: &str, name: &str, port: u16, slot: SlotAlias, weights_mib: f64| WorkerInfo {
        worker_id: id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: name.to_string(),
        model_path: format!("/models/{name}.g8d"),
        slot: Some(slot),
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(46_000),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32_768,
        mtp_enabled: true,
        thinking_enabled: false,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len: 32_768,
        },
        vram_weights_mib: weights_mib,
        vram_kv_mib: 32.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(115.0),
        ttft_ms: Some(8.0),
        started_at_ms: 1_700_000_036,
        last_error: None,
    };

    cascade_state.register_worker(
        "local",
        &mk_worker(
            "w-fast",
            "fast-native-8gb",
            fast_port,
            SlotAlias::Fast,
            8_192.0,
        ),
        true,
    );
    cascade_state.register_worker(
        "local",
        &mk_worker(
            "w-heavy",
            "heavy-planner-48gb",
            heavy_port,
            SlotAlias::Planner,
            49_152.0,
        ),
        true,
    );
    cascade_state
        .update_routing(
            Some(SmartRoutingConfig {
                global_mode: RoutingMode::Smart,
                enable_calibrated_cascade: true,
                cascade_confidence_threshold: ConfidenceThreshold::default(), // 0.85
                cascade_max_latency_ms: 50,
                cascade_fast_slot: Some(SlotAlias::Fast),
                cascade_escalate_slot: Some(SlotAlias::Planner),
                cascade_classifier_url: Some(decision_url.clone()),
                cascade_two_stop_enabled: true,
                cascade_stop1_depth_pct: 33,
                cascade_stop2_depth_pct: 50,
                ..SmartRoutingConfig::default()
            }),
            Some(SlotBinding {
                slot: SlotAlias::Default,
                node_id: "local".into(),
                worker_id: "w-fast".into(),
                model_name: "fast-native-8gb".into(),
                fallback_chain: vec![],
                mode_override: None,
            }),
        )
        .expect("configure Mid-Layer /v1/decision cascade");

    let (gw_port, _h_gw) =
        spawn_axum(build_gateway_router_with_state(cascade_state.clone())).await;
    let gw_url = format!("http://127.0.0.1:{gw_port}");
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(15))
        .build()
        .expect("http client");

    // 1A. Exact `v0.3.6` superset JSON -> Fast Tier, stop_reached=1, tap_depth_pct=33, tap_layer=12, coding_engram_recommended=true
    let resp_1a: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Explain cuModuleLoadDataEx arguments in CUDA driver API"}]
        }))
        .send()
        .await
        .expect("1A chat request")
        .json()
        .await
        .expect("1A chat json");
    assert_eq!(resp_1a["choices"][0]["message"]["content"], "fast-tier-ok");

    {
        let reqs = captured_decision_reqs.lock().expect("lock captured reqs");
        assert_eq!(reqs.len(), 1, "expected exactly 1 POST /v1/decision");
        let sent = &reqs[0];
        assert_eq!(sent["threshold"], 0.85);
        assert_eq!(sent["two_stop"]["enabled"], true);
        assert_eq!(sent["two_stop"]["stop1_depth_pct"], 33);
        assert_eq!(sent["two_stop"]["stop2_depth_pct"], 50);
        assert_eq!(sent["two_stop"]["max_depth_pct"], 67);
        assert_eq!(sent["two_stop"]["early_exit_if_confident"], true);
        assert_eq!(sent["two_stop"]["min_calibration_temp"], 1.0);
    }

    let r_1a: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 1A")
        .json()
        .await
        .expect("routing 1A json");
    let d_1a = &r_1a.feed.last().expect("feed 1A").decision;
    assert_eq!(d_1a.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d_1a.target_worker_id, "w-fast");
    assert_eq!(d_1a.cascade_stop_reached, Some(1));
    assert_eq!(d_1a.cascade_tap_depth_pct, Some(33));
    assert_eq!(d_1a.cascade_tap_layer, Some(12));
    assert_eq!(d_1a.cascade_coding_engram_recommended, Some(true));
    assert_eq!(
        d_1a.cascade_confidence.map(ConfidenceThreshold::as_milli),
        Some(942)
    );
    assert!(
        !d_1a.reason.contains("T_cal>=1.0 floor"),
        "temperature_cal=1.04 >= 1.0 must not clamp temperature floor: {}",
        d_1a.reason
    );

    // 1B. Stop-2 Escalation: confidence=0.41, escalate=true, stop_reached=2, tap_depth_pct=50
    *active_decision_reply.lock().expect("lock") = json!({
        "confidence": 0.41,
        "escalate": true,
        "temperature_cal": 1.02,
        "stop_reached": 2,
        "tap_depth_pct": 50,
        "tap_layer": 18,
        "coding_engram": false
    });
    let resp_1b: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Prove linearizability of multi-leader consensus under network partition"}]
        }))
        .send()
        .await
        .expect("1B chat request")
        .json()
        .await
        .expect("1B chat json");
    assert_eq!(resp_1b["choices"][0]["message"]["content"], "heavy-tier-ok");

    let r_1b: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 1B")
        .json()
        .await
        .expect("routing 1B json");
    let d_1b = &r_1b.feed.last().expect("feed 1B").decision;
    assert_eq!(d_1b.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d_1b.target_worker_id, "w-heavy");
    assert_eq!(d_1b.cascade_stop_reached, Some(2));
    assert_eq!(d_1b.cascade_tap_depth_pct, Some(50));
    assert_eq!(d_1b.cascade_tap_layer, Some(18));
    assert_eq!(d_1b.cascade_coding_engram_recommended, Some(false));
    assert_eq!(
        d_1b.cascade_confidence.map(ConfidenceThreshold::as_milli),
        Some(410)
    );

    // 1C. Overconfident `temperature_cal: 0.25` triggers `temp_floor_clamped == true` (`T_cal>=1.0 floor`)
    //     AND `tap_depth_pct: 85` is hard-clamped to `<= 67` (`Some(67)`).
    *active_decision_reply.lock().expect("lock") = json!({
        "confidence": 0.90,
        "escalate": false,
        "temperature_cal": 0.25,
        "stop_reached": 2,
        "tap_depth_pct": 85,
        "tap_layer": 24,
        "coding_engram": true
    });
    let resp_1c: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "Audit memory ordering in lock-free ring buffer"}]
        }))
        .send()
        .await
        .expect("1C chat request")
        .json()
        .await
        .expect("1C chat json");
    assert_eq!(
        resp_1c["choices"][0]["message"]["content"], "heavy-tier-ok",
        "temperature_cal=0.25 floor clamp must soften p=0.90 -> ~0.634 (<0.85) and escalate"
    );

    let r_1c: RoutingStateResponse = client
        .get(format!("{gw_url}/api/routing"))
        .send()
        .await
        .expect("routing 1C")
        .json()
        .await
        .expect("routing 1C json");
    let d_1c = &r_1c.feed.last().expect("feed 1C").decision;
    assert_eq!(d_1c.rule_id, SmartRuleId::CalibratedCascade);
    assert_eq!(d_1c.target_worker_id, "w-heavy");
    assert_eq!(d_1c.cascade_stop_reached, Some(2));
    assert_eq!(
        d_1c.cascade_tap_depth_pct,
        Some(67),
        "tap_depth_pct=85 must be hard-clamped to <= 67"
    );
    assert!(
        d_1c.cascade_tap_depth_pct.is_some_and(|d| d <= 67),
        "tap_depth_pct must never exceed 67"
    );
    assert_eq!(d_1c.cascade_tap_layer, Some(24));
    assert_eq!(d_1c.cascade_coding_engram_recommended, Some(true));
    assert!(
        d_1c.reason.contains("T_cal>=1.0 floor"),
        "expected temp_floor_clamped == true (`T_cal>=1.0 floor` in reason), got: {}",
        d_1c.reason
    );
    let softened = d_1c.cascade_confidence.expect("softened confidence").as_milli();
    assert!(
        (630..=638).contains(&softened),
        "expected softened confidence ~634 milli, got {softened}"
    );

    // =========================================================================
    // Part 2: Authenticated Single-Port Worker Proxy (`POST /agent/workers/:id/proxy/v1/decision`)
    //         `200 OK` with Bearer auth, `401` without auth, `403` on `GET /v1/decision`
    // =========================================================================
    *active_decision_reply.lock().expect("lock") = v036_superset_stop1.clone();
    let proxy_token = "0123456789abcdef0123456789abcdef".to_string();
    let proxy_agent_router = build_agent_router(AgentServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        bearer_token: Some(proxy_token.clone()),
        token_file: None,
        model_dirs: Vec::new(),
        engram_dirs: Vec::new(),
        invram_bin: None,
    })
    .expect("build bearer-protected agent router");
    let (proxy_agent_port, _h_proxy_agent) = spawn_axum(proxy_agent_router).await;
    let proxy_agent_url = format!("http://127.0.0.1:{proxy_agent_port}");

    let attach_resp = client
        .post(format!("{proxy_agent_url}/agent/deploy"))
        .header(header::AUTHORIZATION, format!("Bearer {proxy_token}"))
        .json(&DeployRequest {
            provider: ProviderKind::Vllm,
            model_path: format!("http://127.0.0.1:{decision_port}"),
            model_name: "native-decision-worker".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 32_768,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .send()
        .await
        .expect("attach decision worker");
    assert_eq!(attach_resp.status(), StatusCode::OK);
    let attached: DeployResponse = attach_resp.json().await.expect("parse attached worker");
    let wid = attached.worker.worker_id;

    // Without Bearer auth -> 401 Unauthorized
    let unauth_decision = client
        .post(format!("{proxy_agent_url}/agent/workers/{wid}/proxy/v1/decision"))
        .json(&json!({"prompt_preview": "test", "threshold": 0.85}))
        .send()
        .await
        .expect("unauthenticated POST proxy /v1/decision");
    assert_eq!(unauth_decision.status(), StatusCode::UNAUTHORIZED);

    // GET /v1/decision with Bearer auth -> 403 Forbidden
    let get_decision = client
        .get(format!("{proxy_agent_url}/agent/workers/{wid}/proxy/v1/decision"))
        .header(header::AUTHORIZATION, format!("Bearer {proxy_token}"))
        .send()
        .await
        .expect("GET proxy /v1/decision");
    assert_eq!(get_decision.status(), StatusCode::FORBIDDEN);

    // POST /v1/decision with Bearer auth -> 200 OK with exact v0.3.6 payload
    let post_decision = client
        .post(format!("{proxy_agent_url}/agent/workers/{wid}/proxy/v1/decision"))
        .header(header::AUTHORIZATION, format!("Bearer {proxy_token}"))
        .json(&json!({
            "prompt_preview": "cuModuleLoadDataEx",
            "threshold": 0.85,
            "two_stop": {
                "enabled": true,
                "stop1_depth_pct": 33,
                "stop2_depth_pct": 50,
                "max_depth_pct": 67,
                "early_exit_if_confident": true,
                "min_calibration_temp": 1.0
            }
        }))
        .send()
        .await
        .expect("authenticated POST proxy /v1/decision");
    assert_eq!(post_decision.status(), StatusCode::OK);
    let proxied_json: Value = post_decision.json().await.expect("proxied decision json");
    assert_eq!(proxied_json["confidence"], 0.942);
    assert_eq!(proxied_json["stop_reached"], 1);
    assert_eq!(proxied_json["tap_depth_pct"], 33);
    assert_eq!(proxied_json["tap_layer"], 12);
    assert_eq!(proxied_json["coding_engram"], true);

    // =========================================================================
    // Part 3: `EngramMode::Auto` (`"auto"`) Schema, UI, CLI Argv & `/api/agent/act`
    //         (`load_model` & `switch_engram`) E2E with `0 MiB` GPU VRAM Overhead
    // =========================================================================
    assert!(
        EMBEDDED_UI_HTML.contains("deploy-engram-auto-btn")
            && EMBEDDED_UI_HTML.contains("use-native-decision-url-btn")
            && EMBEDDED_UI_HTML.contains("Use Active Native Worker (/v1/decision)"),
        "EMBEDDED_UI_HTML missing required ORD-036 Auto-Engram or /v1/decision helper controls"
    );

    let manifest_json: Value = client
        .get(format!("{gw_url}/api/agent"))
        .send()
        .await
        .expect("GET /api/agent")
        .json()
        .await
        .expect("parse /api/agent manifest");
    let manifest_str = manifest_json.to_string();
    assert!(
        manifest_str.contains("[\"ram\",\"nvme\",\"auto\"]"),
        "GET /api/agent manifest must advertise [\"ram\",\"nvme\",\"auto\"] engram_mode enum"
    );

    let mut auto_cfg =
        InvramRunConfig::new(PathBuf::from("/models/demo.g8d"), 0, 18100, "ord036-auto");
    auto_cfg.engram = EngramSelection::File {
        path: PathBuf::from("/engrams/coding_auto.bin"),
        mode: EngramMode::Auto,
    };
    let auto_args = auto_cfg.to_serve_args().expect("to_serve_args auto");
    assert!(auto_args
        .windows(2)
        .any(|w| w == ["--engram", "/engrams/coding_auto.bin"]));
    assert!(auto_args.windows(2).any(|w| w == ["--engram-mode", "auto"]));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};

        use invram_switchboard::agent::inventory::scan_inventory;
        use invram_switchboard::agent::providers::invram_native::InvramNativeProvider;
        use invram_switchboard::agent::security::AgentPathGuards;
        use invram_switchboard::core::agent_api::{
            GpuTelemetry, HostTelemetry, SwitchEngramRequest, UnloadRequest,
        };
        use invram_switchboard::core::provider::ModelProvider;

        let tmp = ord028_safe_tempdir("sb-qa036-auto-");
        let models_dir = tmp.path().join("models");
        let engrams_dir = tmp.path().join("engrams");
        let capture_dir = tmp.path().join("capture");
        fs::create_dir_all(&models_dir).expect("mkdir models");
        fs::create_dir_all(&engrams_dir).expect("mkdir engrams");
        fs::create_dir_all(&capture_dir).expect("mkdir capture");

        let g8d_file = models_dir.join("ord036-native.g8d");
        write_synthetic_g8d_file(&g8d_file, 512 * 1024 * 1024); // 512 MiB
        let coding_bin = write_synthetic_modular_engram(&engrams_dir, "engram_coding_auto");
        let prose_bin = write_synthetic_modular_engram(&engrams_dir, "engram_prose_auto");
        let canon_coding = fs::canonicalize(&coding_bin).expect("canon coding bin");
        let canon_prose = fs::canonicalize(&prose_bin).expect("canon prose bin");

        let mock_invram = tmp.path().join("invram-run");
        let script = format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then echo \"invram-run 0.3.6\"; exit 0; fi\n\
             if [ \"$1\" = \"--help\" ] || [ \"$2\" = \"--help\" ]; then\n\
               echo \"Usage: invram-run serve --model <path> --device <id> --devices <csv> --engram <path> --engram-mode <ram|nvme|auto>\"\n\
               exit 0\n\
             fi\n\
             SEQ=$(date +%s%N)_$$\n\
             printf '%s\\n' \"$@\" > \"{cap}/.argv_${{SEQ}}.tmp\"\n\
             mv \"{cap}/.argv_${{SEQ}}.tmp\" \"{cap}/argv_${{SEQ}}.txt\"\n\
             exec sleep 60\n",
            cap = capture_dir.display()
        );
        fs::write(&mock_invram, script).expect("write mock invram-run v0.3.6");
        fs::set_permissions(&mock_invram, fs::Permissions::from_mode(0o755))
            .expect("chmod mock invram-run v0.3.6");

        let recorded_argvs: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let server_handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let cap_w = capture_dir.clone();
        let argvs_w = Arc::clone(&recorded_argvs);
        let handles_w = Arc::clone(&server_handles);
        let stop_w = Arc::clone(&stop);
        let watcher = tokio::spawn(async move {
            let mut seen = std::collections::HashSet::<String>::new();
            while !stop_w.load(Ordering::SeqCst) {
                if let Ok(rd) = fs::read_dir(&cap_w) {
                    let mut names: Vec<_> = rd
                        .flatten()
                        .map(|e| {
                            (
                                e.file_name().to_string_lossy().to_string(),
                                e.path(),
                            )
                        })
                        .filter(|(n, _)| n.starts_with("argv_"))
                        .collect();
                    names.sort_by(|a, b| a.0.cmp(&b.0));
                    for (name, path) in names {
                        if !seen.insert(name) {
                            continue;
                        }
                        if let Ok(content) = fs::read_to_string(&path) {
                            let args: Vec<String> = content
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(ToOwned::to_owned)
                                .collect();
                            let port = args
                                .windows(2)
                                .find(|w| w[0] == "--port")
                                .and_then(|w| w[1].parse::<u16>().ok());
                            let has_engram = args
                                .windows(2)
                                .find(|w| w[0] == "--engram")
                                .is_some_and(|w| w[1] != "none");
                            argvs_w.lock().expect("lock argvs").push(args);
                            if let Some(p) = port {
                                let mut bound = None;
                                for _ in 0..25 {
                                    if let Ok(listener) = TcpListener::bind(("127.0.0.1", p)).await
                                    {
                                        bound = Some(listener);
                                        break;
                                    }
                                    tokio::time::sleep(Duration::from_millis(20)).await;
                                }
                                if let Some(listener) = bound {
                                    let h = tokio::spawn(async move {
                                        let app = Router::new().route(
                                            "/health",
                                            get(move || async move {
                                                Json(json!({
                                                    "status": "ok",
                                                    "engine": "invram-native-cpp17",
                                                    "version": "0.3.6",
                                                    "python": false,
                                                    "model": "ord036-native",
                                                    "has_mtp": true,
                                                    "has_engram": has_engram,
                                                    "vram_weights_mib": 512.0,
                                                    "vram_kv_mib": 32.0,
                                                    "uva_host_mib": 0.0,
                                                    "max_seq_len": 16384,
                                                    "queue_depth": 0
                                                }))
                                            }),
                                        );
                                        let _ = axum::serve(listener, app).await;
                                    });
                                    handles_w.lock().expect("lock handles").push(h);
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        });

        let guards = AgentPathGuards::new(
            vec![models_dir.clone()],
            vec![engrams_dir.clone()],
            Some(&mock_invram),
        );
        let mock_gpu = GpuTelemetry {
            index: 0,
            name: "Simulated 24GB Workstation GPU".to_string(),
            total_vram_mib: 24_576,
            used_vram_mib: 512,
            free_vram_mib: 24_064,
            temperature_c: Some(40),
            power_watts: Some(25.0),
            util_pct: Some(2),
            is_unified_memory: false,
        };
        let provider = Arc::new(
            InvramNativeProvider::with_gpu_telemetry(
                guards.clone(),
                Some(mock_invram.clone()),
                Arc::new(move || vec![mock_gpu.clone()]),
            )
            .expect("build InvramNativeProvider for ORD-036"),
        );

        let p_status = Arc::clone(&provider);
        let p_inv = Arc::clone(&provider);
        let g_inv = guards.clone();
        let p_pf = Arc::clone(&provider);
        let p_dep = Arc::clone(&provider);
        let p_sw = Arc::clone(&provider);
        let p_un = Arc::clone(&provider);
        let sw_handles = Arc::clone(&server_handles);
        let un_handles = Arc::clone(&server_handles);

        let native_agent_router = Router::new()
            .route(
                "/agent/status",
                get(move || {
                    let p = Arc::clone(&p_status);
                    async move {
                        let workers = p.list_workers_with_live_health().await;
                        Json(AgentStatusResponse {
                            node_id: "local".to_string(),
                            version: "0.1.0".to_string(),
                            host: HostTelemetry {
                                os: "linux".to_string(),
                                arch: "x86_64".to_string(),
                                hostname: "ord036-auto-rig".to_string(),
                                cpu_cores: 16,
                                ram_total_mib: 65_536,
                                ram_free_mib: 48_000,
                            },
                            gpus: p.collect_gpus(),
                            workers,
                            uptime_secs: 10,
                        })
                    }
                }),
            )
            .route(
                "/agent/inventory",
                get(move || {
                    let p = Arc::clone(&p_inv);
                    let g = g_inv.clone();
                    async move {
                        let bin = p.configured_bin();
                        let mut inv = scan_inventory(&g, bin.as_deref(), None);
                        inv.models = p.discover_models().await.unwrap_or(inv.models);
                        Json(inv)
                    }
                }),
            )
            .route(
                "/agent/preflight",
                post(move |Json(req): Json<VramPreflightRequest>| {
                    let p = Arc::clone(&p_pf);
                    async move { Json(p.preflight(&req).expect("preflight")) }
                }),
            )
            .route(
                "/agent/deploy",
                post(move |Json(req): Json<DeployRequest>| {
                    let p = Arc::clone(&p_dep);
                    async move {
                        let worker = p.deploy(req).await.expect("deploy auto engram");
                        Json(DeployResponse { worker })
                    }
                }),
            )
            .route(
                "/agent/switch-engram",
                post(move |Json(req): Json<SwitchEngramRequest>| {
                    let p = Arc::clone(&p_sw);
                    let hs = Arc::clone(&sw_handles);
                    async move {
                        // Release mock /health listener on the outgoing port before live respawn rebinds it.
                        for h in hs.lock().expect("lock handles").drain(..) {
                            h.abort();
                        }
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        let worker = p
                            .switch_engram_live(req)
                            .await
                            .expect("switch_engram_live auto");
                        Json(DeployResponse { worker })
                    }
                }),
            )
            .route(
                "/agent/unload",
                post(move |Json(req): Json<UnloadRequest>| {
                    let p = Arc::clone(&p_un);
                    let hs = Arc::clone(&un_handles);
                    async move {
                        for h in hs.lock().expect("lock handles").drain(..) {
                            h.abort();
                        }
                        Json(p.unload_worker(&req.worker_id).await.expect("unload"))
                    }
                }),
            );
        let (native_agent_port, _h_native_agent) = spawn_axum(native_agent_router).await;

        let act_state = GatewayState::new(GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            local_agent_url: format!("http://127.0.0.1:{native_agent_port}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 10,
            ui_html: EMBEDDED_UI_HTML,
        });
        let (act_gw_port, _h_act_gw) =
            spawn_axum(build_gateway_router_with_state(act_state)).await;
        let act_gw_url = format!("http://127.0.0.1:{act_gw_port}");

        // 3A. `POST /api/agent/act` (`load_model` with `"engram_mode": "auto"`)
        let load_act_resp = client
            .post(format!("{act_gw_url}/api/agent/act"))
            .json(&json!({
                "action": "load_model",
                "provider": "invram_native",
                "model": g8d_file.display().to_string(),
                "model_name": "ord036-native",
                "role": "default",
                "engram": coding_bin.display().to_string(),
                "engram_mode": "auto",
                "max_seq_len": "auto"
            }))
            .send()
            .await
            .expect("POST /api/agent/act load_model auto");
        assert_eq!(load_act_resp.status(), StatusCode::OK);
        let load_act_json: Value = load_act_resp.json().await.expect("load_model json");
        assert_eq!(load_act_json["ok"], true);
        assert_eq!(load_act_json["worker"]["engram"]["kind"], "file");
        assert_eq!(load_act_json["worker"]["engram"]["mode"], "auto");
        assert_eq!(
            load_act_json["worker"]["engram"]["path"],
            canon_coding.display().to_string()
        );
        assert_eq!(
            load_act_json["worker"]["engram_gpu_vram_mib"], 0,
            "EngramMode::Auto must preserve 0 MiB GPU VRAM overhead on load_model"
        );

        {
            let argvs = recorded_argvs.lock().expect("lock argvs");
            assert_eq!(argvs.len(), 1, "expected 1 spawned invram-run after load_model");
            let first_argv = &argvs[0];
            assert!(
                first_argv
                    .windows(2)
                    .any(|w| w[0] == "--engram" && w[1] == canon_coding.display().to_string()),
                "load_model argv missing `--engram {}`: {first_argv:?}",
                canon_coding.display()
            );
            assert!(
                first_argv.windows(2).any(|w| w == ["--engram-mode", "auto"]),
                "load_model argv missing `--engram-mode auto`: {first_argv:?}"
            );
        }

        // 3B. `POST /api/agent/act` (`switch_engram` with `"engram_mode": "auto"`)
        let switch_act_resp = client
            .post(format!("{act_gw_url}/api/agent/act"))
            .json(&json!({
                "action": "switch_engram",
                "target": "default",
                "engram": prose_bin.display().to_string(),
                "engram_mode": "auto"
            }))
            .send()
            .await
            .expect("POST /api/agent/act switch_engram auto");
        assert_eq!(switch_act_resp.status(), StatusCode::OK);
        let switch_act_json: Value = switch_act_resp.json().await.expect("switch_engram json");
        assert_eq!(switch_act_json["ok"], true);
        assert_eq!(switch_act_json["worker"]["engram"]["kind"], "file");
        assert_eq!(switch_act_json["worker"]["engram"]["mode"], "auto");
        assert_eq!(
            switch_act_json["worker"]["engram"]["path"],
            canon_prose.display().to_string()
        );
        assert_eq!(
            switch_act_json["worker"]["engram_gpu_vram_mib"], 0,
            "EngramMode::Auto must preserve 0 MiB GPU VRAM overhead on switch_engram"
        );

        {
            let argvs = recorded_argvs.lock().expect("lock argvs");
            assert_eq!(
                argvs.len(),
                2,
                "expected 2 spawned invram-run invocations after switch_engram"
            );
            let second_argv = &argvs[1];
            assert!(
                second_argv
                    .windows(2)
                    .any(|w| w[0] == "--engram" && w[1] == canon_prose.display().to_string()),
                "switch_engram argv missing `--engram {}`: {second_argv:?}",
                canon_prose.display()
            );
            assert!(
                second_argv
                    .windows(2)
                    .any(|w| w == ["--engram-mode", "auto"]),
                "switch_engram argv missing `--engram-mode auto`: {second_argv:?}"
            );
        }

        // Clean teardown
        let unload_act = client
            .post(format!("{act_gw_url}/api/agent/act"))
            .json(&json!({
                "action": "unload",
                "target": "all"
            }))
            .send()
            .await
            .expect("unload all");
        assert_eq!(unload_act.status(), StatusCode::OK);

        stop.store(true, Ordering::SeqCst);
        let _ = watcher.await;
        for h in server_handles.lock().expect("lock handles").drain(..) {
            h.abort();
        }
    }
}



