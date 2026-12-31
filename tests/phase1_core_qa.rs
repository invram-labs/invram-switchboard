//! Independent Phase 1 core integration, negative-security, protocol translation,
//! zero-drop hot-swap, bounded grace-queue, and env-gated live silicon QA tests
//! (`REQ-06`..`REQ-16`, `ORD-001`..`ORD-010`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State as AxumState;
use axum::http::{header, HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use http_body_util::BodyExt;
use invram_switchboard::agent::{build_agent_router, run_agent, AgentServerConfig};
use invram_switchboard::core::agent_api::{
    AgentHealthResponse, AgentStatusResponse, DeployRequest, DeployResponse, HostTelemetry,
    ProbeRequest, ProbeResponse, SwitchEngramRequest, UnloadResponse,
    VramPreflightRequest, VramPreflightResponse, WorkerInfo, WorkerState,
};
use invram_switchboard::core::anthropic::{
    AnthropicContentBlock, AnthropicCountTokensResponse, AnthropicMessagesResponse,
    AnthropicStopReason,
};
use invram_switchboard::core::constants::{
    AGENT_DEFAULT_HOST, AGENT_DEFAULT_PORT, MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN,
};
use invram_switchboard::core::invram_flags::{EngramMode, EngramSelection};
use invram_switchboard::core::openai::OpenAiModelsResponse;
use invram_switchboard::core::provider::{ProviderCapabilities, ProviderKind};
use invram_switchboard::core::routing::{SlotAlias, SlotBinding};
use invram_switchboard::core::ui_api::{FleetSnapshotResponse, RoutingStateResponse};
use invram_switchboard::core::ApiErrorResponse;
use invram_switchboard::gateway::{build_gateway_router, run_gateway, GatewayServerConfig};
use invram_switchboard::EMBEDDED_UI_HTML;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify};
use tower::ServiceExt;

async fn spawn_axum(router: Router) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (port, handle)
}

fn free_loopback_port() -> u16 {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral");
    listener.local_addr().expect("local_addr").port()
}

fn make_mock_worker(id: &str, model_name: &str, port: u16, slot: Option<SlotAlias>) -> WorkerInfo {
    WorkerInfo {
        worker_id: id.to_string(),
        provider: ProviderKind::InvramNative,
        model_name: model_name.to_string(),
        model_path: format!("/models/{model_name}.g8d"),
        slot,
        gpu_index: 0,
        gpu_indices: Vec::new(),
        host: "127.0.0.1".to_string(),
        port,
        pid: Some(4242),
        state: WorkerState::Healthy,
        engram: EngramSelection::None,
        engram_gpu_vram_mib: 0,
        max_seq_len: 32768,
        mtp_enabled: true,
        thinking_enabled: true,
        capabilities: ProviderCapabilities {
            supports_vision: false,
            supports_tools: true,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len: 32768,
        },
        vram_weights_mib: 3500.0,
        vram_kv_mib: 256.0,
        uva_host_mib: 0.0,
        queue_depth: 0,
        in_flight: 0,
        tok_per_sec: Some(90.0),
        ttft_ms: Some(30.0),
        started_at_ms: 1000,
        last_error: None,
    }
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

#[tokio::test]
async fn qa_phase1_agent_bearer_auth_and_path_guard_negative_security() {
    let token_dir = TempDir::new().expect("token dir");
    let token_file = token_dir.path().join("agent.token");
    let allowed_models = TempDir::new().expect("models dir");
    let allowed_engrams = TempDir::new().expect("engrams dir");
    let outside = TempDir::new().expect("outside dir");

    let good_model = allowed_models.path().join("ok.g8d");
    fs::write(&good_model, vec![0u8; 4096]).expect("write model");
    let outside_model = outside.path().join("escaped.g8d");
    fs::write(&outside_model, vec![0u8; 2048]).expect("write outside model");
    let outside_engram = outside.path().join("escaped_engram.bin");
    fs::write(&outside_engram, vec![0u8; 2048]).expect("write outside engram");

    // 1. Non-loopback bind auto-generates 32-byte (64-hex) Bearer token with 0600 perms on Unix.
    let app = build_agent_router(AgentServerConfig {
        host: "0.0.0.0".to_string(),
        port: AGENT_DEFAULT_PORT,
        bearer_token: None,
        token_file: Some(token_file.clone()),
        model_dirs: vec![allowed_models.path().to_path_buf()],
        engram_dirs: vec![allowed_engrams.path().to_path_buf()],
        invram_bin: None,
    })
    .expect("build non-loopback agent router");

    let generated_token = fs::read_to_string(&token_file)
        .expect("read generated token")
        .trim()
        .to_string();
    assert_eq!(generated_token.len(), 64);
    assert!(generated_token.chars().all(|c| c.is_ascii_hexdigit()));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&token_file)
            .expect("token metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "token file must have strict 0600 permissions");
    }

    // /health remains unauthenticated and reports auth_required: true.
    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("health resp");
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health: AgentHealthResponse = serde_json::from_slice(
        &health_resp
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes(),
    )
    .expect("health json");
    assert!(health.auth_required);

    // Missing and wrong Bearer tokens rejected with 401 on protected /agent/* endpoints.
    for (method, path) in [
        (Method::GET, "/agent/status"),
        (Method::GET, "/agent/inventory"),
        (Method::POST, "/agent/deploy"),
        (Method::POST, "/agent/switch-engram"),
        (Method::POST, "/agent/unload"),
        (Method::POST, "/agent/probe"),
    ] {
        let missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method.clone())
                    .uri(path)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("missing resp");
        assert_eq!(
            missing.status(),
            StatusCode::UNAUTHORIZED,
            "missing token on {path} must return 401"
        );
        let err: ApiErrorResponse = serde_json::from_slice(
            &missing
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
        )
        .expect("401 json");
        assert_eq!(err.error.code, "unauthorized");

        let wrong = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::AUTHORIZATION, "Bearer deadbeef-wrong-token")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("wrong resp");
        assert_eq!(
            wrong.status(),
            StatusCode::UNAUTHORIZED,
            "wrong token on {path} must return 401"
        );
    }

    // Valid Bearer token succeeds on /agent/status.
    let ok_status = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/agent/status")
                .header(header::AUTHORIZATION, format!("Bearer {generated_token}"))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("ok status");
    assert_eq!(ok_status.status(), StatusCode::OK);

    // 2. PathGuard negative security on POST /agent/deploy and POST /agent/switch-engram:
    //    `../` traversal AND symlink escape must return 403 Forbidden.
    let auth_header = format!("Bearer {generated_token}");
    let traversal_model = allowed_models
        .path()
        .join("..")
        .join(outside.path().file_name().expect("outside name"))
        .join("escaped.g8d");

    let bad_deploy_paths = [
        traversal_model,
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = allowed_models.path().join("sym_escape.g8d");
            symlink(&outside_model, &link).expect("create model symlink");
            link
        },
    ];

    for bad_path in bad_deploy_paths {
        let req = DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: bad_path.display().to_string(),
            model_name: "evil".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: None,
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: true,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: false,
        };
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/agent/deploy")
                    .header(header::AUTHORIZATION, &auth_header)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&req).expect("ser deploy")))
                    .expect("req"),
            )
            .await
            .expect("deploy resp");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "deploy must reject escaped model path {:?}",
            bad_path
        );
        let err: ApiErrorResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("403 json");
        assert_eq!(err.error.code, "path_traversal");
    }

    let traversal_engram = allowed_engrams
        .path()
        .join("..")
        .join(outside.path().file_name().expect("outside name"))
        .join("escaped_engram.bin");

    let bad_engram_paths = [
        traversal_engram,
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = allowed_engrams.path().join("sym_engram_escape.bin");
            symlink(&outside_engram, &link).expect("create engram symlink");
            link
        },
    ];

    for bad_engram in bad_engram_paths {
        let req = SwitchEngramRequest {
            worker_id: "w-any".to_string(),
            engram: EngramSelection::File {
                path: bad_engram.clone(),
                mode: EngramMode::Ram,
            },
            drain_timeout_secs: Some(1),
        };
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/agent/switch-engram")
                    .header(header::AUTHORIZATION, &auth_header)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&req).expect("ser switch")))
                    .expect("req"),
            )
            .await
            .expect("switch resp");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "switch-engram must reject escaped engram path {:?}",
            bad_engram
        );
        let err: ApiErrorResponse = serde_json::from_slice(
            &resp.into_body().collect().await.expect("body").to_bytes(),
        )
        .expect("403 json");
        assert_eq!(err.error.code, "path_traversal");
    }
}

#[tokio::test]
async fn qa_phase1_protocol_modality_and_anthropic_6_event_sse_translation() {
    let captured_openai_reqs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured_openai_reqs);

    let worker_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    cap.lock().await.push(body.clone());
                    let mode = body["messages"]
                        .as_array()
                        .and_then(|arr| arr.last())
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("");
                    let stream = body["stream"].as_bool() == Some(true);

                    if stream && mode.contains("INLINE_THINK") {
                        // Stream <think>...</think> split across chunks with multibyte UTF-8 + tool_call.
                        let sse = concat!(
                            "data: {\"id\":\"c-inline\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<thi\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-inline\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>Analyzing \u{2705} plan</th\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-inline\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ink>Final answer!\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-inline\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_42\",\"type\":\"function\",\"function\":{\"name\":\"run_check\",\"arguments\":\"{\\\"k\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":25,\"completion_tokens\":14,\"total_tokens\":39}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let mut resp = (StatusCode::OK, sse).into_response();
                        resp.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        );
                        resp
                    } else if stream {
                        // Stream explicit reasoning_content + visible content + tool_calls.
                        let sse = concat!(
                            "data: {\"id\":\"c-rc\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Step A. \"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-rc\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Step B.\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-rc\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Ready.\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"c-rc\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"coder-35b\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_rc\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":19,\"total_tokens\":49}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let mut resp = (StatusCode::OK, sse).into_response();
                        resp.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        );
                        resp
                    } else {
                        Json(json!({
                            "id": "chatcmpl-nonstream",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "coder-35b",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "Checked tool output.",
                                    "content": "<think>Checked tool output.</think>\nAll green."
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}
                        }))
                        .into_response()
                    }
                }
            }),
        )
        .route(
            "/v1/embeddings",
            post(|Json(body): Json<Value>| async move {
                Json(json!({
                    "object": "list",
                    "model": body["model"],
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.75]}]
                }))
            }),
        )
        .route(
            "/v1/audio/speech",
            post(|| async move {
                let mut resp = (StatusCode::OK, vec![0x52u8, 0x49, 0x46, 0x46]).into_response();
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
                resp
            }),
        )
        .route(
            "/v1/audio/transcriptions",
            post(|headers: HeaderMap, body: axum::body::Bytes| async move {
                let ct = headers
                    .get(header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                Json(json!({
                    "text": "hello from stt",
                    "content_type": ct,
                    "bytes": body.len()
                }))
            }),
        );

    let (worker_port, _w_handle) = spawn_axum(worker_router).await;

    let agent_status = AgentStatusResponse {
        node_id: "local".into(),
        version: "0.1.0".into(),
        host: HostTelemetry {
            os: "linux".into(),
            arch: "x86_64".into(),
            hostname: "qa-host".into(),
            cpu_cores: 8,
            ram_total_mib: 32768,
            ram_free_mib: 16384,
        },
        gpus: vec![],
        workers: vec![
            make_mock_worker("w-coder", "coder-35b", worker_port, Some(SlotAlias::Coder)),
            make_mock_worker("w-embed", "embed-v1", worker_port, Some(SlotAlias::Embed)),
            make_mock_worker("w-tts", "tts-v1", worker_port, Some(SlotAlias::Tts)),
            make_mock_worker("w-stt", "stt-v1", worker_port, Some(SlotAlias::Stt)),
        ],
        uptime_secs: 5,
    };
    let agent_router = Router::new().route(
        "/agent/status",
        get(move || {
            let st = agent_status.clone();
            async move { Json(st) }
        }),
    );
    let (agent_port, _a_handle) = spawn_axum(agent_router).await;

    let gw = build_gateway_router(GatewayServerConfig {
        host: "127.0.0.1".into(),
        port: 8088,
        local_agent_url: format!("http://127.0.0.1:{agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });

    // 1. OpenAI GET /v1/models
    let models_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("models resp");
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models: OpenAiModelsResponse = serde_json::from_slice(
        &models_resp
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes(),
    )
    .expect("models json");
    assert!(models.data.iter().any(|m| m.id == "coder"));
    assert!(models.data.iter().any(|m| m.id == "coder-35b"));

    // 2. OpenAI SSE + tools=[]
    let oai_sse = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "coder",
                        "stream": true,
                        "messages": [{"role": "user", "content": "Call tool"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {"type": "object"}
                            }
                        }]
                    })
                    .to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("oai sse");
    assert_eq!(oai_sse.status(), StatusCode::OK);
    let oai_text = String::from_utf8(
        oai_sse
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes()
            .to_vec(),
    )
    .expect("utf8");
    assert!(oai_text.contains("\"tool_calls\""));
    assert!(oai_text.contains("data: [DONE]"));

    // 3. Modality auto-routing: /v1/embeddings -> embed, /v1/audio/speech -> tts, /v1/audio/transcriptions -> stt
    let emb = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model": "custom", "input": "vector"}).to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("emb");
    assert_eq!(emb.status(), StatusCode::OK);
    let emb_json: Value = serde_json::from_slice(
        &emb.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("emb json");
    assert_eq!(emb_json["model"], "embed-v1");

    let tts = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model": "tts", "input": "hi", "voice": "alloy"}).to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("tts");
    assert_eq!(tts.status(), StatusCode::OK);
    assert_eq!(
        tts.headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("audio/wav")
    );
    assert_eq!(
        tts.into_body().collect().await.expect("b").to_bytes().as_ref(),
        b"RIFF"
    );

    let stt = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=QA123")
                .body(Body::from("--QA123--\r\n"))
                .expect("req"),
        )
        .await
        .expect("stt");
    assert_eq!(stt.status(), StatusCode::OK);
    let stt_json: Value = serde_json::from_slice(
        &stt.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("stt json");
    assert_eq!(stt_json["text"], "hello from stt");
    assert_eq!(stt_json["content_type"], "multipart/form-data; boundary=QA123");

    // 4. Anthropic /v1/messages/count_tokens
    let count_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages/count_tokens")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "coder",
                        "system": [{"type": "text", "text": "Be concise."}],
                        "messages": [{"role": "user", "content": "Hello world from QA!"}]
                    })
                    .to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("count resp");
    assert_eq!(count_resp.status(), StatusCode::OK);
    let count_json: AnthropicCountTokensResponse = serde_json::from_slice(
        &count_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("count json");
    assert!(count_json.input_tokens >= 1);

    // 5. Anthropic /v1/messages multi-turn with tool_use + tool_result + deduplicated thinking (non-stream)
    let multi_resp = gw
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "coder",
                        "max_tokens": 256,
                        "system": "System instructions",
                        "tools": [{
                            "name": "read_file",
                            "description": "Read a file",
                            "input_schema": {"type": "object"}
                        }],
                        "tool_choice": {"type": "auto"},
                        "messages": [
                            {"role": "user", "content": "Check a.rs"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "Need to read a.rs"},
                                    {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "a.rs"}}
                                ]
                            },
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "Follow-up after tool"},
                                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": "fn main() {}"}
                                ]
                            }
                        ]
                    })
                    .to_string(),
                ))
                .expect("req"),
        )
        .await
        .expect("multi resp");
    assert_eq!(multi_resp.status(), StatusCode::OK);
    let anth_msg: AnthropicMessagesResponse = serde_json::from_slice(
        &multi_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("anth msg");
    assert_eq!(anth_msg.stop_reason, Some(AnthropicStopReason::EndTurn));
    // Verify thinking was NOT duplicated when both reasoning_content and <think> matched.
    let thinking_blocks: Vec<&str> = anth_msg
        .content
        .iter()
        .filter_map(|b| match b {
            AnthropicContentBlock::Thinking { thinking, .. } => Some(thinking.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(thinking_blocks, vec!["Checked tool output."]);

    // Verify outbound OpenAI translation placed `role: "tool"` BEFORE user text in the multi-turn request.
    {
        let caps = captured_openai_reqs.lock().await;
        let last_oai = caps.last().expect("captured req");
        let roles: Vec<&str> = last_oai["messages"]
            .as_array()
            .expect("messages array")
            .iter()
            .map(|m| m["role"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool", "user"]);
    }

    // 6. Anthropic SSE exact 6-event order for BOTH `reasoning_content` AND inline `<think>...</think>`
    for (prompt, expected_think_substr, expected_tool_name) in [
        ("REASONING_CONTENT_CASE", "Step A.", "read_file"),
        ("INLINE_THINK_CASE", "Analyzing \u{2705} plan", "run_check"),
    ] {
        let sse_resp = gw
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "coder",
                            "max_tokens": 128,
                            "stream": true,
                            "messages": [{"role": "user", "content": prompt}]
                        })
                        .to_string(),
                    ))
                    .expect("req"),
            )
            .await
            .expect("sse resp");
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_text = String::from_utf8(
            sse_resp
                .into_body()
                .collect()
                .await
                .expect("b")
                .to_bytes()
                .to_vec(),
        )
        .expect("utf8");

        let events = extract_anthropic_sse_events(&sse_text);
        assert!(
            events.len() >= 6,
            "expected >= 6 SSE events for {prompt}, got {}",
            events.len()
        );
        assert_eq!(events.first().expect("first").0, "message_start");
        assert_eq!(events[events.len() - 2].0, "message_delta");
        assert_eq!(events.last().expect("last").0, "message_stop");

        let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
        for required in [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ] {
            assert!(
                names.contains(&required),
                "missing `{required}` for {prompt}: {names:?}"
            );
        }

        // Verify strict block start -> delta -> stop lifecycle ordering and thinking/tool_use payloads.
        let mut combined_thinking = String::new();
        let mut saw_tool_name = false;
        for (ev, val) in &events {
            if ev == "content_block_delta" && val["delta"]["type"] == "thinking_delta" {
                combined_thinking.push_str(val["delta"]["thinking"].as_str().unwrap_or(""));
            }
            if ev == "content_block_start"
                && val["content_block"]["type"] == "tool_use"
                && val["content_block"]["name"] == expected_tool_name
            {
                saw_tool_name = true;
            }
        }
        assert!(
            combined_thinking.contains(expected_think_substr),
            "missing `{expected_think_substr}` in thinking deltas `{combined_thinking}`"
        );
        assert!(saw_tool_name, "missing tool_use `{expected_tool_name}`");
        assert_eq!(
            events[events.len() - 2].1["delta"]["stop_reason"],
            "tool_use"
        );
    }
}

#[tokio::test]
async fn qa_phase1_zero_drop_hot_swap_and_grace_queue_reload_and_timeout() {
    // Raw TCP SSE mock Worker A so we have deterministic mid-stream pause without extra dev-deps.
    let worker_a_started = Arc::new(Notify::new());
    let worker_a_release = Arc::new(Notify::new());
    let listener_a = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind A");
    let port_a = listener_a.local_addr().expect("addr A").port();

    let started_a = Arc::clone(&worker_a_started);
    let release_a = Arc::clone(&worker_a_release);
    let _worker_a_task = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener_a.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let chunk1 = "data: {\"id\":\"a1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FRAME_A_1\"},\"finish_reason\":null}]}\n\n";
            let _ = sock.write_all(hdr.as_bytes()).await;
            let _ = sock.write_all(chunk1.as_bytes()).await;
            let _ = sock.flush().await;
            started_a.notify_one();

            release_a.notified().await;
            let chunk2 = "data: {\"id\":\"a1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FRAME_A_2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let _ = sock.write_all(chunk2.as_bytes()).await;
            let _ = sock.flush().await;
            let _ = sock.shutdown().await;
        }
    });

    // Mock Worker B (fast JSON responder).
    let worker_b_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async move {
            Json(json!({
                "id": "b1",
                "object": "chat.completion",
                "created": 1,
                "model": "model-b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "FROM_WORKER_B"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
            }))
        }),
    );
    let (port_b, _hb) = spawn_axum(worker_b_router).await;

    // Mock Agent supporting /agent/status and delayed /agent/switch-engram.
    #[derive(Clone)]
    struct MockAgentState {
        workers: Arc<Mutex<Vec<WorkerInfo>>>,
        switch_delay_ms: Arc<Mutex<u64>>,
    }

    let agent_state = MockAgentState {
        workers: Arc::new(Mutex::new(vec![
            make_mock_worker("w-a", "model-a", port_a, Some(SlotAlias::Coder)),
            make_mock_worker("w-b", "model-b", port_b, Some(SlotAlias::Planner)),
        ])),
        switch_delay_ms: Arc::new(Mutex::new(250)),
    };

    let agent_router = Router::new()
        .route(
            "/agent/status",
            get(|AxumState(st): AxumState<MockAgentState>| async move {
                let workers = st.workers.lock().await.clone();
                Json(AgentStatusResponse {
                    node_id: "local".into(),
                    version: "0.1.0".into(),
                    host: HostTelemetry {
                        os: "linux".into(),
                        arch: "x86_64".into(),
                        hostname: "qa".into(),
                        cpu_cores: 8,
                        ram_total_mib: 32768,
                        ram_free_mib: 16384,
                    },
                    gpus: vec![],
                    workers,
                    uptime_secs: 1,
                })
            }),
        )
        .route(
            "/agent/switch-engram",
            post(
                |AxumState(st): AxumState<MockAgentState>, Json(req): Json<SwitchEngramRequest>| async move {
                    let delay = *st.switch_delay_ms.lock().await;
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                    let mut workers = st.workers.lock().await;
                    let worker = workers
                        .iter_mut()
                        .find(|w| w.worker_id == req.worker_id)
                        .expect("worker exists");
                    worker.engram = req.engram;
                    worker.state = WorkerState::Healthy;
                    Json(DeployResponse {
                        worker: worker.clone(),
                    })
                },
            ),
        )
        .with_state(agent_state.clone());

    let (agent_port, _ha) = spawn_axum(agent_router).await;

    let gw_router = build_gateway_router(GatewayServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        local_agent_url: format!("http://127.0.0.1:{agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 5,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (gw_port, _hgw) = spawn_axum(gw_router).await;
    let client = reqwest::Client::new();

    // Seed gateway from local agent via GET /api/fleet.
    let fleet: FleetSnapshotResponse = client
        .get(format!("http://127.0.0.1:{gw_port}/api/fleet"))
        .send()
        .await
        .expect("fleet")
        .json()
        .await
        .expect("fleet json");
    assert_eq!(fleet.nodes.len(), 1);

    // 1. Open SSE stream on `coder` (bound to Worker A).
    let sse_future = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "coder",
            "stream": true,
            "messages": [{"role": "user", "content": "hold open"}]
        }))
        .send()
        .await
        .expect("open sse");
    assert_eq!(sse_future.status(), StatusCode::OK);
    worker_a_started.notified().await;

    // 2. Mid-session atomic hot-swap: re-bind `coder` -> `w-b`.
    let rebind: RoutingStateResponse = client
        .post(format!("http://127.0.0.1:{gw_port}/api/routing"))
        .json(&json!({
            "bind_slot": SlotBinding {
                slot: SlotAlias::Coder,
                node_id: "local".into(),
                worker_id: "w-b".into(),
                model_name: "model-b".into(),
                fallback_chain: vec![],
                mode_override: None,
            }
        }))
        .send()
        .await
        .expect("rebind")
        .json()
        .await
        .expect("rebind json");
    assert!(rebind
        .slots
        .iter()
        .any(|s| s.slot == SlotAlias::Coder && s.worker_id == "w-b"));

    // 3. New request on `coder` routes immediately to Worker B.
    let new_resp: Value = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "after hot swap"}]
        }))
        .send()
        .await
        .expect("new req")
        .json()
        .await
        .expect("new json");
    assert_eq!(new_resp["choices"][0]["message"]["content"], "FROM_WORKER_B");

    // 4. Release Worker A and verify old SSE stream completed with 0 dropped frames.
    worker_a_release.notify_one();
    let sse_body = sse_future.text().await.expect("read sse body");
    assert!(sse_body.contains("FRAME_A_1"));
    assert!(sse_body.contains("FRAME_A_2"));
    assert!(sse_body.contains("data: [DONE]"));

    // 5. Bounded Grace Queue holds concurrent request across switch-engram reload (0 502s).
    let c_sw = client.clone();
    let sw_handle = tokio::spawn(async move {
        c_sw.post(format!(
            "http://127.0.0.1:{gw_port}/api/workers/w-b/switch-engram"
        ))
        .json(&json!({
            "engram": { "kind": "file", "path": "/engrams/coding.bin", "mode": "ram" }
        }))
        .send()
        .await
        .expect("switch send")
    });

    tokio::time::sleep(Duration::from_millis(40)).await;
    let parked_start = Instant::now();
    let parked_resp = client
        .post(format!("http://127.0.0.1:{gw_port}/v1/chat/completions"))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "during engram switch"}]
        }))
        .send()
        .await
        .expect("parked req");
    let parked_elapsed = parked_start.elapsed();
    assert_eq!(
        parked_resp.status(),
        StatusCode::OK,
        "grace queue must hold request across reload with 0 502s"
    );
    assert!(
        parked_elapsed >= Duration::from_millis(120),
        "expected request to wait in grace queue, waited {:?}",
        parked_elapsed
    );
    let sw_resp = sw_handle.await.expect("switch join");
    assert_eq!(sw_resp.status(), StatusCode::OK);

    // 6. Verify Grace Queue returns 504 Gateway Timeout when reload exceeds configured timeout.
    *agent_state.switch_delay_ms.lock().await = 1500;
    let short_gw = build_gateway_router(GatewayServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        local_agent_url: format!("http://127.0.0.1:{agent_port}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 1,
        ui_html: EMBEDDED_UI_HTML,
    });
    let (short_gw_port, _h_short) = spawn_axum(short_gw).await;
    let _ = client
        .get(format!("http://127.0.0.1:{short_gw_port}/api/fleet"))
        .send()
        .await
        .expect("short fleet");
    let _ = client
        .post(format!("http://127.0.0.1:{short_gw_port}/api/routing"))
        .json(&json!({
            "bind_slot": SlotBinding {
                slot: SlotAlias::Coder,
                node_id: "local".into(),
                worker_id: "w-b".into(),
                model_name: "model-b".into(),
                fallback_chain: vec![],
                mode_override: None,
            }
        }))
        .send()
        .await
        .expect("short rebind");

    let c_slow = client.clone();
    let slow_sw = tokio::spawn(async move {
        c_slow
            .post(format!(
                "http://127.0.0.1:{short_gw_port}/api/workers/w-b/switch-engram"
            ))
            .json(&json!({ "engram": { "kind": "none" } }))
            .send()
            .await
            .expect("slow switch")
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let timeout_resp = client
        .post(format!(
            "http://127.0.0.1:{short_gw_port}/v1/chat/completions"
        ))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "should timeout"}]
        }))
        .send()
        .await
        .expect("timeout req");
    assert_eq!(timeout_resp.status(), StatusCode::GATEWAY_TIMEOUT);
    let _ = slow_sw.await;
}

#[cfg(target_os = "linux")]
fn process_exists(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}"))
        .try_exists()
        .expect("inspect worker PID")
}

#[cfg(not(target_os = "linux"))]
fn process_exists(pid: u32) -> bool {
    #[cfg(windows)]
    let output = Command::new("tasklist").args(["/FO", "CSV", "/NH"]).output();
    #[cfg(not(windows))]
    let output = Command::new("ps").args(["-A", "-o", "pid="]).output();
    let output = output.expect("list processes");
    assert!(output.status.success(), "could not list processes");
    let listing = String::from_utf8_lossy(&output.stdout);
    let mut pids = listing.lines().filter_map(|line| {
        // The second quoted tasklist column is the PID, regardless of locale.
        #[cfg(windows)]
        let line = line.split(r#"",""#).nth(1)?;
        line.trim().parse::<u32>().ok()
    });
    // Never treat an unexpected output format as evidence that the worker exited.
    assert!(pids.clone().any(|id| id == std::process::id()), "test PID missing from process list");
    pids.any(|id| id == pid)
}

#[test]
fn process_probe_distinguishes_running_and_reaped_processes() {
    assert!(process_exists(std::process::id()));
    let mut child = Command::new(std::env::current_exe().unwrap())
        .arg("--list")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    assert!(child.wait().unwrap().success());
    drop(child);
    assert!(!process_exists(pid));
}

/// Env-gated LIVE SILICON E2E test against real `invram-run v0.3.0` on local GPU 0.
///
/// Activated only when BOTH `SWITCHBOARD_INVRAM_BIN` and
/// `SWITCHBOARD_LIVE_TEST_MODEL_DIR` are set in the environment.
#[tokio::test]
async fn qa_live_silicon_invram_v030_e2e_and_zero_orphan_supervision() {
    let Ok(invram_bin_str) = std::env::var("SWITCHBOARD_INVRAM_BIN") else {
        eprintln!("SKIPPING live silicon E2E (SWITCHBOARD_INVRAM_BIN not set)");
        return;
    };
    let Ok(model_dir_str) = std::env::var("SWITCHBOARD_LIVE_TEST_MODEL_DIR") else {
        eprintln!("SKIPPING live silicon E2E (SWITCHBOARD_LIVE_TEST_MODEL_DIR not set)");
        return;
    };

    let invram_bin = PathBuf::from(&invram_bin_str);
    let model_dir = PathBuf::from(&model_dir_str);
    assert!(invram_bin.is_file(), "invram-run binary missing");
    assert!(model_dir.is_dir(), "live model dir missing");

    let engram_dir = TempDir::new().expect("temp engram dir");
    let engram_bin = write_synthetic_modular_engram(engram_dir.path(), "engram_coding");

    let agent_port = free_loopback_port();
    let gw_port = free_loopback_port();
    let agent_url = format!("http://127.0.0.1:{agent_port}");
    let gw_url = format!("http://127.0.0.1:{gw_port}");

    let agent_cfg = AgentServerConfig {
        host: AGENT_DEFAULT_HOST.to_string(),
        port: agent_port,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![model_dir.clone()],
        engram_dirs: vec![engram_dir.path().to_path_buf()],
        invram_bin: Some(invram_bin.clone()),
    };
    let agent_handle = tokio::spawn(async move {
        let _ = run_agent(agent_cfg).await;
    });

    let gw_cfg = GatewayServerConfig {
        host: "127.0.0.1".to_string(),
        port: gw_port,
        local_agent_url: agent_url.clone(),
        local_agent_token: None,
        grace_queue_timeout_secs: 60,
        ui_html: EMBEDDED_UI_HTML,
    };
    let gw_handle = tokio::spawn(async move {
        let _ = run_gateway(gw_cfg).await;
    });

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(180))
        .build()
        .expect("http client");

    // Wait for both Agent and Gateway /health to come online.
    for _ in 0..40 {
        let a_ok = client
            .get(format!("{agent_url}/health"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        let g_ok = client
            .get(format!("{gw_url}/health"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        if a_ok && g_ok {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // 1. Verify GET /agent/status reports real local GPU telemetry (NVML / nvidia-smi).
    let status_before: AgentStatusResponse = client
        .get(format!("{agent_url}/agent/status"))
        .send()
        .await
        .expect("agent status")
        .json()
        .await
        .expect("status json");
    assert!(
        !status_before.gpus.is_empty(),
        "expected at least 1 real GPU in /agent/status"
    );
    let gpu0 = &status_before.gpus[0];
    assert!(gpu0.total_vram_mib > 0);
    println!(
        "[LIVE-QA] GPU0={} total={}MiB used={}MiB free={}MiB",
        gpu0.name, gpu0.total_vram_mib, gpu0.used_vram_mib, gpu0.free_vram_mib
    );

    // Preflight check via Gateway -> 0 MiB GPU VRAM for Engram.
    let preflight: VramPreflightResponse = client
        .post(format!("{gw_url}/api/deploy/preflight"))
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
        .expect("preflight")
        .json()
        .await
        .expect("preflight json");
    assert_eq!(preflight.engram_gpu_vram_mib, 0);
    println!(
        "[LIVE-QA] Preflight level={:?} weights={}MiB kv={}MiB engram_gpu={}MiB",
        preflight.level,
        preflight.estimated_weights_mib,
        preflight.estimated_kv_mib,
        preflight.engram_gpu_vram_mib
    );

    // 2. Deploy Worker 1 via Gateway POST /api/deploy (Engram: OFF, allow_multi_model: true).
    let deploy1_resp = client
        .post(format!("{gw_url}/api/deploy"))
        .json(&DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_dir.display().to_string(),
            model_name: "live-worker-1".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: false,
            cubin_dir: None,
            allow_multi_model: true,
        })
        .send()
        .await
        .expect("deploy1");
    assert_eq!(
        deploy1_resp.status(),
        StatusCode::OK,
        "deploy1 failed: {}",
        deploy1_resp.text().await.unwrap_or_default()
    );
    let deploy1: DeployResponse = deploy1_resp.json().await.expect("deploy1 json");
    let w1 = deploy1.worker;
    assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&w1.port));
    assert_eq!(w1.engram_gpu_vram_mib, 0);
    assert_eq!(w1.state, WorkerState::Healthy);
    println!(
        "[LIVE-QA] Worker1 id={} port={} pid={:?} vram_weights={:.1}MiB vram_kv={:.1}MiB",
        w1.worker_id, w1.port, w1.pid, w1.vram_weights_mib, w1.vram_kv_mib
    );

    // 3. Real OpenAI /v1/chat/completions SSE (with tools=[]) through Gateway.
    let oai_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": true,
            "max_tokens": 16,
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
        .expect("live oai sse");
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_sse = oai_resp.text().await.expect("live oai sse text");
    assert!(
        oai_sse.contains("data: [DONE]"),
        "live OpenAI SSE missing [DONE]: {oai_sse}"
    );
    assert!(
        oai_sse.contains("chat.completion.chunk"),
        "live OpenAI SSE missing chunk: {oai_sse}"
    );
    println!("[LIVE-QA] OpenAI SSE + tools=[] PASS ({} bytes)", oai_sse.len());

    // 4. Real Anthropic /v1/messages 6-event SSE through Gateway.
    let anth_resp = client
        .post(format!("{gw_url}/v1/messages"))
        .json(&json!({
            "model": "default",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "Reply with OK."}]
        }))
        .send()
        .await
        .expect("live anthropic sse");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let anth_sse = anth_resp.text().await.expect("live anthropic sse text");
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
    println!(
        "[LIVE-QA] Anthropic 6-event SSE PASS ({} events)",
        anth_events.len()
    );

    // 5. Co-pack Worker 2 simultaneously on GPU 0 (allow_multi_model: true).
    let deploy2_resp = client
        .post(format!("{gw_url}/api/deploy"))
        .json(&DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_dir.display().to_string(),
            model_name: "live-worker-2".to_string(),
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
        .expect("deploy2");
    assert_eq!(
        deploy2_resp.status(),
        StatusCode::OK,
        "deploy2 failed: {}",
        deploy2_resp.text().await.unwrap_or_default()
    );
    let w2 = deploy2_resp.json::<DeployResponse>().await.expect("w2").worker;
    assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&w2.port));
    assert_ne!(w1.port, w2.port);
    println!(
        "[LIVE-QA] Co-packed Worker2 id={} port={} pid={:?}",
        w2.worker_id, w2.port, w2.pid
    );

    // 6. Live mid-session hot-swap across the two real invram-run v0.3.0 workers:
    //    Start a streaming completion on `default` (Worker 1), re-bind `default` -> Worker 2
    //    while stream is active, verify new request hits Worker 2, and old stream finishes cleanly.
    let c_stream = client.clone();
    let gw_url_stream = gw_url.clone();
    let stream_task = tokio::spawn(async move {
        let resp = c_stream
            .post(format!("{gw_url_stream}/v1/chat/completions"))
            .json(&json!({
                "model": "default",
                "stream": true,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Count from 1 to 10."}]
            }))
            .send()
            .await
            .expect("live hot-swap stream");
        let status = resp.status();
        let body = resp.text().await.expect("live hot-swap stream body");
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
        .expect("live rebind");
    assert_eq!(rebind_resp.status(), StatusCode::OK);

    let after_swap_resp: Value = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Say yes."}]
        }))
        .send()
        .await
        .expect("after swap")
        .json()
        .await
        .expect("after swap json");
    assert_eq!(after_swap_resp["model"], w2.model_name);

    let (old_status, old_body) = stream_task.await.expect("join live stream");
    assert_eq!(old_status, StatusCode::OK);
    assert!(
        old_body.contains("data: [DONE]"),
        "hot-swapped in-flight stream dropped [DONE]"
    );
    println!("[LIVE-QA] Live mid-session hot-swap PASS (0 dropped SSE streams)");

    // Re-bind `default` back to Worker 1 before testing Switch Engram + Grace Queue on Worker 1.
    let _ = client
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

    // 7. Live Switch Engram: OFF -> Coding (RAM) with concurrent Grace Queue request -> Coding (NVMe) -> OFF.
    let c_sw = client.clone();
    let gw_sw = gw_url.clone();
    let w1_id = w1.worker_id.clone();
    let engram_ram = engram_bin.clone();
    let switch_ram_task = tokio::spawn(async move {
        c_sw.post(format!("{gw_sw}/api/workers/{w1_id}/switch-engram"))
            .json(&json!({
                "engram": {
                    "kind": "file",
                    "path": engram_ram,
                    "mode": "ram"
                }
            }))
            .send()
            .await
            .expect("switch ram send")
    });

    tokio::time::sleep(Duration::from_millis(150)).await;
    let grace_resp = client
        .post(format!("{gw_url}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Grace queue check."}]
        }))
        .send()
        .await
        .expect("grace req during engram switch");
    assert_eq!(
        grace_resp.status(),
        StatusCode::OK,
        "concurrent request during Switch Engram must NOT 502; got {}",
        grace_resp.status()
    );

    let ram_resp = switch_ram_task.await.expect("switch ram join");
    assert_eq!(ram_resp.status(), StatusCode::OK);
    let w1_ram = ram_resp.json::<DeployResponse>().await.expect("ram json").worker;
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
    assert!(
        ram_probe
            .health_stats
            .as_ref()
            .is_some_and(|s| s.has_engram),
        "expected has_engram=true after RAM switch"
    );
    println!("[LIVE-QA] Switch Engram OFF -> RAM + Grace Queue PASS (0 502s, has_engram=true)");

    // Switch RAM -> NVMe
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
        .expect("switch nvme");
    assert_eq!(nvme_resp.status(), StatusCode::OK);
    let w1_nvme = nvme_resp.json::<DeployResponse>().await.expect("nvme json").worker;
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
    println!("[LIVE-QA] Switch Engram RAM -> NVMe PASS (has_engram=true, engram_gpu_vram=0)");

    // Switch NVMe -> OFF
    let off_resp = client
        .post(format!("{gw_url}/api/workers/{}/switch-engram", w1.worker_id))
        .json(&json!({
            "engram": { "kind": "none" }
        }))
        .send()
        .await
        .expect("switch off");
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
    println!("[LIVE-QA] Switch Engram NVMe -> OFF PASS (has_engram=false)");

    // 8. Surgical Unload of Worker 2 verifying VRAM release while Worker 1 stays healthy.
    let unload2: UnloadResponse = client
        .post(format!("{gw_url}/api/workers/{}/unload", w2.worker_id))
        .send()
        .await
        .expect("unload2")
        .json()
        .await
        .expect("unload2 json");
    assert!(unload2.unloaded);
    assert!(
        unload2.released_vram_mib.unwrap_or(0) > 0,
        "expected positive released_vram_mib on surgical unload, got {:?}",
        unload2.released_vram_mib
    );

    let w1_still_ok: ProbeResponse = client
        .post(format!("{agent_url}/agent/probe"))
        .json(&ProbeRequest {
            worker_id: w1.worker_id.clone(),
            prompt: Some("Ping".to_string()),
        })
        .send()
        .await
        .expect("w1 probe after w2 unload")
        .json()
        .await
        .expect("w1 probe json");
    assert!(w1_still_ok.healthy, "Worker 1 must remain healthy after Worker 2 unload");
    println!(
        "[LIVE-QA] Surgical unload Worker2 PASS (released_vram_mib={:?}, Worker1 healthy=true)",
        unload2.released_vram_mib
    );

    // Unload Worker 1 cleanly before testing kill-parent PR_SET_PDEATHSIG supervision.
    let unload1: UnloadResponse = client
        .post(format!("{gw_url}/api/workers/{}/unload", w1.worker_id))
        .send()
        .await
        .expect("unload1")
        .json()
        .await
        .expect("unload1 json");
    assert!(unload1.unloaded);

    gw_handle.abort();
    agent_handle.abort();

    // 9. Verify worker supervision after abrupt termination of the compiled agent.
    let orphan_port = free_loopback_port();
    let orphan_url = format!("http://127.0.0.1:{orphan_port}");
    let switchboard_bin = env!("CARGO_BIN_EXE_switchboard");
    let mut agent_proc = Command::new(switchboard_bin)
        .args([
            "agent",
            "--host",
            "127.0.0.1",
            "--port",
            &orphan_port.to_string(),
            "--model-dir",
            &model_dir.display().to_string(),
            "--invram-bin",
            &invram_bin.display().to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn switchboard agent binary");

    for _ in 0..40 {
        if client
            .get(format!("{orphan_url}/health"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    let dep_orphan: DeployResponse = client
        .post(format!("{orphan_url}/agent/deploy"))
        .json(&DeployRequest {
            provider: ProviderKind::InvramNative,
            model_path: model_dir.display().to_string(),
            model_name: "orphan-test".to_string(),
            gpu_index: 0,
            gpu_indices: Vec::new(),
            slot: Some(SlotAlias::Default),
            engram: EngramSelection::None,
            max_seq_len: 4096,
            mtp: false,
            mtp_k: None,
            mtp_vocab_limit: None,
            no_think: true,
            cubin_dir: None,
            allow_multi_model: false,
        })
        .send()
        .await
        .expect("deploy orphan test")
        .json()
        .await
        .expect("deploy orphan json");
    let child_pid = dep_orphan.worker.pid.expect("live worker pid");
    println!(
        "[LIVE-QA] Spawned external switchboard agent pid={} holding invram-run pid={}",
        agent_proc.id(),
        child_pid
    );

    assert!(process_exists(child_pid), "worker missing before agent termination");
    agent_proc.kill().expect("terminate switchboard agent");
    agent_proc.wait().expect("reap switchboard agent");

    let deadline = Instant::now() + Duration::from_secs(3);
    while process_exists(child_pid) {
        assert!(
            Instant::now() < deadline,
            "worker pid {child_pid} survived termination of the agent"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // Other users' workers can share the GPU. Only check the PID we deployed.
    let smi_out = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
        .output()
        .expect("run nvidia-smi");
    assert!(smi_out.status.success(), "nvidia-smi query failed");
    let smi_text = String::from_utf8_lossy(&smi_out.stdout);
    assert!(
        !smi_text.lines().any(|line| line.trim().parse() == Ok(child_pid)),
        "nvidia-smi still reports worker pid {child_pid}"
    );
    println!("[LIVE-QA] Worker pid {child_pid} exited with its agent");
}
