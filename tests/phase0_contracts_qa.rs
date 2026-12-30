//! Independent Phase 0 contract and negative-security QA integration tests
//! (`REQ-01`..`REQ-05`, `ORD-001`..`ORD-008`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use axum::body::Body;
use http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use invram_switchboard::agent::{build_agent_router, AgentServerConfig};
use invram_switchboard::core::agent_api::{
    AgentHealthResponse, PreflightLevel, VramPreflightResponse,
};
use invram_switchboard::core::anthropic::{
    AnthropicContent, AnthropicContentBlock, AnthropicContentBlockDelta,
    AnthropicCountTokensRequest, AnthropicCountTokensResponse, AnthropicImageSource,
    AnthropicMessage, AnthropicMessageDeltaPayload, AnthropicMessageDeltaUsage,
    AnthropicMessagesRequest, AnthropicMessagesResponse, AnthropicSseEvent, AnthropicStopReason,
    AnthropicSystem, AnthropicSystemBlock, AnthropicThinkingConfig, AnthropicTool,
    AnthropicToolChoice, AnthropicToolResultContent, AnthropicUsage,
};
use invram_switchboard::core::constants::{
    AGENT_DEFAULT_HOST, AGENT_DEFAULT_PORT, GATEWAY_DEFAULT_HOST, GATEWAY_DEFAULT_PORT,
    MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN, UI_CSP_HEADER,
};
use invram_switchboard::core::invram_flags::{
    validate_managed_port, EngramMode, EngramSelection, InvramHealthStats, InvramRunConfig,
};
use invram_switchboard::core::openai::{
    AudioSpeechRequest, ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatContent, ChatContentPart, ChatDelta, ChatMessage, EmbeddingRequest,
    ImageUrlDetail, OpenAiModelEntry, OpenAiModelsResponse, ToolCall, ToolCallFunction,
    ToolDefinition, ToolFunction, UsageStats,
};
use invram_switchboard::core::routing::SlotAlias;
use invram_switchboard::core::security::{
    constant_time_eq, generate_bearer_token_hex, is_loopback_host, PathGuard,
};
use invram_switchboard::core::transport::SshTunnelSpec;
use invram_switchboard::core::ui_api::GatewayHealthResponse;
use invram_switchboard::core::{ApiErrorResponse, SwitchboardError};
use invram_switchboard::gateway::{build_gateway_router, GatewayServerConfig};
use invram_switchboard::EMBEDDED_UI_HTML;
use tempfile::TempDir;
use tower::ServiceExt;

#[test]
fn qa_invram_run_config_port_bounds_and_v030_flags() {
    // Reject reserved Gateway/Agent ports and out-of-range worker ports.
    for rejected_port in [0u16, 80, 8088, 8089, 18099, 18200, 65535] {
        let err = validate_managed_port(rejected_port).expect_err("port must be rejected");
        assert!(
            matches!(err, SwitchboardError::InvalidPort { port, .. } if port == rejected_port),
            "unexpected error for port {rejected_port}: {err:?}"
        );
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);

        let cfg = InvramRunConfig::new(
            PathBuf::from("/models/test.g8d"),
            0,
            rejected_port,
            "default",
        );
        assert!(
            cfg.to_serve_args().is_err(),
            "InvramRunConfig must reject port {rejected_port}"
        );
    }

    // Accept the full managed worker port range 18100..=18199.
    assert_eq!(MANAGED_WORKER_PORT_MIN, 18100);
    assert_eq!(MANAGED_WORKER_PORT_MAX, 18199);
    for port in MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX {
        assert_eq!(
            validate_managed_port(port).expect("valid managed port"),
            port
        );
    }

    // Thinking ON + Engram OFF: must emit `--engram none`, omit `--no-think`, never emit `--think`.
    let cfg_think_on = InvramRunConfig::new(PathBuf::from("/models/model.g8d"), 0, 18100, "coder");
    let args_on = cfg_think_on.to_serve_args().expect("valid args");
    assert_eq!(args_on.first().map(String::as_str), Some("serve"));
    assert!(args_on.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
    assert!(args_on.windows(2).any(|w| w == ["--port", "18100"]));
    assert!(args_on.windows(2).any(|w| w == ["--engram", "none"]));
    assert!(!args_on.iter().any(|a| a == "--engram-mode"));
    assert!(!args_on.iter().any(|a| a == "--no-think"));
    assert!(!args_on.iter().any(|a| a == "--think"));
    assert!(!args_on.iter().any(|a| a == "--cubin-dir"));
    assert!(args_on.iter().any(|a| a == "--mtp"));

    // Thinking OFF + Engram ON (RAM & NVMe) + --no-mtp + --cubin-dir.
    for (mode, expected_mode_str) in [(EngramMode::Ram, "ram"), (EngramMode::Nvme, "nvme")] {
        let mut cfg_off =
            InvramRunConfig::new(PathBuf::from("/models/model.g8d"), 1, 18199, "planner");
        cfg_off.engram = EngramSelection::File {
            path: PathBuf::from("/engrams/coding.bin"),
            mode,
        };
        cfg_off.max_seq_len = 1_048_576;
        cfg_off.mtp = false;
        cfg_off.no_think = true;
        cfg_off.cubin_dir = Some(PathBuf::from("/opt/invram/cubins"));

        let args_off = cfg_off.to_serve_args().expect("valid args");
        assert!(args_off
            .windows(2)
            .any(|w| w == ["--engram", "/engrams/coding.bin"]));
        assert!(args_off
            .windows(2)
            .any(|w| w == ["--engram-mode", expected_mode_str]));
        assert!(args_off
            .windows(2)
            .any(|w| w == ["--max-seq-len", "1048576"]));
        assert!(args_off.iter().any(|a| a == "--no-mtp"));
        assert!(!args_off.iter().any(|a| a == "--mtp"));
        assert!(args_off.iter().any(|a| a == "--no-think"));
        assert!(!args_off.iter().any(|a| a == "--think"));
        assert!(args_off
            .windows(2)
            .any(|w| w == ["--cubin-dir", "/opt/invram/cubins"]));
    }

    // Reject non-loopback host, out-of-range max_seq_len, and leading-dash model_name.
    let mut bad_host = InvramRunConfig::new(PathBuf::from("/models/m.g8d"), 0, 18101, "default");
    bad_host.host = "0.0.0.0".to_string();
    assert!(bad_host.to_serve_args().is_err());

    let mut bad_seq_low = InvramRunConfig::new(PathBuf::from("/models/m.g8d"), 0, 18101, "default");
    bad_seq_low.max_seq_len = 2048;
    assert!(bad_seq_low.to_serve_args().is_err());

    let mut bad_seq_high =
        InvramRunConfig::new(PathBuf::from("/models/m.g8d"), 0, 18101, "default");
    bad_seq_high.max_seq_len = 1_048_577;
    assert!(bad_seq_high.to_serve_args().is_err());

    let bad_name = InvramRunConfig::new(PathBuf::from("/models/m.g8d"), 0, 18101, "--injected");
    assert!(bad_name.to_serve_args().is_err());

    // InvramHealthStats schema deserialization check.
    let health_json = r#"{
        "status": "ok",
        "engine": "invram-native",
        "version": "0.3.0",
        "python": false,
        "model": "coder",
        "arch": "qwen",
        "vocab_size": 151936,
        "num_layers": 40,
        "has_mtp": true,
        "has_engram": true,
        "vram_weights_mib": 7800.0,
        "vram_kv_mib": 512.0,
        "uva_host_mib": 2048.0,
        "queue_depth": 1
    }"#;
    let parsed: InvramHealthStats =
        serde_json::from_str(health_json).expect("deserialize InvramHealthStats");
    assert_eq!(parsed.version, "0.3.0");
    assert!(!parsed.python);
    assert!(parsed.has_engram);
    assert_eq!(parsed.queue_depth, 1);

    // Preflight always reports 0 MiB GPU VRAM for Engram.
    let preflight = VramPreflightResponse::evaluate(0, 12288, 512, 7800, 512, vec![]);
    assert_eq!(preflight.engram_gpu_vram_mib, 0);
    assert_eq!(preflight.level, PreflightLevel::Green);
}

#[test]
fn qa_path_guard_containment_traversal_prefix_and_symlink_escape() {
    let base = TempDir::new().expect("create temp base");
    let allowed = base.path().join("allowed");
    let sibling_prefix = base.path().join("allowed_evil");
    let outside = base.path().join("outside");

    fs::create_dir_all(allowed.join("subdir")).expect("create allowed/subdir");
    fs::create_dir_all(&sibling_prefix).expect("create sibling_prefix");
    fs::create_dir_all(&outside).expect("create outside");

    let inside_file = allowed.join("subdir").join("model.g8d");
    fs::write(&inside_file, b"model-bytes").expect("write inside file");

    let sibling_file = sibling_prefix.join("leak.bin");
    fs::write(&sibling_file, b"sibling-secret").expect("write sibling file");

    let outside_file = outside.join("secret.key");
    fs::write(&outside_file, b"outside-secret").expect("write outside file");

    let guard = PathGuard::new([allowed.clone()]);

    // 1. Canonical inside file is accepted.
    let resolved = guard
        .resolve_contained(&inside_file)
        .expect("canonical inside file must succeed");
    assert_eq!(
        resolved,
        fs::canonicalize(&inside_file).expect("canonical inside")
    );

    // 2. `../` traversal out of allow-listed root is rejected with PathTraversal (403).
    let traversal = allowed
        .join("subdir")
        .join("..")
        .join("..")
        .join("outside")
        .join("secret.key");
    let err = guard
        .resolve_contained(&traversal)
        .expect_err("`../` traversal must fail");
    assert!(matches!(err, SwitchboardError::PathTraversal { .. }));
    assert_eq!(err.status_code(), StatusCode::FORBIDDEN);

    // 3. Sibling directory sharing string prefix (`/allowed_evil`) is rejected.
    assert!(matches!(
        guard.resolve_contained(&sibling_file),
        Err(SwitchboardError::PathTraversal { .. })
    ));

    // 4. Direct outside file and non-existent file are rejected.
    assert!(guard.resolve_contained(&outside_file).is_err());
    assert!(guard
        .resolve_contained(&allowed.join("does_not_exist.g8d"))
        .is_err());

    // 5. Empty PathGuard fails closed.
    let empty_guard = PathGuard::new(Vec::<PathBuf>::new());
    assert!(empty_guard.resolve_contained(&inside_file).is_err());

    // 6. Symlink inside allowed dir pointing outside must be rejected.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let escape_link = allowed.join("subdir").join("symlink_escape.bin");
        symlink(&outside_file, &escape_link).expect("create symlink escape");
        let sym_err = guard
            .resolve_contained(&escape_link)
            .expect_err("symlink escape must be rejected");
        assert!(matches!(sym_err, SwitchboardError::PathTraversal { .. }));
        assert_eq!(sym_err.status_code(), StatusCode::FORBIDDEN);
    }

    // 7. Constant-time comparison, CSPRNG token generation, and loopback detection.
    assert!(constant_time_eq(b"secret-token-123", b"secret-token-123"));
    assert!(!constant_time_eq(b"secret-token-123", b"secret-token-124"));
    assert!(!constant_time_eq(b"short", b"longer"));

    let tok_a = generate_bearer_token_hex().expect("generate token a");
    let tok_b = generate_bearer_token_hex().expect("generate token b");
    assert_eq!(tok_a.len(), 64);
    assert_ne!(tok_a, tok_b);
    assert!(tok_a.chars().all(|c| c.is_ascii_hexdigit()));

    assert!(is_loopback_host("127.0.0.1"));
    assert!(is_loopback_host("localhost"));
    assert!(is_loopback_host("::1"));
    assert!(is_loopback_host("[::1]"));
    assert!(!is_loopback_host("0.0.0.0"));
    assert!(!is_loopback_host("10.0.0.5"));
}

#[test]
fn qa_ssh_tunnel_spec_negative_security_and_safe_argv() {
    let malicious_specs = [
        // Leading-dash option injection in host
        SshTunnelSpec {
            user: None,
            host: "-oProxyCommand=touch /tmp/pwned".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // Leading-dash option injection in user
        SshTunnelSpec {
            user: Some("-oProxyCommand=id".to_string()),
            host: "gpu-rig.local".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // Whitespace in host
        SshTunnelSpec {
            user: Some("ops".to_string()),
            host: "gpu-rig -oPermitLocalCommand=yes".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // Whitespace in user
        SshTunnelSpec {
            user: Some("ops admin".to_string()),
            host: "gpu-rig.local".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // Control characters in host & user
        SshTunnelSpec {
            user: None,
            host: "gpu-rig\n-oProxyCommand=id".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        SshTunnelSpec {
            user: Some("ops\r\0".to_string()),
            host: "gpu-rig.local".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // `@` injection and shell metacharacters
        SshTunnelSpec {
            user: Some("a@b".to_string()),
            host: "gpu-rig.local".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        SshTunnelSpec {
            user: None,
            host: "gpu-rig;id".to_string(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        // Empty host or zero ports
        SshTunnelSpec {
            user: None,
            host: String::new(),
            ssh_port: 22,
            local_port: 19089,
            remote_port: 8089,
        },
        SshTunnelSpec {
            user: None,
            host: "gpu-rig.local".to_string(),
            ssh_port: 22,
            local_port: 0,
            remote_port: 8089,
        },
    ];

    for bad in malicious_specs {
        let err = bad
            .to_ssh_args()
            .expect_err("malicious SSH spec must be rejected");
        assert!(matches!(err, SwitchboardError::InvalidSshTarget { .. }));
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
    }

    // Valid SSH spec with custom port emits safe `-- <target>` separator.
    let valid = SshTunnelSpec {
        user: Some("dev_user".to_string()),
        host: "100.64.0.12".to_string(),
        ssh_port: 2222,
        local_port: 19123,
        remote_port: 8089,
    };
    let args = valid.to_ssh_args().expect("valid SSH args");
    assert_eq!(
        args,
        vec![
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            "2222",
            "-L",
            "127.0.0.1:19123:127.0.0.1:8089",
            "--",
            "dev_user@100.64.0.12",
        ]
    );
}

#[test]
fn qa_openai_and_anthropic_all_six_sse_events_roundtrip() {
    // OpenAI models, chat completion request/response/chunk, embeddings, audio speech.
    let models = OpenAiModelsResponse {
        object: "list".to_string(),
        data: SlotAlias::ALL
            .iter()
            .map(|slot| OpenAiModelEntry {
                id: slot.as_str().to_string(),
                object: "model".to_string(),
                created: 1_700_000_000,
                owned_by: "invram-switchboard".to_string(),
                root: Some("local-worker-1".to_string()),
                slot: Some(slot.as_str().to_string()),
                provider: Some("invram_native".to_string()),
            })
            .collect(),
    };
    assert_eq!(models.data.len(), 10);
    let models_rt: OpenAiModelsResponse =
        serde_json::from_str(&serde_json::to_string(&models).expect("ser models"))
            .expect("de models");
    assert_eq!(models, models_rt);

    let oai_req = ChatCompletionRequest {
        model: "smart".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Some(ChatContent::MultiPart(vec![
                ChatContentPart::Text {
                    text: "Analyze image and call tool".to_string(),
                },
                ChatContentPart::ImageUrl {
                    image_url: ImageUrlDetail {
                        url: "data:image/png;base64,iVBORw0KGgo=".to_string(),
                        detail: Some("high".to_string()),
                    },
                },
            ])),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        tools: Some(vec![ToolDefinition {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: "inspect_gpu".to_string(),
                description: Some("Query GPU VRAM".to_string()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": { "device": { "type": "integer" } },
                    "required": ["device"]
                })),
                strict: Some(true),
            },
        }]),
        tool_choice: Some(serde_json::json!("auto")),
        response_format: Some(serde_json::json!({ "type": "json_object" })),
        stream: Some(true),
        stream_options: Some(serde_json::json!({ "include_usage": true })),
        max_tokens: Some(1024),
        max_completion_tokens: None,
        temperature: Some(0.2),
        top_p: Some(0.95),
        stop: None,
        reasoning_effort: Some("medium".to_string()),
        enable_thinking: Some(true),
        extra: Default::default(),
    };
    assert!(oai_req.has_images());
    assert!(oai_req.has_tools());
    let oai_req_rt: ChatCompletionRequest =
        serde_json::from_str(&serde_json::to_string(&oai_req).expect("ser oai req"))
            .expect("de oai req");
    assert_eq!(oai_req, oai_req_rt);

    let oai_resp = ChatCompletionResponse {
        id: "chatcmpl-qa-1".to_string(),
        object: "chat.completion".to_string(),
        created: 1_700_000_001,
        model: "coder".to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: Some(ChatContent::Text("Done".to_string())),
                name: None,
                reasoning_content: Some("Verified tool inputs.".to_string()),
                tool_calls: Some(vec![ToolCall {
                    index: Some(0),
                    id: Some("call_gpu_0".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: Some("inspect_gpu".to_string()),
                        arguments: "{\"device\":0}".to_string(),
                    },
                }]),
                tool_call_id: None,
            },
            finish_reason: Some("tool_calls".to_string()),
        }],
        usage: Some(UsageStats {
            prompt_tokens: 80,
            completion_tokens: 20,
            total_tokens: 100,
        }),
    };
    let oai_resp_rt: ChatCompletionResponse =
        serde_json::from_str(&serde_json::to_string(&oai_resp).expect("ser oai resp"))
            .expect("de oai resp");
    assert_eq!(oai_resp, oai_resp_rt);

    let oai_chunk = ChatCompletionChunk {
        id: "chatcmpl-qa-1".to_string(),
        object: "chat.completion.chunk".to_string(),
        created: 1_700_000_001,
        model: "coder".to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatDelta {
                role: Some("assistant".to_string()),
                content: Some("Partial".to_string()),
                reasoning_content: Some("Thinking...".to_string()),
                tool_calls: None,
            },
            finish_reason: None,
        }],
        usage: None,
    };
    let oai_chunk_rt: ChatCompletionChunk =
        serde_json::from_str(&serde_json::to_string(&oai_chunk).expect("ser oai chunk"))
            .expect("de oai chunk");
    assert_eq!(oai_chunk, oai_chunk_rt);

    let emb_req = EmbeddingRequest {
        model: "embed".to_string(),
        input: serde_json::json!(["hello world"]),
        encoding_format: Some("float".to_string()),
        dimensions: Some(768),
        extra: Default::default(),
    };
    let emb_rt: EmbeddingRequest =
        serde_json::from_str(&serde_json::to_string(&emb_req).expect("ser emb")).expect("de emb");
    assert_eq!(emb_req, emb_rt);

    let tts_req = AudioSpeechRequest {
        model: "tts".to_string(),
        input: "Local native Rust router online.".to_string(),
        voice: "alloy".to_string(),
        response_format: Some("wav".to_string()),
        speed: Some(1.0),
        extra: Default::default(),
    };
    let tts_rt: AudioSpeechRequest =
        serde_json::from_str(&serde_json::to_string(&tts_req).expect("ser tts")).expect("de tts");
    assert_eq!(tts_req, tts_rt);

    // Anthropic Messages request/response + count_tokens with thinking, image, tool_use, tool_result.
    let anth_req = AnthropicMessagesRequest {
        model: "coder".to_string(),
        max_tokens: 2048,
        system: Some(AnthropicSystem::Blocks(vec![AnthropicSystemBlock {
            block_type: "text".to_string(),
            text: "You are a systems engineer.".to_string(),
        }])),
        messages: vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicContent::Blocks(vec![
                    AnthropicContentBlock::Text {
                        text: "Inspect screenshot".to_string(),
                    },
                    AnthropicContentBlock::Image {
                        source: AnthropicImageSource::Base64 {
                            media_type: "image/png".to_string(),
                            data: "AAAA".to_string(),
                        },
                    },
                ]),
            },
            AnthropicMessage {
                role: "assistant".to_string(),
                content: AnthropicContent::Blocks(vec![
                    AnthropicContentBlock::Thinking {
                        thinking: "Planning tool invocation.".to_string(),
                        signature: Some("sig-1".to_string()),
                    },
                    AnthropicContentBlock::ToolUse {
                        id: "toolu_01".to_string(),
                        name: "inspect_gpu".to_string(),
                        input: serde_json::json!({ "device": 0 }),
                    },
                ]),
            },
            AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicContent::Blocks(vec![AnthropicContentBlock::ToolResult {
                    tool_use_id: "toolu_01".to_string(),
                    content: Some(AnthropicToolResultContent::Text("12288 MiB".to_string())),
                    is_error: Some(false),
                }]),
            },
        ],
        tools: Some(vec![AnthropicTool {
            name: "inspect_gpu".to_string(),
            description: Some("Inspect GPU".to_string()),
            input_schema: serde_json::json!({ "type": "object" }),
        }]),
        tool_choice: Some(AnthropicToolChoice::Auto {
            disable_parallel_tool_use: Some(false),
        }),
        stream: Some(true),
        temperature: Some(0.1),
        top_p: None,
        top_k: None,
        stop_sequences: Some(vec!["STOP".to_string()]),
        thinking: Some(AnthropicThinkingConfig::Enabled {
            budget_tokens: Some(4096),
        }),
        metadata: Some(serde_json::json!({ "session": "qa-phase0" })),
    };
    let anth_req_rt: AnthropicMessagesRequest =
        serde_json::from_str(&serde_json::to_string(&anth_req).expect("ser anth req"))
            .expect("de anth req");
    assert_eq!(anth_req, anth_req_rt);

    let count_req = AnthropicCountTokensRequest {
        model: "coder".to_string(),
        system: Some(AnthropicSystem::Text("System".to_string())),
        messages: vec![AnthropicMessage {
            role: "user".to_string(),
            content: AnthropicContent::Text("Count me".to_string()),
        }],
        tools: None,
        thinking: Some(AnthropicThinkingConfig::Disabled),
    };
    let count_req_rt: AnthropicCountTokensRequest =
        serde_json::from_str(&serde_json::to_string(&count_req).expect("ser count req"))
            .expect("de count req");
    assert_eq!(count_req, count_req_rt);

    let count_resp = AnthropicCountTokensResponse { input_tokens: 42 };
    let count_resp_rt: AnthropicCountTokensResponse =
        serde_json::from_str(&serde_json::to_string(&count_resp).expect("ser count resp"))
            .expect("de count resp");
    assert_eq!(count_resp, count_resp_rt);

    // All 6 Anthropic SSE lifecycle events covering thinking + tool_use + text.
    let sse_events = vec![
        (
            "message_start",
            AnthropicSseEvent::MessageStart {
                message: AnthropicMessagesResponse {
                    id: "msg_qa_01".to_string(),
                    response_type: "message".to_string(),
                    role: "assistant".to_string(),
                    content: vec![],
                    model: "coder".to_string(),
                    stop_reason: None,
                    stop_sequence: None,
                    usage: AnthropicUsage {
                        input_tokens: 100,
                        output_tokens: 0,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: None,
                    },
                },
            },
        ),
        (
            "content_block_start",
            AnthropicSseEvent::ContentBlockStart {
                index: 0,
                content_block: AnthropicContentBlock::Thinking {
                    thinking: String::new(),
                    signature: None,
                },
            },
        ),
        (
            "content_block_delta",
            AnthropicSseEvent::ContentBlockDelta {
                index: 0,
                delta: AnthropicContentBlockDelta::ThinkingDelta {
                    thinking: "Evaluating schema...".to_string(),
                },
            },
        ),
        (
            "content_block_stop",
            AnthropicSseEvent::ContentBlockStop { index: 0 },
        ),
        (
            "content_block_start",
            AnthropicSseEvent::ContentBlockStart {
                index: 1,
                content_block: AnthropicContentBlock::ToolUse {
                    id: "toolu_qa_1".to_string(),
                    name: "inspect_gpu".to_string(),
                    input: serde_json::json!({}),
                },
            },
        ),
        (
            "content_block_delta",
            AnthropicSseEvent::ContentBlockDelta {
                index: 1,
                delta: AnthropicContentBlockDelta::InputJsonDelta {
                    partial_json: "{\"device\":0}".to_string(),
                },
            },
        ),
        (
            "content_block_stop",
            AnthropicSseEvent::ContentBlockStop { index: 1 },
        ),
        (
            "content_block_start",
            AnthropicSseEvent::ContentBlockStart {
                index: 2,
                content_block: AnthropicContentBlock::Text {
                    text: String::new(),
                },
            },
        ),
        (
            "content_block_delta",
            AnthropicSseEvent::ContentBlockDelta {
                index: 2,
                delta: AnthropicContentBlockDelta::TextDelta {
                    text: "Verified.".to_string(),
                },
            },
        ),
        (
            "content_block_stop",
            AnthropicSseEvent::ContentBlockStop { index: 2 },
        ),
        (
            "message_delta",
            AnthropicSseEvent::MessageDelta {
                delta: AnthropicMessageDeltaPayload {
                    stop_reason: Some(AnthropicStopReason::ToolUse),
                    stop_sequence: None,
                },
                usage: AnthropicMessageDeltaUsage { output_tokens: 37 },
            },
        ),
        ("message_stop", AnthropicSseEvent::MessageStop),
    ];

    for (expected_name, event) in sse_events {
        assert_eq!(event.event_name(), expected_name);
        let frame = event.to_sse_frame().expect("serialize SSE frame");
        assert!(frame.starts_with(&format!("event: {expected_name}\ndata: ")));
        assert!(frame.ends_with("\n\n"));

        let data_json = frame
            .lines()
            .nth(1)
            .and_then(|l| l.strip_prefix("data: "))
            .expect("SSE data line");
        let parsed: AnthropicSseEvent = serde_json::from_str(data_json).expect("reparse SSE event");
        assert_eq!(parsed, event);
    }
}

#[tokio::test]
async fn qa_gateway_and_agent_phase0_routers_and_offline_ui() {
    let gw_router = build_gateway_router(GatewayServerConfig {
        host: GATEWAY_DEFAULT_HOST.to_string(),
        port: GATEWAY_DEFAULT_PORT,
        local_agent_url: format!("http://{AGENT_DEFAULT_HOST}:{AGENT_DEFAULT_PORT}"),
        local_agent_token: None,
        grace_queue_timeout_secs: 20,
        ui_html: EMBEDDED_UI_HTML,
    });

    // GET / -> 302 redirect to /ui
    let root_resp = gw_router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).expect("req"))
        .await
        .expect("root resp");
    assert_eq!(root_resp.status(), StatusCode::FOUND);
    assert_eq!(
        root_resp
            .headers()
            .get(header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/ui")
    );

    // GET /ui -> 200 OK with strict Content-Security-Policy and 0 CDN/external asset URLs.
    let ui_resp = gw_router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ui")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("ui resp");
    assert_eq!(ui_resp.status(), StatusCode::OK);
    assert_eq!(
        ui_resp
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some(UI_CSP_HEADER)
    );
    let ui_bytes = ui_resp.into_body().collect().await.expect("body").to_bytes();
    let ui_html = std::str::from_utf8(&ui_bytes).expect("utf-8 ui html");
    assert!(ui_html.contains("InVRAM Switchboard"));

    let lower = ui_html.to_ascii_lowercase();
    for forbidden_cdn in [
        "cdn.jsdelivr.net",
        "unpkg.com",
        "cdnjs.cloudflare.com",
        "fonts.googleapis.com",
        "fonts.gstatic.com",
        "ajax.googleapis.com",
        "stackpath.bootstrapcdn.com",
        "cdn.tailwindcss.com",
        "<script src=",
        "<link rel=\"stylesheet\"",
        "@import",
    ] {
        assert!(
            !lower.contains(forbidden_cdn),
            "ui/index.html must not contain external CDN/asset reference `{forbidden_cdn}`"
        );
    }

    // Verify every `http://` or `https://` occurrence in ui/index.html is strictly an approved public URL.
    let mut scan = ui_html;
    while let Some(pos) = scan.find("http://").or_else(|| scan.find("https://")) {
        let rest = &scan[pos..];
        let end = rest
            .find(['"', '\'', '<', '>', ' ', '\n', '\r', ')'])
            .unwrap_or(rest.len());
        let url = &rest[..end];
        assert!(
            url == "https://invram.ai" || url == "https://huggingface.co/InVRAM-Labs",
            "unexpected external URL in ui/index.html: `{url}`"
        );
        scan = &rest[end..];
    }

    // GET /health -> 200 OK JSON GatewayHealthResponse
    let health_resp = gw_router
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
    let health_bytes = health_resp
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let gw_health: GatewayHealthResponse =
        serde_json::from_slice(&health_bytes).expect("parse GatewayHealthResponse");
    assert_eq!(gw_health.status, "ok");
    assert!(gw_health.pure_native_rust);
    assert!(!gw_health.python);

    // Unknown /api/* fallback routes return typed JSON 501.
    for (method, path) in [
        (Method::GET, "/api/unimplemented-future-route"),
        (Method::POST, "/api/reserved/unknown-endpoint"),
    ] {
        let resp = gw_router
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("reserved route resp");
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED, "route {path}");
        let body = resp.into_body().collect().await.expect("body").to_bytes();
        let api_err: ApiErrorResponse =
            serde_json::from_slice(&body).expect("parse ApiErrorResponse");
        assert_eq!(api_err.error.code, "not_implemented");
    }

    // Implemented Phase 2 read-only Gateway control routes respond 200 OK.
    for path in ["/api/presets", "/api/nodes", "/api/routing"] {
        let resp = gw_router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(path)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("phase2 route resp");
        assert_eq!(resp.status(), StatusCode::OK, "route {path}");
    }

    // Node Agent router GET /health returns 200 OK JSON AgentHealthResponse.
    let agent_router = build_agent_router(AgentServerConfig {
        host: AGENT_DEFAULT_HOST.to_string(),
        port: AGENT_DEFAULT_PORT,
        bearer_token: None,
        token_file: None,
        model_dirs: vec![],
        engram_dirs: vec![],
        invram_bin: None,
    })
    .expect("build agent router");

    let agent_health_resp = agent_router
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("agent health resp");
    assert_eq!(agent_health_resp.status(), StatusCode::OK);
    let agent_health_bytes = agent_health_resp
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let agent_health: AgentHealthResponse =
        serde_json::from_slice(&agent_health_bytes).expect("parse AgentHealthResponse");
    assert_eq!(agent_health.status, "ok");
    assert!(!agent_health.auth_required);
}

#[test]
fn qa_compiled_switchboard_binary_version_exits_zero() {
    let bin_path = env!("CARGO_BIN_EXE_switchboard");
    let out = Command::new(bin_path)
        .arg("--version")
        .output()
        .expect("execute switchboard --version");
    assert!(
        out.status.success(),
        "switchboard --version exited with {:?}",
        out.status
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("switchboard") && stdout.contains("Pure Native Rust, Zero Python"),
        "unexpected --version output: {stdout}"
    );

    let sub_out = Command::new(bin_path)
        .arg("version")
        .output()
        .expect("execute switchboard version");
    assert!(
        sub_out.status.success(),
        "switchboard version exited with {:?}",
        sub_out.status
    );
    let sub_stdout = String::from_utf8_lossy(&sub_out.stdout);
    assert!(
        sub_stdout.contains("switchboard") && sub_stdout.contains("Pure Native Rust, Zero Python"),
        "unexpected version subcommand output: {sub_stdout}"
    );
}

// This integration binary runs separately from the worker-spawning agent tests.
// Check actual loopback socket reuse as well as the process-wide allocator.
#[test]
fn qa_managed_port_reuse_on_loopback() {
    use switchboard_agent::port_pool::ManagedPortPool;

    let first = ManagedPortPool::new();
    let second = ManagedPortPool::new();
    let port = first.allocate().expect("available managed loopback port");
    assert!(second.reserve_specific(port).is_err());
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).expect("first bind");
    first.release(port);
    assert!(second.reserve_specific(port).is_err(), "socket is still occupied");
    drop(listener);
    assert_eq!(second.reserve_specific(port).expect("reclaim released port"), port);
    let _listener = std::net::TcpListener::bind(("127.0.0.1", port)).expect("second bind");
}
