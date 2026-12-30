//! Zero-dependency pure-Rust `stdio` MCP (Model Context Protocol) JSON-RPC 2.0
//! server (`switchboard mcp`) (`ORD-020`).
//!
//! - Uses `std::io::BufReader::new(std::io::stdin())` inside `tokio::task::spawn_blocking`
//!   so zero additional Tokio features or Cargo crates are required.
//! - Seamlessly supports **both** framing modes per incoming message and replies
//!   in the matching framing mode:
//!   1. LSP / MCP `Content-Length: <n>\r\n\r\n<json>` (capped at [`MAX_MCP_MESSAGE_BYTES`])
//!   2. Newline-delimited JSON-RPC (`{...}\n`, capped at [`MAX_MCP_MESSAGE_BYTES`])
//! - Exposes all 12 typed tools from [`crate::agent_control::mcp_tool_definitions`]
//!   forwarding `tools/call` cleanly to `POST <gateway_url>/api/agent/act`.

use std::io::{BufRead, BufReader, Write};

use serde_json::{json, Map, Value};
use switchboard_core::constants::SWITCHBOARD_VERSION;
use tokio::sync::mpsc;

use crate::agent_control::mcp_tool_definitions;
use crate::cli_ctl::{build_ctl_http_client, ctl_post_action, validate_gateway_url};

/// Hard cap on any single MCP JSON-RPC message payload (`4 MiB`) to prevent OOM.
pub const MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of header lines permitted in a single `Content-Length` frame.
const MAX_MCP_HEADER_LINES: usize = 32;

/// Maximum byte length permitted for a single header line (`8 KiB`).
const MAX_MCP_HEADER_LINE_BYTES: usize = 8 * 1024;

/// Supported MCP JSON-RPC wire framing modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpFraming {
    ContentLength,
    Newline,
}

#[derive(Debug)]
enum FrameReadError {
    InvalidRequest {
        framing: McpFraming,
        message: String,
        fatal: bool,
    },
    ParseError {
        framing: McpFraming,
        message: String,
    },
    Io,
}

enum IncomingFrame {
    Message {
        framing: McpFraming,
        payload: String,
    },
    Error(FrameReadError),
}

/// Run the native `stdio` MCP server targeting `gateway_url`.
pub async fn run_mcp_stdio(gateway_url: String) -> Result<(), String> {
    let normalized = validate_gateway_url(&gateway_url)?;
    let reader = BufReader::new(std::io::stdin());
    let writer = std::io::stdout();
    run_mcp_io(normalized, reader, writer).await
}

/// Core testable MCP I/O loop accepting any `BufRead` + `Write` pair.
pub async fn run_mcp_io<R, W>(gateway_url: String, reader: R, mut writer: W) -> Result<(), String>
where
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    let normalized = validate_gateway_url(&gateway_url)?;
    let http = build_ctl_http_client();

    let (tx, mut rx) = mpsc::channel::<IncomingFrame>(16);
    let reader_task = tokio::task::spawn_blocking(move || {
        let mut r = reader;
        loop {
            match read_next_mcp_frame(&mut r) {
                Ok(Some((framing, payload))) => {
                    if tx
                        .blocking_send(IncomingFrame::Message { framing, payload })
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    let fatal = matches!(
                        err,
                        FrameReadError::InvalidRequest { fatal: true, .. } | FrameReadError::Io
                    );
                    let _ = tx.blocking_send(IncomingFrame::Error(err));
                    if fatal {
                        break;
                    }
                }
            }
        }
    });

    while let Some(frame) = rx.recv().await {
        match frame {
            IncomingFrame::Message { framing, payload } => {
                if let Some(reply) = handle_mcp_request(&http, &normalized, &payload).await {
                    write_mcp_frame(&mut writer, framing, &reply)
                        .map_err(|err| format!("failed writing MCP response: {err}"))?;
                }
            }
            IncomingFrame::Error(FrameReadError::InvalidRequest {
                framing,
                message,
                fatal,
            }) => {
                let err_val = jsonrpc_error(Value::Null, -32600, &message);
                let _ = write_mcp_frame(&mut writer, framing, &err_val);
                if fatal {
                    break;
                }
            }
            IncomingFrame::Error(FrameReadError::ParseError { framing, message }) => {
                let err_val = jsonrpc_error(Value::Null, -32700, &message);
                let _ = write_mcp_frame(&mut writer, framing, &err_val);
            }
            IncomingFrame::Error(FrameReadError::Io) => {
                break;
            }
        }
    }

    let _ = reader_task.await;
    Ok(())
}

/// Process a single raw JSON-RPC 2.0 MCP message and return an optional JSON-RPC response.
///
/// Notifications (messages omitting `"id"`) return `None` (strictly silent).
pub async fn handle_mcp_request(
    http: &reqwest::Client,
    gateway_url: &str,
    raw_json: &str,
) -> Option<Value> {
    let msg: Value = match serde_json::from_str(raw_json) {
        Ok(val) => val,
        Err(err) => {
            return Some(jsonrpc_error(
                Value::Null,
                -32700,
                &format!("parse error: {err}"),
            ));
        }
    };

    let Some(obj) = msg.as_object() else {
        return Some(jsonrpc_error(
            Value::Null,
            -32600,
            "invalid JSON-RPC request: expected JSON object",
        ));
    };

    // Notifications omit `id` — never emit a response for them.
    let id = obj.get("id").cloned()?;

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(jsonrpc_error(id, -32600, "missing `method` string"));
    };

    match method {
        "initialize" => Some(jsonrpc_ok(
            id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "invram-switchboard",
                    "version": SWITCHBOARD_VERSION
                }
            }),
        )),
        "ping" => Some(jsonrpc_ok(id, json!({}))),
        "tools/list" => Some(jsonrpc_ok(
            id,
            json!({
                "tools": mcp_tool_definitions()
            }),
        )),
        "tools/call" => {
            let params = obj.get("params").and_then(Value::as_object);
            let Some(tool_name) = params.and_then(|p| p.get("name")).and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    id,
                    -32602,
                    "`tools/call` requires `params.name`",
                ));
            };
            let args = params
                .and_then(|p| p.get("arguments"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();

            let (result_json, is_error) =
                dispatch_mcp_tool_call(http, gateway_url, tool_name, &args).await;
            let text = serde_json::to_string_pretty(&result_json)
                .unwrap_or_else(|_| result_json.to_string());

            Some(jsonrpc_ok(
                id,
                json!({
                    "content": [
                        {
                            "type": "text",
                            "text": text
                        }
                    ],
                    "isError": is_error
                }),
            ))
        }
        other => Some(jsonrpc_error(
            id,
            -32601,
            &format!("method `{other}` not found"),
        )),
    }
}

/// Map one of the 12 typed MCP tool calls to a `POST /api/agent/act` request payload.
pub fn map_mcp_tool_to_action(
    tool_name: &str,
    args: &Map<String, Value>,
) -> Result<Value, String> {
    let mut payload = args.clone();
    let action = match tool_name {
        "switchboard_status" => "status",
        "switchboard_list_models" => "list_models",
        "switchboard_preflight_model" => "preflight",
        "switchboard_load_model" => "load",
        "switchboard_unload_model" => "unload",
        "switchboard_park_or_wake_model" => {
            let op = args
                .get("operation")
                .or_else(|| args.get("mode"))
                .or_else(|| args.get("action"))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase());
            match op.as_deref() {
                Some("park") => "park",
                Some("wake") => "wake",
                other => {
                    return Err(format!(
                        "`switchboard_park_or_wake_model` requires `operation` = \"park\" or \"wake\" (got {other:?})"
                    ));
                }
            }
        }
        "switchboard_set_model_settings" => "set_model_settings",
        "switchboard_set_global_mode" | "switchboard_set_mode" => "set_mode",
        "switchboard_bind_role" => "bind_role",
        "switchboard_manage_profiles" => {
            let op = args
                .get("operation")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase());
            match op.as_deref() {
                Some("list") => "list_profiles",
                Some("save") => "save_profile",
                Some("activate") => "activate_profile",
                Some("delete") => "delete_profile",
                other => {
                    return Err(format!(
                        "`switchboard_manage_profiles` requires `operation` = \"list\"|\"save\"|\"activate\"|\"delete\" (got {other:?})"
                    ));
                }
            }
        }
        "switchboard_pause_or_resume_gpus" => {
            let op = args
                .get("operation")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase());
            match op.as_deref() {
                Some("pause") => "pause",
                Some("resume") => "resume",
                other => {
                    return Err(format!(
                        "`switchboard_pause_or_resume_gpus` requires `operation` = \"pause\" or \"resume\" (got {other:?})"
                    ));
                }
            }
        }
        "switchboard_manage_remote_nodes" => {
            let op = args
                .get("operation")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase().replace('-', "_"));
            match op.as_deref() {
                Some("list") => "list_nodes",
                Some("discover_tailscale") => "discover_tailscale",
                Some("add") => "add_node",
                Some("remove" | "delete") => "remove_node",
                other => {
                    return Err(format!(
                        "`switchboard_manage_remote_nodes` requires `operation` = \"list\"|\"discover_tailscale\"|\"add\"|\"remove\" (got {other:?})"
                    ));
                }
            }
        }
        unknown => {
            return Err(format!("unknown Switchboard MCP tool `{unknown}`"));
        }
    };

    payload.remove("operation");
    payload.insert("action".to_string(), Value::String(action.to_string()));
    Ok(Value::Object(payload))
}

async fn dispatch_mcp_tool_call(
    http: &reqwest::Client,
    gateway_url: &str,
    tool_name: &str,
    args: &Map<String, Value>,
) -> (Value, bool) {
    let payload = match map_mcp_tool_to_action(tool_name, args) {
        Ok(p) => p,
        Err(msg) => {
            return (json!({ "ok": false, "error": msg }), true);
        }
    };

    match ctl_post_action(http, gateway_url, &payload).await {
        Ok(val) => (val, false),
        Err(err) => (json!({ "ok": false, "error": err }), true),
    }
}

fn read_bounded_line(
    reader: &mut impl BufRead,
    max_bytes: usize,
) -> Result<Option<(Vec<u8>, bool)>, std::io::Error> {
    let mut out = Vec::new();
    let mut truncated = false;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if out.is_empty() && !truncated {
                return Ok(None);
            }
            return Ok(Some((out, truncated)));
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if !truncated {
                if out.len().saturating_add(take) <= max_bytes {
                    out.extend_from_slice(&available[..take]);
                } else {
                    truncated = true;
                }
            }
            reader.consume(take);
            return Ok(Some((out, truncated)));
        }

        let len = available.len();
        if !truncated {
            if out.len().saturating_add(len) <= max_bytes {
                out.extend_from_slice(available);
            } else {
                truncated = true;
            }
        }
        reader.consume(len);
    }
}

fn read_next_mcp_frame(
    reader: &mut impl BufRead,
) -> Result<Option<(McpFraming, String)>, FrameReadError> {
    let first_line = loop {
        let Some((raw, truncated)) =
            read_bounded_line(reader, MAX_MCP_MESSAGE_BYTES).map_err(|_| FrameReadError::Io)?
        else {
            return Ok(None);
        };
        if truncated {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::Newline,
                message: format!(
                    "MCP message exceeds maximum permitted size of {MAX_MCP_MESSAGE_BYTES} bytes"
                ),
                fatal: false,
            });
        }
        if raw.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        break raw;
    };

    let first_trimmed = String::from_utf8(first_line).map_err(|_| FrameReadError::ParseError {
        framing: McpFraming::Newline,
        message: "non-UTF-8 MCP input".to_string(),
    })?;
    let trimmed = first_trimmed.trim();

    // Mode 2: Newline-delimited JSON-RPC
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Ok(Some((McpFraming::Newline, trimmed.to_string())));
    }

    // Mode 1: Content-Length header framed LSP / MCP message
    let mut content_length: Option<usize> = None;
    let mut header_count = 0usize;

    let mut parse_header = |line: &str| -> Result<(), FrameReadError> {
        if line.len() > MAX_MCP_HEADER_LINE_BYTES {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: "MCP header line exceeds maximum length".to_string(),
                fatal: true,
            });
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: format!("malformed MCP header line `{line}`"),
                fatal: true,
            });
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            let parsed_len = val.trim().parse::<usize>().map_err(|_| {
                FrameReadError::InvalidRequest {
                    framing: McpFraming::ContentLength,
                    message: format!("invalid Content-Length value `{}`", val.trim()),
                    fatal: true,
                }
            })?;
            if let Some(prev) = content_length {
                if prev != parsed_len {
                    return Err(FrameReadError::InvalidRequest {
                        framing: McpFraming::ContentLength,
                        message: "conflicting duplicate Content-Length headers".to_string(),
                        fatal: true,
                    });
                }
            }
            content_length = Some(parsed_len);
        }
        Ok(())
    };

    header_count += 1;
    parse_header(trimmed)?;

    loop {
        let Some((raw_hdr, truncated)) =
            read_bounded_line(reader, MAX_MCP_HEADER_LINE_BYTES).map_err(|_| FrameReadError::Io)?
        else {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: "unexpected EOF inside MCP header block".to_string(),
                fatal: true,
            });
        };
        if truncated {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: "MCP header line exceeds maximum length".to_string(),
                fatal: true,
            });
        }
        let hdr_str =
            String::from_utf8(raw_hdr).map_err(|_| FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: "non-UTF-8 MCP header".to_string(),
                fatal: true,
            })?;
        let hdr_trimmed = hdr_str.trim();
        if hdr_trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_MCP_HEADER_LINES {
            return Err(FrameReadError::InvalidRequest {
                framing: McpFraming::ContentLength,
                message: "too many MCP headers".to_string(),
                fatal: true,
            });
        }
        parse_header(hdr_trimmed)?;
    }

    let Some(len) = content_length else {
        return Err(FrameReadError::InvalidRequest {
            framing: McpFraming::ContentLength,
            message: "missing Content-Length header".to_string(),
            fatal: true,
        });
    };

    if len == 0 || len > MAX_MCP_MESSAGE_BYTES {
        return Err(FrameReadError::InvalidRequest {
            framing: McpFraming::ContentLength,
            message: format!(
                "Content-Length {len} is outside permitted range 1..={MAX_MCP_MESSAGE_BYTES}"
            ),
            fatal: true,
        });
    }

    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).map_err(|_| FrameReadError::Io)?;
    let payload = String::from_utf8(body).map_err(|_| FrameReadError::ParseError {
        framing: McpFraming::ContentLength,
        message: "non-UTF-8 MCP JSON body".to_string(),
    })?;

    Ok(Some((McpFraming::ContentLength, payload)))
}

fn write_mcp_frame(
    writer: &mut impl Write,
    framing: McpFraming,
    value: &Value,
) -> std::io::Result<()> {
    let encoded = serde_json::to_string(value)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    match framing {
        McpFraming::ContentLength => {
            write!(
                writer,
                "Content-Length: {}\r\n\r\n{}",
                encoded.len(),
                encoded
            )?;
        }
        McpFraming::Newline => {
            writeln!(writer, "{encoded}")?;
        }
    }
    writer.flush()
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    struct SharedWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn maps_all_twelve_mcp_tools_cleanly() {
        let cases: &[(&str, Value, &str)] = &[
            ("switchboard_status", json!({}), "status"),
            ("switchboard_list_models", json!({"node_id": "local"}), "list_models"),
            ("switchboard_preflight_model", json!({"model": "qwen.g8d", "gpus": [0, 1], "max_seq_len": "auto"}), "preflight"),
            ("switchboard_load_model", json!({"model": "qwen.g8d", "gpus": [0, 1], "max_seq_len": "auto"}), "load"),
            ("switchboard_unload_model", json!({"target": "all"}), "unload"),
            ("switchboard_park_or_wake_model", json!({"operation": "park", "target": "default"}), "park"),
            ("switchboard_park_or_wake_model", json!({"operation": "wake", "target": "default"}), "wake"),
            ("switchboard_set_model_settings", json!({"thinking_enabled": false}), "set_model_settings"),
            ("switchboard_set_global_mode", json!({"ui_mode": "dev", "cascade": true, "cascade_threshold": 0.85, "cascade_max_ms": 5, "cascade_two_stop": true, "cascade_stop1_pct": 33, "cascade_stop2_pct": 50}), "set_mode"),
            ("switchboard_bind_role", json!({"role": "coder", "target": "w-1"}), "bind_role"),
            ("switchboard_manage_profiles", json!({"operation": "list"}), "list_profiles"),
            ("switchboard_manage_profiles", json!({"operation": "save", "name": "Coding"}), "save_profile"),
            ("switchboard_manage_profiles", json!({"operation": "activate", "profile": "Coding"}), "activate_profile"),
            ("switchboard_manage_profiles", json!({"operation": "delete", "profile": "Coding"}), "delete_profile"),
            ("switchboard_pause_or_resume_gpus", json!({"operation": "pause"}), "pause"),
            ("switchboard_pause_or_resume_gpus", json!({"operation": "resume"}), "resume"),
            ("switchboard_manage_remote_nodes", json!({"operation": "list"}), "list_nodes"),
            ("switchboard_manage_remote_nodes", json!({"operation": "discover_tailscale"}), "discover_tailscale"),
            ("switchboard_manage_remote_nodes", json!({"operation": "add", "name": "rig", "transport": "lan"}), "add_node"),
            ("switchboard_manage_remote_nodes", json!({"operation": "remove", "node_id": "rig"}), "remove_node"),
        ];
        for (tool, args, expected_action) in cases {
            let mapped = map_mcp_tool_to_action(tool, args.as_object().unwrap()).unwrap();
            assert_eq!(mapped["action"], *expected_action, "tool {tool}");
            assert!(mapped.get("operation").is_none());
        }
        assert!(map_mcp_tool_to_action("unknown_tool", &Map::new()).is_err());
    }

    #[tokio::test]
    async fn mcp_io_supports_newline_and_content_length_and_rejects_oversized() {
        // 1. Newline-delimited JSON-RPC: initialize + notification (silent) + ping + tools/list
        let newline_in = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n"
        );
        let out_buf = Arc::new(Mutex::new(Vec::new()));
        run_mcp_io(
            "http://127.0.0.1:8088".to_string(),
            Cursor::new(newline_in.as_bytes().to_vec()),
            SharedWriter(Arc::clone(&out_buf)),
        )
        .await
        .expect("newline mcp ok");

        let out_text = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = out_text.lines().collect();
        // Exactly 3 replies (notification emitted nothing!).
        assert_eq!(lines.len(), 3);
        let r1: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r1["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(r1["result"]["serverInfo"]["name"], "invram-switchboard");
        let r2: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(r2["id"], 2);
        assert_eq!(r2["result"], json!({}));
        let r3: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(r3["id"], 3);
        assert_eq!(r3["result"]["tools"].as_array().unwrap().len(), 12);

        // 2. Content-Length framed JSON-RPC
        let body = "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}";
        let framed = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
        let out_framed = Arc::new(Mutex::new(Vec::new()));
        run_mcp_io(
            "http://127.0.0.1:8088".to_string(),
            Cursor::new(framed.into_bytes()),
            SharedWriter(Arc::clone(&out_framed)),
        )
        .await
        .expect("framed mcp ok");
        let framed_text = String::from_utf8(out_framed.lock().unwrap().clone()).unwrap();
        assert!(framed_text.starts_with("Content-Length: "));
        let (_, json_part) = framed_text.split_once("\r\n\r\n").unwrap();
        let parsed: Value = serde_json::from_str(json_part).unwrap();
        assert_eq!(parsed["id"], 7);
        assert_eq!(parsed["result"], json!({}));

        // 3. Oversized Content-Length (> 4 MiB) rejected cleanly with -32600 without OOM
        let huge = format!("Content-Length: {}\r\n\r\n", MAX_MCP_MESSAGE_BYTES + 1);
        let out_err = Arc::new(Mutex::new(Vec::new()));
        run_mcp_io(
            "http://127.0.0.1:8088".to_string(),
            Cursor::new(huge.into_bytes()),
            SharedWriter(Arc::clone(&out_err)),
        )
        .await
        .expect("oversized rejected cleanly");
        let err_text = String::from_utf8(out_err.lock().unwrap().clone()).unwrap();
        let (_, err_json) = err_text.split_once("\r\n\r\n").unwrap();
        let err_parsed: Value = serde_json::from_str(err_json).unwrap();
        assert_eq!(err_parsed["error"]["code"], -32600);
    }
}
