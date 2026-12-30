//! OpenAI-compatible `:8088` handlers (`GET /v1/models`, `POST /v1/chat/completions`,
//! `POST /v1/embeddings`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`)
//! (`REQ-06`, `REQ-07`, `REQ-10`, `REQ-17`..`REQ-19`).

use std::collections::HashSet;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use switchboard_core::openai::{
    AudioSpeechRequest, ChatCompletionRequest, ChatCompletionResponse, EmbeddingRequest,
    OpenAiModelEntry, OpenAiModelsResponse,
};
use switchboard_core::routing::SlotAlias;
use switchboard_core::SwitchboardError;

use crate::smart_router::extract_openai_signals;
use crate::state::{gateway_error_response, unix_timestamp_secs, GatewayState, InFlightGuard};

/// `GET /v1/models` — returns merged bound slot aliases and healthy deployed workers.
pub async fn list_models(State(state): State<GatewayState>) -> Json<OpenAiModelsResponse> {
    if state.has_no_workers() {
        state.sync_all_nodes().await;
    }

    let created = unix_timestamp_secs();
    let (slots, workers) = state.list_models_snapshot();
    let mut data = Vec::new();
    let mut seen_ids = HashSet::new();

    if !slots.is_empty() || !workers.is_empty() {
        let switchboard_root = slots
            .iter()
            .find(|b| b.slot == SlotAlias::Default)
            .map(|b| b.model_name.clone())
            .or_else(|| workers.first().map(|w| w.model_name.clone()))
            .or_else(|| slots.first().map(|b| b.model_name.clone()));
        seen_ids.insert("switchboard".to_string());
        data.push(OpenAiModelEntry {
            id: "switchboard".to_string(),
            object: "model".to_string(),
            created,
            owned_by: "invram-switchboard".to_string(),
            root: switchboard_root,
            slot: Some("default".to_string()),
            provider: None,
        });
    }

    for binding in slots {
        let slot_id = binding.slot.as_str().to_string();
        if seen_ids.insert(slot_id.clone()) {
            data.push(OpenAiModelEntry {
                id: slot_id.clone(),
                object: "model".to_string(),
                created,
                owned_by: "invram-switchboard".to_string(),
                root: Some(binding.model_name.clone()),
                slot: Some(slot_id),
                provider: None,
            });
        }
    }

    for worker in workers {
        if seen_ids.insert(worker.model_name.clone()) {
            data.push(OpenAiModelEntry {
                id: worker.model_name.clone(),
                object: "model".to_string(),
                created,
                owned_by: "invram-switchboard".to_string(),
                root: Some(worker.worker_id.clone()),
                slot: worker.slot.map(|s| s.as_str().to_string()),
                provider: Some(worker.provider.as_str().to_string()),
            });
        }
    }

    Json(OpenAiModelsResponse {
        object: "list".to_string(),
        data,
    })
}

/// `POST /v1/chat/completions` — Smart-Switch routed SSE streaming and
/// non-streaming passthrough holding `Arc<WorkerTarget>` + `InFlightGuard` for
/// zero-drop hot-swap (`REQ-06`, `REQ-10`, `REQ-17`..`REQ-19`).
pub async fn chat_completions(
    State(state): State<GatewayState>,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Response {
    let signals = extract_openai_signals(&req);
    let resolved = match state
        .resolve_target_with_signals(&req.model, "/v1/chat/completions", None, &signals)
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };

    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;
    state.record_slot_context_prefix(
        resolved.decision.resolved_slot,
        req.messages.clone(),
        req.tools.clone(),
    );
    let is_stream = req.stream.unwrap_or(false);
    let expects_json_response = req
        .response_format
        .as_ref()
        .and_then(|rf| rf.get("type"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|t| matches!(t, "json_object" | "json_schema"));
    req.model = target.model_name.clone();
    state.apply_enforced_generation_settings(&target.worker_id, &target.model_name, &mut req);

    let started = Instant::now();
    let upstream = match state
        .worker_post(&target, "/v1/chat/completions")
        .json(&req)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "upstream_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "worker `{}` chat request failed: {err}",
                target.worker_id
            )));
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        let body = upstream.bytes().await.unwrap_or_default();
        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            started.elapsed().as_millis() as u64,
            None,
            None,
            &format!("http_{}", status.as_u16()),
        );
        return forward_raw_error(status, body);
    }

    if is_stream {
        let byte_stream = upstream.bytes_stream();
        // Move `guard` (which pins `Arc<WorkerTarget>` and tracks `in_flight`)
        // into the response stream so it lives until the SSE stream ends, and
        // record rolling TTFT/tok/s + RoutingFeedEntry latency on completion.
        let tracker = StreamMetricsTracker {
            stream: byte_stream,
            _guard: guard,
            state: state.clone(),
            worker_id: target.worker_id.clone(),
            feed_id,
            started,
            first_byte_ms: None,
            chunks: 0,
            finished: false,
        };
        let tracked = futures_util::stream::unfold(tracker, |mut st| async move {
            match st.stream.next().await {
                Some(Ok(chunk)) => {
                    if !chunk.is_empty() {
                        st.first_byte_ms
                            .get_or_insert_with(|| st.started.elapsed().as_millis() as f64);
                        st.chunks = st.chunks.saturating_add(1);
                    }
                    Some((Ok(chunk), st))
                }
                Some(Err(err)) => {
                    st.record_final("stream_error");
                    Some((Err(err), st))
                }
                None => {
                    st.record_final("ok");
                    None
                }
            }
        });

        let mut response = Response::new(Body::from_stream(tracked));
        *response.status_mut() = StatusCode::OK;
        let headers = response.headers_mut();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(
            header::HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
        response
    } else {
        let body = match upstream.bytes().await {
            Ok(bytes) => bytes,
            Err(err) => {
                state.record_request_completion(
                    &target.worker_id,
                    &feed_id,
                    started.elapsed().as_millis() as u64,
                    None,
                    None,
                    "read_error",
                );
                return gateway_error_response(SwitchboardError::Upstream(format!(
                    "failed to read worker `{}` response body: {err}",
                    target.worker_id
                )));
            }
        };
        drop(guard);

        let body = if expects_json_response {
            sanitize_chat_completion_json_body(body)
        } else {
            body
        };

        let elapsed_ms = started.elapsed().as_millis() as u64;
        let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
        let tok_per_sec = serde_json::from_slice::<ChatCompletionResponse>(&body)
            .ok()
            .and_then(|parsed| parsed.usage)
            .filter(|u| u.completion_tokens > 0)
            .map(|u| f64::from(u.completion_tokens) / elapsed_secs);

        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            elapsed_ms,
            Some(elapsed_ms as f64),
            tok_per_sec,
            "ok",
        );

        let mut response = (StatusCode::OK, body).into_response();
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        response
    }
}

struct StreamMetricsTracker<S> {
    stream: S,
    _guard: InFlightGuard,
    state: GatewayState,
    worker_id: String,
    feed_id: String,
    started: Instant,
    first_byte_ms: Option<f64>,
    chunks: u32,
    finished: bool,
}

impl<S> StreamMetricsTracker<S> {
    fn record_final(&mut self, status: &str) {
        if self.finished {
            return;
        }
        self.finished = true;
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        let elapsed_secs = self.started.elapsed().as_secs_f64().max(1e-6);
        let tps = if self.chunks > 0 {
            Some(f64::from(self.chunks) / elapsed_secs)
        } else {
            None
        };
        self.state.record_request_completion(
            &self.worker_id,
            &self.feed_id,
            elapsed_ms,
            self.first_byte_ms,
            tps,
            status,
        );
    }
}

impl<S> Drop for StreamMetricsTracker<S> {
    fn drop(&mut self) {
        self.record_final("ok");
    }
}

/// `POST /v1/embeddings` — routes deterministically to `SlotAlias::Embed` (`REQ-07`).
pub async fn embeddings(
    State(state): State<GatewayState>,
    Json(mut req): Json<EmbeddingRequest>,
) -> Response {
    let resolved = match state
        .resolve_target_with_signals(
            &req.model,
            "/v1/embeddings",
            Some(SlotAlias::Embed),
            &Default::default(),
        )
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };
    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;

    req.model = target.model_name.clone();
    let started = Instant::now();
    let upstream = match state
        .worker_post(&target, "/v1/embeddings")
        .json(&req)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "upstream_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "embeddings worker `{}` failed: {err}",
                target.worker_id
            )));
        }
    };

    let status = upstream.status();
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let body = match upstream.bytes().await {
        Ok(bytes) => bytes,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "read_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed to read embeddings response: {err}"
            )));
        }
    };
    drop(guard);
    state.record_request_completion(
        &target.worker_id,
        &feed_id,
        started.elapsed().as_millis() as u64,
        None,
        None,
        if status.is_success() { "ok" } else { "error" },
    );

    let mut response = (status, body).into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    response
}

/// `POST /v1/audio/speech` — routes deterministically to `SlotAlias::Tts` and
/// streams binary audio preserving upstream `Content-Type` (`REQ-07`).
pub async fn audio_speech(
    State(state): State<GatewayState>,
    Json(mut req): Json<AudioSpeechRequest>,
) -> Response {
    let resolved = match state
        .resolve_target_with_signals(
            &req.model,
            "/v1/audio/speech",
            Some(SlotAlias::Tts),
            &Default::default(),
        )
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };
    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;

    req.model = target.model_name.clone();
    let started = Instant::now();
    let upstream = match state
        .worker_post(&target, "/v1/audio/speech")
        .json(&req)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "upstream_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "tts worker `{}` failed: {err}",
                target.worker_id
            )));
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        let body = upstream.bytes().await.unwrap_or_default();
        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            started.elapsed().as_millis() as u64,
            None,
            None,
            "error",
        );
        return forward_raw_error(status, body);
    }

    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("audio/mpeg"));

    let tracker = StreamMetricsTracker {
        stream: upstream.bytes_stream(),
        _guard: guard,
        state: state.clone(),
        worker_id: target.worker_id.clone(),
        feed_id,
        started,
        first_byte_ms: None,
        chunks: 0,
        finished: false,
    };
    let tracked = futures_util::stream::unfold(tracker, |mut st| async move {
        match st.stream.next().await {
            Some(Ok(chunk)) => {
                if !chunk.is_empty() {
                    st.first_byte_ms
                        .get_or_insert_with(|| st.started.elapsed().as_millis() as f64);
                }
                Some((Ok(chunk), st))
            }
            Some(Err(err)) => {
                st.record_final("stream_error");
                Some((Err(err), st))
            }
            None => {
                st.record_final("ok");
                None
            }
        }
    });

    let mut response = Response::new(Body::from_stream(tracked));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    response
}

/// `POST /v1/audio/transcriptions` — routes deterministically to `SlotAlias::Stt`
/// forwarding raw `multipart/form-data` body and `Content-Type` boundary (`REQ-07`).
pub async fn audio_transcriptions(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let requested_model = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|ct| parse_multipart_model_field(ct, &body))
        .unwrap_or_else(|| "stt".to_string());
    let resolved = match state
        .resolve_target_with_signals(
            &requested_model,
            "/v1/audio/transcriptions",
            Some(SlotAlias::Stt),
            &Default::default(),
        )
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };
    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;

    let started = Instant::now();
    let mut req_builder = state.worker_post(&target, "/v1/audio/transcriptions").body(body);
    if let Some(ct) = headers.get(header::CONTENT_TYPE) {
        req_builder = req_builder.header(header::CONTENT_TYPE, ct.clone());
    }

    let upstream = match req_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "upstream_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "stt worker `{}` failed: {err}",
                target.worker_id
            )));
        }
    };

    let status = upstream.status();
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let resp_bytes = match upstream.bytes().await {
        Ok(bytes) => bytes,
        Err(err) => {
            state.record_request_completion(
                &target.worker_id,
                &feed_id,
                started.elapsed().as_millis() as u64,
                None,
                None,
                "read_error",
            );
            return gateway_error_response(SwitchboardError::Upstream(format!(
                "failed to read stt response: {err}"
            )));
        }
    };
    drop(guard);
    state.record_request_completion(
        &target.worker_id,
        &feed_id,
        started.elapsed().as_millis() as u64,
        None,
        None,
        if status.is_success() { "ok" } else { "error" },
    );

    let mut response = (status, resp_bytes).into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    response
}

fn parse_multipart_model_field(content_type: &str, body: &[u8]) -> Option<String> {
    let boundary = content_type.split(';').find_map(|param| {
        let trimmed = param.trim();
        let (k, v) = trimmed.split_once('=')?;
        if k.trim().eq_ignore_ascii_case("boundary") {
            let val = v.trim().trim_matches('"');
            if !val.is_empty() && val.len() <= 200 {
                return Some(val);
            }
        }
        None
    })?;

    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], delim_bytes) {
        let after_delim = pos + rel + delim_bytes.len();
        if body[after_delim..].starts_with(b"--") {
            break;
        }
        let part_start = if body[after_delim..].starts_with(b"\r\n") {
            after_delim + 2
        } else if body[after_delim..].starts_with(b"\n") {
            after_delim + 1
        } else {
            pos = after_delim;
            continue;
        };
        let Some(next_rel) = find_bytes(&body[part_start..], delim_bytes) else {
            break;
        };
        let part = &body[part_start..part_start + next_rel];
        pos = part_start + next_rel;

        let (headers_bytes, value_bytes) = if let Some(sep) = find_bytes(part, b"\r\n\r\n") {
            (&part[..sep], &part[sep + 4..])
        } else if let Some(sep) = find_bytes(part, b"\n\n") {
            (&part[..sep], &part[sep + 2..])
        } else {
            continue;
        };
        let headers_str = String::from_utf8_lossy(headers_bytes);
        let is_model_part = headers_str.lines().any(|line| {
            let lower = line.to_ascii_lowercase();
            lower.starts_with("content-disposition:")
                && (lower.contains("name=\"model\"") || lower.contains("name=model"))
        });
        if is_model_part {
            let trimmed_bytes = value_bytes
                .strip_suffix(b"\r\n")
                .or_else(|| value_bytes.strip_suffix(b"\n"))
                .unwrap_or(value_bytes);
            if let Ok(val) = std::str::from_utf8(trimmed_bytes) {
                let model = val.trim();
                if !model.is_empty() && model.len() <= 128 {
                    return Some(model.to_string());
                }
            }
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Non-destructive Zero-JSON-Error sanitizer for non-streaming structured JSON
/// chat completions (`ORD-023`).
///
/// - Leaves already-valid JSON untouched (`None`).
/// - Otherwise strips leading `<think>...</think>` reasoning block(s) and outer
///   markdown ```` ```json ... ``` ```` / ```` ``` ... ``` ```` fences **only**
///   when the extracted body parses as valid [`serde_json::Value`].
#[must_use]
pub fn sanitize_json_response_content(raw: &str) -> Option<String> {
    if serde_json::from_str::<serde_json::Value>(raw).is_ok() {
        return None;
    }

    let mut s = raw.trim();
    loop {
        let trimmed = s.trim_start();
        if trimmed
            .as_bytes()
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"<think>"))
        {
            let after_close = trimmed.get(7..).and_then(|after_open| {
                let close_idx = find_ascii_case_insensitive(after_open, "</think>")?;
                after_open.get(close_idx + 8..)
            });
            if let Some(rest) = after_close {
                s = rest.trim();
                continue;
            }
        }
        s = trimmed.trim();
        break;
    }

    if let Some(rest) = s.strip_prefix("```") {
        let after_header = if let Some((header, body)) = rest.split_once('\n') {
            let lang = header.trim();
            if lang.is_empty() || lang.eq_ignore_ascii_case("json") {
                body
            } else {
                rest
            }
        } else {
            rest
        };
        if let Some(inner) = after_header.trim_end().strip_suffix("```") {
            s = inner.trim();
        }
    }

    if s != raw && serde_json::from_str::<serde_json::Value>(s).is_ok() {
        Some(s.to_string())
    } else {
        None
    }
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() || !needle.is_ascii() {
        return None;
    }
    h.windows(n.len())
        .position(|w| w.eq_ignore_ascii_case(n))
}

fn sanitize_chat_completion_json_body(body: Bytes) -> Bytes {
    let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return body;
    };
    let mut modified = false;
    if let Some(choices) = val.get_mut("choices").and_then(serde_json::Value::as_array_mut) {
        for choice in choices {
            if let Some(content) = choice
                .get_mut("message")
                .and_then(|m| m.get_mut("content"))
            {
                if let Some(raw_text) = content.as_str() {
                    if let Some(cleaned) = sanitize_json_response_content(raw_text) {
                        *content = serde_json::Value::String(cleaned);
                        modified = true;
                    }
                }
            }
        }
    }
    if !modified {
        return body;
    }
    serde_json::to_vec(&val).map(Bytes::from).unwrap_or(body)
}

fn forward_raw_error(status: StatusCode, body: Bytes) -> Response {
    if serde_json::from_slice::<serde_json::Value>(&body).is_ok() {
        let mut resp = (status, body).into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        return resp;
    }
    let text = String::from_utf8_lossy(&body).to_string();
    gateway_error_response(SwitchboardError::Upstream(format!(
        "upstream returned HTTP {status}: {text}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_json_response_content_strips_think_and_fences_only_when_valid_json() {
        // Already-valid JSON stays untouched byte-for-byte (`None`).
        assert_eq!(sanitize_json_response_content(r#"{"ok": true, "n": 1}"#), None);
        assert_eq!(sanitize_json_response_content(r#"[1, 2, 3]"#), None);

        // Leading <think>...</think> stripped.
        let with_think = "<think>Let me verify schema fields.</think>\n{\"status\":\"ok\"}";
        assert_eq!(
            sanitize_json_response_content(with_think).as_deref(),
            Some("{\"status\":\"ok\"}")
        );

        // Multiple <think> blocks + ```json ... ``` fence stripped.
        let with_both = "<THINK>step 1</THINK><think>step 2</think>\n```json\n{\"items\":[1,2]}\n```";
        assert_eq!(
            sanitize_json_response_content(with_both).as_deref(),
            Some("{\"items\":[1,2]}")
        );

        // Bare ``` ... ``` fence stripped.
        let bare_fence = "```\n[true, false]\n```";
        assert_eq!(
            sanitize_json_response_content(bare_fence).as_deref(),
            Some("[true, false]")
        );

        // Non-JSON prose or broken JSON is NEVER corrupted (`None`).
        assert_eq!(
            sanitize_json_response_content("<think>hmm</think>\nNot valid json at all"),
            None
        );
        assert_eq!(
            sanitize_json_response_content("```json\n{\"unterminated\": \n```"),
            None
        );
    }

    #[test]
    fn sanitize_json_response_content_handles_multibyte_utf8_without_panic() {
        assert_eq!(sanitize_json_response_content("你好世界"), None);
        assert_eq!(sanitize_json_response_content("🚀🎉✨"), None);
        assert_eq!(sanitize_json_response_content("ééééééé"), None);
        assert_eq!(
            sanitize_json_response_content("<THINK>ok</THINK>\n```json\n{\"ok\":true}\n```")
                .as_deref(),
            Some("{\"ok\":true}")
        );
        assert_eq!(
            sanitize_json_response_content(
                "<think>你好🚀ééé</think>\n```json\n{\"msg\":\"你好🎉\"}\n```"
            )
            .as_deref(),
            Some("{\"msg\":\"你好🎉\"}")
        );
    }
}
