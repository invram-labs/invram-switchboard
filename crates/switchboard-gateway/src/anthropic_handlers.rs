//! Native Anthropic Messages API HTTP handlers (`POST /v1/messages`,
//! `POST /v1/messages/count_tokens`) (`REQ-08`, `REQ-09`, `REQ-10`, `REQ-17`..`REQ-19`).

use std::collections::VecDeque;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use switchboard_core::anthropic::{
    AnthropicCountTokensRequest, AnthropicCountTokensResponse, AnthropicMessagesRequest,
    AnthropicSseEvent,
};
use switchboard_core::openai::{ChatCompletionChunk, ChatCompletionResponse};
use switchboard_core::SwitchboardError;

use crate::anthropic_translator::{
    anthropic_to_openai, estimate_anthropic_input_tokens, estimate_messages_input_tokens,
    openai_to_anthropic, AnthropicStreamTranslator,
};
use crate::smart_router::extract_anthropic_signals;
use crate::state::{gateway_error_response, GatewayState, InFlightGuard};

/// `POST /v1/messages/count_tokens` — deterministic token estimator (`REQ-08`).
pub async fn count_tokens(
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Json<AnthropicCountTokensResponse> {
    Json(AnthropicCountTokensResponse {
        input_tokens: estimate_anthropic_input_tokens(&req),
    })
}

/// `POST /v1/messages` — native Anthropic Messages API handler accepting local
/// requests with any or no `x-api-key` / `anthropic-version` headers (`REQ-08`, `REQ-09`).
pub async fn messages(
    State(state): State<GatewayState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let requested_model = req.model.clone();
    let is_stream = req.stream.unwrap_or(false);
    let estimated_input_tokens = estimate_messages_input_tokens(&req);
    let signals = extract_anthropic_signals(&req);

    let resolved = match state
        .resolve_target_with_signals(&requested_model, "/v1/messages", None, &signals)
        .await
    {
        Ok(resolved) => resolved,
        Err(err) => return gateway_error_response(err),
    };
    let target = resolved.target;
    let guard = resolved.guard;
    let feed_id = resolved.feed_id;

    let mut openai_req = anthropic_to_openai(&req, &target.model_name);
    state.record_slot_context_prefix(
        resolved.decision.resolved_slot,
        openai_req.messages.clone(),
        openai_req.tools.clone(),
    );
    state.apply_enforced_generation_settings(
        &target.worker_id,
        &target.model_name,
        &mut openai_req,
    );
    let started = Instant::now();

    let upstream = match state
        .worker_post(&target, "/v1/chat/completions")
        .json(&openai_req)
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
                "worker `{}` /v1/messages upstream call failed: {err}",
                target.worker_id
            )));
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        let body = upstream.text().await.unwrap_or_default();
        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            started.elapsed().as_millis() as u64,
            None,
            None,
            &format!("http_{}", status.as_u16()),
        );
        return gateway_error_response(SwitchboardError::Upstream(format!(
            "worker `{}` returned HTTP {status}: {body}",
            target.worker_id
        )));
    }

    if is_stream {
        let translator = AnthropicStreamTranslator::new(requested_model, estimated_input_tokens);
        let sse_stream = build_anthropic_sse_stream(
            upstream.bytes_stream(),
            translator,
            guard,
            state.clone(),
            target.worker_id.clone(),
            feed_id,
            started,
        );

        let mut response = Response::new(Body::from_stream(sse_stream));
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
        let openai_resp: ChatCompletionResponse = match upstream.json().await {
            Ok(parsed) => parsed,
            Err(err) => {
                state.record_request_completion(
                    &target.worker_id,
                    &feed_id,
                    started.elapsed().as_millis() as u64,
                    None,
                    None,
                    "parse_error",
                );
                return gateway_error_response(SwitchboardError::Upstream(format!(
                    "worker `{}` returned invalid OpenAI completion JSON: {err}",
                    target.worker_id
                )));
            }
        };
        drop(guard);

        let elapsed_ms = started.elapsed().as_millis() as u64;
        let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
        let tps = openai_resp
            .usage
            .filter(|u| u.completion_tokens > 0)
            .map(|u| f64::from(u.completion_tokens) / elapsed_secs);

        state.record_request_completion(
            &target.worker_id,
            &feed_id,
            elapsed_ms,
            Some(elapsed_ms as f64),
            tps,
            "ok",
        );

        let anthropic_resp =
            openai_to_anthropic(&openai_resp, &requested_model, estimated_input_tokens);
        (StatusCode::OK, Json(anthropic_resp)).into_response()
    }
}

struct SseAdapterState<S> {
    upstream: S,
    translator: AnthropicStreamTranslator,
    _guard: InFlightGuard,
    gateway: GatewayState,
    worker_id: String,
    feed_id: String,
    started: Instant,
    first_token_ms: Option<f64>,
    token_events: u32,
    metrics_recorded: bool,
    line_buf: Vec<u8>,
    outbound: VecDeque<Bytes>,
    done: bool,
}

impl<S> SseAdapterState<S> {
    fn record_metrics(&mut self, status: &str) {
        if self.metrics_recorded {
            return;
        }
        self.metrics_recorded = true;
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        let elapsed_secs = self.started.elapsed().as_secs_f64().max(1e-6);
        let tps = if self.token_events > 0 {
            Some(f64::from(self.token_events) / elapsed_secs)
        } else {
            None
        };
        self.gateway.record_request_completion(
            &self.worker_id,
            &self.feed_id,
            elapsed_ms,
            self.first_token_ms,
            tps,
            status,
        );
    }
}

impl<S> Drop for SseAdapterState<S> {
    fn drop(&mut self) {
        self.record_metrics("ok");
    }
}

fn build_anthropic_sse_stream<S>(
    upstream: S,
    mut translator: AnthropicStreamTranslator,
    guard: InFlightGuard,
    gateway: GatewayState,
    worker_id: String,
    feed_id: String,
    started: Instant,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: futures_util::Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + Send,
{
    let mut initial = VecDeque::new();
    if let Some(start_ev) = translator.start_event() {
        push_event(&mut initial, &start_ev);
    }

    let state = SseAdapterState {
        upstream,
        translator,
        _guard: guard,
        gateway,
        worker_id,
        feed_id,
        started,
        first_token_ms: None,
        token_events: 0,
        metrics_recorded: false,
        line_buf: Vec::new(),
        outbound: initial,
        done: false,
    };

    futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(frame) = st.outbound.pop_front() {
                return Some((Ok(frame), st));
            }
            if st.done {
                st.record_metrics("ok");
                return None;
            }

            match st.upstream.next().await {
                Some(Ok(bytes)) => {
                    if !bytes.is_empty() {
                        st.first_token_ms
                            .get_or_insert_with(|| st.started.elapsed().as_millis() as f64);
                    }
                    st.line_buf.extend_from_slice(&bytes);
                    let before = st.outbound.len();
                    drain_complete_lines(
                        &mut st.line_buf,
                        &mut st.translator,
                        &mut st.outbound,
                        &mut st.done,
                    );
                    let added = st.outbound.len().saturating_sub(before) as u32;
                    st.token_events = st.token_events.saturating_add(added);
                }
                Some(Err(err)) => {
                    tracing::warn!(error = %err, "upstream OpenAI SSE stream error during Anthropic translation");
                    st.record_metrics("stream_error");
                    finalize_stream(&mut st);
                }
                None => {
                    if !st.line_buf.is_empty() {
                        let tail = std::mem::take(&mut st.line_buf);
                        process_sse_line(
                            &tail,
                            &mut st.translator,
                            &mut st.outbound,
                            &mut st.done,
                        );
                    }
                    finalize_stream(&mut st);
                }
            }
        }
    })
}

fn drain_complete_lines(
    line_buf: &mut Vec<u8>,
    translator: &mut AnthropicStreamTranslator,
    outbound: &mut VecDeque<Bytes>,
    done: &mut bool,
) {
    let mut start = 0usize;
    while let Some(rel_nl) = line_buf[start..].iter().position(|&b| b == b'\n') {
        let end = start + rel_nl;
        let line = &line_buf[start..end];
        process_sse_line(line, translator, outbound, done);
        start = end + 1;
        if *done {
            break;
        }
    }
    if start > 0 {
        line_buf.drain(..start);
    }
}

fn process_sse_line(
    raw_line: &[u8],
    translator: &mut AnthropicStreamTranslator,
    outbound: &mut VecDeque<Bytes>,
    done: &mut bool,
) {
    let trimmed_bytes = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    let line = String::from_utf8_lossy(trimmed_bytes);
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return;
    }

    let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
        return;
    };

    if data == "[DONE]" {
        for ev in translator.finish() {
            push_event(outbound, &ev);
        }
        *done = true;
        return;
    }

    if let Ok(chunk) = serde_json::from_str::<ChatCompletionChunk>(data) {
        for ev in translator.push_openai_chunk(&chunk) {
            push_event(outbound, &ev);
        }
    }
}

fn finalize_stream<S>(st: &mut SseAdapterState<S>) {
    for ev in st.translator.finish() {
        push_event(&mut st.outbound, &ev);
    }
    st.done = true;
}

fn push_event(outbound: &mut VecDeque<Bytes>, event: &AnthropicSseEvent) {
    if let Ok(frame) = event.to_sse_frame() {
        outbound.push_back(Bytes::from(frame));
    }
}
