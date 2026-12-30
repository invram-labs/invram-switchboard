//! Pure bidirectional Anthropic Messages API <-> OpenAI Chat Completions
//! translator and exact 6-event Anthropic SSE streaming state machine
//! (`REQ-08`, `REQ-09`).

use std::collections::BTreeMap;

use serde_json::{json, Value};
use switchboard_core::anthropic::{
    AnthropicContent, AnthropicContentBlock, AnthropicContentBlockDelta,
    AnthropicCountTokensRequest, AnthropicImageSource, AnthropicMessageDeltaPayload,
    AnthropicMessageDeltaUsage, AnthropicMessagesRequest, AnthropicMessagesResponse,
    AnthropicSseEvent, AnthropicStopReason, AnthropicSystem, AnthropicThinkingConfig,
    AnthropicToolChoice, AnthropicToolResultContent, AnthropicUsage,
};
use switchboard_core::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatContent,
    ChatContentPart, ChatMessage, ImageUrlDetail, ToolCall, ToolCallFunction, ToolDefinition,
    ToolFunction,
};
use uuid::Uuid;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Deterministic `ceil(chars / 3.5).max(1)` token estimator for
/// `POST /v1/messages/count_tokens` and `message_start` usage accounting.
#[must_use]
pub fn estimate_anthropic_input_tokens(req: &AnthropicCountTokensRequest) -> u32 {
    let mut chars = 0usize;

    if let Some(system) = &req.system {
        chars += count_system_chars(system);
    }

    for msg in &req.messages {
        chars += msg.role.len();
        chars += count_content_chars(&msg.content);
    }

    if let Some(tools) = &req.tools {
        if let Ok(serialized) = serde_json::to_string(tools) {
            chars += serialized.len();
        }
    }

    ((chars as f64) / 3.5).ceil().max(1.0) as u32
}

/// Convenience wrapper estimating input tokens directly from an
/// [`AnthropicMessagesRequest`].
#[must_use]
pub fn estimate_messages_input_tokens(req: &AnthropicMessagesRequest) -> u32 {
    let count_req = AnthropicCountTokensRequest {
        model: req.model.clone(),
        system: req.system.clone(),
        messages: req.messages.clone(),
        tools: req.tools.clone(),
        thinking: req.thinking.clone(),
    };
    estimate_anthropic_input_tokens(&count_req)
}

fn count_system_chars(system: &AnthropicSystem) -> usize {
    match system {
        AnthropicSystem::Text(s) => s.len(),
        AnthropicSystem::Blocks(blocks) => blocks.iter().map(|b| b.text.len()).sum(),
    }
}

fn count_content_chars(content: &AnthropicContent) -> usize {
    match content {
        AnthropicContent::Text(s) => s.len(),
        AnthropicContent::Blocks(blocks) => blocks.iter().map(count_block_chars).sum(),
    }
}

fn count_block_chars(block: &AnthropicContentBlock) -> usize {
    match block {
        AnthropicContentBlock::Text { text } => text.len(),
        AnthropicContentBlock::Image { .. } => 256,
        AnthropicContentBlock::Thinking { thinking, .. } => thinking.len(),
        AnthropicContentBlock::ToolUse { id, name, input } => {
            id.len() + name.len() + serde_json::to_string(input).map(|s| s.len()).unwrap_or(0)
        }
        AnthropicContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => {
            let nested = match content {
                None => 0,
                Some(AnthropicToolResultContent::Text(s)) => s.len(),
                Some(AnthropicToolResultContent::Blocks(bs)) => {
                    bs.iter().map(count_block_chars).sum()
                }
            };
            tool_use_id.len() + nested
        }
    }
}

/// Translate an inbound [`AnthropicMessagesRequest`] into an OpenAI
/// [`ChatCompletionRequest`] targeting `target_model`.
#[must_use]
pub fn anthropic_to_openai(
    req: &AnthropicMessagesRequest,
    target_model: &str,
) -> ChatCompletionRequest {
    let mut messages = Vec::new();

    if let Some(system) = &req.system {
        let text = match system {
            AnthropicSystem::Text(s) => s.clone(),
            AnthropicSystem::Blocks(blocks) => blocks
                .iter()
                .map(|b| b.text.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n"),
        };
        if !text.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(ChatContent::Text(text)),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }
    }

    for msg in &req.messages {
        match &msg.content {
            AnthropicContent::Text(text) => {
                messages.push(ChatMessage {
                    role: msg.role.clone(),
                    content: Some(ChatContent::Text(text.clone())),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
            AnthropicContent::Blocks(blocks) if msg.role == "assistant" => {
                let mut thinking_parts = Vec::new();
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();

                for block in blocks {
                    match block {
                        AnthropicContentBlock::Thinking { thinking, .. } => {
                            if !thinking.is_empty() {
                                thinking_parts.push(thinking.clone());
                            }
                        }
                        AnthropicContentBlock::Text { text } => {
                            if !text.is_empty() {
                                text_parts.push(text.clone());
                            }
                        }
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            let idx = tool_calls.len() as u32;
                            let arguments =
                                serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string());
                            tool_calls.push(ToolCall {
                                index: Some(idx),
                                id: Some(id.clone()),
                                call_type: Some("function".to_string()),
                                function: ToolCallFunction {
                                    name: Some(name.clone()),
                                    arguments,
                                },
                            });
                        }
                        AnthropicContentBlock::Image { .. }
                        | AnthropicContentBlock::ToolResult { .. } => {}
                    }
                }

                let content = if text_parts.is_empty() {
                    if tool_calls.is_empty() {
                        Some(ChatContent::Text(String::new()))
                    } else {
                        None
                    }
                } else {
                    Some(ChatContent::Text(text_parts.join("\n")))
                };

                let reasoning_content = if thinking_parts.is_empty() {
                    None
                } else {
                    Some(thinking_parts.join("\n"))
                };

                let tool_calls_opt = if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                };

                messages.push(ChatMessage {
                    role: "assistant".to_string(),
                    content,
                    name: None,
                    reasoning_content,
                    tool_calls: tool_calls_opt,
                    tool_call_id: None,
                });
            }
            AnthropicContent::Blocks(blocks) => {
                // Emit `role: "tool"` messages for any `tool_result` blocks FIRST
                // before user text/image parts in the same turn (`REQ-08`).
                let mut user_parts = Vec::new();
                let mut has_image = false;
                let mut emitted_tool_result = false;

                for block in blocks {
                    match block {
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            emitted_tool_result = true;
                            let text = flatten_tool_result_content(content.as_ref());
                            messages.push(ChatMessage {
                                role: "tool".to_string(),
                                content: Some(ChatContent::Text(text)),
                                name: None,
                                reasoning_content: None,
                                tool_calls: None,
                                tool_call_id: Some(tool_use_id.clone()),
                            });
                        }
                        AnthropicContentBlock::Text { text } => {
                            user_parts.push(ChatContentPart::Text { text: text.clone() });
                        }
                        AnthropicContentBlock::Image { source } => {
                            has_image = true;
                            let url = match source {
                                AnthropicImageSource::Base64 { media_type, data } => {
                                    format!("data:{media_type};base64,{data}")
                                }
                                AnthropicImageSource::Url { url } => url.clone(),
                            };
                            user_parts.push(ChatContentPart::ImageUrl {
                                image_url: ImageUrlDetail { url, detail: None },
                            });
                        }
                        AnthropicContentBlock::Thinking { thinking, .. } => {
                            if !thinking.is_empty() {
                                user_parts.push(ChatContentPart::Text {
                                    text: thinking.clone(),
                                });
                            }
                        }
                        AnthropicContentBlock::ToolUse { .. } => {}
                    }
                }

                if !user_parts.is_empty() {
                    let content = if has_image {
                        ChatContent::MultiPart(user_parts)
                    } else {
                        let joined = user_parts
                            .into_iter()
                            .filter_map(|p| match p {
                                ChatContentPart::Text { text } => Some(text),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        ChatContent::Text(joined)
                    };
                    messages.push(ChatMessage {
                        role: msg.role.clone(),
                        content: Some(content),
                        name: None,
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                } else if !emitted_tool_result {
                    messages.push(ChatMessage {
                        role: msg.role.clone(),
                        content: Some(ChatContent::Text(String::new())),
                        name: None,
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
            }
        }
    }

    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| ToolDefinition {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: Some(t.input_schema.clone()),
                    strict: None,
                },
            })
            .collect()
    });

    let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
        AnthropicToolChoice::Auto { .. } => json!("auto"),
        AnthropicToolChoice::Any { .. } => json!("required"),
        AnthropicToolChoice::None => json!("none"),
        AnthropicToolChoice::Tool { name, .. } => json!({
            "type": "function",
            "function": { "name": name }
        }),
    });

    let enable_thinking = req.thinking.as_ref().map(|t| match t {
        AnthropicThinkingConfig::Enabled { .. } | AnthropicThinkingConfig::Adaptive => true,
        AnthropicThinkingConfig::Disabled => false,
    });

    let stop = req
        .stop_sequences
        .as_ref()
        .filter(|s| !s.is_empty())
        .and_then(|s| serde_json::to_value(s).ok());

    let stream = req.stream;
    let stream_options = if stream == Some(true) {
        Some(json!({ "include_usage": true }))
    } else {
        None
    };

    ChatCompletionRequest {
        model: target_model.to_string(),
        messages,
        tools,
        tool_choice,
        response_format: None,
        stream,
        stream_options,
        max_tokens: Some(req.max_tokens),
        max_completion_tokens: None,
        temperature: req.temperature,
        top_p: req.top_p,
        stop,
        reasoning_effort: None,
        enable_thinking,
        extra: BTreeMap::new(),
    }
}

fn flatten_tool_result_content(content: Option<&AnthropicToolResultContent>) -> String {
    match content {
        None => String::new(),
        Some(AnthropicToolResultContent::Text(s)) => s.clone(),
        Some(AnthropicToolResultContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(|b| match b {
                AnthropicContentBlock::Text { text } => Some(text.clone()),
                AnthropicContentBlock::Thinking { thinking, .. } => Some(thinking.clone()),
                other => serde_json::to_string(other).ok(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// Translate a non-streaming OpenAI [`ChatCompletionResponse`] into an
/// [`AnthropicMessagesResponse`], extracting thinking from BOTH
/// `reasoning_content` and inline `<think>...</think>` without duplication.
#[must_use]
pub fn openai_to_anthropic(
    resp: &ChatCompletionResponse,
    requested_model: &str,
    estimated_input_tokens: u32,
) -> AnthropicMessagesResponse {
    let mut blocks = Vec::new();
    let mut saw_tool_use = false;
    let mut raw_finish_reason: Option<&str> = None;

    if let Some(choice) = resp.choices.first() {
        raw_finish_reason = choice.finish_reason.as_deref();
        let msg = &choice.message;

        let visible_owned: String;
        let visible_raw = match &msg.content {
            Some(ChatContent::Text(t)) => t.as_str(),
            Some(ChatContent::MultiPart(parts)) => {
                visible_owned = parts
                    .iter()
                    .filter_map(|p| match p {
                        ChatContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                visible_owned.as_str()
            }
            None => "",
        };

        let (inline_thinking, clean_text) = extract_inline_think_tags(visible_raw);

        let combined_thinking = merge_thinking(msg.reasoning_content.as_deref(), &inline_thinking);
        if let Some(thinking) = combined_thinking {
            blocks.push(AnthropicContentBlock::Thinking {
                thinking,
                signature: None,
            });
        }

        if !clean_text.is_empty() {
            blocks.push(AnthropicContentBlock::Text { text: clean_text });
        }

        if let Some(tool_calls) = &msg.tool_calls {
            for tc in tool_calls {
                saw_tool_use = true;
                let id = tc
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("toolu_{}", Uuid::new_v4().simple()));
                let name = tc.function.name.clone().unwrap_or_default();
                let input = parse_tool_arguments(&tc.function.arguments);
                blocks.push(AnthropicContentBlock::ToolUse { id, name, input });
            }
        }
    }

    if blocks.is_empty() {
        blocks.push(AnthropicContentBlock::Text {
            text: String::new(),
        });
    }

    let stop_reason = map_stop_reason(raw_finish_reason, saw_tool_use);
    let usage = match resp.usage {
        Some(u) => AnthropicUsage {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        },
        None => AnthropicUsage {
            input_tokens: estimated_input_tokens,
            output_tokens: 0,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        },
    };

    AnthropicMessagesResponse {
        id: format!("msg_{}", Uuid::new_v4().simple()),
        response_type: "message".to_string(),
        role: "assistant".to_string(),
        content: blocks,
        model: requested_model.to_string(),
        stop_reason: Some(stop_reason),
        stop_sequence: None,
        usage,
    }
}

fn extract_inline_think_tags(input: &str) -> (String, String) {
    let mut splitter = ThinkTagSplitter::new();
    let mut thinking = String::new();
    let mut visible = String::new();

    for (is_think, seg) in splitter.push(input) {
        if is_think {
            thinking.push_str(&seg);
        } else {
            visible.push_str(&seg);
        }
    }
    for (is_think, seg) in splitter.finish() {
        if is_think {
            thinking.push_str(&seg);
        } else {
            visible.push_str(&seg);
        }
    }

    // Trim leading whitespace right after a closing </think> tag if thinking was extracted.
    if !thinking.is_empty() {
        let trimmed = visible.trim_start_matches(['\n', '\r']);
        visible = trimmed.to_string();
    }

    (thinking, visible)
}

fn merge_thinking(reasoning_content: Option<&str>, inline_thinking: &str) -> Option<String> {
    let rc = reasoning_content.unwrap_or("").trim();
    let inline = inline_thinking.trim();
    match (rc.is_empty(), inline.is_empty()) {
        (true, true) => None,
        (false, true) => Some(rc.to_string()),
        (true, false) => Some(inline.to_string()),
        (false, false) => {
            // Avoid duplicating identical reasoning emitted via both fields.
            if rc == inline || rc.contains(inline) {
                Some(rc.to_string())
            } else if inline.contains(rc) {
                Some(inline.to_string())
            } else {
                Some(format!("{rc}\n{inline}"))
            }
        }
    }
}

fn parse_tool_arguments(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| json!({ "raw": raw }))
}

fn map_stop_reason(finish_reason: Option<&str>, saw_tool_use: bool) -> AnthropicStopReason {
    if saw_tool_use || finish_reason == Some("tool_calls") {
        return AnthropicStopReason::ToolUse;
    }
    match finish_reason {
        Some("length") => AnthropicStopReason::MaxTokens,
        Some("stop_sequence") => AnthropicStopReason::StopSequence,
        _ => AnthropicStopReason::EndTurn,
    }
}

/// UTF-8-safe incremental `<think>...</think>` tag splitter for streaming SSE.
///
/// Never slices inside a multi-byte UTF-8 sequence because tag prefixes are
/// matched strictly at ASCII `'<'` byte positions.
#[derive(Debug, Default)]
pub struct ThinkTagSplitter {
    in_think: bool,
    pending: String,
}

impl ThinkTagSplitter {
    /// Construct a fresh streaming tag splitter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed the next UTF-8 text chunk and receive `(is_thinking, segment)` pairs.
    pub fn push(&mut self, chunk: &str) -> Vec<(bool, String)> {
        self.pending.push_str(chunk);
        let mut out = Vec::new();

        loop {
            let tag = if self.in_think {
                THINK_CLOSE
            } else {
                THINK_OPEN
            };

            if let Some(pos) = self.pending.find(tag) {
                if pos > 0 {
                    out.push((self.in_think, self.pending[..pos].to_string()));
                }
                let rest = self.pending[pos + tag.len()..].to_string();
                self.pending = rest;
                self.in_think = !self.in_think;
                continue;
            }

            let keep = longest_suffix_matching_tag_prefix(&self.pending, tag);
            let emit_len = self.pending.len() - keep;
            if emit_len > 0 {
                out.push((self.in_think, self.pending[..emit_len].to_string()));
                self.pending = self.pending[emit_len..].to_string();
            }
            break;
        }

        out
    }

    /// Flush any buffered tail bytes when the stream completes.
    pub fn finish(&mut self) -> Vec<(bool, String)> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let tail = std::mem::take(&mut self.pending);
        vec![(self.in_think, tail)]
    }
}

/// Compute the byte length of the longest suffix of `text` that is a strict
/// prefix of ASCII `tag`. Always lands on a valid UTF-8 char boundary because
/// `tag` begins with ASCII `'<'`.
fn longest_suffix_matching_tag_prefix(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_k = bytes.len().min(tag_bytes.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if bytes[bytes.len() - k..] == tag_bytes[..k] {
            return k;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
    ToolUse(usize),
}

/// Stateful OpenAI SSE chunk -> exact 6-event Anthropic SSE translator (`REQ-09`).
#[derive(Debug)]
pub struct AnthropicStreamTranslator {
    message_id: String,
    model: String,
    input_tokens: u32,
    output_tokens: u32,
    saw_usage: bool,
    fallback_output_chunks: u32,
    started: bool,
    finished: bool,
    active_block: ActiveBlock,
    next_block_index: usize,
    tool_blocks: BTreeMap<u32, usize>,
    open_tool_blocks: Vec<usize>,
    next_unindexed_tool_key: u32,
    last_unindexed_tool_key: Option<u32>,
    think_splitter: ThinkTagSplitter,
    saw_tool_use: bool,
    finish_reason: Option<String>,
}

impl AnthropicStreamTranslator {
    /// Create a new streaming translator for a single `/v1/messages` response.
    #[must_use]
    pub fn new(model: impl Into<String>, estimated_input_tokens: u32) -> Self {
        Self {
            message_id: format!("msg_{}", Uuid::new_v4().simple()),
            model: model.into(),
            input_tokens: estimated_input_tokens,
            output_tokens: 0,
            saw_usage: false,
            fallback_output_chunks: 0,
            started: false,
            finished: false,
            active_block: ActiveBlock::None,
            next_block_index: 0,
            tool_blocks: BTreeMap::new(),
            open_tool_blocks: Vec::new(),
            next_unindexed_tool_key: u32::MAX / 2,
            last_unindexed_tool_key: None,
            think_splitter: ThinkTagSplitter::new(),
            saw_tool_use: false,
            finish_reason: None,
        }
    }

    /// Emit the initial `message_start` SSE event (idempotent).
    pub fn start_event(&mut self) -> Option<AnthropicSseEvent> {
        if self.started {
            return None;
        }
        self.started = true;
        Some(AnthropicSseEvent::MessageStart {
            message: AnthropicMessagesResponse {
                id: self.message_id.clone(),
                response_type: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: self.model.clone(),
                stop_reason: None,
                stop_sequence: None,
                usage: AnthropicUsage {
                    input_tokens: self.input_tokens,
                    output_tokens: 0,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                },
            },
        })
    }

    /// Consume one parsed OpenAI [`ChatCompletionChunk`] and emit zero or more
    /// ordered [`AnthropicSseEvent`]s.
    pub fn push_openai_chunk(&mut self, chunk: &ChatCompletionChunk) -> Vec<AnthropicSseEvent> {
        if self.finished {
            return Vec::new();
        }
        let mut events = Vec::new();
        if let Some(ev) = self.start_event() {
            events.push(ev);
        }

        if let Some(usage) = chunk.usage {
            self.saw_usage = true;
            self.input_tokens = usage.prompt_tokens;
            self.output_tokens = usage.completion_tokens;
        }

        let Some(choice) = chunk.choices.first() else {
            return events;
        };

        if let Some(fr) = &choice.finish_reason {
            self.finish_reason = Some(fr.clone());
        }

        // 1. Explicit `reasoning_content` delta (invram-run v0.3.0 / OpenAI reasoning).
        if let Some(rc) = &choice.delta.reasoning_content {
            if !rc.is_empty() {
                self.fallback_output_chunks = self.fallback_output_chunks.saturating_add(1);
                self.emit_thinking_delta(&mut events, rc.clone());
            }
        }

        // 2. `content` delta (parsed through UTF-8-safe streaming <think> splitter).
        if let Some(content) = &choice.delta.content {
            if !content.is_empty() {
                self.fallback_output_chunks = self.fallback_output_chunks.saturating_add(1);
                let segments = self.think_splitter.push(content);
                for (is_thinking, seg) in segments {
                    if seg.is_empty() {
                        continue;
                    }
                    if is_thinking {
                        self.emit_thinking_delta(&mut events, seg);
                    } else {
                        self.emit_text_delta(&mut events, seg);
                    }
                }
            }
        }

        // 3. `tool_calls` delta (supports both single-chunk invram-run v0.3.0
        //    and interleaved/parallel multi-chunk OpenAI streaming tool calls).
        if let Some(tool_calls) = &choice.delta.tool_calls {
            if !tool_calls.is_empty() {
                self.flush_pending_text(&mut events);
                if matches!(
                    self.active_block,
                    ActiveBlock::Thinking(_) | ActiveBlock::Text(_)
                ) {
                    self.close_active_block(&mut events);
                }
            }
            for tc in tool_calls {
                self.saw_tool_use = true;
                let tc_idx = match tc.index {
                    Some(idx) => idx,
                    None => {
                        let starts_new = (tc.id.is_some() || tc.function.name.is_some())
                            && self.tool_blocks.contains_key(&0);
                        let key = if starts_new {
                            let k = self.next_unindexed_tool_key;
                            self.next_unindexed_tool_key =
                                self.next_unindexed_tool_key.saturating_add(1);
                            k
                        } else if tc.id.is_some() || tc.function.name.is_some() {
                            0
                        } else {
                            self.last_unindexed_tool_key.unwrap_or(0)
                        };
                        self.last_unindexed_tool_key = Some(key);
                        key
                    }
                };

                let block_idx = if let Some(&existing) = self.tool_blocks.get(&tc_idx) {
                    existing
                } else {
                    let idx = self.next_block_index;
                    self.next_block_index += 1;
                    let id = tc
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("toolu_{}", Uuid::new_v4().simple()));
                    let name = tc.function.name.clone().unwrap_or_default();
                    events.push(AnthropicSseEvent::ContentBlockStart {
                        index: idx,
                        content_block: AnthropicContentBlock::ToolUse {
                            id,
                            name,
                            input: json!({}),
                        },
                    });
                    self.open_tool_blocks.push(idx);
                    self.active_block = ActiveBlock::ToolUse(idx);
                    self.tool_blocks.insert(tc_idx, idx);
                    idx
                };

                if !tc.function.arguments.is_empty() {
                    self.fallback_output_chunks = self.fallback_output_chunks.saturating_add(1);
                    events.push(AnthropicSseEvent::ContentBlockDelta {
                        index: block_idx,
                        delta: AnthropicContentBlockDelta::InputJsonDelta {
                            partial_json: tc.function.arguments.clone(),
                        },
                    });
                }
            }
        }

        events
    }

    /// Finalize the stream, emitting any buffered text, closing any open block,
    /// and appending `message_delta` + `message_stop` (idempotent).
    pub fn finish(&mut self) -> Vec<AnthropicSseEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;

        let mut events = Vec::new();
        if let Some(ev) = self.start_event() {
            events.push(ev);
        }

        self.flush_pending_text(&mut events);
        self.close_active_block(&mut events);
        self.close_all_open_tool_blocks(&mut events);

        let stop_reason = map_stop_reason(self.finish_reason.as_deref(), self.saw_tool_use);
        let output_tokens = if self.saw_usage {
            self.output_tokens
        } else {
            self.fallback_output_chunks
        };
        events.push(AnthropicSseEvent::MessageDelta {
            delta: AnthropicMessageDeltaPayload {
                stop_reason: Some(stop_reason),
                stop_sequence: None,
            },
            usage: AnthropicMessageDeltaUsage { output_tokens },
        });
        events.push(AnthropicSseEvent::MessageStop);
        events
    }

    fn flush_pending_text(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        let tail = self.think_splitter.finish();
        for (is_thinking, seg) in tail {
            if seg.is_empty() {
                continue;
            }
            if is_thinking {
                self.emit_thinking_delta(events, seg);
            } else {
                self.emit_text_delta(events, seg);
            }
        }
    }

    fn emit_thinking_delta(&mut self, events: &mut Vec<AnthropicSseEvent>, thinking: String) {
        let idx = match self.active_block {
            ActiveBlock::Thinking(idx) => idx,
            _ => {
                self.close_active_block(events);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                events.push(AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicContentBlock::Thinking {
                        thinking: String::new(),
                        signature: None,
                    },
                });
                self.active_block = ActiveBlock::Thinking(idx);
                idx
            }
        };
        events.push(AnthropicSseEvent::ContentBlockDelta {
            index: idx,
            delta: AnthropicContentBlockDelta::ThinkingDelta { thinking },
        });
    }

    fn emit_text_delta(&mut self, events: &mut Vec<AnthropicSseEvent>, text: String) {
        let idx = match self.active_block {
            ActiveBlock::Text(idx) => idx,
            _ => {
                self.close_active_block(events);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                events.push(AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicContentBlock::Text {
                        text: String::new(),
                    },
                });
                self.active_block = ActiveBlock::Text(idx);
                idx
            }
        };
        events.push(AnthropicSseEvent::ContentBlockDelta {
            index: idx,
            delta: AnthropicContentBlockDelta::TextDelta { text },
        });
    }

    fn close_active_block(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        match self.active_block {
            ActiveBlock::None => {}
            ActiveBlock::Thinking(idx) | ActiveBlock::Text(idx) => {
                events.push(AnthropicSseEvent::ContentBlockStop { index: idx });
                self.active_block = ActiveBlock::None;
            }
            ActiveBlock::ToolUse(_) => {
                self.close_all_open_tool_blocks(events);
            }
        }
    }

    fn close_all_open_tool_blocks(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        if self.open_tool_blocks.is_empty() {
            return;
        }
        let open = std::mem::take(&mut self.open_tool_blocks);
        for idx in open {
            events.push(AnthropicSseEvent::ContentBlockStop { index: idx });
        }
        if matches!(self.active_block, ActiveBlock::ToolUse(_)) {
            self.active_block = ActiveBlock::None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchboard_core::anthropic::{AnthropicMessage, AnthropicSystemBlock, AnthropicTool};
    use switchboard_core::openai::{ChatChoice, ChatChunkChoice, ChatDelta, UsageStats};

    #[test]
    fn inbound_translation_orders_tool_results_before_user_text_and_handles_images() {
        let req = AnthropicMessagesRequest {
            model: "coder".to_string(),
            max_tokens: 512,
            system: Some(AnthropicSystem::Blocks(vec![AnthropicSystemBlock {
                block_type: "text".to_string(),
                text: "Be concise.".to_string(),
            }])),
            messages: vec![
                AnthropicMessage {
                    role: "assistant".to_string(),
                    content: AnthropicContent::Blocks(vec![
                        AnthropicContentBlock::Thinking {
                            thinking: "Need file contents".to_string(),
                            signature: None,
                        },
                        AnthropicContentBlock::ToolUse {
                            id: "toolu_1".to_string(),
                            name: "read_file".to_string(),
                            input: json!({ "path": "Cargo.toml" }),
                        },
                    ]),
                },
                AnthropicMessage {
                    role: "user".to_string(),
                    content: AnthropicContent::Blocks(vec![
                        AnthropicContentBlock::Text {
                            text: "Now inspect the screenshot".to_string(),
                        },
                        AnthropicContentBlock::ToolResult {
                            tool_use_id: "toolu_1".to_string(),
                            content: Some(AnthropicToolResultContent::Text(
                                "[workspace]".to_string(),
                            )),
                            is_error: None,
                        },
                        AnthropicContentBlock::Image {
                            source: AnthropicImageSource::Base64 {
                                media_type: "image/png".to_string(),
                                data: "AAAA".to_string(),
                            },
                        },
                    ]),
                },
            ],
            tools: Some(vec![AnthropicTool {
                name: "read_file".to_string(),
                description: Some("Read file".to_string()),
                input_schema: json!({"type": "object"}),
            }]),
            tool_choice: Some(AnthropicToolChoice::Auto {
                disable_parallel_tool_use: None,
            }),
            stream: Some(false),
            temperature: Some(0.2),
            top_p: None,
            top_k: None,
            stop_sequences: Some(vec!["STOP".to_string()]),
            thinking: Some(AnthropicThinkingConfig::Enabled {
                budget_tokens: Some(1024),
            }),
            metadata: None,
        };

        let oai = anthropic_to_openai(&req, "local-coder-model");
        assert_eq!(oai.model, "local-coder-model");
        assert_eq!(oai.enable_thinking, Some(true));
        assert_eq!(oai.messages.len(), 4);
        assert_eq!(oai.messages[0].role, "system");
        assert_eq!(oai.messages[1].role, "assistant");
        assert_eq!(
            oai.messages[1].reasoning_content.as_deref(),
            Some("Need file contents")
        );
        assert_eq!(oai.messages[1].tool_calls.as_ref().map(Vec::len), Some(1));
        // tool_result MUST precede user text+image in same turn
        assert_eq!(oai.messages[2].role, "tool");
        assert_eq!(oai.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(oai.messages[3].role, "user");
        assert!(oai.has_images());
        assert!(oai.has_tools());
    }

    #[test]
    fn non_streaming_deduplicates_thinking_and_maps_tool_use() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion".to_string(),
            created: 1,
            model: "local-coder".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: Some(ChatContent::Text(
                        "<think>Plan A</think>\nCalling tool.".to_string(),
                    )),
                    name: None,
                    reasoning_content: Some("Plan A".to_string()),
                    tool_calls: Some(vec![ToolCall {
                        index: Some(0),
                        id: Some("call_1".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: Some("search".to_string()),
                            arguments: "{\"q\":\"rust\"}".to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
                finish_reason: Some("tool_calls".to_string()),
            }],
            usage: Some(UsageStats {
                prompt_tokens: 50,
                completion_tokens: 12,
                total_tokens: 62,
            }),
        };

        let anth = openai_to_anthropic(&resp, "coder", 50);
        assert_eq!(anth.stop_reason, Some(AnthropicStopReason::ToolUse));
        assert_eq!(anth.usage.input_tokens, 50);
        assert_eq!(anth.usage.output_tokens, 12);
        assert_eq!(anth.content.len(), 3);
        match &anth.content[0] {
            AnthropicContentBlock::Thinking { thinking, .. } => assert_eq!(thinking, "Plan A"),
            other => panic!("expected thinking block, got {other:?}"),
        }
        match &anth.content[1] {
            AnthropicContentBlock::Text { text } => assert_eq!(text, "Calling tool."),
            other => panic!("expected text block, got {other:?}"),
        }
        match &anth.content[2] {
            AnthropicContentBlock::ToolUse { id, name, input } => {
                assert_eq!(id, "call_1");
                assert_eq!(name, "search");
                assert_eq!(input["q"], "rust");
            }
            other => panic!("expected tool_use block, got {other:?}"),
        }
    }

    #[test]
    fn streaming_translator_handles_split_utf8_think_tags_and_single_and_multi_chunk_tools() {
        let mut tr = AnthropicStreamTranslator::new("coder", 30);
        let mut all = Vec::new();

        let chunks = vec![
            // Split `<think>` tag across chunks + multi-byte UTF-8 emoji inside thinking
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant".into()),
                        content: Some("<thi".into()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: Some("nk>Thinking 🔍 deeply</th".into()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: Some("ink>Done!".into()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            // Multi-chunk tool call (OpenAI style: header chunk + args fragment)
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            index: Some(0),
                            id: Some("call_multi".into()),
                            call_type: Some("function".into()),
                            function: ToolCallFunction {
                                name: Some("ls".into()),
                                arguments: "{\"dir\":".into(),
                            },
                        }]),
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            index: Some(0),
                            id: None,
                            call_type: None,
                            function: ToolCallFunction {
                                name: None,
                                arguments: "\"/tmp\"}".into(),
                            },
                        }]),
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            // Single-chunk tool call (invram-run v0.3.0 style) + usage
            ChatCompletionChunk {
                id: "c1".into(),
                object: "chat.completion.chunk".into(),
                created: 1,
                model: "m".into(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![ToolCall {
                            index: Some(1),
                            id: Some("call_single".into()),
                            call_type: Some("function".into()),
                            function: ToolCallFunction {
                                name: Some("pwd".into()),
                                arguments: "{}".into(),
                            },
                        }]),
                    },
                    finish_reason: Some("tool_calls".into()),
                }],
                usage: Some(UsageStats {
                    prompt_tokens: 30,
                    completion_tokens: 19,
                    total_tokens: 49,
                }),
            },
        ];

        for c in &chunks {
            all.extend(tr.push_openai_chunk(c));
        }
        all.extend(tr.finish());

        let names: Vec<&str> = all.iter().map(AnthropicSseEvent::event_name).collect();
        assert_eq!(names.first().copied(), Some("message_start"));
        assert_eq!(names.last().copied(), Some("message_stop"));
        assert!(names.contains(&"content_block_start"));
        assert!(names.contains(&"content_block_delta"));
        assert!(names.contains(&"content_block_stop"));
        assert!(names.contains(&"message_delta"));

        // Verify thinking delta preserved emoji cleanly
        let thinking_text: String = all
            .iter()
            .filter_map(|e| match e {
                AnthropicSseEvent::ContentBlockDelta {
                    delta: AnthropicContentBlockDelta::ThinkingDelta { thinking },
                    ..
                } => Some(thinking.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(thinking_text, "Thinking 🔍 deeply");

        // Verify visible text
        let visible_text: String = all
            .iter()
            .filter_map(|e| match e {
                AnthropicSseEvent::ContentBlockDelta {
                    delta: AnthropicContentBlockDelta::TextDelta { text },
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(visible_text, "Done!");

        // Verify stop_reason & output_tokens
        let final_delta = all
            .iter()
            .find_map(|e| match e {
                AnthropicSseEvent::MessageDelta { delta, usage } => Some((delta, usage)),
                _ => None,
            })
            .expect("message_delta present");
        assert_eq!(final_delta.0.stop_reason, Some(AnthropicStopReason::ToolUse));
        assert_eq!(final_delta.1.output_tokens, 19);
    }

    #[test]
    fn interleaved_multi_tool_sse_and_multipart_join_and_empty_blocks() {
        use std::collections::HashSet;
        use switchboard_core::openai::{ToolCall, ToolCallFunction};

        // 1. Interleaved multi-tool SSE never emits delta on a stopped block,
        //    and reports fallback output chunk count when upstream omits `usage`.
        let mut tr = AnthropicStreamTranslator::new("coder", 12);
        let mk_tc = |index, id: Option<&str>, name: Option<&str>, args: &str| ChatCompletionChunk {
            id: "c1".into(),
            object: "chat.completion.chunk".into(),
            created: 1,
            model: "coder".into(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        index,
                        id: id.map(str::to_string),
                        call_type: Some("function".into()),
                        function: ToolCallFunction {
                            name: name.map(str::to_string),
                            arguments: args.into(),
                        },
                    }]),
                },
                finish_reason: None,
            }],
            usage: None,
        };

        let mut all = Vec::new();
        all.extend(tr.push_openai_chunk(&mk_tc(Some(0), Some("t0"), Some("read"), "{")));
        all.extend(tr.push_openai_chunk(&mk_tc(Some(1), Some("t1"), Some("write"), "{")));
        all.extend(tr.push_openai_chunk(&mk_tc(Some(0), None, None, "\"a\":1}")));
        all.extend(tr.push_openai_chunk(&mk_tc(Some(1), None, None, "\"b\":2}")));
        all.extend(tr.push_openai_chunk(&mk_tc(None, Some("t2"), Some("run"), "{}")));
        all.extend(tr.finish());

        let mut stopped = HashSet::new();
        let mut started = HashSet::new();
        for ev in &all {
            match ev {
                AnthropicSseEvent::ContentBlockStart { index, .. } => {
                    assert!(started.insert(*index));
                }
                AnthropicSseEvent::ContentBlockDelta { index, .. } => {
                    assert!(started.contains(index), "delta before start on {index}");
                    assert!(!stopped.contains(index), "delta after stop on {index}");
                }
                AnthropicSseEvent::ContentBlockStop { index } => {
                    assert!(stopped.insert(*index));
                }
                _ => {}
            }
        }
        assert_eq!(started.len(), 3);
        assert_eq!(stopped, started);
        let usage = all
            .iter()
            .find_map(|e| match e {
                AnthropicSseEvent::MessageDelta { usage, .. } => Some(usage.output_tokens),
                _ => None,
            })
            .expect("message_delta");
        assert_eq!(usage, 5);

        // 2. openai_to_anthropic joins ALL Text items in MultiPart.
        let resp = ChatCompletionResponse {
            id: "r1".into(),
            object: "chat.completion".into(),
            created: 1,
            model: "default".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".into(),
                    content: Some(ChatContent::MultiPart(vec![
                        ChatContentPart::Text {
                            text: "Hello ".into(),
                        },
                        ChatContentPart::Text {
                            text: "world!".into(),
                        },
                    ])),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason: Some("stop".into()),
            }],
            usage: None,
        };
        let anth = openai_to_anthropic(&resp, "default", 5);
        assert!(anth.content.iter().any(|b| matches!(
            b,
            AnthropicContentBlock::Text { text } if text == "Hello world!"
        )));

        // 3. anthropic_to_openai does NOT drop a user turn with empty Blocks([]).
        let req = AnthropicMessagesRequest {
            model: "default".into(),
            max_tokens: 16,
            system: None,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Blocks(vec![]),
            }],
            tools: None,
            tool_choice: None,
            temperature: None,
            top_p: None,
            stream: None,
            stop_sequences: None,
            metadata: None,
            thinking: None,
            top_k: None,
        };
        let oai = anthropic_to_openai(&req, "default");
        assert_eq!(oai.messages.len(), 1);
        assert_eq!(oai.messages[0].role, "user");
        assert_eq!(oai.messages[0].content, Some(ChatContent::Text(String::new())));
    }
}
