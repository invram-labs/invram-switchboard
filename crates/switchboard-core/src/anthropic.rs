//! Native Anthropic Messages API wire schemas (`/v1/messages`,
//! `/v1/messages/count_tokens`, and all 6 SSE lifecycle events) (`REQ-03`, `REQ-08`, `REQ-09`).

use serde::{Deserialize, Serialize};

/// Anthropic `POST /v1/messages` request payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

/// Thinking configuration accepted by Anthropic `POST /v1/messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicThinkingConfig {
    Enabled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        budget_tokens: Option<u32>,
    },
    Disabled,
    Adaptive,
}

/// System prompt field: plain string or structured text blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

/// Structured system prompt block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub text: String,
}

/// Single conversation turn in Anthropic Messages format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

/// Message content: plain text or typed content blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

/// Image source inside an `AnthropicContentBlock::Image`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicImageSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

/// Typed content block used in both requests and responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<AnthropicToolResultContent>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
}

/// Content nested inside a `tool_result` block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

/// Tool schema in Anthropic Messages format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: serde_json::Value,
}

/// Tool choice constraint in Anthropic Messages format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicToolChoice {
    Auto {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    Any {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    None,
    Tool {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
}

/// Canonical Anthropic stop reason enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicStopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    StopSequence,
}

/// Token usage reported in Anthropic responses and SSE frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u32>,
}

/// Non-streaming `POST /v1/messages` response payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicMessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: String,
    pub role: String,
    pub content: Vec<AnthropicContentBlock>,
    pub model: String,
    pub stop_reason: Option<AnthropicStopReason>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

/// Request payload for `POST /v1/messages/count_tokens`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicCountTokensRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<AnthropicThinkingConfig>,
}

/// Response payload for `POST /v1/messages/count_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicCountTokensResponse {
    pub input_tokens: u32,
}

/// Delta payload emitted inside `content_block_delta` SSE events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlockDelta {
    TextDelta { text: String },
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
    InputJsonDelta { partial_json: String },
}

/// Final delta payload inside `message_delta` SSE events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicMessageDeltaPayload {
    pub stop_reason: Option<AnthropicStopReason>,
    pub stop_sequence: Option<String>,
}

/// Usage payload inside `message_delta` SSE events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AnthropicMessageDeltaUsage {
    pub output_tokens: u32,
}

/// Exact 6-event Anthropic SSE streaming lifecycle (`REQ-09`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicSseEvent {
    MessageStart {
        message: AnthropicMessagesResponse,
    },
    ContentBlockStart {
        index: usize,
        content_block: AnthropicContentBlock,
    },
    ContentBlockDelta {
        index: usize,
        delta: AnthropicContentBlockDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: AnthropicMessageDeltaPayload,
        usage: AnthropicMessageDeltaUsage,
    },
    MessageStop,
}

impl AnthropicSseEvent {
    /// Exact SSE `event:` header name for this lifecycle frame.
    #[must_use]
    pub const fn event_name(&self) -> &'static str {
        match self {
            Self::MessageStart { .. } => "message_start",
            Self::ContentBlockStart { .. } => "content_block_start",
            Self::ContentBlockDelta { .. } => "content_block_delta",
            Self::ContentBlockStop { .. } => "content_block_stop",
            Self::MessageDelta { .. } => "message_delta",
            Self::MessageStop => "message_stop",
        }
    }

    /// Render this event as a wire-ready SSE frame (`event: ...\ndata: ...\n\n`).
    pub fn to_sse_frame(&self) -> Result<String, serde_json::Error> {
        let data = serde_json::to_string(self)?;
        Ok(format!("event: {}\ndata: {}\n\n", self.event_name(), data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_anthropic_sse_events_roundtrip_and_format_frames() {
        let events = vec![
            AnthropicSseEvent::MessageStart {
                message: AnthropicMessagesResponse {
                    id: "msg_01".to_string(),
                    response_type: "message".to_string(),
                    role: "assistant".to_string(),
                    content: vec![],
                    model: "coder".to_string(),
                    stop_reason: None,
                    stop_sequence: None,
                    usage: AnthropicUsage {
                        input_tokens: 42,
                        output_tokens: 0,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: None,
                    },
                },
            },
            AnthropicSseEvent::ContentBlockStart {
                index: 0,
                content_block: AnthropicContentBlock::Thinking {
                    thinking: String::new(),
                    signature: None,
                },
            },
            AnthropicSseEvent::ContentBlockDelta {
                index: 0,
                delta: AnthropicContentBlockDelta::ThinkingDelta {
                    thinking: "Checking schema.".to_string(),
                },
            },
            AnthropicSseEvent::ContentBlockStop { index: 0 },
            AnthropicSseEvent::ContentBlockStart {
                index: 1,
                content_block: AnthropicContentBlock::ToolUse {
                    id: "toolu_1".to_string(),
                    name: "run_tests".to_string(),
                    input: serde_json::json!({}),
                },
            },
            AnthropicSseEvent::ContentBlockDelta {
                index: 1,
                delta: AnthropicContentBlockDelta::InputJsonDelta {
                    partial_json: "{\"target\":\"all\"}".to_string(),
                },
            },
            AnthropicSseEvent::ContentBlockStop { index: 1 },
            AnthropicSseEvent::MessageDelta {
                delta: AnthropicMessageDeltaPayload {
                    stop_reason: Some(AnthropicStopReason::ToolUse),
                    stop_sequence: None,
                },
                usage: AnthropicMessageDeltaUsage { output_tokens: 18 },
            },
            AnthropicSseEvent::MessageStop,
        ];

        for ev in events {
            let frame = ev.to_sse_frame().expect("format SSE frame");
            assert!(frame.starts_with(&format!("event: {}\ndata: ", ev.event_name())));
            assert!(frame.ends_with("\n\n"));

            let json_line = frame
                .lines()
                .nth(1)
                .expect("data line")
                .strip_prefix("data: ")
                .expect("data prefix");
            let parsed: AnthropicSseEvent = serde_json::from_str(json_line).expect("reparse SSE");
            assert_eq!(parsed, ev);
        }
    }

    #[test]
    fn anthropic_request_with_blocks_tools_and_thinking_roundtrips() {
        let raw = r#"{
            "model": "coder",
            "max_tokens": 1024,
            "system": [{"type": "text", "text": "You are a Rust architect."}],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "tools": [
                {
                    "name": "edit_file",
                    "description": "Edit file contents",
                    "input_schema": {"type": "object"}
                }
            ],
            "tool_choice": {"type": "auto"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Fix bug"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Step 1"},
                        {"type": "tool_use", "id": "toolu_1", "name": "edit_file", "input": {"path": "a.rs"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}
                    ]
                }
            ]
        }"#;
        let req: AnthropicMessagesRequest = serde_json::from_str(raw).expect("parse request");
        assert_eq!(req.messages.len(), 3);
        let reencoded = serde_json::to_string(&req).expect("reencode");
        let reparsed: AnthropicMessagesRequest = serde_json::from_str(&reencoded).expect("reparse");
        assert_eq!(req, reparsed);
    }
}
