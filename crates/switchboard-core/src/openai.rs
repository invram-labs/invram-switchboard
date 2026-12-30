//! OpenAI-compatible wire schemas (`/v1/models`, `/v1/chat/completions`,
//! `/v1/embeddings`, `/v1/audio/*`) (`REQ-03`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Response returned by `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiModelsResponse {
    pub object: String,
    pub data: Vec<OpenAiModelEntry>,
}

/// Single model or slot alias entry in `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiModelEntry {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

/// OpenAI `POST /v1/chat/completions` request payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Forward-compatible pass-through for any additional provider-specific fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl ChatCompletionRequest {
    /// Returns `true` if any message carries an image attachment (`image_url`).
    #[must_use]
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|msg| match &msg.content {
            Some(ChatContent::MultiPart(parts)) => parts
                .iter()
                .any(|part| matches!(part, ChatContentPart::ImageUrl { .. })),
            _ => false,
        })
    }

    /// Returns `true` if the request supplies at least one tool definition.
    #[must_use]
    pub fn has_tools(&self) -> bool {
        self.tools.as_ref().is_some_and(|t| !t.is_empty())
    }

    /// Deterministic character count across messages and tool schemas for fast
    /// `0 ms` context-length routing (`chars / 3.5`).
    #[must_use]
    pub fn estimated_char_count(&self) -> usize {
        let mut chars = 0usize;
        for msg in &self.messages {
            chars += msg.role.len();
            match &msg.content {
                Some(ChatContent::Text(t)) => chars += t.len(),
                Some(ChatContent::MultiPart(parts)) => {
                    for part in parts {
                        match part {
                            ChatContentPart::Text { text } => chars += text.len(),
                            ChatContentPart::ImageUrl { .. } => chars += 256,
                            ChatContentPart::InputAudio { .. } => chars += 256,
                        }
                    }
                }
                None => {}
            }
            if let Some(rc) = &msg.reasoning_content {
                chars += rc.len();
            }
            if let Some(calls) = &msg.tool_calls {
                for call in calls {
                    if let Some(name) = &call.function.name {
                        chars += name.len();
                    }
                    chars += call.function.arguments.len();
                }
            }
        }
        if let Some(tools) = &self.tools {
            if let Ok(serialized) = serde_json::to_string(tools) {
                chars += serialized.len();
            }
        }
        chars
    }

    /// Fast heuristic token estimate (`ceil(chars / 3.5)`).
    #[must_use]
    pub fn estimated_token_count(&self) -> u32 {
        let chars = self.estimated_char_count() as f64;
        (chars / 3.5).ceil() as u32
    }
}

/// Single conversation message in OpenAI chat format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<ChatContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Message content: either a plain string or an array of typed multimodal parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    MultiPart(Vec<ChatContentPart>),
}

/// Individual multimodal content part inside a `ChatContent::MultiPart` array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlDetail },
    InputAudio { input_audio: serde_json::Value },
}

/// Image URL or `data:` URI descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrlDetail {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// OpenAI tool definition entry inside `tools[]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

/// Function schema inside an OpenAI `ToolDefinition`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Tool invocation emitted by an assistant message or streaming delta.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: ToolCallFunction,
}

/// Function name and JSON arguments string inside a `ToolCall`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: String,
}

/// Non-streaming response returned by `POST /v1/chat/completions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
}

/// Single choice inside a non-streaming `ChatCompletionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

/// Streaming SSE chunk returned by `POST /v1/chat/completions` when `stream: true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
}

/// Choice delta inside a streaming `ChatCompletionChunk`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

/// Incremental assistant output delta, including `reasoning_content` and `tool_calls`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Token usage accounting reported at the end of a completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// OpenAI `POST /v1/embeddings` request payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// OpenAI `POST /v1/audio/speech` text-to-speech request payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_completion_request_roundtrip_with_vision_tools_and_extra() {
        let raw = r#"{
            "model": "smart",
            "stream": true,
            "enable_thinking": true,
            "custom_vendor_flag": 42,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this diagram"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                    ]
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                    }
                }
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).expect("parse request");
        assert!(req.has_images());
        assert!(req.has_tools());
        assert_eq!(req.extra.get("custom_vendor_flag"), Some(&serde_json::json!(42)));
        assert!(req.estimated_token_count() > 0);

        let serialized = serde_json::to_string(&req).expect("serialize request");
        let reparsed: ChatCompletionRequest =
            serde_json::from_str(&serialized).expect("reparse request");
        assert_eq!(req, reparsed);
    }

    #[test]
    fn chat_completion_chunk_preserves_reasoning_and_tool_calls() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1_700_000_000,
            model: "coder".to_string(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant".to_string()),
                    content: None,
                    reasoning_content: Some("Let me inspect the call graph.".to_string()),
                    tool_calls: Some(vec![ToolCall {
                        index: Some(0),
                        id: Some("call_1".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: Some("search".to_string()),
                            arguments: "{\"q\":\"router\"}".to_string(),
                        },
                    }]),
                },
                finish_reason: None,
            }],
            usage: Some(UsageStats {
                prompt_tokens: 120,
                completion_tokens: 24,
                total_tokens: 144,
            }),
        };

        let encoded = serde_json::to_string(&chunk).expect("encode chunk");
        let decoded: ChatCompletionChunk = serde_json::from_str(&encoded).expect("decode chunk");
        assert_eq!(chunk, decoded);
    }
}
