//! Deterministic `0 ms` Smart-Switch routing engine (`REQ-17`..`REQ-19`).
//!
//! Evaluates incoming OpenAI and Anthropic requests across all 10 stable slot
//! aliases using strict rule precedence:
//! `EndpointModality` -> `ManualPin` -> `MultimodalVision` ->
//! `ContextLengthEscalation` -> `ToolCallingCapability` ->
//! `CodingVsPlanningHeuristic` -> `QueueDepthSpillover` -> `NodeFailover`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use switchboard_core::agent_api::{WorkerInfo, WorkerState};
use switchboard_core::anthropic::{
    AnthropicContent, AnthropicContentBlock, AnthropicMessagesRequest, AnthropicSystem,
    AnthropicToolResultContent,
};
use switchboard_core::constants::{
    MAX_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP2_DEPTH_PCT, MIN_CASCADE_STOP1_DEPTH_PCT,
    MIN_CASCADE_STOP2_DEPTH_PCT,
};
use switchboard_core::openai::{ChatCompletionRequest, ChatContent, ChatContentPart};
use switchboard_core::routing::{
    ConfidenceThreshold, RouteDecision, RoutingMode, SlotAlias, SlotBinding, SmartRoutingConfig,
    SmartRuleId,
};

use crate::state::{GraceQueue, ParkedWorkerEntry, WorkerTarget};

/// Maximum UTF-8 byte budget retained in [`RequestSignals::prompt_preview`].
const PROMPT_PREVIEW_MAX_BYTES: usize = 4096;

/// Maximum JSON recursion depth inspected for schema complexity scoring (`ORD-023`).
const MAX_SCHEMA_INSPECT_DEPTH: usize = 16;

/// Lexical deep-reasoning indicators shared by Stop 1 murky detection and Stop 2 scoring.
const REASONING_KEYWORDS: &[&str] = &[
    "prove",
    "theorem",
    "formal proof",
    "distributed",
    "consensus",
    "race condition",
    "deadlock",
    "root cause",
    "architecture",
    "security audit",
    "threat model",
    "redesign",
    "migrate",
    "multi-step",
];

/// Optional metadata returned by an external two-stop single-pass cascade classifier (`ORD-024`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExternalCascadeMeta {
    pub stop_reached: Option<u8>,
    pub tap_depth_pct: Option<u8>,
    pub tap_layer: Option<u16>,
    pub coding_engram_recommended: Option<bool>,
    pub temp_floor_clamped: bool,
}

/// Outcome of the built-in Two-Stop Single-Pass Calibrated Cascade check (`ORD-024`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoStopCascadeEval {
    pub confidence: ConfidenceThreshold,
    pub latency_us: u64,
    pub tags: Vec<&'static str>,
    pub stop_reached: Option<u8>,
    pub tap_depth_pct: Option<u8>,
    pub coding_engram_recommended: Option<bool>,
}

/// Fast `0 ms` signals extracted from an incoming OpenAI or Anthropic request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestSignals {
    pub has_images: bool,
    pub has_tools: bool,
    pub estimated_tokens: u32,
    pub prompt_preview: String,
    pub has_json_schema: bool,
    pub has_json_object: bool,
    pub tool_count: usize,
    pub max_schema_depth: usize,
    pub turn_count: usize,
    pub external_cascade_score: Option<(ConfidenceThreshold, u64)>,
    pub external_cascade_meta: Option<ExternalCascadeMeta>,
    pub external_cascade_failed: bool,
}

/// Read-only view of fleet state required for deterministic `0 ms` routing.
pub struct RoutingContext<'a> {
    pub workers: &'a BTreeMap<String, Arc<WorkerTarget>>,
    pub worker_infos: &'a BTreeMap<String, WorkerInfo>,
    pub slots: &'a HashMap<SlotAlias, SlotBinding>,
    pub node_online: &'a BTreeMap<String, bool>,
    pub routing_config: &'a SmartRoutingConfig,
    pub grace: &'a GraceQueue,
    pub sleeping_slots: &'a HashMap<SlotAlias, String>,
    pub parked_workers: &'a BTreeMap<String, ParkedWorkerEntry>,
    pub woken_worker_aliases: &'a BTreeMap<String, String>,
    pub replica_rr_seed: u64,
    pub enforce_active_model: bool,
}

/// Outcome of a single lock-held routing evaluation pass.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum SmartResolveOutcome {
    Ready {
        target: Arc<WorkerTarget>,
        decision: RouteDecision,
        /// When failover occurred because a node was offline, carries
        /// `(failed_node_id, fallback_worker_id)` so the caller can record a
        /// deduplicated `FailoverAlert`.
        failover_alert: Option<(String, String)>,
    },
    Reloading {
        slot_label: String,
        node_id: Option<String>,
    },
    Sleeping {
        slot: SlotAlias,
    },
    Parked {
        worker_id: String,
    },
    Missing(String),
}

/// Extract `0 ms` routing signals from an OpenAI [`ChatCompletionRequest`].
#[must_use]
pub fn extract_openai_signals(req: &ChatCompletionRequest) -> RequestSignals {
    let has_images = req.has_images();
    let has_tools = req.has_tools();
    let tool_count = req.tools.as_ref().map_or(0, Vec::len);
    let turn_count = req.messages.len();
    let chars = req.estimated_char_count();
    let estimated_tokens = estimate_tokens_from_chars(chars);

    let mut has_json_schema = false;
    let mut has_json_object = false;
    let mut max_schema_depth = 0usize;

    if let Some(rf) = &req.response_format {
        match rf.get("type").and_then(serde_json::Value::as_str) {
            Some("json_schema") => {
                has_json_schema = true;
                let schema_root = rf
                    .get("json_schema")
                    .and_then(|j| j.get("schema"))
                    .unwrap_or(rf);
                max_schema_depth = max_schema_depth.max(json_schema_depth(schema_root, 0));
            }
            Some("json_object") => {
                has_json_object = true;
            }
            _ => {}
        }
    }

    let mut preview = String::new();
    for msg in &req.messages {
        match &msg.content {
            Some(ChatContent::Text(t)) => append_preview(&mut preview, t),
            Some(ChatContent::MultiPart(parts)) => {
                for part in parts {
                    if let ChatContentPart::Text { text } = part {
                        append_preview(&mut preview, text);
                    }
                }
            }
            None => {}
        }
    }

    if let Some(tools) = &req.tools {
        for tool in tools {
            if let Some(params) = &tool.function.parameters {
                max_schema_depth = max_schema_depth.max(json_schema_depth(params, 0));
            }
        }
        let names: Vec<&str> = tools.iter().map(|t| t.function.name.as_str()).collect();
        append_tool_names_preview(&mut preview, &names);
    }

    RequestSignals {
        has_images,
        has_tools,
        estimated_tokens,
        prompt_preview: preview,
        has_json_schema,
        has_json_object,
        tool_count,
        max_schema_depth,
        turn_count,
        external_cascade_score: None,
        external_cascade_meta: None,
        external_cascade_failed: false,
    }
}

/// Extract `0 ms` routing signals from an Anthropic [`AnthropicMessagesRequest`].
#[must_use]
pub fn extract_anthropic_signals(req: &AnthropicMessagesRequest) -> RequestSignals {
    let mut has_images = false;
    let mut chars = 0usize;
    let mut preview = String::new();
    let turn_count = req.messages.len();
    let mut max_schema_depth = 0usize;

    if let Some(system) = &req.system {
        match system {
            AnthropicSystem::Text(t) => {
                chars += t.len();
                append_preview(&mut preview, t);
            }
            AnthropicSystem::Blocks(blocks) => {
                for b in blocks {
                    chars += b.text.len();
                    append_preview(&mut preview, &b.text);
                }
            }
        }
    }

    for msg in &req.messages {
        chars += msg.role.len();
        match &msg.content {
            AnthropicContent::Text(t) => {
                chars += t.len();
                append_preview(&mut preview, t);
            }
            AnthropicContent::Blocks(blocks) => {
                for block in blocks {
                    inspect_anthropic_block(block, &mut has_images, &mut chars, &mut preview);
                }
            }
        }
    }

    let tool_count = req.tools.as_ref().map_or(0, Vec::len);
    let has_tools = tool_count > 0;
    if let Some(tools) = &req.tools {
        if let Ok(serialized) = serde_json::to_string(tools) {
            chars += serialized.len();
        }
        for tool in tools {
            max_schema_depth = max_schema_depth.max(json_schema_depth(&tool.input_schema, 0));
        }
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        append_tool_names_preview(&mut preview, &names);
    }

    RequestSignals {
        has_images,
        has_tools,
        estimated_tokens: estimate_tokens_from_chars(chars),
        prompt_preview: preview,
        has_json_schema: false,
        has_json_object: false,
        tool_count,
        max_schema_depth,
        turn_count,
        external_cascade_score: None,
        external_cascade_meta: None,
        external_cascade_failed: false,
    }
}

/// Bounded recursive JSON depth inspector (`<= 16`) for `response_format` and
/// tool parameter schemas (`ORD-023`).
#[must_use]
fn json_schema_depth(val: &serde_json::Value, current: usize) -> usize {
    if current >= MAX_SCHEMA_INSPECT_DEPTH {
        return MAX_SCHEMA_INSPECT_DEPTH;
    }
    match val {
        serde_json::Value::Object(map) => {
            let mut best = current + 1;
            for child in map.values() {
                let d = json_schema_depth(child, current + 1);
                if d > best {
                    best = d;
                    if best >= MAX_SCHEMA_INSPECT_DEPTH {
                        return MAX_SCHEMA_INSPECT_DEPTH;
                    }
                }
            }
            best
        }
        serde_json::Value::Array(arr) => {
            let mut best = current + 1;
            for child in arr {
                let d = json_schema_depth(child, current + 1);
                if d > best {
                    best = d;
                    if best >= MAX_SCHEMA_INSPECT_DEPTH {
                        return MAX_SCHEMA_INSPECT_DEPTH;
                    }
                }
            }
            best
        }
        _ => current,
    }
}

/// Built-in `<50 µs` pure-Rust calibrated cascade confidence scorer (`ORD-023`).
///
/// Estimates fast-tier answer confidence `p` in `0.05..=0.99`, measured latency
/// in microseconds, and calibrated penalty tags explaining why a request stayed
/// on the Fast tier or escalated to the Heavy tier.
#[must_use]
pub fn score_calibrated_cascade(
    signals: &RequestSignals,
    fast_max_seq_len: u32,
) -> (ConfidenceThreshold, u64, Vec<&'static str>) {
    let started = Instant::now();
    let mut score_milli: i32 = 940;
    let mut tags: Vec<&'static str> = Vec::new();

    if signals.has_json_schema {
        score_milli -= 220;
        tags.push("json_schema");
        if signals.max_schema_depth > 2 {
            let extra_depth = (signals.max_schema_depth - 2).min(4) as i32;
            score_milli -= extra_depth * 40;
            tags.push("deep_schema");
        }
    } else if signals.has_json_object {
        score_milli -= 80;
        tags.push("json_object");
    }

    if signals.tool_count >= 6 {
        score_milli -= 200;
        tags.push("multi_tool_6+");
    } else if signals.tool_count >= 3 {
        score_milli -= 120;
        tags.push("multi_tool_3+");
    }

    let lower = signals.prompt_preview.to_ascii_lowercase();
    let reasoning_hits = REASONING_KEYWORDS
        .iter()
        .filter(|&&kw| lower.contains(kw))
        .count();
    if reasoning_hits >= 2 {
        score_milli -= 300;
        tags.push("deep_reasoning_2+");
    } else if reasoning_hits == 1 {
        score_milli -= 200;
        tags.push("deep_reasoning");
    }

    if signals.prompt_preview.contains("diff --git")
        || signals.prompt_preview.contains("@@ -")
        || lower.contains("panicked at")
        || lower.contains("traceback")
    {
        score_milli -= 140;
        tags.push("complex_code_trace");
    }

    if signals.turn_count >= 6 {
        score_milli -= 80;
        tags.push("multi_turn");
    }
    if signals.estimated_tokens > 4000 {
        score_milli -= 80;
        tags.push("long_prompt");
    }
    if fast_max_seq_len > 0 {
        let three_quarters = ((u64::from(fast_max_seq_len) * 3) / 4) as u32;
        if signals.estimated_tokens > three_quarters {
            score_milli -= 180;
            tags.push("ctx_pressure");
        }
    }

    let clamped = score_milli.clamp(
        i32::from(ConfidenceThreshold::MIN_MILLI),
        i32::from(ConfidenceThreshold::MAX_MILLI),
    ) as u16;
    let confidence = ConfidenceThreshold::from_milli_clamped(clamped);
    let latency_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    (confidence, latency_us, tags)
}

/// Built-in Two-Stop Single-Pass Calibrated Cascade evaluator (`ORD-024`).
///
/// - **Stop 1 (`15%..=33%` Early Peek, Layer 4–12):** Inspects `O(1)` envelope
///   signals plus a UTF-8-safe fast lexical scan. When zero murky cues appear and
///   `p_stop1 >= threshold`, returns immediately (`stop_reached = Some(1)`)
///   without executing Stop 2.
/// - **Stop 2 (`34%..=67%` Murky Deep Check, Layer 14–18, capped `<= 67%`):**
///   Runs only when Stop 1 detects murky cues or `p_stop1 < threshold`,
///   executing full [`score_calibrated_cascade`] and [`is_coding_request`] to
///   surface optional `coding_engram_recommended`.
/// - When `two_stop_enabled == false`, runs single-stop [`score_calibrated_cascade`]
///   with `stop_reached = None` and `tap_depth_pct = None`.
#[must_use]
pub fn evaluate_two_stop_cascade(
    signals: &RequestSignals,
    fast_max_seq_len: u32,
    threshold: ConfidenceThreshold,
    two_stop_enabled: bool,
    stop1_pct: u8,
    stop2_pct: u8,
) -> TwoStopCascadeEval {
    let stop1 = stop1_pct.clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
    let stop2 = stop2_pct.clamp(
        (stop1 + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
        MAX_CASCADE_STOP2_DEPTH_PCT,
    );

    if !two_stop_enabled {
        let (confidence, latency_us, tags) = score_calibrated_cascade(signals, fast_max_seq_len);
        return TwoStopCascadeEval {
            confidence,
            latency_us,
            tags,
            stop_reached: None,
            tap_depth_pct: None,
            coding_engram_recommended: None,
        };
    }

    let started = Instant::now();
    let token_limit = 200u32.saturating_add(u32::from(stop1).saturating_mul(12));
    let ctx_pressure = fast_max_seq_len > 0
        && signals.estimated_tokens > ((u64::from(fast_max_seq_len) * 3) / 4) as u32;
    let lower = signals.prompt_preview.to_ascii_lowercase();
    let has_code_trace_cue = signals.prompt_preview.contains("```")
        || signals.prompt_preview.contains("diff --git")
        || signals.prompt_preview.contains("@@ -")
        || lower.contains("panicked at")
        || lower.contains("traceback");
    let has_reasoning_cue = REASONING_KEYWORDS.iter().any(|&kw| lower.contains(kw));
    let murky = signals.has_json_schema
        || signals.has_json_object
        || signals.tool_count >= 2
        || signals.turn_count >= 5
        || signals.estimated_tokens > token_limit
        || ctx_pressure
        || has_code_trace_cue
        || has_reasoning_cue;

    if !murky {
        let mut stop1_milli: u16 = 940;
        if signals.tool_count == 1 {
            stop1_milli = stop1_milli.saturating_sub(30);
        }
        let p_stop1 = ConfidenceThreshold::from_milli_clamped(stop1_milli);
        if p_stop1 >= threshold {
            let latency_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
            return TwoStopCascadeEval {
                confidence: p_stop1,
                latency_us,
                tags: Vec::new(),
                stop_reached: Some(1),
                tap_depth_pct: Some(stop1),
                coding_engram_recommended: None,
            };
        }
    }

    let (confidence, _score_us, tags) = score_calibrated_cascade(signals, fast_max_seq_len);
    let coding_engram_recommended = if is_coding_request(signals) {
        Some(true)
    } else {
        None
    };
    let latency_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    TwoStopCascadeEval {
        confidence,
        latency_us,
        tags,
        stop_reached: Some(2),
        tap_depth_pct: Some(stop2),
        coding_engram_recommended,
    }
}

fn inspect_anthropic_block(
    block: &AnthropicContentBlock,
    has_images: &mut bool,
    chars: &mut usize,
    preview: &mut String,
) {
    match block {
        AnthropicContentBlock::Text { text } => {
            *chars += text.len();
            append_preview(preview, text);
        }
        AnthropicContentBlock::Image { .. } => {
            *has_images = true;
            *chars += 256;
        }
        AnthropicContentBlock::Thinking { thinking, .. } => {
            *chars += thinking.len();
        }
        AnthropicContentBlock::ToolUse { name, input, .. } => {
            *chars += name.len();
            if let Ok(s) = serde_json::to_string(input) {
                *chars += s.len();
            }
            append_tool_names_preview(preview, &[name.as_str()]);
        }
        AnthropicContentBlock::ToolResult { content, .. } => {
            if let Some(c) = content {
                match c {
                    AnthropicToolResultContent::Text(t) => {
                        *chars += t.len();
                        append_preview(preview, t);
                    }
                    AnthropicToolResultContent::Blocks(inner) => {
                        for sub in inner {
                            inspect_anthropic_block(sub, has_images, chars, preview);
                        }
                    }
                }
            }
        }
    }
}

/// Fast `chars / 3.5` token estimator (minimum 1 when non-empty).
#[must_use]
pub fn estimate_tokens_from_chars(chars: usize) -> u32 {
    if chars == 0 {
        return 0;
    }
    ((chars as f64) / 3.5).ceil().max(1.0) as u32
}

fn append_preview(preview: &mut String, text: &str) {
    if text.is_empty() || preview.len() >= PROMPT_PREVIEW_MAX_BYTES {
        return;
    }
    if !preview.is_empty() {
        preview.push('\n');
    }
    let remaining = PROMPT_PREVIEW_MAX_BYTES.saturating_sub(preview.len());
    if text.len() <= remaining {
        preview.push_str(text);
    } else {
        let mut end = remaining;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        preview.push_str(&text[..end]);
    }
}

fn append_tool_names_preview(preview: &mut String, names: &[&str]) {
    if names.is_empty() {
        return;
    }
    let tag = format!("\n[tools: {}]", names.join(","));
    if preview.len() + tag.len() <= PROMPT_PREVIEW_MAX_BYTES {
        preview.push_str(&tag);
    } else {
        // Always ensure tool marker is visible even on very long prompts by
        // trimming the tail of the preview to make room.
        let keep = PROMPT_PREVIEW_MAX_BYTES.saturating_sub(tag.len());
        let mut cut = keep.min(preview.len());
        while cut > 0 && !preview.is_char_boundary(cut) {
            cut -= 1;
        }
        preview.truncate(cut);
        preview.push_str(&tag);
    }
}

/// Deterministic `0 ms` coding vs planning classifier for `SlotAlias::Smart`.
///
/// Detects unified diffs (`diff --git` / `@@`), stack traces (`Traceback`,
/// `panicked at`, `at `), fenced code blocks (`` ``` ``), and file-edit tool
/// names (`edit`, `write`, `bash`, `shell`, `patch`, `grep`).
#[must_use]
pub fn is_coding_request(signals: &RequestSignals) -> bool {
    let text = signals.prompt_preview.as_str();
    if text.is_empty() {
        return false;
    }

    // 1. Code fences & unified diffs.
    if text.contains("```")
        || text.contains("diff --git")
        || text.contains("@@ -")
        || text.contains("\n@@ ")
        || text.contains("+++ b/")
        || text.contains("--- a/")
    {
        return true;
    }

    // 2. Stack traces / compiler diagnostics.
    let lower = text.to_ascii_lowercase();
    if lower.contains("traceback (most recent call last)")
        || lower.contains("traceback:")
        || lower.contains("panicked at")
        || lower.contains("stack backtrace:")
        || lower.contains("exception in thread")
        || lower.contains("error[e")
    {
        return true;
    }

    // JS/Java/Rust stack-frame line heuristic (`    at fn (file:line)` or `\n  at `).
    for line in text.lines() {
        let trimmed_start = line.trim_start();
        if line.len() > trimmed_start.len()
            && trimmed_start.starts_with("at ")
            && (trimmed_start.contains(':') || trimmed_start.contains('('))
        {
            return true;
        }
    }

    // 3. File-edit / execution tool names in `[tools: ...]` marker.
    for segment in lower.split("[tools:").skip(1) {
        let end = segment.find(']').unwrap_or(segment.len());
        let tools_slice = &segment[..end];
        for raw_name in tools_slice.split(',') {
            let tool = raw_name.trim();
            if is_coding_tool_name(tool) {
                return true;
            }
        }
    }

    // 4. Direct tool identifiers in constructed previews (e.g. `edit_file`, `apply_patch`).
    const EXPLICIT_TOOL_TOKENS: &[&str] = &[
        "edit_file",
        "write_file",
        "apply_patch",
        "str_replace",
        "run_bash",
        "shell_exec",
        "grep_search",
    ];
    EXPLICIT_TOOL_TOKENS.iter().any(|tok| lower.contains(tok))
}

fn is_coding_tool_name(tool_lower: &str) -> bool {
    const CODING_TOOL_MARKERS: &[&str] = &["edit", "write", "bash", "shell", "patch", "grep"];
    CODING_TOOL_MARKERS
        .iter()
        .any(|marker| tool_lower.contains(marker))
}

fn default_slot_available(ctx: &RoutingContext<'_>) -> bool {
    ctx.slots.contains_key(&SlotAlias::Default)
        || ctx.grace.is_reloading(Some(SlotAlias::Default), None)
        || ctx.sleeping_slots.contains_key(&SlotAlias::Default)
        || ctx
            .parked_workers
            .values()
            .any(|p| p.slot == Some(SlotAlias::Default))
}

fn active_auto_slot(ctx: &RoutingContext<'_>) -> &'static str {
    if ctx.routing_config.global_mode == RoutingMode::Smart {
        "smart"
    } else {
        "default"
    }
}

/// Evaluate deterministic `0 ms` Smart-Switch rules against the live registry.
#[must_use]
pub fn evaluate_route(
    ctx: &RoutingContext<'_>,
    requested_model: &str,
    forced_slot: Option<SlotAlias>,
    signals: &RequestSignals,
) -> SmartResolveOutcome {
    let est_tokens = if signals.estimated_tokens > 0 {
        Some(signals.estimated_tokens)
    } else {
        None
    };

    // 1. EndpointModality: /v1/embeddings -> embed, /v1/audio/speech -> tts,
    //    /v1/audio/transcriptions -> stt.
    if let Some(slot) = forced_slot {
        return resolve_modality_slot(ctx, requested_model, slot, signals, est_tokens);
    }

    // Virtual `"switchboard"` auto-follow model & sticky `enforce_active_model` (`ORD-018`).
    let should_auto_follow = requested_model.eq_ignore_ascii_case("switchboard")
        || (ctx.enforce_active_model
            && SlotAlias::parse_opt(requested_model).is_none()
            && !ctx.workers.contains_key(requested_model)
            && !ctx.parked_workers.contains_key(requested_model)
            && !ctx.woken_worker_aliases.contains_key(requested_model)
            && default_slot_available(ctx));
    let effective_model: &str = if should_auto_follow {
        active_auto_slot(ctx)
    } else {
        requested_model
    };

    // Determine initial requested slot and base binding / direct match.
    let requested_slot = SlotAlias::parse_opt(effective_model);

    // Check if the explicitly requested slot is currently reloading, sleeping, or parked.
    if let Some(slot) = requested_slot {
        if ctx.grace.is_reloading(Some(slot), None) {
            return SmartResolveOutcome::Reloading {
                slot_label: slot.as_str().to_string(),
                node_id: ctx.slots.get(&slot).map(|b| b.node_id.clone()),
            };
        }
        if ctx.sleeping_slots.contains_key(&slot) && !slot_has_live_worker(ctx, slot) {
            return SmartResolveOutcome::Sleeping { slot };
        }
        if !slot_has_live_worker(ctx, slot) {
            if let Some(parked) = ctx.parked_workers.values().find(|p| p.slot == Some(slot)) {
                if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                    return SmartResolveOutcome::Reloading {
                        slot_label: slot.as_str().to_string(),
                        node_id: Some(parked.node_id.clone()),
                    };
                }
                return SmartResolveOutcome::Parked {
                    worker_id: parked.worker_id.clone(),
                };
            }
        }
    }

    // Resolve initial candidate slot + binding (or direct worker/model match).
    let (resolved_slot, base_binding, direct_target): (
        SlotAlias,
        Option<&SlotBinding>,
        Option<Arc<WorkerTarget>>,
    ) = if let Some(slot) = requested_slot {
        if let Some(binding) = ctx.slots.get(&slot) {
            (slot, Some(binding), None)
        } else if slot == SlotAlias::Ocr || slot == SlotAlias::Vision {
            // Companion fallback: `ocr <-> vision` across live -> reloading -> sleeping -> parked.
            let companion = if slot == SlotAlias::Ocr {
                SlotAlias::Vision
            } else {
                SlotAlias::Ocr
            };
            let require_vision = slot == SlotAlias::Vision;
            match resolve_companion_slot(ctx, companion, require_vision) {
                CompanionLookup::Live(binding) => (companion, Some(binding), None),
                CompanionLookup::Outcome(outcome) => return *outcome,
                CompanionLookup::None => {
                    return SmartResolveOutcome::Missing(format!(
                        "slot `{slot}` has no bound worker"
                    ));
                }
            }
        } else if slot == SlotAlias::Smart {
            // `smart` may route via CodingVsPlanningHeuristic or fall back to `default`.
            if slot_has_live_worker(ctx, SlotAlias::Default) {
                (SlotAlias::Smart, ctx.slots.get(&SlotAlias::Default), None)
            } else {
                // Allow Smart rules (vision, coding/planning, etc.) to pick a healthy worker;
                // if nothing is selected, `default` reloading/sleeping/parked is checked below.
                (SlotAlias::Smart, None, None)
            }
        } else {
            return SmartResolveOutcome::Missing(format!("slot `{slot}` has no bound worker"));
        }
    } else if let Some(target) = find_direct_worker(ctx, effective_model, signals) {
        let slot = target.slot.unwrap_or(SlotAlias::Default);
        if is_worker_reloading(ctx, &target.worker_id, Some(slot)) {
            return SmartResolveOutcome::Reloading {
                slot_label: slot.as_str().to_string(),
                node_id: Some(target.node_id.clone()),
            };
        }
        (slot, ctx.slots.get(&slot), Some(target))
    } else if let Some(parked) = find_parked_worker(ctx, effective_model) {
        let slot_label = parked
            .slot
            .map(|s| s.as_str().to_string())
            .unwrap_or_else(|| parked.model_name.clone());
        if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
            return SmartResolveOutcome::Reloading {
                slot_label,
                node_id: Some(parked.node_id.clone()),
            };
        }
        return SmartResolveOutcome::Parked {
            worker_id: parked.worker_id.clone(),
        };
    } else {
        // Harness-friendly fallback: unknown model IDs map to `default` slot.
        if ctx.grace.is_reloading(Some(SlotAlias::Default), None) {
            return SmartResolveOutcome::Reloading {
                slot_label: SlotAlias::Default.as_str().to_string(),
                node_id: Some("local".to_string()),
            };
        }
        if ctx.sleeping_slots.contains_key(&SlotAlias::Default)
            && !slot_has_live_worker(ctx, SlotAlias::Default)
        {
            return SmartResolveOutcome::Sleeping {
                slot: SlotAlias::Default,
            };
        }
        if !slot_has_live_worker(ctx, SlotAlias::Default) {
            if let Some(parked) = ctx
                .parked_workers
                .values()
                .find(|p| p.slot == Some(SlotAlias::Default))
            {
                if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                    return SmartResolveOutcome::Reloading {
                        slot_label: SlotAlias::Default.as_str().to_string(),
                        node_id: Some(parked.node_id.clone()),
                    };
                }
                return SmartResolveOutcome::Parked {
                    worker_id: parked.worker_id.clone(),
                };
            }
        }
        match ctx.slots.get(&SlotAlias::Default) {
            Some(binding) => (SlotAlias::Default, Some(binding), None),
            None => {
                return SmartResolveOutcome::Missing(format!(
                    "no worker available for requested model `{requested_model}` and `default` slot is unbound"
                ));
            }
        }
    };

    // Determine effective routing mode (per-slot mode_override takes precedence over global_mode).
    let effective_mode = base_binding
        .and_then(|b| b.mode_override)
        .or_else(|| {
            requested_slot
                .and_then(|s| ctx.slots.get(&s))
                .and_then(|b| b.mode_override)
        })
        .unwrap_or(ctx.routing_config.global_mode);

    // Check reloading on primary bound worker before evaluating rules.
    if let Some(binding) = base_binding {
        if is_worker_reloading(ctx, &binding.worker_id, Some(resolved_slot)) {
            return SmartResolveOutcome::Reloading {
                slot_label: resolved_slot.as_str().to_string(),
                node_id: Some(binding.node_id.clone()),
            };
        }
    }

    // Resolve primary candidate worker (if healthy & on an online node).
    let primary_candidate: Option<Arc<WorkerTarget>> = if let Some(direct) = direct_target {
        if is_target_healthy_and_online(ctx, &direct) {
            Some(direct)
        } else {
            None
        }
    } else if let Some(binding) = base_binding {
        ctx.workers
            .get(&binding.worker_id)
            .filter(|t| is_target_healthy_and_online(ctx, t))
            .cloned()
    } else {
        None
    };

    // 2. ManualPin: strictly obey the pinned target (load-balancing across identical replicas).
    if effective_mode == RoutingMode::ManualPin {
        if let Some(primary) = primary_candidate {
            let (target, replica_idx, replica_total) =
                select_replica_for_request(ctx, &primary, signals, effective_model);
            let mut reason = if requested_slot.is_some() {
                format!(
                    "manual pin on slot `{resolved_slot}` routed to `{}`",
                    target.worker_id
                )
            } else {
                format!(
                    "manual pin routed `{requested_model}` to `{}`",
                    target.worker_id
                )
            };
            append_replica_reason(&mut reason, replica_idx, replica_total, target.in_flight_count());
            return SmartResolveOutcome::Ready {
                decision: build_decision(
                    requested_model,
                    resolved_slot,
                    &target,
                    SmartRuleId::ManualPin,
                    reason,
                    est_tokens,
                    None,
                    None,
                    CascadeDecisionMeta::default(),
                ),
                target,
                failover_alert: None,
            };
        }
        // Even in ManualPin, allow NodeFailover when primary is down & failover is enabled.
        return attempt_failover(
            ctx,
            requested_model,
            resolved_slot,
            base_binding,
            signals,
            est_tokens,
        );
    }

    // === Smart Mode Deterministic Precedence ===
    let mut selected: Option<Arc<WorkerTarget>> = primary_candidate.clone();
    let mut selected_slot = resolved_slot;
    let mut rule_id = SmartRuleId::ManualPin;
    let mut reason = selected
        .as_ref()
        .map(|t| {
            format!(
                "slot `{resolved_slot}` routed to worker `{}`",
                t.worker_id
            )
        })
        .unwrap_or_default();
    let mut failover_from: Option<String> = None;
    let mut failover_alert: Option<(String, String)> = None;

    // If primary is down/offline/unhealthy, check NodeFailover early so Smart rules
    // operate on a healthy survivor (or report NodeFailover directly).
    if selected.is_none() {
        if let SmartResolveOutcome::Ready {
            target,
            decision,
            failover_alert: alert,
        } = attempt_failover(
            ctx,
            requested_model,
            resolved_slot,
            base_binding,
            signals,
            est_tokens,
        ) {
            selected = Some(target);
            selected_slot = decision.resolved_slot;
            rule_id = decision.rule_id;
            reason = decision.reason;
            failover_from = decision.failover_from;
            failover_alert = alert;
        }
    }

    // Track whether a higher-precedence capability rule already fired.
    let mut capability_rule_locked = false;
    let mut cascade_meta = CascadeDecisionMeta::default();
    let mut cascade_handled = false;

    // 3. MultimodalVision: image payload -> vision-capable worker.
    if ctx.routing_config.enable_vision_rule && signals.has_images {
        if let Some((vision_target, vision_slot)) = select_vision_worker(ctx, selected.as_ref()) {
            selected = Some(vision_target.clone());
            selected_slot = vision_slot;
            rule_id = SmartRuleId::MultimodalVision;
            reason = format!(
                "multimodal image payload routed to vision-capable worker `{}`",
                vision_target.worker_id
            );
            capability_rule_locked = true;
        } else {
            // Check reloading/sleeping/parked companion vision/ocr slots before falling back to text-only Default.
            for companion in [SlotAlias::Vision, SlotAlias::Ocr] {
                if let CompanionLookup::Outcome(outcome) =
                    resolve_companion_slot(ctx, companion, true)
                {
                    return *outcome;
                }
            }
        }
    }

    // 4. ContextLengthEscalation: estimated_tokens > current target max_seq_len -> larger KV worker.
    //    `max_seq_len == 0` (`MAX_SEQ_LEN_AUTO`) denotes engine-managed auto-ctx, so do not escalate.
    if ctx.routing_config.enable_context_escalation_rule && signals.estimated_tokens > 0 {
        let current_max = selected
            .as_ref()
            .map(|t| worker_max_seq_len(ctx, t))
            .unwrap_or(0);
        if current_max > 0 && signals.estimated_tokens > current_max {
            if let Some((esc_target, esc_slot)) = select_context_escalation_worker(
                ctx,
                signals.estimated_tokens,
                current_max,
                signals.has_images,
                signals.has_tools,
            ) {
                let esc_max = worker_max_seq_len(ctx, &esc_target);
                selected = Some(esc_target.clone());
                selected_slot = esc_slot;
                rule_id = SmartRuleId::ContextLengthEscalation;
                reason = format!(
                    "estimated {} tokens exceeded {} ctx; escalated to `{}` ({} ctx)",
                    signals.estimated_tokens, current_max, esc_target.worker_id, esc_max
                );
                capability_rule_locked = true;
            }
        }
    }

    // 5. ToolCallingCapability: non-empty tools[] & current target lacks supports_tools.
    if ctx.routing_config.enable_tool_calling_rule && signals.has_tools {
        let current_supports_tools = selected
            .as_ref()
            .is_some_and(|t| t.capabilities.supports_tools);
        if !current_supports_tools {
            if let Some((tool_target, tool_slot)) = select_tool_calling_worker(
                ctx,
                signals.has_images,
                signals.estimated_tokens,
            ) {
                selected = Some(tool_target.clone());
                selected_slot = tool_slot;
                rule_id = SmartRuleId::ToolCallingCapability;
                reason = format!(
                    "non-empty tools[] routed to tool-capable worker `{}`",
                    tool_target.worker_id
                );
                capability_rule_locked = true;
            }
        }
    }

    // 5b. CalibratedCascade (`ORD-023` + `ORD-024` Two-Stop Single-Pass Check):
    //     when enabled in Smart mode on default/smart/fast or auto-follow `"switchboard"`,
    //     keep high-confidence requests (`p >= threshold`) on the Fast tier (exiting early
    //     at Stop 1 when confident and clean) and auto-escalate low-confidence requests
    //     (`p < threshold`) to the Heavy escalation tier (auto-waking sleeping/parked slots).
    let cascade_target_eligible = should_auto_follow
        || matches!(
            requested_slot,
            Some(SlotAlias::Default | SlotAlias::Smart | SlotAlias::Fast)
        );
    if !capability_rule_locked
        && ctx.routing_config.enable_calibrated_cascade
        && cascade_target_eligible
    {
        let fast_choice = select_cascade_fast_worker(ctx, selected.as_ref(), signals);
        let fast_max = fast_choice
            .as_ref()
            .map(|(t, _)| worker_max_seq_len(ctx, t))
            .unwrap_or(0);
        let threshold = ctx.routing_config.cascade_confidence_threshold;
        let two_stop_enabled = ctx.routing_config.cascade_two_stop_enabled;
        let stop1 = ctx
            .routing_config
            .cascade_stop1_depth_pct
            .clamp(MIN_CASCADE_STOP1_DEPTH_PCT, MAX_CASCADE_STOP1_DEPTH_PCT);
        let stop2 = ctx.routing_config.cascade_stop2_depth_pct.clamp(
            (stop1 + 1).max(MIN_CASCADE_STOP2_DEPTH_PCT),
            MAX_CASCADE_STOP2_DEPTH_PCT,
        );

        let (
            p,
            latency_us,
            score_source,
            tags,
            stop_reached,
            tap_depth_pct,
            tap_layer,
            coding_engram_recommended,
        ) = if let Some((ext_p, ext_us)) = signals.external_cascade_score {
            let meta = signals.external_cascade_meta.unwrap_or_default();
            let (stop_r, depth_p) = if two_stop_enabled {
                let s = match meta.stop_reached {
                    Some(1) => 1u8,
                    Some(2) => 2u8,
                    _ => {
                        if ext_p >= threshold {
                            1u8
                        } else {
                            2u8
                        }
                    }
                };
                let d = meta
                    .tap_depth_pct
                    .map(|raw| raw.clamp(1, MAX_CASCADE_STOP2_DEPTH_PCT))
                    .unwrap_or(if s == 1 { stop1 } else { stop2 });
                (Some(s), Some(d))
            } else {
                (meta.stop_reached, meta.tap_depth_pct)
            };
            let source = if meta.temp_floor_clamped {
                "external classifier, T_cal>=1.0 floor"
            } else {
                "external classifier"
            };
            (
                ext_p,
                ext_us,
                source,
                Vec::new(),
                stop_r,
                depth_p,
                meta.tap_layer,
                meta.coding_engram_recommended,
            )
        } else {
            let eval = evaluate_two_stop_cascade(
                signals,
                fast_max,
                threshold,
                two_stop_enabled,
                stop1,
                stop2,
            );
            let source = if signals.external_cascade_failed {
                "built-in heuristic fallback (external classifier unavailable)"
            } else {
                "built-in heuristic scorer"
            };
            (
                eval.confidence,
                eval.latency_us,
                source,
                eval.tags,
                eval.stop_reached,
                eval.tap_depth_pct,
                None,
                eval.coding_engram_recommended,
            )
        };

        let stop_prefix = match (stop_reached, tap_depth_pct) {
            (Some(s), Some(d)) => format!("Stop {s} ({d}%): "),
            (Some(s), None) => format!("Stop {s}: "),
            _ => String::new(),
        };

        let evaluated_meta = CascadeDecisionMeta {
            confidence: Some(p),
            latency_us: Some(latency_us),
            stop_reached,
            tap_depth_pct,
            tap_layer,
            coding_engram_recommended,
        };

        if p >= threshold {
            if let Some((fast_target, fast_slot)) = fast_choice {
                selected = Some(fast_target.clone());
                selected_slot = fast_slot;
                rule_id = SmartRuleId::CalibratedCascade;
                cascade_meta = evaluated_meta;
                reason = if stop_reached == Some(1) {
                    format!(
                        "{stop_prefix}p={p} >= {threshold}; early-exit kept fast worker `{}` in {latency_us} µs ({score_source})",
                        fast_target.worker_id
                    )
                } else {
                    format!(
                        "{stop_prefix}p={p} >= {threshold}; kept fast worker `{}` in {latency_us} µs ({score_source})",
                        fast_target.worker_id
                    )
                };
                cascade_handled = true;
            }
        } else {
            // Escalate: check if explicit cascade_escalate_slot (or Planner) is reloading/sleeping/parked.
            let wake_slot = ctx
                .routing_config
                .cascade_escalate_slot
                .or(Some(SlotAlias::Planner));
            if let Some(esc_slot) = wake_slot {
                if let Some(outcome) = check_cascade_slot_wake_or_reload(ctx, esc_slot) {
                    return outcome;
                }
            }

            let fast_id = fast_choice.as_ref().map(|(t, _)| t.worker_id.as_str());
            if let Some((heavy_target, heavy_slot)) =
                select_cascade_heavy_worker(ctx, fast_id, signals)
            {
                let tag_suffix = if tags.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", tags.join(", "))
                };
                selected = Some(heavy_target.clone());
                selected_slot = heavy_slot;
                rule_id = SmartRuleId::CalibratedCascade;
                cascade_meta = evaluated_meta;
                reason = format!(
                    "{stop_prefix}p={p} < {threshold}; escalated in {latency_us} µs ({score_source}{tag_suffix}) -> `{}`",
                    heavy_target.worker_id
                );
                cascade_handled = true;
            } else if let Some((fast_target, fast_slot)) = fast_choice {
                selected = Some(fast_target.clone());
                selected_slot = fast_slot;
                rule_id = SmartRuleId::CalibratedCascade;
                cascade_meta = evaluated_meta;
                reason = format!(
                    "{stop_prefix}p={p} < {threshold}; no distinct heavy worker available, kept `{}` ({latency_us} µs, {score_source})",
                    fast_target.worker_id
                );
                cascade_handled = true;
            }
        }
    }

    // 6. CodingVsPlanningHeuristic: on `SlotAlias::Smart`, route coding markers -> `coder`
    //    and planning/prose -> `planner` when bound & healthy.
    if !capability_rule_locked
        && !cascade_handled
        && ctx.routing_config.enable_coding_planning_heuristic
        && requested_slot == Some(SlotAlias::Smart)
    {
        let wants_coder = is_coding_request(signals);
        let desired_slot = if wants_coder {
            SlotAlias::Coder
        } else {
            SlotAlias::Planner
        };

        if ctx.grace.is_reloading(Some(desired_slot), None) {
            return SmartResolveOutcome::Reloading {
                slot_label: desired_slot.as_str().to_string(),
                node_id: ctx.slots.get(&desired_slot).map(|b| b.node_id.clone()),
            };
        }

        if ctx.sleeping_slots.contains_key(&desired_slot) && !slot_has_live_worker(ctx, desired_slot)
        {
            return SmartResolveOutcome::Sleeping { slot: desired_slot };
        }

        if let Some(desired_binding) = ctx.slots.get(&desired_slot) {
            if let Some(candidate) = ctx
                .workers
                .get(&desired_binding.worker_id)
                .filter(|t| is_target_healthy_and_online(ctx, t))
                .cloned()
            {
                let fits_context = !ctx.routing_config.enable_context_escalation_rule
                    || worker_fits_context(ctx, &candidate, signals.estimated_tokens);
                let fits_tools = !ctx.routing_config.enable_tool_calling_rule
                    || !signals.has_tools
                    || candidate.capabilities.supports_tools;
                if fits_context && fits_tools {
                    selected = Some(candidate.clone());
                    selected_slot = desired_slot;
                    rule_id = SmartRuleId::CodingVsPlanningHeuristic;
                    reason = if wants_coder {
                        format!(
                            "smart heuristic detected coding markers; routed to `coder` worker `{}`",
                            candidate.worker_id
                        )
                    } else {
                        format!(
                            "smart heuristic detected planning/prose prompt; routed to `planner` worker `{}`",
                            candidate.worker_id
                        )
                    };
                }
            }
        }
    }

    // Ensure we have a selected target; if still none on `smart`, check `default`
    // reloading -> sleeping -> parked before returning Missing.
    let mut target = match selected {
        Some(t) => t,
        None => {
            if requested_slot == Some(SlotAlias::Smart) {
                if ctx.grace.is_reloading(Some(SlotAlias::Default), None) {
                    return SmartResolveOutcome::Reloading {
                        slot_label: SlotAlias::Default.as_str().to_string(),
                        node_id: ctx
                            .slots
                            .get(&SlotAlias::Default)
                            .map(|b| b.node_id.clone())
                            .or_else(|| Some("local".to_string())),
                    };
                }
                if ctx.sleeping_slots.contains_key(&SlotAlias::Default)
                    && !slot_has_live_worker(ctx, SlotAlias::Default)
                {
                    return SmartResolveOutcome::Sleeping {
                        slot: SlotAlias::Default,
                    };
                }
                if !slot_has_live_worker(ctx, SlotAlias::Default) {
                    if let Some(parked) = ctx
                        .parked_workers
                        .values()
                        .find(|p| p.slot == Some(SlotAlias::Default))
                    {
                        if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                            return SmartResolveOutcome::Reloading {
                                slot_label: SlotAlias::Default.as_str().to_string(),
                                node_id: Some(parked.node_id.clone()),
                            };
                        }
                        return SmartResolveOutcome::Parked {
                            worker_id: parked.worker_id.clone(),
                        };
                    }
                }
            }
            return SmartResolveOutcome::Missing(format!(
                "no healthy online worker available for requested model `{requested_model}`"
            ));
        }
    };

    // 6b. Multi-Replica Least-Busy + Round-Robin Load-Balancing (ORD-015)
    //     Runs before cross-model QueueDepthSpillover so identical sibling replicas
    //     share load evenly before spilling to a different model.
    let (balanced_target, replica_idx, replica_total) =
        select_replica_for_request(ctx, &target, signals, effective_model);
    if replica_total > 1 {
        append_replica_reason(
            &mut reason,
            replica_idx,
            replica_total,
            balanced_target.in_flight_count(),
        );
    }
    target = balanced_target;

    // 7. QueueDepthSpillover: if selected target is saturated (`in_flight >= threshold`),
    //    spill over to an idle/least-loaded healthy worker matching required capabilities.
    let mut spillover_from: Option<String> = None;
    let threshold = ctx.routing_config.queue_spillover_threshold;
    if ctx.routing_config.enable_queue_spillover
        && threshold > 0
        && target.in_flight_count() >= threshold
    {
        if let Some(alt) = select_spillover_worker(
            ctx,
            &target,
            signals.has_images,
            signals.has_tools,
            signals.estimated_tokens,
        ) {
            let busy_id = target.worker_id.clone();
            let busy_count = target.in_flight_count();
            let alt_count = alt.in_flight_count();
            spillover_from = Some(busy_id.clone());
            rule_id = SmartRuleId::QueueDepthSpillover;
            reason = format!(
                "worker `{busy_id}` busy (in_flight={busy_count} >= {threshold}); spilled over to `{}` (in_flight={alt_count})",
                alt.worker_id
            );
            target = alt;
        }
    }

    let decision = build_decision(
        requested_model,
        selected_slot,
        &target,
        rule_id,
        reason,
        est_tokens,
        spillover_from,
        failover_from,
        cascade_meta,
    );

    SmartResolveOutcome::Ready {
        target,
        decision,
        failover_alert,
    }
}

fn resolve_modality_slot(
    ctx: &RoutingContext<'_>,
    requested_model: &str,
    slot: SlotAlias,
    signals: &RequestSignals,
    est_tokens: Option<u32>,
) -> SmartResolveOutcome {
    if ctx.grace.is_reloading(Some(slot), None) {
        return SmartResolveOutcome::Reloading {
            slot_label: slot.as_str().to_string(),
            node_id: ctx.slots.get(&slot).map(|b| b.node_id.clone()),
        };
    }
    if ctx.sleeping_slots.contains_key(&slot) && !slot_has_live_worker(ctx, slot) {
        return SmartResolveOutcome::Sleeping { slot };
    }
    if !slot_has_live_worker(ctx, slot) {
        if let Some(parked) = ctx.parked_workers.values().find(|p| p.slot == Some(slot)) {
            if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                return SmartResolveOutcome::Reloading {
                    slot_label: slot.as_str().to_string(),
                    node_id: Some(parked.node_id.clone()),
                };
            }
            return SmartResolveOutcome::Parked {
                worker_id: parked.worker_id.clone(),
            };
        }
    }
    if let Some(binding) = ctx.slots.get(&slot) {
        if is_worker_reloading(ctx, &binding.worker_id, Some(slot)) {
            return SmartResolveOutcome::Reloading {
                slot_label: slot.as_str().to_string(),
                node_id: Some(binding.node_id.clone()),
            };
        }
        if let Some(primary) = ctx
            .workers
            .get(&binding.worker_id)
            .filter(|t| is_target_healthy_and_online(ctx, t))
            .cloned()
        {
            let (target, replica_idx, replica_total) =
                select_replica_for_request(ctx, &primary, signals, requested_model);
            let mut reason = format!("modality endpoint routed to `{slot}` slot");
            append_replica_reason(&mut reason, replica_idx, replica_total, target.in_flight_count());
            return SmartResolveOutcome::Ready {
                decision: build_decision(
                    requested_model,
                    slot,
                    &target,
                    SmartRuleId::EndpointModality,
                    reason,
                    est_tokens,
                    None,
                    None,
                    CascadeDecisionMeta::default(),
                ),
                target,
                failover_alert: None,
            };
        }
        if ctx.routing_config.enable_failover {
            return attempt_failover(
                ctx,
                requested_model,
                slot,
                Some(binding),
                signals,
                est_tokens,
            );
        }
    }

    if let Some(primary) = find_direct_worker(ctx, requested_model, signals) {
        if is_worker_reloading(ctx, &primary.worker_id, Some(slot)) {
            return SmartResolveOutcome::Reloading {
                slot_label: slot.as_str().to_string(),
                node_id: Some(primary.node_id.clone()),
            };
        }
        if is_target_healthy_and_online(ctx, &primary) {
            let (target, replica_idx, replica_total) =
                select_replica_for_request(ctx, &primary, signals, requested_model);
            let mut reason = format!("modality endpoint matched worker `{}`", target.worker_id);
            append_replica_reason(&mut reason, replica_idx, replica_total, target.in_flight_count());
            return SmartResolveOutcome::Ready {
                decision: build_decision(
                    requested_model,
                    slot,
                    &target,
                    SmartRuleId::EndpointModality,
                    reason,
                    est_tokens,
                    None,
                    None,
                    CascadeDecisionMeta::default(),
                ),
                target,
                failover_alert: None,
            };
        }
    }

    if let Some(parked) = find_parked_worker(ctx, requested_model) {
        if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
            return SmartResolveOutcome::Reloading {
                slot_label: slot.as_str().to_string(),
                node_id: Some(parked.node_id.clone()),
            };
        }
        return SmartResolveOutcome::Parked {
            worker_id: parked.worker_id.clone(),
        };
    }

    SmartResolveOutcome::Missing(format!(
        "no healthy worker bound to `{slot}` slot for model `{requested_model}`"
    ))
}

fn attempt_failover(
    ctx: &RoutingContext<'_>,
    requested_model: &str,
    slot: SlotAlias,
    binding: Option<&SlotBinding>,
    signals: &RequestSignals,
    est_tokens: Option<u32>,
) -> SmartResolveOutcome {
    if !ctx.routing_config.enable_failover {
        return SmartResolveOutcome::Missing(format!(
            "primary worker for slot `{slot}` is unavailable and failover is disabled"
        ));
    }

    let failed_node_id = binding
        .map(|b| b.node_id.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let failed_worker_label = binding
        .map(|b| format!("{}:{}", b.node_id, b.worker_id))
        .unwrap_or_else(|| requested_model.to_string());

    // 1. Walk explicit `binding.fallback_chain` in order (supports worker_id or slot alias).
    if let Some(b) = binding {
        for entry in &b.fallback_chain {
            let candidate = ctx.workers.get(entry).cloned().or_else(|| {
                SlotAlias::parse_opt(entry)
                    .and_then(|s| ctx.slots.get(&s))
                    .and_then(|sb| ctx.workers.get(&sb.worker_id))
                    .cloned()
            });
            if let Some(target) = candidate {
                if target.worker_id != b.worker_id && is_target_healthy_and_online(ctx, &target) {
                    let fallback_id = target.worker_id.clone();
                    return SmartResolveOutcome::Ready {
                        decision: build_decision(
                            requested_model,
                            slot,
                            &target,
                            SmartRuleId::NodeFailover,
                            format!(
                                "primary `{failed_worker_label}` offline/unhealthy; failed over to `{fallback_id}` on node `{}`",
                                target.node_id
                            ),
                            est_tokens,
                            None,
                            Some(failed_worker_label),
                            CascadeDecisionMeta::default(),
                        ),
                        target,
                        failover_alert: Some((failed_node_id, fallback_id)),
                    };
                }
            }
        }
    }

    // 2. If the primary node itself is offline and no explicit fallback chain matched,
    //    prefer healthy companion (`ocr <-> vision`) before `default`, then any online worker.
    let primary_node_offline = binding
        .and_then(|b| ctx.node_online.get(&b.node_id).copied())
        .is_some_and(|online| !online);

    if primary_node_offline {
        let companion_worker = match slot {
            SlotAlias::Ocr => ctx
                .slots
                .get(&SlotAlias::Vision)
                .and_then(|b| ctx.workers.get(&b.worker_id))
                .filter(|t| is_target_healthy_and_online(ctx, t))
                .cloned(),
            SlotAlias::Vision => ctx
                .slots
                .get(&SlotAlias::Ocr)
                .and_then(|b| ctx.workers.get(&b.worker_id))
                .filter(|t| is_target_healthy_and_online(ctx, t) && t.capabilities.supports_vision)
                .cloned(),
            _ if signals.has_images => select_vision_worker(ctx, None).map(|(t, _)| t),
            _ => None,
        };
        let fallback_worker = companion_worker
            .or_else(|| {
                ctx.slots
                    .get(&SlotAlias::Default)
                    .and_then(|db| ctx.workers.get(&db.worker_id))
                    .filter(|t| is_target_healthy_and_online(ctx, t))
                    .cloned()
            })
            .or_else(|| {
                healthy_online_workers(ctx)
                    .into_iter()
                    .filter(|t| !signals.has_images || t.capabilities.supports_vision)
                    .min_by_key(|t| (t.in_flight_count(), t.worker_id.clone()))
            });

        if let Some(target) = fallback_worker {
            let fallback_id = target.worker_id.clone();
            return SmartResolveOutcome::Ready {
                decision: build_decision(
                    requested_model,
                    slot,
                    &target,
                    SmartRuleId::NodeFailover,
                    format!(
                        "node `{failed_node_id}` offline; failed over to `{fallback_id}` on node `{}`",
                        target.node_id
                    ),
                    est_tokens,
                    None,
                    Some(failed_worker_label),
                    CascadeDecisionMeta::default(),
                ),
                target,
                failover_alert: Some((failed_node_id, fallback_id)),
            };
        }
    }

    SmartResolveOutcome::Missing(format!(
        "slot `{slot}` primary `{failed_worker_label}` is unavailable and no healthy fallback worker was found"
    ))
}

fn select_vision_worker(
    ctx: &RoutingContext<'_>,
    current: Option<&Arc<WorkerTarget>>,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    // 1. Prefer the worker bound to `SlotAlias::Vision` if healthy, online, and vision-capable.
    if let Some(binding) = ctx.slots.get(&SlotAlias::Vision) {
        if let Some(target) = ctx.workers.get(&binding.worker_id) {
            if is_target_healthy_and_online(ctx, target) && target.capabilities.supports_vision {
                return Some((Arc::clone(target), SlotAlias::Vision));
            }
        }
    }

    // 2. Companion fallback: prefer `SlotAlias::Ocr` if bound, healthy, online, and vision-capable.
    if let Some(binding) = ctx.slots.get(&SlotAlias::Ocr) {
        if let Some(target) = ctx.workers.get(&binding.worker_id) {
            if is_target_healthy_and_online(ctx, target) && target.capabilities.supports_vision {
                return Some((Arc::clone(target), SlotAlias::Ocr));
            }
        }
    }

    // 3. If current target already supports vision, keep it under MultimodalVision.
    if let Some(cur) = current {
        if cur.capabilities.supports_vision && is_target_healthy_and_online(ctx, cur) {
            return Some((Arc::clone(cur), cur.slot.unwrap_or(SlotAlias::Vision)));
        }
    }

    // 4. Otherwise pick the least-loaded healthy online worker supporting vision.
    healthy_online_workers(ctx)
        .into_iter()
        .filter(|t| t.capabilities.supports_vision)
        .min_by_key(|t| (t.in_flight_count(), t.worker_id.clone()))
        .map(|t| {
            let slot = t.slot.unwrap_or(SlotAlias::Vision);
            (t, slot)
        })
}

fn select_context_escalation_worker(
    ctx: &RoutingContext<'_>,
    estimated_tokens: u32,
    current_max: u32,
    needs_vision: bool,
    needs_tools: bool,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    let candidates: Vec<Arc<WorkerTarget>> = healthy_online_workers(ctx)
        .into_iter()
        .filter(|t| {
            let max_len = worker_max_seq_len(ctx, t);
            max_len > current_max
                && max_len >= estimated_tokens
                && (!needs_vision || t.capabilities.supports_vision)
        })
        .collect();

    if candidates.is_empty() {
        return None;
    }

    // Prefer tool-capable if requested, then fewest in-flight, then largest max_seq_len.
    let best = candidates.into_iter().min_by_key(|t| {
        let tool_penalty = u8::from(needs_tools && !t.capabilities.supports_tools);
        let max_len = worker_max_seq_len(ctx, t);
        (
            tool_penalty,
            t.in_flight_count(),
            std::cmp::Reverse(max_len),
            t.worker_id.clone(),
        )
    })?;
    let slot = best.slot.unwrap_or(SlotAlias::Default);
    Some((best, slot))
}

fn select_tool_calling_worker(
    ctx: &RoutingContext<'_>,
    needs_vision: bool,
    estimated_tokens: u32,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    let best = healthy_online_workers(ctx)
        .into_iter()
        .filter(|t| {
            t.capabilities.supports_tools
                && (!needs_vision || t.capabilities.supports_vision)
                && worker_fits_context(ctx, t, estimated_tokens)
        })
        .min_by_key(|t| (t.in_flight_count(), t.worker_id.clone()))?;
    let slot = best.slot.unwrap_or(SlotAlias::Default);
    Some((best, slot))
}

fn select_spillover_worker(
    ctx: &RoutingContext<'_>,
    busy: &Arc<WorkerTarget>,
    needs_vision: bool,
    needs_tools: bool,
    estimated_tokens: u32,
) -> Option<Arc<WorkerTarget>> {
    let busy_in_flight = busy.in_flight_count();
    let modality_slots = [SlotAlias::Embed, SlotAlias::Tts, SlotAlias::Stt];

    healthy_online_workers(ctx)
        .into_iter()
        .filter(|t| {
            t.worker_id != busy.worker_id
                && t.in_flight_count() < busy_in_flight
                && !t.slot.is_some_and(|s| modality_slots.contains(&s))
                && (!needs_vision || t.capabilities.supports_vision)
                && (!needs_tools || t.capabilities.supports_tools)
                && worker_fits_context(ctx, t, estimated_tokens)
        })
        .min_by_key(|t| {
            let ttft_key = ctx
                .worker_infos
                .get(&t.worker_id)
                .and_then(|i| i.ttft_ms)
                .map(|v| v.round() as u64)
                .unwrap_or(u64::MAX / 2);
            (t.in_flight_count(), ttft_key, t.worker_id.clone())
        })
}

fn is_cascade_capable(
    ctx: &RoutingContext<'_>,
    target: &WorkerTarget,
    signals: &RequestSignals,
) -> bool {
    if !is_target_healthy_and_online(ctx, target) {
        return false;
    }
    if signals.has_images && !target.capabilities.supports_vision {
        return false;
    }
    if signals.has_tools
        && ctx.routing_config.enable_tool_calling_rule
        && !target.capabilities.supports_tools
    {
        return false;
    }
    if ctx.routing_config.enable_context_escalation_rule
        && !worker_fits_context(ctx, target, signals.estimated_tokens)
    {
        return false;
    }
    true
}

fn bound_cascade_worker(
    ctx: &RoutingContext<'_>,
    slot: SlotAlias,
    signals: &RequestSignals,
    exclude_worker_id: Option<&str>,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    let binding = ctx.slots.get(&slot)?;
    if exclude_worker_id == Some(binding.worker_id.as_str()) {
        return None;
    }
    let target = ctx.workers.get(&binding.worker_id)?;
    if is_cascade_capable(ctx, target, signals) {
        Some((Arc::clone(target), slot))
    } else {
        None
    }
}

fn select_cascade_fast_worker(
    ctx: &RoutingContext<'_>,
    current: Option<&Arc<WorkerTarget>>,
    signals: &RequestSignals,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    if let Some(explicit) = ctx.routing_config.cascade_fast_slot {
        if let Some(found) = bound_cascade_worker(ctx, explicit, signals, None) {
            return Some(found);
        }
    }
    if let Some(found) = bound_cascade_worker(ctx, SlotAlias::Fast, signals, None) {
        return Some(found);
    }
    if let Some(found) = bound_cascade_worker(ctx, SlotAlias::Default, signals, None) {
        return Some(found);
    }
    if let Some(cur) = current {
        if is_cascade_capable(ctx, cur, signals) {
            return Some((Arc::clone(cur), cur.slot.unwrap_or(SlotAlias::Default)));
        }
    }
    None
}

fn check_cascade_slot_wake_or_reload(
    ctx: &RoutingContext<'_>,
    slot: SlotAlias,
) -> Option<SmartResolveOutcome> {
    if ctx.grace.is_reloading(Some(slot), None) {
        return Some(SmartResolveOutcome::Reloading {
            slot_label: slot.as_str().to_string(),
            node_id: ctx.slots.get(&slot).map(|b| b.node_id.clone()),
        });
    }
    if ctx.sleeping_slots.contains_key(&slot) && !slot_has_live_worker(ctx, slot) {
        return Some(SmartResolveOutcome::Sleeping { slot });
    }
    if !slot_has_live_worker(ctx, slot) {
        if let Some(parked) = ctx.parked_workers.values().find(|p| p.slot == Some(slot)) {
            if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                return Some(SmartResolveOutcome::Reloading {
                    slot_label: slot.as_str().to_string(),
                    node_id: Some(parked.node_id.clone()),
                });
            }
            return Some(SmartResolveOutcome::Parked {
                worker_id: parked.worker_id.clone(),
            });
        }
    }
    None
}

fn select_cascade_heavy_worker(
    ctx: &RoutingContext<'_>,
    fast_worker_id: Option<&str>,
    signals: &RequestSignals,
) -> Option<(Arc<WorkerTarget>, SlotAlias)> {
    if let Some(explicit) = ctx.routing_config.cascade_escalate_slot {
        if let Some(found) = bound_cascade_worker(ctx, explicit, signals, fast_worker_id) {
            return Some(found);
        }
    }
    if let Some(found) = bound_cascade_worker(ctx, SlotAlias::Planner, signals, fast_worker_id) {
        return Some(found);
    }
    if let Some(found) = bound_cascade_worker(ctx, SlotAlias::Coder, signals, fast_worker_id) {
        return Some(found);
    }

    let modality_slots = [SlotAlias::Embed, SlotAlias::Tts, SlotAlias::Stt];
    healthy_online_workers(ctx)
        .into_iter()
        .filter(|t| {
            fast_worker_id != Some(t.worker_id.as_str())
                && !t.slot.is_some_and(|s| modality_slots.contains(&s))
                && is_cascade_capable(ctx, t, signals)
        })
        .max_by_key(|t| {
            let vram_mib = ctx
                .worker_infos
                .get(&t.worker_id)
                .map(|i| (i.vram_weights_mib + i.vram_kv_mib).round().max(0.0) as u64)
                .unwrap_or(0);
            let is_remote = u8::from(t.node_id != "local");
            (
                vram_mib,
                is_remote,
                std::cmp::Reverse(t.in_flight_count()),
                std::cmp::Reverse(t.worker_id.clone()),
            )
        })
        .map(|t| {
            let slot = t.slot.unwrap_or(SlotAlias::Planner);
            (t, slot)
        })
}

fn healthy_online_workers(ctx: &RoutingContext<'_>) -> Vec<Arc<WorkerTarget>> {
    ctx.workers
        .values()
        .filter(|t| is_target_healthy_and_online(ctx, t))
        .cloned()
        .collect()
}

enum CompanionLookup<'a> {
    Live(&'a SlotBinding),
    Outcome(Box<SmartResolveOutcome>),
    None,
}

fn resolve_companion_slot<'a>(
    ctx: &'a RoutingContext<'a>,
    companion: SlotAlias,
    require_vision: bool,
) -> CompanionLookup<'a> {
    if let Some(binding) = ctx.slots.get(&companion) {
        if ctx
            .workers
            .get(&binding.worker_id)
            .is_some_and(|t| {
                is_target_healthy_and_online(ctx, t)
                    && (!require_vision || t.capabilities.supports_vision)
            })
        {
            return CompanionLookup::Live(binding);
        }
    }
    if ctx.grace.is_reloading(Some(companion), None) {
        return CompanionLookup::Outcome(Box::new(SmartResolveOutcome::Reloading {
            slot_label: companion.as_str().to_string(),
            node_id: ctx
                .slots
                .get(&companion)
                .map(|b| b.node_id.clone())
                .or_else(|| Some("local".to_string())),
        }));
    }
    if ctx.sleeping_slots.contains_key(&companion) && !slot_has_live_worker(ctx, companion) {
        return CompanionLookup::Outcome(Box::new(SmartResolveOutcome::Sleeping {
            slot: companion,
        }));
    }
    if !slot_has_live_worker(ctx, companion) {
        if let Some(parked) = ctx
            .parked_workers
            .values()
            .find(|p| p.slot == Some(companion))
        {
            if ctx.grace.is_reloading(parked.slot, Some(&parked.worker_id)) {
                return CompanionLookup::Outcome(Box::new(SmartResolveOutcome::Reloading {
                    slot_label: companion.as_str().to_string(),
                    node_id: Some(parked.node_id.clone()),
                }));
            }
            return CompanionLookup::Outcome(Box::new(SmartResolveOutcome::Parked {
                worker_id: parked.worker_id.clone(),
            }));
        }
    }
    CompanionLookup::None
}

fn select_replica_for_request(
    ctx: &RoutingContext<'_>,
    primary: &Arc<WorkerTarget>,
    signals: &RequestSignals,
    requested_model: &str,
) -> (Arc<WorkerTarget>, usize, usize) {
    if requested_model == primary.worker_id {
        return (Arc::clone(primary), 1, 1);
    }
    select_least_busy_replica(ctx, primary, signals)
}

/// Select the least-busy healthy, online, non-reloading sibling replica sharing
/// `model_name` with `primary`, breaking ties across replicas sorted
/// by `worker_id` using `ctx.replica_rr_seed` (`ORD-015`).
///
/// Returns `(chosen_target, idx_1based, total_replicas)`.
#[must_use]
pub fn select_least_busy_replica(
    ctx: &RoutingContext<'_>,
    primary: &Arc<WorkerTarget>,
    signals: &RequestSignals,
) -> (Arc<WorkerTarget>, usize, usize) {
    let mut replicas: Vec<(Arc<WorkerTarget>, u32)> = ctx
        .workers
        .values()
        .filter(|w| {
            let same_group = w.model_name == primary.model_name;
            if !same_group {
                return false;
            }
            if !is_target_healthy_and_online(ctx, w) || is_worker_reloading(ctx, &w.worker_id, w.slot)
            {
                return false;
            }
            let vision_ok = !signals.has_images || w.capabilities.supports_vision;
            let tools_ok = !signals.has_tools
                || w.capabilities.supports_tools
                || !ctx.routing_config.enable_tool_calling_rule;
            let ctx_ok = !ctx.routing_config.enable_context_escalation_rule
                || worker_fits_context(ctx, w, signals.estimated_tokens);
            vision_ok && tools_ok && ctx_ok
        })
        .map(|w| (Arc::clone(w), w.in_flight_count()))
        .collect();

    if replicas.is_empty() {
        return (Arc::clone(primary), 1, 1);
    }

    replicas.sort_by(|(a, _), (b, _)| a.worker_id.cmp(&b.worker_id));
    let total = replicas.len();
    let min_in_flight = replicas.iter().map(|(_, c)| *c).min().unwrap_or(0);

    let tied: Vec<&(Arc<WorkerTarget>, u32)> = replicas
        .iter()
        .filter(|(_, c)| *c == min_in_flight)
        .collect();

    if tied.is_empty() {
        return (Arc::clone(primary), 1, 1);
    }

    let pick_idx = (ctx.replica_rr_seed as usize) % tied.len();
    let chosen = Arc::clone(&tied[pick_idx].0);
    let idx_1based = replicas
        .iter()
        .position(|(w, _)| w.worker_id == chosen.worker_id)
        .map(|i| i + 1)
        .unwrap_or(1);

    (chosen, idx_1based, total)
}

fn append_replica_reason(reason: &mut String, idx: usize, total: usize, in_flight: u32) {
    if total > 1 {
        reason.push_str(&format!(
            " [replica load-balance {idx}/{total}, in_flight={in_flight}]"
        ));
    }
}

fn find_direct_worker(
    ctx: &RoutingContext<'_>,
    requested_model: &str,
    signals: &RequestSignals,
) -> Option<Arc<WorkerTarget>> {
    let mut resolved_key = requested_model;
    for _ in 0..4 {
        if ctx.workers.contains_key(resolved_key) {
            break;
        }
        match ctx.woken_worker_aliases.get(resolved_key) {
            Some(next) => resolved_key = next.as_str(),
            None => break,
        }
    }
    if let Some(exact) = ctx.workers.get(resolved_key) {
        return Some(Arc::clone(exact));
    }

    let mut first_any: Option<Arc<WorkerTarget>> = None;
    let mut first_healthy: Option<Arc<WorkerTarget>> = None;
    for w in ctx.workers.values() {
        if w.model_name == requested_model {
            if first_any.is_none() {
                first_any = Some(Arc::clone(w));
            }
            if is_target_healthy_and_online(ctx, w)
                && !is_worker_reloading(ctx, &w.worker_id, w.slot)
            {
                first_healthy = Some(Arc::clone(w));
                break;
            }
        }
    }

    if let Some(primary) = first_healthy {
        let (chosen, _, _) = select_least_busy_replica(ctx, &primary, signals);
        return Some(chosen);
    }

    first_any
}

fn find_parked_worker<'a>(
    ctx: &'a RoutingContext<'a>,
    requested_model: &str,
) -> Option<&'a ParkedWorkerEntry> {
    ctx.parked_workers
        .get(requested_model)
        .or_else(|| {
            ctx.parked_workers
                .values()
                .find(|p| p.model_name == requested_model)
        })
}

fn slot_has_live_worker(ctx: &RoutingContext<'_>, slot: SlotAlias) -> bool {
    ctx.slots
        .get(&slot)
        .is_some_and(|b| ctx.workers.contains_key(&b.worker_id))
}

fn is_target_healthy_and_online(ctx: &RoutingContext<'_>, target: &WorkerTarget) -> bool {
    let online = ctx
        .node_online
        .get(&target.node_id)
        .copied()
        .unwrap_or(target.node_id == "local");
    if !online {
        return false;
    }
    if let Some(info) = ctx.worker_infos.get(&target.worker_id) {
        return info.state == WorkerState::Healthy;
    }
    true
}

fn is_worker_reloading(
    ctx: &RoutingContext<'_>,
    worker_id: &str,
    slot: Option<SlotAlias>,
) -> bool {
    if ctx.grace.is_reloading(slot, Some(worker_id)) {
        return true;
    }
    matches!(
        ctx.worker_infos.get(worker_id).map(|w| w.state),
        Some(WorkerState::SwitchingEngram | WorkerState::Booting)
    )
}

fn worker_max_seq_len(ctx: &RoutingContext<'_>, target: &WorkerTarget) -> u32 {
    let info_len = ctx
        .worker_infos
        .get(&target.worker_id)
        .map(|i| i.max_seq_len)
        .unwrap_or(0);
    info_len.max(target.capabilities.max_seq_len).max(target.max_seq_len)
}

/// Returns `true` when `target` can accept a request of `estimated_tokens`.
///
/// `max_seq_len == 0` (`MAX_SEQ_LEN_AUTO`) represents engine-managed automatic
/// context sizing, so it is treated as fitting rather than 0-token capacity.
fn worker_fits_context(
    ctx: &RoutingContext<'_>,
    target: &WorkerTarget,
    estimated_tokens: u32,
) -> bool {
    if estimated_tokens == 0 {
        return true;
    }
    let max_len = worker_max_seq_len(ctx, target);
    max_len == 0 || max_len >= estimated_tokens
}

#[derive(Debug, Clone, Copy, Default)]
struct CascadeDecisionMeta {
    confidence: Option<ConfidenceThreshold>,
    latency_us: Option<u64>,
    stop_reached: Option<u8>,
    tap_depth_pct: Option<u8>,
    tap_layer: Option<u16>,
    coding_engram_recommended: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn build_decision(
    requested_model: &str,
    resolved_slot: SlotAlias,
    target: &WorkerTarget,
    rule_id: SmartRuleId,
    reason: String,
    estimated_tokens: Option<u32>,
    spillover_from: Option<String>,
    failover_from: Option<String>,
    cascade: CascadeDecisionMeta,
) -> RouteDecision {
    RouteDecision {
        requested_model: requested_model.to_string(),
        resolved_slot,
        target_node_id: target.node_id.clone(),
        target_worker_id: target.worker_id.clone(),
        target_model: target.model_name.clone(),
        rule_id,
        reason,
        estimated_tokens,
        spillover_from,
        failover_from,
        cascade_confidence: cascade.confidence,
        cascade_latency_us: cascade.latency_us,
        cascade_stop_reached: cascade.stop_reached,
        cascade_tap_depth_pct: cascade.tap_depth_pct,
        cascade_tap_layer: cascade.tap_layer,
        cascade_coding_engram_recommended: cascade.coding_engram_recommended,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use switchboard_core::anthropic::{AnthropicImageSource, AnthropicMessage, AnthropicTool};
    use switchboard_core::invram_flags::EngramSelection;
    use switchboard_core::openai::{
        ChatMessage, ImageUrlDetail, ToolDefinition, ToolFunction,
    };
    use switchboard_core::provider::{ProviderCapabilities, ProviderKind};

    fn make_worker(
        id: &str,
        node_id: &str,
        slot: Option<SlotAlias>,
        vision: bool,
        tools: bool,
        max_seq_len: u32,
        in_flight: u32,
    ) -> (Arc<WorkerTarget>, WorkerInfo) {
        let caps = ProviderCapabilities {
            supports_vision: vision,
            supports_tools: tools,
            supports_engram: true,
            supports_mtp: true,
            max_seq_len,
        };
        let target = Arc::new(WorkerTarget {
            worker_id: id.to_string(),
            node_id: node_id.to_string(),
            base_url: "http://127.0.0.1:18100".to_string(),
            bearer_token: None,
            model_name: format!("model-{id}"),
            slot,
            max_seq_len,
            capabilities: caps,
            in_flight: Arc::new(AtomicU32::new(in_flight)),
        });
        let info = WorkerInfo {
            worker_id: id.to_string(),
            provider: ProviderKind::InvramNative,
            model_name: format!("model-{id}"),
            model_path: format!("/models/{id}.g8d"),
            slot,
            gpu_index: 0,
            gpu_indices: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 18100,
            pid: Some(100),
            state: WorkerState::Healthy,
            engram: EngramSelection::None,
            engram_gpu_vram_mib: 0,
            max_seq_len,
            mtp_enabled: true,
            thinking_enabled: true,
            capabilities: caps,
            vram_weights_mib: 4096.0,
            vram_kv_mib: 256.0,
            uva_host_mib: 0.0,
            queue_depth: 0,
            in_flight,
            tok_per_sec: Some(90.0),
            ttft_ms: Some(40.0),
            started_at_ms: 1,
            last_error: None,
        };
        (target, info)
    }

    fn bind(slot: SlotAlias, node_id: &str, worker_id: &str, fallback: Vec<&str>) -> SlotBinding {
        SlotBinding {
            slot,
            node_id: node_id.to_string(),
            worker_id: worker_id.to_string(),
            model_name: format!("model-{worker_id}"),
            fallback_chain: fallback.into_iter().map(String::from).collect(),
            mode_override: None,
        }
    }

    #[test]
    fn extracts_openai_and_anthropic_signals_accurately() {
        let oa_req = ChatCompletionRequest {
            model: "smart".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(ChatContent::MultiPart(vec![
                    ChatContentPart::Text {
                        text: "Review this diff:\ndiff --git a/a.rs b/a.rs".into(),
                    },
                    ChatContentPart::ImageUrl {
                        image_url: ImageUrlDetail {
                            url: "data:image/png;base64,AA==".into(),
                            detail: None,
                        },
                    },
                ])),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            tools: Some(vec![ToolDefinition {
                tool_type: "function".into(),
                function: ToolFunction {
                    name: "edit_file".into(),
                    description: None,
                    parameters: None,
                    strict: None,
                },
            }]),
            tool_choice: None,
            response_format: None,
            stream: None,
            stream_options: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            reasoning_effort: None,
            enable_thinking: None,
            extra: BTreeMap::new(),
        };
        let sig = extract_openai_signals(&oa_req);
        assert!(sig.has_images);
        assert!(sig.has_tools);
        assert!(sig.estimated_tokens > 0);
        assert!(is_coding_request(&sig));

        let anth_req = AnthropicMessagesRequest {
            model: "smart".into(),
            max_tokens: 256,
            system: Some(AnthropicSystem::Text("Plan carefully".into())),
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Blocks(vec![
                    AnthropicContentBlock::Text {
                        text: "Draft an executive architecture roadmap for Q3.".into(),
                    },
                    AnthropicContentBlock::Image {
                        source: AnthropicImageSource::Base64 {
                            media_type: "image/png".into(),
                            data: "AA==".into(),
                        },
                    },
                ]),
            }],
            tools: Some(vec![AnthropicTool {
                name: "summarize_doc".into(),
                description: None,
                input_schema: serde_json::json!({"type": "object"}),
            }]),
            tool_choice: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            thinking: None,
            metadata: None,
        };
        let asig = extract_anthropic_signals(&anth_req);
        assert!(asig.has_images);
        assert!(asig.has_tools);
        assert!(asig.estimated_tokens > 0);
        assert!(!is_coding_request(&asig));
    }

    #[test]
    fn evaluates_all_smart_switch_rules_in_deterministic_precedence() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        for (t, i) in [
            make_worker("w-default", "local", Some(SlotAlias::Default), false, false, 32768, 0),
            make_worker("w-vision", "local", Some(SlotAlias::Vision), true, true, 32768, 0),
            make_worker("w-1m", "local", Some(SlotAlias::Fast), false, true, 1_048_576, 0),
            make_worker("w-coder", "local", Some(SlotAlias::Coder), false, true, 32768, 0),
            make_worker("w-planner", "local", Some(SlotAlias::Planner), false, true, 32768, 0),
        ] {
            workers.insert(t.worker_id.clone(), t);
            infos.insert(i.worker_id.clone(), i);
        }

        let mut slots = HashMap::new();
        slots.insert(SlotAlias::Default, bind(SlotAlias::Default, "local", "w-default", vec![]));
        slots.insert(SlotAlias::Vision, bind(SlotAlias::Vision, "local", "w-vision", vec![]));
        slots.insert(SlotAlias::Fast, bind(SlotAlias::Fast, "local", "w-1m", vec![]));
        slots.insert(SlotAlias::Coder, bind(SlotAlias::Coder, "local", "w-coder", vec![]));
        slots.insert(SlotAlias::Planner, bind(SlotAlias::Planner, "local", "w-planner", vec![]));

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig::default();

        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        // Vision beats everything else in Smart mode.
        let vision_sig = RequestSignals {
            has_images: true,
            has_tools: true,
            estimated_tokens: 100,
            prompt_preview: "```rust fn a(){}```".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "smart", None, &vision_sig)
        else {
            panic!("expected vision route");
        };
        assert_eq!(decision.rule_id, SmartRuleId::MultimodalVision);
        assert_eq!(decision.target_worker_id, "w-vision");

        // Context escalation (>32K -> 1M).
        let long_sig = RequestSignals {
            has_images: false,
            has_tools: false,
            estimated_tokens: 45_000,
            prompt_preview: "long context".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "default", None, &long_sig)
        else {
            panic!("expected context escalation");
        };
        assert_eq!(decision.rule_id, SmartRuleId::ContextLengthEscalation);
        assert_eq!(decision.target_worker_id, "w-1m");

        // Tool calling redirects off non-tool default worker.
        let tool_sig = RequestSignals {
            has_images: false,
            has_tools: true,
            estimated_tokens: 200,
            prompt_preview: "call lookup".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "default", None, &tool_sig)
        else {
            panic!("expected tool route");
        };
        assert_eq!(decision.rule_id, SmartRuleId::ToolCallingCapability);
        assert!(workers[&decision.target_worker_id].capabilities.supports_tools);

        // Coding vs Planning on `smart` (when default also supports tools or no tools).
        let code_sig = RequestSignals {
            has_images: false,
            has_tools: false,
            estimated_tokens: 250,
            prompt_preview: "Fix panic:\nthread 'main' panicked at src/lib.rs:42".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "smart", None, &code_sig)
        else {
            panic!("expected coder route");
        };
        assert_eq!(decision.rule_id, SmartRuleId::CodingVsPlanningHeuristic);
        assert_eq!(decision.target_worker_id, "w-coder");

        let plan_sig = RequestSignals {
            has_images: false,
            has_tools: false,
            estimated_tokens: 250,
            prompt_preview: "Outline the release milestones and product strategy.".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "smart", None, &plan_sig)
        else {
            panic!("expected planner route");
        };
        assert_eq!(decision.rule_id, SmartRuleId::CodingVsPlanningHeuristic);
        assert_eq!(decision.target_worker_id, "w-planner");

        // ManualPin ignores Smart rules.
        let pin_cfg = SmartRoutingConfig {
            global_mode: RoutingMode::ManualPin,
            ..SmartRoutingConfig::default()
        };
        let pin_ctx = RoutingContext {
            routing_config: &pin_cfg,
            ..ctx
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&pin_ctx, "default", None, &vision_sig)
        else {
            panic!("expected manual pin");
        };
        assert_eq!(decision.rule_id, SmartRuleId::ManualPin);
        assert_eq!(decision.target_worker_id, "w-default");
    }

    #[test]
    fn replica_load_balancing_least_busy_and_round_robin() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        for (id, in_flight) in [("w-rep-a", 0u32), ("w-rep-b", 0u32)] {
            let (mut t, mut i) =
                make_worker(id, "local", Some(SlotAlias::Coder), false, true, 32768, in_flight);
            Arc::get_mut(&mut t).expect("unique").model_name = "shared-coder-35b".into();
            i.model_name = "shared-coder-35b".into();
            workers.insert(t.worker_id.clone(), t);
            infos.insert(i.worker_id.clone(), i);
        }

        let mut slots = HashMap::new();
        slots.insert(
            SlotAlias::Coder,
            SlotBinding {
                slot: SlotAlias::Coder,
                node_id: "local".into(),
                worker_id: "w-rep-a".into(),
                model_name: "shared-coder-35b".into(),
                fallback_chain: vec![],
                mode_override: None,
            },
        );

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig::default();

        // Seed 0 -> replica 1/2 (w-rep-a), Seed 1 -> replica 2/2 (w-rep-b).
        let ctx0 = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };
        let SmartResolveOutcome::Ready { decision: d0, .. } =
            evaluate_route(&ctx0, "coder", None, &RequestSignals::default())
        else {
            panic!("expected ready");
        };
        assert_eq!(d0.target_worker_id, "w-rep-a");
        assert!(
            d0.reason.contains("[replica load-balance 1/2, in_flight=0]"),
            "unexpected reason: {}",
            d0.reason
        );

        let ctx1 = RoutingContext {
            replica_rr_seed: 1,
            ..ctx0
        };
        let SmartResolveOutcome::Ready { decision: d1, .. } =
            evaluate_route(&ctx1, "coder", None, &RequestSignals::default())
        else {
            panic!("expected ready");
        };
        assert_eq!(d1.target_worker_id, "w-rep-b");
        assert!(
            d1.reason.contains("[replica load-balance 2/2, in_flight=0]"),
            "unexpected reason: {}",
            d1.reason
        );

        // When w-rep-a is busy (in_flight=3), least-busy picks w-rep-b even with seed 0.
        workers["w-rep-a"]
            .in_flight
            .store(3, std::sync::atomic::Ordering::Release);
        let SmartResolveOutcome::Ready { decision: d_busy, .. } =
            evaluate_route(&ctx0, "shared-coder-35b", None, &RequestSignals::default())
        else {
            panic!("expected ready");
        };
        assert_eq!(d_busy.target_worker_id, "w-rep-b");
        assert!(d_busy
            .reason
            .contains("[replica load-balance 2/2, in_flight=0]"));

        // ManualPin also load-balances across identical replicas.
        let pin_cfg = SmartRoutingConfig {
            global_mode: RoutingMode::ManualPin,
            ..SmartRoutingConfig::default()
        };
        let pin_ctx = RoutingContext {
            routing_config: &pin_cfg,
            ..ctx0
        };
        let SmartResolveOutcome::Ready { decision: d_pin, .. } =
            evaluate_route(&pin_ctx, "coder", None, &RequestSignals::default())
        else {
            panic!("expected ready");
        };
        assert_eq!(d_pin.rule_id, SmartRuleId::ManualPin);
        assert_eq!(d_pin.target_worker_id, "w-rep-b");
        assert!(d_pin
            .reason
            .contains("[replica load-balance 2/2, in_flight=0]"));
    }

    #[test]
    fn companion_ocr_and_vision_seamless_fallback() {
        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig::default();

        // Case 1: Only `vision` is bound; requesting `ocr` seamlessly falls back to `vision`.
        {
            let mut workers = BTreeMap::new();
            let mut infos = BTreeMap::new();
            let (t, i) =
                make_worker("w-vis", "local", Some(SlotAlias::Vision), true, true, 32768, 0);
            workers.insert(t.worker_id.clone(), t);
            infos.insert(i.worker_id.clone(), i);
            let mut slots = HashMap::new();
            slots.insert(
                SlotAlias::Vision,
                bind(SlotAlias::Vision, "local", "w-vis", vec![]),
            );
            let ctx = RoutingContext {
                workers: &workers,
                worker_infos: &infos,
                slots: &slots,
                node_online: &node_online,
                routing_config: &cfg,
                grace: &grace,
                sleeping_slots: &sleeping,
                parked_workers: &parked,
                woken_worker_aliases: &aliases,
                replica_rr_seed: 0,
                enforce_active_model: false,
            };
            let SmartResolveOutcome::Ready { decision, .. } =
                evaluate_route(&ctx, "ocr", None, &RequestSignals::default())
            else {
                panic!("expected ocr -> vision fallback");
            };
            assert_eq!(decision.target_worker_id, "w-vis");
            assert_eq!(decision.resolved_slot, SlotAlias::Vision);
        }

        // Case 2: Only `ocr` (with supports_vision=true) is bound; requesting `vision` OR sending
        // an image request seamlessly falls back to `ocr`.
        {
            let mut workers = BTreeMap::new();
            let mut infos = BTreeMap::new();
            let (t_def, i_def) =
                make_worker("w-def", "local", Some(SlotAlias::Default), false, true, 32768, 0);
            let (t_ocr, i_ocr) =
                make_worker("w-ocr", "local", Some(SlotAlias::Ocr), true, false, 32768, 0);
            workers.insert(t_def.worker_id.clone(), t_def);
            infos.insert(i_def.worker_id.clone(), i_def);
            workers.insert(t_ocr.worker_id.clone(), t_ocr);
            infos.insert(i_ocr.worker_id.clone(), i_ocr);
            let mut slots = HashMap::new();
            slots.insert(
                SlotAlias::Default,
                bind(SlotAlias::Default, "local", "w-def", vec![]),
            );
            slots.insert(
                SlotAlias::Ocr,
                bind(SlotAlias::Ocr, "local", "w-ocr", vec![]),
            );
            let ctx = RoutingContext {
                workers: &workers,
                worker_infos: &infos,
                slots: &slots,
                node_online: &node_online,
                routing_config: &cfg,
                grace: &grace,
                sleeping_slots: &sleeping,
                parked_workers: &parked,
                woken_worker_aliases: &aliases,
                replica_rr_seed: 0,
                enforce_active_model: false,
            };

            let SmartResolveOutcome::Ready { decision: d_vis, .. } =
                evaluate_route(&ctx, "vision", None, &RequestSignals::default())
            else {
                panic!("expected vision -> ocr fallback");
            };
            assert_eq!(d_vis.target_worker_id, "w-ocr");
            assert_eq!(d_vis.resolved_slot, SlotAlias::Ocr);

            let img_sig = RequestSignals {
                has_images: true,
                has_tools: false,
                estimated_tokens: 64,
                prompt_preview: "read receipt".into(),
                ..RequestSignals::default()
            };
            let SmartResolveOutcome::Ready { decision: d_img, .. } =
                evaluate_route(&ctx, "default", None, &img_sig)
            else {
                panic!("expected multimodal image -> ocr fallback");
            };
            assert_eq!(d_img.rule_id, SmartRuleId::MultimodalVision);
            assert_eq!(d_img.target_worker_id, "w-ocr");
            assert_eq!(d_img.resolved_slot, SlotAlias::Ocr);
        }
    }

    #[test]
    fn replica_cross_model_isolation_and_explicit_worker_id_pin() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        // Distinct models that happen to share the same initial slot tag `Coder`.
        let (mut ta, mut ia) =
            make_worker("w-model-a", "local", Some(SlotAlias::Coder), false, true, 32768, 2);
        Arc::get_mut(&mut ta).expect("unique").model_name = "model-alpha".into();
        ia.model_name = "model-alpha".into();
        let (mut tb, mut ib) =
            make_worker("w-model-b", "local", Some(SlotAlias::Coder), false, true, 32768, 0);
        Arc::get_mut(&mut tb).expect("unique").model_name = "model-beta".into();
        ib.model_name = "model-beta".into();

        // Also add a true sibling replica of `model-alpha`.
        let (mut ta2, mut ia2) =
            make_worker("w-model-a2", "local", Some(SlotAlias::Coder), false, true, 32768, 0);
        Arc::get_mut(&mut ta2).expect("unique").model_name = "model-alpha".into();
        ia2.model_name = "model-alpha".into();

        workers.insert(ta.worker_id.clone(), Arc::clone(&ta));
        infos.insert(ia.worker_id.clone(), ia);
        workers.insert(tb.worker_id.clone(), tb);
        infos.insert(ib.worker_id.clone(), ib);
        workers.insert(ta2.worker_id.clone(), ta2);
        infos.insert(ia2.worker_id.clone(), ia2);

        let mut slots = HashMap::new();
        slots.insert(
            SlotAlias::Coder,
            SlotBinding {
                slot: SlotAlias::Coder,
                node_id: "local".into(),
                worker_id: "w-model-a".into(),
                model_name: "model-alpha".into(),
                fallback_chain: vec![],
                mode_override: None,
            },
        );
        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig::default();

        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        // Cross-model isolation: `model-beta` must NOT be chosen for `w-model-a` even though it shares SlotAlias::Coder and has 0 in-flight.
        let (chosen, idx, total) = select_least_busy_replica(&ctx, &ta, &RequestSignals::default());
        assert_eq!(chosen.worker_id, "w-model-a2");
        assert_eq!(total, 2);
        assert_eq!(idx, 2);

        // Explicit `worker_id` request bypasses replica load-balancing even when busy.
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "w-model-a", None, &RequestSignals::default())
        else {
            panic!("expected ready for explicit worker_id");
        };
        assert_eq!(decision.target_worker_id, "w-model-a");
    }

    #[test]
    fn deleted_non_local_node_offline_and_woken_alias_and_smart_reloading() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        let (t_remote, i_remote) =
            make_worker("w-rem", "deleted-node", Some(SlotAlias::Default), false, true, 32768, 0);
        let (t_new, i_new) =
            make_worker("w-new", "local", Some(SlotAlias::Coder), false, true, 32768, 0);
        let (t_def, i_def) =
            make_worker("w-def", "local", Some(SlotAlias::Default), false, true, 32768, 0);
        workers.insert(t_remote.worker_id.clone(), Arc::clone(&t_remote));
        infos.insert(i_remote.worker_id.clone(), i_remote);
        workers.insert(t_new.worker_id.clone(), t_new);
        infos.insert(i_new.worker_id.clone(), i_new);
        workers.insert(t_def.worker_id.clone(), t_def);
        infos.insert(i_def.worker_id.clone(), i_def);

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let mut aliases = BTreeMap::new();
        aliases.insert("w-old-0".into(), "w-old-1".into());
        aliases.insert("w-old-1".into(), "w-new".into());

        let grace = Arc::new(GraceQueue::new());
        let mut sleeping = HashMap::new();
        sleeping.insert(SlotAlias::Coder, "w-old-0".into());
        let parked = BTreeMap::new();
        let cfg = SmartRoutingConfig::default();
        let mut slots = HashMap::new();
        slots.insert(
            SlotAlias::Default,
            bind(SlotAlias::Default, "local", "w-def", vec![]),
        );

        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        // Deleted non-local node is treated as offline.
        assert!(!is_target_healthy_and_online(&ctx, &t_remote));

        // Alias chain resolves old parked worker_id -> live new worker_id.
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "w-old-0", None, &RequestSignals::default())
        else {
            panic!("expected alias resolution to w-new");
        };
        assert_eq!(decision.target_worker_id, "w-new");

        // CodingVsPlanningHeuristic checks reloading BEFORE sleeping.
        let _rg = grace.begin_reload(vec![SlotAlias::Coder], None);
        let coding_sig = RequestSignals {
            has_images: false,
            has_tools: false,
            estimated_tokens: 32,
            prompt_preview: "```rust\nfn main(){}\n```".into(),
            ..RequestSignals::default()
        };
        match evaluate_route(&ctx, "smart", None, &coding_sig) {
            SmartResolveOutcome::Reloading { slot_label, .. } => {
                assert_eq!(slot_label, "coder");
            }
            other => panic!("expected Reloading before Sleeping, got {other:?}"),
        }
    }

    #[test]
    fn virtual_switchboard_model_and_enforce_active_model_routing() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        for (t, i) in [
            make_worker("w-default", "local", Some(SlotAlias::Default), false, true, 32768, 0),
            make_worker("w-coder", "local", Some(SlotAlias::Coder), false, true, 32768, 0),
            make_worker("w-planner", "local", Some(SlotAlias::Planner), false, true, 32768, 0),
            make_worker("w-stale", "local", Some(SlotAlias::Fast), false, true, 32768, 0),
        ] {
            workers.insert(t.worker_id.clone(), t);
            infos.insert(i.worker_id.clone(), i);
        }

        let mut slots = HashMap::new();
        slots.insert(SlotAlias::Default, bind(SlotAlias::Default, "local", "w-default", vec![]));
        slots.insert(SlotAlias::Coder, bind(SlotAlias::Coder, "local", "w-coder", vec![]));
        slots.insert(SlotAlias::Planner, bind(SlotAlias::Planner, "local", "w-planner", vec![]));
        slots.insert(SlotAlias::Fast, bind(SlotAlias::Fast, "local", "w-stale", vec![]));

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let smart_cfg = SmartRoutingConfig::default();

        let code_sig = RequestSignals {
            has_images: false,
            has_tools: false,
            estimated_tokens: 120,
            prompt_preview: "```rust\nfn main() {}\n```".into(),
            ..RequestSignals::default()
        };

        // 1. `"switchboard"` always auto-follows active mode (SmartAuto -> smart -> coder).
        let ctx_no_enforce = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &smart_cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx_no_enforce, "switchboard", None, &code_sig)
        else {
            panic!("expected switchboard route");
        };
        assert_eq!(decision.requested_model, "switchboard");
        assert_eq!(decision.target_worker_id, "w-coder");

        // In ManualPin mode, `"switchboard"` routes to `default`.
        let pin_cfg = SmartRoutingConfig {
            global_mode: RoutingMode::ManualPin,
            ..SmartRoutingConfig::default()
        };
        let pin_ctx = RoutingContext {
            routing_config: &pin_cfg,
            ..ctx_no_enforce
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&pin_ctx, "SWITCHBOARD", None, &code_sig)
        else {
            panic!("expected switchboard manual pin route");
        };
        assert_eq!(decision.requested_model, "SWITCHBOARD");
        assert_eq!(decision.target_worker_id, "w-default");

        // 2. With `enforce_active_model = false`, raw model name `"model-w-stale"` hits w-stale directly.
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx_no_enforce, "model-w-stale", None, &code_sig)
        else {
            panic!("expected direct stale model route");
        };
        assert_eq!(decision.target_worker_id, "w-stale");

        // 3. With `enforce_active_model = true`, stale raw model name is enforced through active selection,
        //    preserving original `requested_model` in `RouteDecision`.
        let ctx_enforced = RoutingContext {
            enforce_active_model: true,
            ..ctx_no_enforce
        };
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx_enforced, "model-w-stale", None, &code_sig)
        else {
            panic!("expected enforced active model route");
        };
        assert_eq!(decision.requested_model, "model-w-stale");
        assert_eq!(decision.target_worker_id, "w-coder");

        // Explicit SlotAlias (`fast`) and explicit worker_id (`w-stale`) still bypass enforcement.
        let SmartResolveOutcome::Ready { decision: d_slot, .. } =
            evaluate_route(&ctx_enforced, "fast", None, &RequestSignals::default())
        else {
            panic!("expected explicit slot route");
        };
        assert_eq!(d_slot.target_worker_id, "w-stale");

        let SmartResolveOutcome::Ready { decision: d_wid, .. } =
            evaluate_route(&ctx_enforced, "w-stale", None, &RequestSignals::default())
        else {
            panic!("expected explicit worker_id route");
        };
        assert_eq!(d_wid.target_worker_id, "w-stale");
    }

    #[test]
    fn calibrated_cascade_scorer_and_routing_escalation_ord023() {
        // 1. Signal extraction captures json_schema depth (<= 16), tool_count, turn_count.
        let deep_req = ChatCompletionRequest {
            model: "smart".into(),
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some(ChatContent::Text("Be precise".into())),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(ChatContent::Text(
                        "Provide a formal proof for distributed consensus deadlock safety.".into(),
                    )),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
            ],
            tools: Some(
                (0..4)
                    .map(|idx| ToolDefinition {
                        tool_type: "function".into(),
                        function: ToolFunction {
                            name: format!("tool_{idx}"),
                            description: None,
                            parameters: Some(serde_json::json!({
                                "type": "object",
                                "properties": {
                                    "nested": {
                                        "type": "object",
                                        "properties": { "leaf": { "type": "string" } }
                                    }
                                }
                            })),
                            strict: None,
                        },
                    })
                    .collect(),
            ),
            tool_choice: None,
            response_format: Some(serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "proof",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "items": { "type": "object", "properties": { "claim": { "type": "string" } } }
                            }
                        }
                    }
                }
            })),
            stream: None,
            stream_options: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            reasoning_effort: None,
            enable_thinking: None,
            extra: BTreeMap::new(),
        };
        let complex_sig = extract_openai_signals(&deep_req);
        assert!(complex_sig.has_json_schema);
        assert!(!complex_sig.has_json_object);
        assert_eq!(complex_sig.tool_count, 4);
        assert_eq!(complex_sig.turn_count, 2);
        assert!(complex_sig.max_schema_depth >= 4 && complex_sig.max_schema_depth <= 16);

        let (p_complex, lat_complex, tags_complex) = score_calibrated_cascade(&complex_sig, 32_768);
        assert!(p_complex.as_f64() < 0.85, "expected low confidence, got {p_complex}");
        assert!(tags_complex.contains(&"json_schema"));
        assert!(tags_complex.contains(&"deep_schema"));
        assert!(tags_complex.contains(&"multi_tool_3+"));
        assert!(tags_complex.contains(&"deep_reasoning_2+"));
        assert!(lat_complex < 50_000);

        let simple_sig = RequestSignals {
            estimated_tokens: 18,
            prompt_preview: "What is the capital of France?".into(),
            turn_count: 1,
            ..RequestSignals::default()
        };
        let (p_simple, _, tags_simple) = score_calibrated_cascade(&simple_sig, 32_768);
        assert!(p_simple.as_f64() >= 0.85, "expected high confidence, got {p_simple}");
        assert!(tags_simple.is_empty());

        // 2. Routing: high confidence stays on Fast; low confidence escalates to Heavy (Planner / remote / highest VRAM).
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        let (t_fast, mut i_fast) =
            make_worker("w-fast", "local", Some(SlotAlias::Fast), false, true, 32_768, 0);
        i_fast.vram_weights_mib = 4096.0;
        let (t_heavy, mut i_heavy) =
            make_worker("w-heavy", "rig-remote", Some(SlotAlias::Planner), false, true, 65_536, 0);
        i_heavy.vram_weights_mib = 20_480.0;
        workers.insert(t_fast.worker_id.clone(), t_fast);
        infos.insert(i_fast.worker_id.clone(), i_fast);
        workers.insert(t_heavy.worker_id.clone(), t_heavy);
        infos.insert(i_heavy.worker_id.clone(), i_heavy);

        let mut slots = HashMap::new();
        slots.insert(SlotAlias::Fast, bind(SlotAlias::Fast, "local", "w-fast", vec![]));
        slots.insert(SlotAlias::Default, bind(SlotAlias::Default, "local", "w-fast", vec![]));
        slots.insert(SlotAlias::Planner, bind(SlotAlias::Planner, "rig-remote", "w-heavy", vec![]));

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        node_online.insert("rig-remote".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            ..SmartRoutingConfig::default()
        };
        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        // Simple prompt stays on Fast.
        let SmartResolveOutcome::Ready { decision: d_fast, .. } =
            evaluate_route(&ctx, "smart", None, &simple_sig)
        else {
            panic!("expected fast cascade route");
        };
        assert_eq!(d_fast.rule_id, SmartRuleId::CalibratedCascade);
        assert_eq!(d_fast.target_worker_id, "w-fast");
        assert!(d_fast.cascade_confidence.unwrap().as_f64() >= 0.85);
        assert!(d_fast.cascade_latency_us.is_some());

        // Complex prompt escalates to Heavy.
        let SmartResolveOutcome::Ready { decision: d_esc, .. } =
            evaluate_route(&ctx, "switchboard", None, &complex_sig)
        else {
            panic!("expected escalated cascade route");
        };
        assert_eq!(d_esc.rule_id, SmartRuleId::CalibratedCascade);
        assert_eq!(d_esc.target_worker_id, "w-heavy");
        assert!(d_esc.cascade_confidence.unwrap().as_f64() < 0.85);
        assert!(d_esc.reason.contains("escalated"));

        // External score overrides local scorer.
        let mut ext_sig = simple_sig.clone();
        ext_sig.external_cascade_score = Some((ConfidenceThreshold::from_milli_clamped(510), 420));
        let SmartResolveOutcome::Ready { decision: d_ext, .. } =
            evaluate_route(&ctx, "default", None, &ext_sig)
        else {
            panic!("expected external cascade escalation");
        };
        assert_eq!(d_ext.rule_id, SmartRuleId::CalibratedCascade);
        assert_eq!(d_ext.target_worker_id, "w-heavy");
        assert_eq!(d_ext.cascade_confidence.unwrap().as_milli(), 510);
        assert_eq!(d_ext.cascade_latency_us, Some(420));

        // Sleeping escalation slot triggers auto-wake!
        let mut workers_fast_only = BTreeMap::new();
        workers_fast_only.insert("w-fast".into(), Arc::clone(&workers["w-fast"]));
        let mut slots_no_planner = HashMap::new();
        slots_no_planner.insert(SlotAlias::Default, bind(SlotAlias::Default, "local", "w-fast", vec![]));
        let mut sleeping_planner = HashMap::new();
        sleeping_planner.insert(SlotAlias::Planner, "w-heavy".into());
        let wake_ctx = RoutingContext {
            workers: &workers_fast_only,
            slots: &slots_no_planner,
            sleeping_slots: &sleeping_planner,
            ..ctx
        };
        assert!(matches!(
            evaluate_route(&wake_ctx, "default", None, &complex_sig),
            SmartResolveOutcome::Sleeping {
                slot: SlotAlias::Planner
            }
        ));
    }

    #[test]
    fn auto_ctx_zero_worker_stays_eligible_without_context_hijack() {
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();

        // Default worker with `max_seq_len == 0` (`MAX_SEQ_LEN_AUTO`), busy with 2 in-flight.
        let (t_auto_def, i_auto_def) =
            make_worker("w-auto-def", "local", Some(SlotAlias::Default), false, false, 0, 2);
        // Sibling fixed-ctx worker with 32K ctx (must NOT hijack normal requests from w-auto-def).
        let (t_fixed, i_fixed) =
            make_worker("w-fixed", "local", Some(SlotAlias::Planner), false, false, 32_768, 2);
        // Auto-ctx coder + tool-capable idle worker (also eligible for spillover & cascade).
        let (t_auto_coder, i_auto_coder) =
            make_worker("w-auto-coder", "local", Some(SlotAlias::Coder), false, true, 0, 0);

        for (t, i) in [
            (t_auto_def, i_auto_def),
            (t_fixed, i_fixed),
            (t_auto_coder, i_auto_coder),
        ] {
            workers.insert(t.worker_id.clone(), t);
            infos.insert(i.worker_id.clone(), i);
        }

        let mut slots = HashMap::new();
        slots.insert(
            SlotAlias::Default,
            bind(SlotAlias::Default, "local", "w-auto-def", vec![]),
        );
        slots.insert(
            SlotAlias::Planner,
            bind(SlotAlias::Planner, "local", "w-fixed", vec![]),
        );
        slots.insert(
            SlotAlias::Coder,
            bind(SlotAlias::Coder, "local", "w-auto-coder", vec![]),
        );

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig {
            queue_spillover_threshold: 10,
            ..SmartRoutingConfig::default()
        };

        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        let normal_sig = RequestSignals {
            estimated_tokens: 4_096,
            prompt_preview: "hello world".into(),
            ..RequestSignals::default()
        };

        // 1. Auto-ctx default worker is NOT hijacked by ContextLengthEscalation onto w-fixed.
        let SmartResolveOutcome::Ready { decision, .. } =
            evaluate_route(&ctx, "default", None, &normal_sig)
        else {
            panic!("expected Ready for auto-ctx default worker");
        };
        assert_eq!(decision.target_worker_id, "w-auto-def");
        assert_ne!(decision.rule_id, SmartRuleId::ContextLengthEscalation);

        // 2. Fixed-ctx worker on oversized prompt does NOT escalate to a `0`-ctx auto worker.
        let oversized_sig = RequestSignals {
            estimated_tokens: 40_000,
            prompt_preview: "summarize long document".into(),
            ..RequestSignals::default()
        };
        let esc = select_context_escalation_worker(&ctx, oversized_sig.estimated_tokens, 32_768, false, false);
        assert!(
            esc.is_none(),
            "0-ctx auto worker must not claim strictly larger explicit capacity than fixed-ctx worker"
        );

        // 3. CodingVsPlanningHeuristic (`fits_context`) routes coding prompt to auto-ctx `coder`.
        let code_sig = RequestSignals {
            estimated_tokens: 2_048,
            prompt_preview: "```rust\nfn main() {}\n```".into(),
            ..RequestSignals::default()
        };
        let SmartResolveOutcome::Ready { decision: code_dec, .. } =
            evaluate_route(&ctx, "smart", None, &code_sig)
        else {
            panic!("expected Ready for auto-ctx coder");
        };
        assert_eq!(code_dec.rule_id, SmartRuleId::CodingVsPlanningHeuristic);
        assert_eq!(code_dec.target_worker_id, "w-auto-coder");

        // 4. select_tool_calling_worker accepts auto-ctx tool-capable worker.
        let (tool_w, _) = select_tool_calling_worker(&ctx, false, 4_096)
            .expect("auto-ctx tool worker should fit");
        assert_eq!(tool_w.worker_id, "w-auto-coder");

        // 5. select_spillover_worker accepts auto-ctx idle worker.
        let busy_def = Arc::clone(&workers["w-auto-def"]);
        let spill_w = select_spillover_worker(&ctx, &busy_def, false, false, 4_096)
            .expect("auto-ctx spillover worker should fit");
        assert_eq!(spill_w.worker_id, "w-auto-coder");

        // 6. is_cascade_capable accepts auto-ctx worker.
        assert!(is_cascade_capable(&ctx, &workers["w-auto-coder"], &code_sig));

        // 7. select_least_busy_replica includes an idle auto-ctx replica of the same model.
        let (mut t_rep_busy, mut i_rep_busy) =
            make_worker("w-rep-a", "local", Some(SlotAlias::Default), false, true, 0, 3);
        Arc::get_mut(&mut t_rep_busy)
            .expect("unique arc")
            .model_name = "shared-auto".into();
        i_rep_busy.model_name = "shared-auto".into();
        let (mut t_rep_idle, mut i_rep_idle) =
            make_worker("w-rep-b", "local", None, false, true, 0, 0);
        Arc::get_mut(&mut t_rep_idle)
            .expect("unique arc")
            .model_name = "shared-auto".into();
        i_rep_idle.model_name = "shared-auto".into();

        let mut rep_workers = BTreeMap::new();
        let mut rep_infos = BTreeMap::new();
        rep_workers.insert(t_rep_busy.worker_id.clone(), Arc::clone(&t_rep_busy));
        rep_infos.insert(i_rep_busy.worker_id.clone(), i_rep_busy);
        rep_workers.insert(t_rep_idle.worker_id.clone(), Arc::clone(&t_rep_idle));
        rep_infos.insert(i_rep_idle.worker_id.clone(), i_rep_idle);

        let rep_ctx = RoutingContext {
            workers: &rep_workers,
            worker_infos: &rep_infos,
            ..ctx
        };
        let (chosen, _, total) = select_least_busy_replica(&rep_ctx, &t_rep_busy, &normal_sig);
        assert_eq!(total, 2);
        assert_eq!(chosen.worker_id, "w-rep-b");
    }

    #[test]
    fn ord024_two_stop_cascade_early_exit_murky_recovery_escalation_clamping_and_utf8() {
        let threshold = ConfidenceThreshold::default(); // 0.85

        // 1. Clean simple prompt hits Stop 1 early exit (`stop_reached=Some(1)`, `tap_depth_pct=Some(33)`).
        let clean_sig = RequestSignals {
            estimated_tokens: 24,
            prompt_preview: "What is the boiling point of water in Celsius?".into(),
            turn_count: 1,
            ..RequestSignals::default()
        };
        let eval_clean = evaluate_two_stop_cascade(&clean_sig, 32_768, threshold, true, 33, 50);
        assert_eq!(eval_clean.stop_reached, Some(1));
        assert_eq!(eval_clean.tap_depth_pct, Some(33));
        assert_eq!(eval_clean.confidence.as_milli(), 940);
        assert_eq!(eval_clean.coding_engram_recommended, None);

        // 2. Benign json_object advances to Stop 2 and recovers cleanly to Fast (`p = 0.86 >= 0.85`).
        let benign_json_sig = RequestSignals {
            estimated_tokens: 48,
            prompt_preview: "Return a JSON object with city and country.".into(),
            has_json_object: true,
            turn_count: 1,
            ..RequestSignals::default()
        };
        let eval_json =
            evaluate_two_stop_cascade(&benign_json_sig, 32_768, threshold, true, 33, 50);
        assert_eq!(eval_json.stop_reached, Some(2));
        assert_eq!(eval_json.tap_depth_pct, Some(50));
        assert_eq!(eval_json.confidence.as_milli(), 860);
        assert!(eval_json.confidence >= threshold);

        // 3. Short code snippet advances to Stop 2, stays on Fast (`0.94 >= 0.85`), and recommends Coding Engram.
        let snippet_sig = RequestSignals {
            estimated_tokens: 42,
            prompt_preview: "Explain this helper:\n```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```"
                .into(),
            turn_count: 1,
            ..RequestSignals::default()
        };
        let eval_code = evaluate_two_stop_cascade(&snippet_sig, 32_768, threshold, true, 33, 50);
        assert_eq!(eval_code.stop_reached, Some(2));
        assert_eq!(eval_code.tap_depth_pct, Some(50));
        assert_eq!(eval_code.confidence.as_milli(), 940);
        assert_eq!(eval_code.coding_engram_recommended, Some(true));

        // 4. Hard prompt (deep reasoning + diff + traceback) escalates at Stop 2 (`p < 0.85`).
        let hard_sig = RequestSignals {
            estimated_tokens: 320,
            prompt_preview: "Find the root cause of this deadlock:\ndiff --git a/src/lib.rs b/src/lib.rs\n@@ -1,3 +1,3 @@\nthread panicked at lock".into(),
            turn_count: 2,
            ..RequestSignals::default()
        };
        let eval_hard = evaluate_two_stop_cascade(&hard_sig, 32_768, threshold, true, 33, 50);
        assert_eq!(eval_hard.stop_reached, Some(2));
        assert_eq!(eval_hard.tap_depth_pct, Some(50));
        assert!(eval_hard.confidence < threshold);
        assert_eq!(eval_hard.coding_engram_recommended, Some(true));

        // 5. Depth bounds clamp `stop1` to `15..=33` and `stop2` to `<= 67%` ceiling.
        let eval_clamp_low = evaluate_two_stop_cascade(&clean_sig, 32_768, threshold, true, 5, 10);
        assert_eq!(eval_clamp_low.stop_reached, Some(1));
        assert_eq!(eval_clamp_low.tap_depth_pct, Some(15));
        let eval_clamp_high =
            evaluate_two_stop_cascade(&hard_sig, 32_768, threshold, true, 99, 95);
        assert_eq!(eval_clamp_high.stop_reached, Some(2));
        assert_eq!(eval_clamp_high.tap_depth_pct, Some(67));

        // 6. Single-stop fallback when `two_stop_enabled == false`.
        let eval_disabled =
            evaluate_two_stop_cascade(&hard_sig, 32_768, threshold, false, 33, 50);
        assert_eq!(eval_disabled.stop_reached, None);
        assert_eq!(eval_disabled.tap_depth_pct, None);
        assert_eq!(eval_disabled.coding_engram_recommended, None);
        assert!(eval_disabled.confidence < threshold);

        // 7. Multi-byte UTF-8 prompts (emoji, CJK, accented) never panic and stay Stop 1 when clean.
        let utf8_sig = RequestSignals {
            estimated_tokens: 30,
            prompt_preview: "こんにちは世界 🚀 café résumé naïve — 日本語の簡単な挨拶を教えてください。".into(),
            turn_count: 1,
            ..RequestSignals::default()
        };
        let eval_utf8 = evaluate_two_stop_cascade(&utf8_sig, 32_768, threshold, true, 33, 50);
        assert_eq!(eval_utf8.stop_reached, Some(1));
        assert_eq!(eval_utf8.tap_depth_pct, Some(33));

        // 8. End-to-end `evaluate_route` telemetry propagation (Stop 1, Stop 2 Fast + Coding Engram,
        //    Stop 2 Escalation, and external metadata clamping <= 67%).
        let mut workers = BTreeMap::new();
        let mut infos = BTreeMap::new();
        let (t_fast, mut i_fast) =
            make_worker("w-fast", "local", Some(SlotAlias::Fast), false, true, 32_768, 0);
        i_fast.vram_weights_mib = 4096.0;
        let (t_heavy, mut i_heavy) =
            make_worker("w-heavy", "local", Some(SlotAlias::Planner), false, true, 65_536, 0);
        i_heavy.vram_weights_mib = 20_480.0;
        workers.insert(t_fast.worker_id.clone(), t_fast);
        infos.insert(i_fast.worker_id.clone(), i_fast);
        workers.insert(t_heavy.worker_id.clone(), t_heavy);
        infos.insert(i_heavy.worker_id.clone(), i_heavy);

        let mut slots = HashMap::new();
        slots.insert(SlotAlias::Fast, bind(SlotAlias::Fast, "local", "w-fast", vec![]));
        slots.insert(SlotAlias::Default, bind(SlotAlias::Default, "local", "w-fast", vec![]));
        slots.insert(SlotAlias::Planner, bind(SlotAlias::Planner, "local", "w-heavy", vec![]));

        let mut node_online = BTreeMap::new();
        node_online.insert("local".into(), true);
        let grace = GraceQueue::new();
        let sleeping = HashMap::new();
        let parked = BTreeMap::new();
        let aliases = BTreeMap::new();
        let cfg = SmartRoutingConfig {
            enable_calibrated_cascade: true,
            cascade_two_stop_enabled: true,
            cascade_stop1_depth_pct: 33,
            cascade_stop2_depth_pct: 50,
            ..SmartRoutingConfig::default()
        };
        let ctx = RoutingContext {
            workers: &workers,
            worker_infos: &infos,
            slots: &slots,
            node_online: &node_online,
            routing_config: &cfg,
            grace: &grace,
            sleeping_slots: &sleeping,
            parked_workers: &parked,
            woken_worker_aliases: &aliases,
            replica_rr_seed: 0,
            enforce_active_model: false,
        };

        let SmartResolveOutcome::Ready {
            decision: dec_stop1,
            ..
        } = evaluate_route(&ctx, "smart", None, &clean_sig)
        else {
            panic!("expected Stop 1 fast route");
        };
        assert_eq!(dec_stop1.target_worker_id, "w-fast");
        assert_eq!(dec_stop1.cascade_stop_reached, Some(1));
        assert_eq!(dec_stop1.cascade_tap_depth_pct, Some(33));
        assert!(dec_stop1.reason.contains("Stop 1 (33%)"));
        assert!(dec_stop1.reason.contains("early-exit"));

        let SmartResolveOutcome::Ready {
            decision: dec_stop2_fast,
            ..
        } = evaluate_route(&ctx, "smart", None, &snippet_sig)
        else {
            panic!("expected Stop 2 benign code fast route");
        };
        assert_eq!(dec_stop2_fast.target_worker_id, "w-fast");
        assert_eq!(dec_stop2_fast.cascade_stop_reached, Some(2));
        assert_eq!(dec_stop2_fast.cascade_tap_depth_pct, Some(50));
        assert_eq!(dec_stop2_fast.cascade_coding_engram_recommended, Some(true));

        let SmartResolveOutcome::Ready {
            decision: dec_stop2_esc,
            ..
        } = evaluate_route(&ctx, "smart", None, &hard_sig)
        else {
            panic!("expected Stop 2 escalation route");
        };
        assert_eq!(dec_stop2_esc.target_worker_id, "w-heavy");
        assert_eq!(dec_stop2_esc.cascade_stop_reached, Some(2));
        assert_eq!(dec_stop2_esc.cascade_tap_depth_pct, Some(50));
        assert!(dec_stop2_esc.reason.contains("Stop 2 (50%)"));
        assert!(dec_stop2_esc.reason.contains("escalated"));

        // External metadata with out-of-ceiling tap_depth_pct=90 is clamped <= 67%.
        let mut ext_sig = clean_sig.clone();
        ext_sig.external_cascade_score = Some((ConfidenceThreshold::from_milli_clamped(610), 18_400));
        ext_sig.external_cascade_meta = Some(ExternalCascadeMeta {
            stop_reached: Some(2),
            tap_depth_pct: Some(90),
            tap_layer: Some(18),
            coding_engram_recommended: Some(true),
            temp_floor_clamped: true,
        });
        let SmartResolveOutcome::Ready { decision: d_ext, .. } =
            evaluate_route(&ctx, "default", None, &ext_sig)
        else {
            panic!("expected external two-stop escalation");
        };
        assert_eq!(d_ext.target_worker_id, "w-heavy");
        assert_eq!(d_ext.cascade_stop_reached, Some(2));
        assert_eq!(d_ext.cascade_tap_depth_pct, Some(67));
        assert_eq!(d_ext.cascade_tap_layer, Some(18));
        assert_eq!(d_ext.cascade_coding_engram_recommended, Some(true));
        assert!(d_ext.reason.contains("T_cal>=1.0 floor"));
        assert!(d_ext.reason.contains("escalated"));

        // ORD-031: Built-in scorer vs external-classifier-unavailable fallback provenance in RouteDecision.reason.
        assert!(dec_stop1.reason.contains("built-in heuristic scorer"));
        assert!(!dec_stop1.reason.contains("calibrated scorer"));

        let mut failed_ext_sig = clean_sig.clone();
        failed_ext_sig.external_cascade_failed = true;
        let SmartResolveOutcome::Ready {
            decision: dec_fallback,
            ..
        } = evaluate_route(&ctx, "smart", None, &failed_ext_sig)
        else {
            panic!("expected fail-open heuristic fallback route");
        };
        assert_eq!(dec_fallback.target_worker_id, "w-fast");
        assert!(
            dec_fallback
                .reason
                .contains("built-in heuristic fallback (external classifier unavailable)"),
            "unexpected fallback reason: {}",
            dec_fallback.reason
        );
    }
}
