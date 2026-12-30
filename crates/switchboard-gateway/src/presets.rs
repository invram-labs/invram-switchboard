//! Diff-based Workstation Presets & Named Hot-Swap Profiles (`REQ-20`, `ORD-014`).
//!
//! - Keeps all `/api/presets` routes 100% backwards-compatible.
//! - Adds Named Hot-Swap Profiles (`/api/profiles`), 1-click `Pause & Free GPUs`
//!   and `Resume`, sticky `"Checkpoint Context to Resume later?"` setting with
//!   immediate zero-retention wipe on `false`, private atomic disk persistence,
//!   and concurrent silent GPU KV prefix pre-warming (`max_tokens: 1`).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use switchboard_core::agent_api::{
    compact_gpu_indices_field, effective_gpu_indices, DeployRequest, DeployResponse, UnloadRequest,
    UnloadResponse, WorkerInfo, WorkerState,
};
use switchboard_core::openai::{
    ChatCompletionRequest, ChatContent, ChatContentPart, ChatMessage, ToolDefinition,
};
use switchboard_core::routing::{
    PresetDiff, PresetSlotSpec, SlotAlias, SlotBinding, SmartRoutingConfig, WorkstationPreset,
};
use switchboard_core::SwitchboardError;
use uuid::Uuid;

use crate::state::{gateway_error_response, GatewayState, ParkedWorkerEntry};

/// Maximum number of saved named profiles retained in memory and on disk.
pub const MAX_PROFILES: usize = 64;

/// Maximum number of persisted per-model generation settings entries (`ORD-018`).
pub const MAX_MODEL_GENERATION_SETTINGS: usize = 128;

/// Maximum length in characters for a model settings key (`ORD-018`).
pub const MAX_MODEL_NAME_CHARS: usize = 256;

/// Maximum UTF-8 byte length for a per-model enforced system prompt (`ORD-018`).
pub const MAX_SYSTEM_PROMPT_BYTES: usize = 16_384;

/// Maximum number of UI Playground chat messages stored per profile checkpoint.
pub const MAX_UI_CHAT_MESSAGES: usize = 64;

/// Maximum number of conversation messages stored per slot context prefix.
pub const MAX_SLOT_PREFIX_MESSAGES: usize = 64;

/// Maximum serialized JSON size (256 KiB) allowed for a single slot context prefix.
pub const MAX_SLOT_PREFIX_BYTES: usize = 256 * 1024;

/// Maximum number of slot prefixes stored per profile (matches the 10 slot aliases).
pub const MAX_SLOT_PREFIXES_PER_PROFILE: usize = 10;

/// Timeout for each non-fatal silent GPU KV prefix pre-warm request.
const KV_PREWARM_TIMEOUT: Duration = Duration::from_secs(5);

/// Live worker snapshot paired with its owning `node_id` for preset diffing.
#[derive(Debug, Clone)]
pub struct LiveWorkerSnapshot {
    pub node_id: String,
    pub worker: WorkerInfo,
}

/// Bounded UI Playground chat message saved with a profile checkpoint (`ORD-014`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
}

/// Bounded active conversation prefix captured per `SlotAlias` for GPU KV pre-warming.
///
/// Strictly stores only conversation messages & tool schemas (zero auth headers or API keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotContextPrefix {
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    pub updated_ms: u64,
}

impl SlotContextPrefix {
    /// Construct a bounded [`SlotContextPrefix`] enforcing `<= 64` messages and
    /// `<= 256 KiB` serialized JSON size.
    #[must_use]
    pub fn bounded(
        mut messages: Vec<ChatMessage>,
        mut tools: Option<Vec<ToolDefinition>>,
        updated_ms: u64,
    ) -> Option<Self> {
        if messages.is_empty() {
            return None;
        }

        // 1. Cap at MAX_SLOT_PREFIX_MESSAGES while preserving a leading system message.
        if messages.len() > MAX_SLOT_PREFIX_MESSAGES {
            let starts_with_system = messages
                .first()
                .is_some_and(|m| m.role.eq_ignore_ascii_case("system"));
            if starts_with_system {
                let first = messages.remove(0);
                let keep_tail = MAX_SLOT_PREFIX_MESSAGES - 1;
                let drop_count = messages.len().saturating_sub(keep_tail);
                messages.drain(..drop_count);
                messages.insert(0, first);
            } else {
                let drop_count = messages.len() - MAX_SLOT_PREFIX_MESSAGES;
                messages.drain(..drop_count);
            }
        }

        let mut prefix = Self {
            messages,
            tools: tools.take().filter(|t| !t.is_empty()),
            updated_ms,
        };

        // 2. Enforce <= 256 KiB serialized JSON size by trimming oldest non-system
        //    messages first, then tools, then truncating oversized message content.
        while serialized_len(&prefix) > MAX_SLOT_PREFIX_BYTES {
            if prefix.messages.len() > 1 {
                let remove_idx = if prefix.messages[0].role.eq_ignore_ascii_case("system") {
                    1
                } else {
                    0
                };
                prefix.messages.remove(remove_idx);
                continue;
            }
            if prefix.tools.is_some() {
                prefix.tools = None;
                continue;
            }
            if let Some(msg) = prefix.messages.first_mut() {
                truncate_chat_message_to_fit(msg, MAX_SLOT_PREFIX_BYTES / 2);
            }
            if serialized_len(&prefix) > MAX_SLOT_PREFIX_BYTES {
                if let Some(msg) = prefix.messages.first_mut() {
                    truncate_chat_message_to_fit(msg, 32 * 1024);
                }
            }
            break;
        }

        if prefix.messages.is_empty() || serialized_len(&prefix) > MAX_SLOT_PREFIX_BYTES {
            None
        } else {
            Some(prefix)
        }
    }
}

fn serialized_len<T: Serialize>(value: &T) -> usize {
    serde_json::to_vec(value).map(|v| v.len()).unwrap_or(usize::MAX)
}

fn truncate_str_bytes(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
}

fn truncate_chat_message_to_fit(msg: &mut ChatMessage, max_text_bytes: usize) {
    msg.reasoning_content = None;
    msg.tool_calls = None;
    match &mut msg.content {
        Some(ChatContent::Text(t)) => truncate_str_bytes(t, max_text_bytes),
        Some(ChatContent::MultiPart(parts)) => {
            parts.retain(|p| matches!(p, ChatContentPart::Text { .. }));
            for part in parts.iter_mut() {
                if let ChatContentPart::Text { text } = part {
                    truncate_str_bytes(text, max_text_bytes / 2);
                }
            }
            parts.truncate(2);
        }
        None => {}
    }
}

/// Bound a list of [`UiChatMessage`]s to at most [`MAX_UI_CHAT_MESSAGES`].
#[must_use]
pub fn bound_ui_chat_messages(mut messages: Vec<UiChatMessage>) -> Vec<UiChatMessage> {
    if messages.len() > MAX_UI_CHAT_MESSAGES {
        let drop_count = messages.len() - MAX_UI_CHAT_MESSAGES;
        messages.drain(..drop_count);
    }
    for msg in &mut messages {
        truncate_str_bytes(&mut msg.content, 64 * 1024);
        if let Some(ref mut thinking) = msg.thinking {
            truncate_str_bytes(thinking, 32 * 1024);
        }
    }
    messages
}

/// Internal stored profile record (combines `WorkstationPreset` + checkpoint state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredProfile {
    pub preset: WorkstationPreset,
    #[serde(default)]
    pub last_used_ms: u64,
    #[serde(default)]
    pub slot_prefixes: BTreeMap<String, SlotContextPrefix>,
    #[serde(default)]
    pub chat_messages: Vec<UiChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_updated_ms: Option<u64>,
}

impl StoredProfile {
    /// Create a fresh stored profile wrapping a [`WorkstationPreset`].
    #[must_use]
    pub fn from_preset(preset: WorkstationPreset, now_ms: u64) -> Self {
        Self {
            preset,
            last_used_ms: now_ms,
            slot_prefixes: BTreeMap::new(),
            chat_messages: Vec::new(),
            checkpoint_updated_ms: None,
        }
    }

    /// Clear all checkpointed context prefixes and UI chat transcripts (`0`-retention wipe).
    pub fn wipe_checkpoint(&mut self) {
        self.slot_prefixes.clear();
        self.chat_messages.clear();
        self.checkpoint_updated_ms = None;
    }

    /// Project to the public [`ProfileSummary`] wire contract.
    #[must_use]
    pub fn to_summary(&self) -> ProfileSummary {
        let checkpoint_slots = ordered_prefix_slot_names(&self.slot_prefixes);
        let prefix_msg_count: usize = self.slot_prefixes.values().map(|p| p.messages.len()).sum();
        let checkpoint_messages_count = prefix_msg_count.max(self.chat_messages.len());
        let has_checkpoint = !self.slot_prefixes.is_empty() || !self.chat_messages.is_empty();
        let checkpoint_updated_ms = if has_checkpoint {
            self.checkpoint_updated_ms.or_else(|| {
                self.slot_prefixes
                    .values()
                    .map(|p| p.updated_ms)
                    .max()
            })
        } else {
            None
        };

        ProfileSummary {
            preset: self.preset.clone(),
            is_free_gpu_profile: self.preset.slots.is_empty(),
            last_used_ms: self.last_used_ms,
            has_checkpoint,
            checkpoint_slots,
            checkpoint_messages_count,
            checkpoint_updated_ms,
            chat_messages: self.chat_messages.clone(),
        }
    }
}

/// Snapshot of a paused session ready for 1-click `POST /api/profiles/resume`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PausedSessionSnapshot {
    /// Preserve the original snapshot while retrying a partial unload.
    #[serde(default)]
    pub unload_pending: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub slots: Vec<PresetSlotSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_config: Option<SmartRoutingConfig>,
    #[serde(default)]
    pub slot_prefixes: BTreeMap<String, SlotContextPrefix>,
    #[serde(default)]
    pub chat_messages: Vec<UiChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_updated_ms: Option<u64>,
}

impl PausedSessionSnapshot {
    /// Returns `true` if this paused session holds any checkpointed prefix or UI chat transcript.
    #[must_use]
    pub fn has_checkpoint(&self) -> bool {
        !self.slot_prefixes.is_empty() || !self.chat_messages.is_empty()
    }

    /// Clear all checkpointed context prefixes and UI chat transcripts (`0`-retention wipe).
    pub fn wipe_checkpoint(&mut self) {
        self.slot_prefixes.clear();
        self.chat_messages.clear();
        self.checkpoint_updated_ms = None;
    }
}

/// Per-model generation & provider enforcement settings (`ORD-018`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGenerationSettings {
    #[serde(default = "default_true")]
    pub enforce: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
}

impl Default for ModelGenerationSettings {
    fn default() -> Self {
        Self {
            enforce: true,
            temperature: None,
            top_p: None,
            max_tokens: None,
            system_prompt: None,
            thinking_enabled: None,
            num_ctx: None,
        }
    }
}

impl ModelGenerationSettings {
    /// Validate and normalize all fields for persistence and runtime enforcement (`ORD-018`).
    pub fn validate_and_normalize(mut self) -> Result<Self, SwitchboardError> {
        if let Some(temp) = self.temperature {
            if !temp.is_finite() || !(0.0..=2.0).contains(&temp) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "temperature".to_string(),
                    reason: format!("temperature `{temp}` must be finite and within 0.0..=2.0"),
                });
            }
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || !(0.01..=1.0).contains(&top_p) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "top_p".to_string(),
                    reason: format!("top_p `{top_p}` must be finite and within 0.01..=1.0"),
                });
            }
        }
        if let Some(max_tokens) = self.max_tokens {
            if !(16..=131_072).contains(&max_tokens) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "max_tokens".to_string(),
                    reason: format!("max_tokens `{max_tokens}` must be within 16..=131072"),
                });
            }
        }
        self.system_prompt = self
            .system_prompt
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Some(ref sys) = self.system_prompt {
            if sys.len() > MAX_SYSTEM_PROMPT_BYTES {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "system_prompt".to_string(),
                    reason: format!(
                        "system_prompt exceeds maximum length of {MAX_SYSTEM_PROMPT_BYTES} bytes"
                    ),
                });
            }
        }
        if let Some(num_ctx) = self.num_ctx {
            if !(512..=1_048_576).contains(&num_ctx) {
                return Err(SwitchboardError::InvalidFlag {
                    flag: "num_ctx".to_string(),
                    reason: format!("num_ctx `{num_ctx}` must be within 512..=1048576"),
                });
            }
        }
        Ok(self)
    }
}

/// On-disk atomic persistence schema (`profiles_state.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedProfilesState {
    #[serde(default = "default_true")]
    pub checkpoint_context_enabled: bool,
    #[serde(default = "default_ui_mode")]
    pub ui_mode: String,
    #[serde(default = "default_true")]
    pub enforce_active_model: bool,
    #[serde(default)]
    pub model_generation: BTreeMap<String, ModelGenerationSettings>,
    #[serde(default)]
    pub active_profile_id: Option<String>,
    #[serde(default)]
    pub is_paused: bool,
    #[serde(default)]
    pub paused_session: Option<PausedSessionSnapshot>,
    #[serde(default)]
    pub profiles: Vec<StoredProfile>,
    #[serde(default)]
    pub parked_workers: BTreeMap<String, ParkedWorkerEntry>,
}

const fn default_true() -> bool {
    true
}

/// Default UI mode for newcomers (`"friendly"` per `ORD-015`).
#[must_use]
pub fn default_ui_mode() -> String {
    "friendly".to_string()
}

/// Validate that a `ui_mode` string is strictly `"friendly"` or `"dev"`.
#[must_use]
pub fn is_valid_ui_mode(mode: &str) -> bool {
    matches!(mode, "friendly" | "dev")
}

impl Default for PersistedProfilesState {
    fn default() -> Self {
        Self {
            checkpoint_context_enabled: true,
            ui_mode: default_ui_mode(),
            enforce_active_model: true,
            model_generation: BTreeMap::new(),
            active_profile_id: None,
            is_paused: false,
            paused_session: None,
            profiles: Vec::new(),
            parked_workers: BTreeMap::new(),
        }
    }
}

/// Resolve the optional test/override path from `SWITCHBOARD_PROFILES_PATH`.
#[must_use]
pub fn env_override_profiles_path() -> Option<PathBuf> {
    std::env::var_os("SWITCHBOARD_PROFILES_PATH")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Resolve the default private per-user persistence path used by `run_gateway`.
///
/// Honors `SWITCHBOARD_PROFILES_PATH` first; otherwise uses
/// `$XDG_CONFIG_HOME/invram-switchboard/profiles_state.json` or
/// `$HOME/.config/invram-switchboard/profiles_state.json` (Unix) /
/// `%APPDATA%\invram-switchboard\profiles_state.json` (Windows).
#[must_use]
pub fn default_profiles_state_path() -> Option<PathBuf> {
    if let Some(override_path) = env_override_profiles_path() {
        return Some(override_path);
    }

    #[cfg(unix)]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(xdg)
                    .join("invram-switchboard")
                    .join("profiles_state.json"),
            );
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join(".config")
                    .join("invram-switchboard")
                    .join("profiles_state.json")
            })
    }

    #[cfg(windows)]
    {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(|appdata| {
                PathBuf::from(appdata)
                    .join("invram-switchboard")
                    .join("profiles_state.json")
            })
    }

    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

/// Load persisted profiles state from `path`. Missing or corrupt files degrade
/// gracefully to default state with a warning log.
#[must_use]
pub fn load_persisted_profiles(path: &Path) -> PersistedProfilesState {
    if !path.exists() {
        return PersistedProfilesState::default();
    }
    let raw = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed reading persisted profiles state; starting fresh");
            return PersistedProfilesState::default();
        }
    };
    let mut parsed: PersistedProfilesState = match serde_json::from_slice(&raw) {
        Ok(state) => state,
        Err(err) => {
            if !raw.is_empty() {
                let mut backup = path.as_os_str().to_os_string();
                backup.push(".corrupt");
                let backup_path = PathBuf::from(backup);
                if let Err(copy_err) = std::fs::copy(path, &backup_path) {
                    tracing::warn!(
                        path = %path.display(),
                        backup = %backup_path.display(),
                        error = %copy_err,
                        "failed backing up corrupt persisted profiles state"
                    );
                } else {
                    tracing::warn!(
                        path = %path.display(),
                        backup = %backup_path.display(),
                        "backed up corrupt persisted profiles state"
                    );
                }
            }
            tracing::warn!(path = %path.display(), error = %err, "corrupt persisted profiles JSON; starting fresh");
            return PersistedProfilesState::default();
        }
    };

    // Enforce bounds, valid ui_mode, and zero-retention invariant on load.
    if !is_valid_ui_mode(&parsed.ui_mode) {
        parsed.ui_mode = default_ui_mode();
    }
    parsed.profiles.truncate(MAX_PROFILES);
    for profile in &mut parsed.profiles {
        if let Some(ref mut cfg) = profile.preset.routing_config {
            cfg.grace_queue_timeout_secs = cfg
                .grace_queue_timeout_secs
                .min(crate::state::MAX_GRACE_QUEUE_TIMEOUT_SECS);
        }
        if !parsed.checkpoint_context_enabled {
            profile.wipe_checkpoint();
        } else {
            profile.chat_messages = bound_ui_chat_messages(std::mem::take(&mut profile.chat_messages));
            trim_slot_prefixes_map(&mut profile.slot_prefixes);
        }
    }
    if let Some(ref mut paused) = parsed.paused_session {
        if let Some(ref mut cfg) = paused.routing_config {
            cfg.grace_queue_timeout_secs = cfg
                .grace_queue_timeout_secs
                .min(crate::state::MAX_GRACE_QUEUE_TIMEOUT_SECS);
        }
        if !parsed.checkpoint_context_enabled {
            paused.wipe_checkpoint();
        } else {
            paused.chat_messages = bound_ui_chat_messages(std::mem::take(&mut paused.chat_messages));
            trim_slot_prefixes_map(&mut paused.slot_prefixes);
        }
    }
    const MAX_PARKED_WORKERS: usize = 256;
    parsed
        .parked_workers
        .retain(|key, entry| key == &entry.worker_id);
    if parsed.parked_workers.len() > MAX_PARKED_WORKERS {
        let excess_keys: Vec<String> = parsed
            .parked_workers
            .keys()
            .skip(MAX_PARKED_WORKERS)
            .cloned()
            .collect();
        for key in excess_keys {
            parsed.parked_workers.remove(&key);
        }
    }
    let mut sanitized_gen = BTreeMap::new();
    for (raw_name, settings) in std::mem::take(&mut parsed.model_generation) {
        if sanitized_gen.len() >= MAX_MODEL_GENERATION_SETTINGS {
            break;
        }
        let name = raw_name.trim().to_string();
        if name.is_empty() || name.chars().count() > MAX_MODEL_NAME_CHARS {
            continue;
        }
        if let Ok(normalized) = settings.validate_and_normalize() {
            sanitized_gen.insert(name, normalized);
        }
    }
    parsed.model_generation = sanitized_gen;
    parsed
}

/// Atomically persist `state` to `path` via a same-directory temp file + rename,
/// enforcing `0o700` dir / `0o600` file permissions on Unix.
pub fn save_persisted_profiles(path: &Path, state: &PersistedProfilesState) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }

    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;

    let tmp_name = format!(".profiles_state.{}.tmp", Uuid::new_v4().simple());
    let tmp_path = parent.join(tmp_name);

    {
        use std::io::Write;
        let mut file = open_private_temp_file(&tmp_path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
    }

    match std::fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            #[cfg(windows)]
            {
                if path.exists() {
                    let _ = std::fs::remove_file(path);
                    if std::fs::rename(&tmp_path, path).is_ok() {
                        return Ok(());
                    }
                }
            }
            let _ = std::fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

fn open_private_temp_file(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
    }
}

pub(crate) fn trim_slot_prefixes_map(map: &mut BTreeMap<String, SlotContextPrefix>) {
    while map.len() > MAX_SLOT_PREFIXES_PER_PROFILE {
        let oldest_key = map
            .iter()
            .min_by_key(|(_, v)| v.updated_ms)
            .map(|(k, _)| k.clone());
        if let Some(k) = oldest_key {
            map.remove(&k);
        } else {
            break;
        }
    }
}

pub(crate) fn ordered_prefix_slot_names(map: &BTreeMap<String, SlotContextPrefix>) -> Vec<String> {
    let mut ordered = Vec::new();
    for slot in SlotAlias::ALL {
        let name = slot.as_str();
        if map.contains_key(name) {
            ordered.push(name.to_string());
        }
    }
    for key in map.keys() {
        if !ordered.contains(key) {
            ordered.push(key.clone());
        }
    }
    ordered
}

// ============================================================================
// Locked `/api/presets` & `/api/profiles` HTTP Payloads
// ============================================================================

/// Request payload accepted by `POST /api/presets` (Phase 2A backwards-compatible).
#[derive(Debug, Clone, Deserialize)]
pub struct SavePresetRequest {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub slots: Vec<PresetSlotSpec>,
    #[serde(default)]
    pub routing_config: Option<SmartRoutingConfig>,
}

/// Response payload returned by `DELETE /api/presets/:preset_id`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletePresetResponse {
    pub preset_id: String,
    pub deleted: bool,
}

/// Response payload returned by `POST /api/presets/:preset_id/activate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetActivateResponse {
    pub preset_id: String,
    pub diff: PresetDiff,
    pub kept_warm: Vec<String>,
    pub unloaded: Vec<String>,
    pub deployed: Vec<WorkerInfo>,
    pub errors: Vec<String>,
}

/// Public profile summary returned inside [`ProfilesStateResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub preset: WorkstationPreset,
    pub is_free_gpu_profile: bool,
    pub last_used_ms: u64,
    pub has_checkpoint: bool,
    pub checkpoint_slots: Vec<String>,
    pub checkpoint_messages_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_updated_ms: Option<u64>,
    #[serde(default)]
    pub chat_messages: Vec<UiChatMessage>,
}

/// Top-level profiles & pause/resume state returned by `GET /api/profiles`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfilesStateResponse {
    pub checkpoint_context_enabled: bool,
    #[serde(default = "default_ui_mode")]
    pub ui_mode: String,
    #[serde(default = "default_true")]
    pub enforce_active_model: bool,
    #[serde(default)]
    pub model_generation: BTreeMap<String, ModelGenerationSettings>,
    pub active_profile_id: Option<String>,
    pub active_profile_name: Option<String>,
    pub is_paused: bool,
    pub paused_profile_name: Option<String>,
    pub paused_has_checkpoint: bool,
    #[serde(default)]
    pub pause_incomplete: bool,
    pub profiles: Vec<ProfileSummary>,
}

/// Request payload for `POST /api/profiles/settings` (`ORD-014`, `ORD-015`, `ORD-018`).
///
/// All fields are optional so partial updates remain 100% backwards-compatible.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct UpdateProfileSettingsRequest {
    #[serde(default)]
    pub checkpoint_context_enabled: Option<bool>,
    #[serde(default)]
    pub ui_mode: Option<String>,
    #[serde(default)]
    pub enforce_active_model: Option<bool>,
}

/// Response payload returned by `GET /api/models/settings` and `POST /api/models/settings` (`ORD-018`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSettingsResponse {
    pub enforce_active_model: bool,
    pub models: BTreeMap<String, ModelGenerationSettings>,
}

/// Request payload accepted by `POST /api/models/settings` (`ORD-018`).
#[derive(Debug, Clone, Deserialize)]
pub struct UpdateModelSettingsRequest {
    pub model_name: String,
    #[serde(default)]
    pub settings: Option<ModelGenerationSettings>,
}

/// Backwards-compatible alias for [`UpdateProfileSettingsRequest`].
pub type ProfileSettingsRequest = UpdateProfileSettingsRequest;

/// Request payload for `POST /api/profiles`.
#[derive(Debug, Clone, Deserialize)]
pub struct SaveProfileRequest {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capture_live: Option<bool>,
    #[serde(default)]
    pub empty_free_gpu: bool,
    #[serde(default)]
    pub slots: Vec<PresetSlotSpec>,
    #[serde(default)]
    pub include_routing: Option<bool>,
    #[serde(default)]
    pub chat_messages: Option<Vec<UiChatMessage>>,
}

/// Optional request payload for `POST /api/profiles/:profile_id/activate`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ProfileActivateRequest {
    #[serde(default)]
    pub chat_messages: Option<Vec<UiChatMessage>>,
}

/// Response payload returned by `POST /api/profiles/:profile_id/activate` and
/// `POST /api/profiles/resume`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileActivateResponse {
    pub profile_id: String,
    pub profile_name: String,
    pub diff: PresetDiff,
    pub kept_warm: Vec<String>,
    pub unloaded: Vec<String>,
    pub deployed: Vec<WorkerInfo>,
    pub errors: Vec<String>,
    pub checkpoint_restored: bool,
    pub prewarmed_slots: Vec<String>,
    pub prewarm_ms: u64,
    pub restored_chat_messages: Vec<UiChatMessage>,
    pub state: ProfilesStateResponse,
}

/// Optional request payload for `POST /api/profiles/pause`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ProfilePauseRequest {
    #[serde(default)]
    pub profile_name: Option<String>,
    #[serde(default)]
    pub chat_messages: Option<Vec<UiChatMessage>>,
}

/// Response payload returned by `POST /api/profiles/pause`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfilePauseResponse {
    pub paused_profile_name: String,
    pub unloaded_workers: Vec<String>,
    pub errors: Vec<String>,
    pub checkpoint_saved: bool,
    pub checkpointed_slots: Vec<String>,
    pub state: ProfilesStateResponse,
}

// ============================================================================
// Minimal Diff & Parallel Apply Engine
// ============================================================================

/// Pure minimal diff calculation comparing a [`WorkstationPreset`] against live
/// workers across all nodes.
#[must_use]
pub fn compute_preset_diff(
    preset: &WorkstationPreset,
    live_workers: &[LiveWorkerSnapshot],
) -> (PresetDiff, Vec<(SlotAlias, String)>) {
    let mut claimed: HashSet<String> = HashSet::new();
    let mut keep_warm: Vec<String> = Vec::new();
    let mut keep_slot_bindings: Vec<(SlotAlias, String)> = Vec::new();
    let mut deploy_specs: Vec<PresetSlotSpec> = Vec::new();

    for spec in &preset.slots {
        let matched = live_workers.iter().find(|live| {
            !claimed.contains(&live.worker.worker_id) && worker_matches_spec(live, spec)
        });

        if let Some(live) = matched {
            claimed.insert(live.worker.worker_id.clone());
            keep_warm.push(live.worker.worker_id.clone());
            keep_slot_bindings.push((spec.slot, live.worker.worker_id.clone()));
        } else {
            deploy_specs.push(spec.clone());
        }
    }

    let mut unload_workers: Vec<String> = live_workers
        .iter()
        .filter(|live| !claimed.contains(&live.worker.worker_id))
        .map(|live| live.worker.worker_id.clone())
        .collect();
    unload_workers.sort();

    let diff = PresetDiff {
        preset_id: preset.id.clone(),
        keep_warm,
        unload_workers,
        deploy_specs,
    };
    (diff, keep_slot_bindings)
}

fn worker_matches_spec(live: &LiveWorkerSnapshot, spec: &PresetSlotSpec) -> bool {
    let w = &live.worker;
    w.state == WorkerState::Healthy
        && live.node_id == spec.node_id
        && effective_gpu_indices(w.gpu_index, &w.gpu_indices)
            == effective_gpu_indices(spec.gpu_index, &spec.gpu_indices)
        && w.provider == spec.provider
        && w.model_path == spec.model_path
        && w.model_name == spec.model_name
        && w.engram == spec.engram
        && w.max_seq_len == spec.max_seq_len
        && w.mtp_enabled == spec.mtp
        && w.thinking_enabled == !spec.no_think
}

/// Convert a [`PresetSlotSpec`] into an agent [`DeployRequest`].
#[must_use]
pub fn spec_to_deploy_request(spec: &PresetSlotSpec) -> DeployRequest {
    let effective_gpus = effective_gpu_indices(spec.gpu_index, &spec.gpu_indices);
    DeployRequest {
        provider: spec.provider,
        model_path: spec.model_path.clone(),
        model_name: spec.model_name.clone(),
        gpu_index: effective_gpus[0],
        gpu_indices: compact_gpu_indices_field(&effective_gpus),
        slot: Some(spec.slot),
        engram: spec.engram.clone(),
        max_seq_len: spec.max_seq_len,
        mtp: spec.mtp,
        mtp_k: None,
        mtp_vocab_limit: None,
        no_think: spec.no_think,
        cubin_dir: None,
        allow_multi_model: true,
    }
}

struct AppliedDiffResult {
    diff: PresetDiff,
    kept_warm: Vec<String>,
    unloaded: Vec<String>,
    deployed: Vec<WorkerInfo>,
    errors: Vec<String>,
}

async fn apply_preset_diff(state: &GatewayState, preset: &WorkstationPreset) -> AppliedDiffResult {
    let live = state.live_worker_snapshots();
    let (diff, keep_slot_bindings) = compute_preset_diff(preset, &live);

    let mut errors: Vec<String> = Vec::new();
    let mut unloaded: Vec<String> = Vec::new();

    // 1. Keep warm workers untouched, ensuring their target preset slot bindings are active.
    let keep_slots: HashSet<SlotAlias> = keep_slot_bindings.iter().map(|(s, _)| *s).collect();
    for (slot, worker_id) in &keep_slot_bindings {
        let node_id = state.node_for_worker(worker_id);
        let _ = state.update_routing(
            None,
            Some(SlotBinding {
                slot: *slot,
                node_id,
                worker_id: worker_id.clone(),
                model_name: String::new(),
                fallback_chain: Vec::new(),
                mode_override: None,
            }),
        );
    }

    // 1b. Clear sleeping slots displaced by this profile (all of them for `empty_free_gpu`).
    if preset.slots.is_empty() {
        state.clear_displaced_sleeping_slots(&HashSet::new());
    } else {
        state.clear_displaced_sleeping_slots(&keep_slots);
    }

    // 2. Unload displaced workers in parallel before deploying replacements.
    if !diff.unload_workers.is_empty() {
        let (done_unloaded, unload_errors) =
            unload_workers_parallel(state, &diff.unload_workers).await;
        unloaded.extend(done_unloaded);
        errors.extend(unload_errors);
    }

    // 3. Deploy new specs in parallel across target node agents.
    let mut deployed: Vec<WorkerInfo> = Vec::new();
    if !diff.deploy_specs.is_empty() {
        let deploy_slots: Vec<SlotAlias> = diff.deploy_specs.iter().map(|s| s.slot).collect();
        let _reload_guard = state.grace.begin_reload(deploy_slots, None);

        let deploy_futs = diff.deploy_specs.iter().map(|spec| {
            let state_ref = state.clone();
            let spec = spec.clone();
            async move {
                let payload = spec_to_deploy_request(&spec);
                let req = state_ref.agent_request(
                    &spec.node_id,
                    reqwest::Method::POST,
                    "/agent/deploy",
                );
                let req = match req {
                    Ok(r) => r.json(&payload),
                    Err(err) => return Err((spec.model_name.clone(), err.to_string())),
                };
                match req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        match resp.json::<DeployResponse>().await {
                            Ok(parsed) => {
                                state_ref.register_worker(&spec.node_id, &parsed.worker, true);
                                Ok(parsed.worker)
                            }
                            Err(err) => Err((
                                spec.model_name.clone(),
                                format!("invalid deploy JSON: {err}"),
                            )),
                        }
                    }
                    Ok(resp) => {
                        let status = resp.status();
                        let body = resp.text().await.unwrap_or_default();
                        Err((
                            spec.model_name.clone(),
                            format!("deploy returned HTTP {status}: {body}"),
                        ))
                    }
                    Err(err) => Err((
                        spec.model_name.clone(),
                        format!("deploy request failed: {err}"),
                    )),
                }
            }
        });

        for res in join_all(deploy_futs).await {
            match res {
                Ok(worker) => deployed.push(worker),
                Err((name, msg)) => errors.push(format!("deploy `{name}`: {msg}")),
            }
        }
    }

    // 4. Apply preset routing config when provided.
    if let Some(ref cfg) = preset.routing_config {
        let _ = state.update_routing(Some(cfg.clone()), None);
    }

    let kept_warm = diff.keep_warm.clone();
    AppliedDiffResult {
        diff,
        kept_warm,
        unloaded,
        deployed,
        errors,
    }
}

pub(crate) async fn unload_workers_parallel(
    state: &GatewayState,
    worker_ids: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut unloaded = Vec::new();
    let mut errors = Vec::new();

    let unload_futs = worker_ids.iter().map(|wid| {
        let state_ref = state.clone();
        let wid = wid.clone();
        async move {
            let node_id = state_ref.node_for_worker(&wid);
            let req = state_ref.agent_request(&node_id, reqwest::Method::POST, "/agent/unload");
            let req = match req {
                Ok(r) => r.json(&UnloadRequest {
                    worker_id: wid.clone(),
                }),
                Err(err) => return Err((wid, err.to_string())),
            };
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<UnloadResponse>().await {
                        Ok(ack) if ack.unloaded && ack.worker_id == wid => {
                            state_ref.remove_worker(&wid);
                            Ok(wid)
                        }
                        _ => Err((wid, "agent did not confirm this unload".into())),
                    }
                }
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    Err((wid, format!("unload returned HTTP {status}: {body}")))
                }
                Err(err) => Err((wid, format!("unload request failed: {err}"))),
            }
        }
    });

    for res in join_all(unload_futs).await {
        match res {
            Ok(wid) => unloaded.push(wid),
            Err((wid, msg)) => errors.push(format!("unload `{wid}`: {msg}")),
        }
    }
    (unloaded, errors)
}

/// Fire concurrent silent `max_tokens: 1, stream: false` `/v1/chat/completions`
/// prefill requests across checkpointed slots to warm GPU KV prefix caches
/// (works identically for local direct workers and remote Bearer-proxied workers).
pub(crate) async fn prewarm_slot_prefixes(
    state: &GatewayState,
    prefixes: &BTreeMap<String, SlotContextPrefix>,
) -> (Vec<String>, u64) {
    if prefixes.is_empty() {
        return (Vec::new(), 0);
    }

    let started = Instant::now();
    let futs = ordered_prefix_slot_names(prefixes)
        .into_iter()
        .filter_map(|slot_name| {
            let prefix = prefixes.get(&slot_name)?.clone();
            if prefix.messages.is_empty() {
                return None;
            }
            let slot = SlotAlias::parse_opt(&slot_name)?;
            let target = state.worker_target_for_slot(slot)?;
            let state_ref = state.clone();
            Some(async move {
                let req_body = ChatCompletionRequest {
                    model: target.model_name.clone(),
                    messages: prefix.messages,
                    tools: prefix.tools,
                    tool_choice: None,
                    response_format: None,
                    stream: Some(false),
                    stream_options: None,
                    max_tokens: Some(1),
                    max_completion_tokens: Some(1),
                    temperature: None,
                    top_p: None,
                    stop: None,
                    reasoning_effort: None,
                    enable_thinking: None,
                    extra: BTreeMap::new(),
                };
                match state_ref
                    .worker_post(&target, "/v1/chat/completions")
                    .timeout(KV_PREWARM_TIMEOUT)
                    .json(&req_body)
                    .send()
                    .await
                {
                    Ok(resp) if resp.status().is_success() => {
                        let _ = resp.bytes().await;
                        Some(slot_name)
                    }
                    Ok(resp) => {
                        tracing::debug!(
                            slot = %slot_name,
                            worker = %target.worker_id,
                            status = %resp.status(),
                            "non-fatal KV prefix pre-warm returned non-2xx"
                        );
                        None
                    }
                    Err(err) => {
                        tracing::debug!(
                            slot = %slot_name,
                            worker = %target.worker_id,
                            error = %err,
                            "non-fatal KV prefix pre-warm failed"
                        );
                        None
                    }
                }
            })
        });

    let prewarmed_slots: Vec<String> = join_all(futs).await.into_iter().flatten().collect();
    let elapsed_ms = started.elapsed().as_millis() as u64;
    (prewarmed_slots, elapsed_ms)
}

// ============================================================================
// Backwards-Compatible `/api/presets` Handlers (`REQ-20`)
// ============================================================================

/// `GET /api/presets` — list all saved workstation presets.
pub async fn list_presets(State(state): State<GatewayState>) -> Json<Vec<WorkstationPreset>> {
    Json(state.list_presets())
}

/// `POST /api/presets` — create or update a workstation preset.
pub async fn save_preset(
    State(state): State<GatewayState>,
    Json(req): Json<SavePresetRequest>,
) -> Response {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return gateway_error_response(SwitchboardError::InvalidFlag {
            flag: "name".into(),
            reason: "preset name must not be empty".into(),
        });
    }

    let id = if req.id.trim().is_empty() {
        format!("preset-{}", Uuid::new_v4().simple())
    } else {
        req.id.trim().to_string()
    };

    let slots = if req.slots.is_empty() {
        state.capture_live_preset_slots()
    } else {
        req.slots
    };

    let preset = WorkstationPreset {
        id,
        name,
        description: req.description,
        slots,
        routing_config: req.routing_config,
    };

    let saved = state.upsert_preset(preset);
    (StatusCode::OK, Json(saved)).into_response()
}

/// `DELETE /api/presets/:preset_id` — remove a saved preset (`404` if missing).
pub async fn delete_preset(
    State(state): State<GatewayState>,
    AxumPath(preset_id): AxumPath<String>,
) -> Response {
    if state.delete_preset(&preset_id) {
        (
            StatusCode::OK,
            Json(DeletePresetResponse {
                preset_id,
                deleted: true,
            }),
        )
            .into_response()
    } else {
        gateway_error_response(SwitchboardError::NotFound(format!(
            "preset `{preset_id}` not found"
        )))
    }
}

/// `POST /api/presets/:preset_id/diff` — compute minimal diff against live fleet.
pub async fn diff_preset(
    State(state): State<GatewayState>,
    AxumPath(preset_id): AxumPath<String>,
) -> Response {
    let Some(preset) = state.get_preset(&preset_id) else {
        return gateway_error_response(SwitchboardError::NotFound(format!(
            "preset `{preset_id}` not found"
        )));
    };
    let live = state.live_worker_snapshots();
    let (diff, _bindings) = compute_preset_diff(&preset, &live);
    (StatusCode::OK, Json(diff)).into_response()
}

/// `POST /api/presets/:preset_id/activate` — apply minimal diff: keep matching
/// warm workers untouched, unload displaced workers, and deploy new specs in parallel.
pub async fn activate_preset(
    State(state): State<GatewayState>,
    AxumPath(preset_id): AxumPath<String>,
) -> Response {
    let Some(preset) = state.get_preset(&preset_id) else {
        return gateway_error_response(SwitchboardError::NotFound(format!(
            "preset `{preset_id}` not found"
        )));
    };

    let applied = apply_preset_diff(&state, &preset).await;
    state.mark_profile_active(&preset_id);

    let response = PresetActivateResponse {
        preset_id,
        diff: applied.diff,
        kept_warm: applied.kept_warm,
        unloaded: applied.unloaded,
        deployed: applied.deployed,
        errors: applied.errors,
    };

    (StatusCode::OK, Json(response)).into_response()
}

// ============================================================================
// Phase 2D `/api/profiles` Handlers (`ORD-014`)
// ============================================================================

/// `GET /api/profiles` — inspect sticky checkpoint setting, active/paused state,
/// and all saved profiles with checkpoint summaries.
pub async fn get_profiles(State(state): State<GatewayState>) -> Json<ProfilesStateResponse> {
    Json(state.profiles_state())
}

/// `POST /api/profiles/settings` — update sticky `checkpoint_context_enabled`,
/// `ui_mode` (`"friendly"` | `"dev"`), and/or `enforce_active_model`.
///
/// When `checkpoint_context_enabled` is toggled `false`, immediately wipes all
/// in-memory & saved context prefixes and UI chat transcripts and atomically
/// rewrites disk state.
pub async fn update_profile_settings(
    State(state): State<GatewayState>,
    Json(req): Json<UpdateProfileSettingsRequest>,
) -> Response {
    match state.update_profile_settings(
        req.checkpoint_context_enabled,
        req.ui_mode,
        req.enforce_active_model,
    ) {
        Ok(updated) => (StatusCode::OK, Json(updated)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `GET /api/models/settings` — inspect `enforce_active_model` and all
/// per-model generation settings (`ORD-018`).
pub async fn get_model_settings(State(state): State<GatewayState>) -> Json<ModelSettingsResponse> {
    Json(state.model_settings_state())
}

/// `POST /api/models/settings` — upsert or remove per-model generation
/// settings (`ORD-018`).
pub async fn update_model_settings(
    State(state): State<GatewayState>,
    Json(req): Json<UpdateModelSettingsRequest>,
) -> Response {
    match state.update_model_settings(req) {
        Ok(updated) => (StatusCode::OK, Json(updated)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `POST /api/profiles` — create or update a named profile (live capture,
/// explicit `slots`, or `0`-worker `empty_free_gpu: true` profile).
pub async fn save_profile(
    State(state): State<GatewayState>,
    Json(req): Json<SaveProfileRequest>,
) -> Response {
    match state.save_named_profile(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `DELETE /api/profiles/:profile_id` — remove a saved profile (`404` if missing).
pub async fn delete_profile(
    State(state): State<GatewayState>,
    AxumPath(profile_id): AxumPath<String>,
) -> Response {
    if state.delete_preset(&profile_id) {
        (StatusCode::OK, Json(state.profiles_state())).into_response()
    } else {
        gateway_error_response(SwitchboardError::NotFound(format!(
            "profile `{profile_id}` not found"
        )))
    }
}

pub(crate) async fn activate_profile_inner(
    state: &GatewayState,
    profile_id: &str,
    chat_messages: Option<Vec<UiChatMessage>>,
) -> Result<ProfileActivateResponse, SwitchboardError> {
    let Some(target_profile) = state.get_stored_profile(profile_id) else {
        return Err(SwitchboardError::NotFound(format!(
            "profile `{profile_id}` not found"
        )));
    };

    // 1. Autosave outgoing active profile (if different and not already paused).
    state.autosave_outgoing_profile(profile_id, chat_messages);

    // 2. Apply minimal-diff hot-swap to target profile.
    let applied = apply_preset_diff(state, &target_profile.preset).await;

    // 3. Activate target profile, clear paused flag, and restore its checkpointed prefixes.
    let (checkpoint_enabled, target_prefixes, restored_chat_messages) =
        state.finalize_profile_activation(profile_id);

    // 4. Fire concurrent silent GPU KV prefix pre-warm requests if checkpointed.
    let (prewarmed_slots, prewarm_ms) = if checkpoint_enabled && !target_prefixes.is_empty() {
        prewarm_slot_prefixes(state, &target_prefixes).await
    } else {
        (Vec::new(), 0)
    };

    let checkpoint_restored =
        checkpoint_enabled && (!target_prefixes.is_empty() || !restored_chat_messages.is_empty());

    Ok(ProfileActivateResponse {
        profile_id: target_profile.preset.id,
        profile_name: target_profile.preset.name,
        diff: applied.diff,
        kept_warm: applied.kept_warm,
        unloaded: applied.unloaded,
        deployed: applied.deployed,
        errors: applied.errors,
        checkpoint_restored,
        prewarmed_slots,
        prewarm_ms,
        restored_chat_messages,
        state: state.profiles_state(),
    })
}

/// `POST /api/profiles/:profile_id/activate` — autosave outgoing active profile
/// & context checkpoint, minimal-diff hot-swap to target profile, and silently
/// pre-warm target's checkpointed GPU KV prefix cache (`max_tokens: 1`).
pub async fn activate_profile(
    State(state): State<GatewayState>,
    AxumPath(profile_id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: ProfileActivateRequest = if body.is_empty() {
        ProfileActivateRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return gateway_error_response(SwitchboardError::InvalidFlag {
                    flag: "body".into(),
                    reason: format!("invalid JSON body: {err}"),
                });
            }
        }
    };

    match activate_profile_inner(&state, &profile_id, req.chat_messages).await {
        Ok(response) => (StatusCode::OK, Json(response)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

pub(crate) async fn pause_profile_inner(
    state: &GatewayState,
    req: ProfilePauseRequest,
) -> ProfilePauseResponse {
    let _transition = state.session_transition.lock().await;
    // 1. Snapshot live stack + checkpointed context into active profile / paused snapshot.
    let (paused_profile_name, checkpoint_saved, checkpointed_slots, live_worker_ids) =
        state.prepare_pause_snapshot(req.profile_name, req.chat_messages);

    // 2. Unload ALL running workers in parallel across all nodes to free 100% GPU VRAM.
    let (unloaded_workers, mut errors) = if live_worker_ids.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        unload_workers_parallel(state, &live_worker_ids).await
    };

    // Keep the full checkpoint until all worker removals are confirmed.
    let profiles_state = state.finish_pause_attempt(errors.is_empty());
    if !profiles_state.is_paused && errors.is_empty() {
        errors.push("The worker list changed during pause. Retry to stop remaining workers.".into());
    }

    ProfilePauseResponse {
        paused_profile_name,
        unloaded_workers,
        errors,
        checkpoint_saved,
        checkpointed_slots,
        state: profiles_state,
    }
}

/// `POST /api/profiles/pause` — autosave active profile or `"Paused Session"`,
/// checkpoint context + UI chat if enabled, unload ALL running workers across
/// nodes to free 100% GPU VRAM, and mark session paused.
pub async fn pause_profile(State(state): State<GatewayState>, body: Bytes) -> Response {
    let req: ProfilePauseRequest = if body.is_empty() {
        ProfilePauseRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return gateway_error_response(SwitchboardError::InvalidFlag {
                    flag: "body".into(),
                    reason: format!("invalid JSON body: {err}"),
                });
            }
        }
    };

    let response = pause_profile_inner(&state, req).await;
    if !response.errors.is_empty() {
        let message = format!("Pause incomplete. Retry the remaining workers. {}", response.errors.join(". "));
        let mut body = serde_json::json!(response);
        body["error"] = serde_json::json!({"code": "pause_incomplete", "message": message});
        return (StatusCode::BAD_GATEWAY, Json(body)).into_response();
    }
    (StatusCode::OK, Json(response)).into_response()
}

pub(crate) async fn resume_profile_inner(
    state: &GatewayState,
) -> Result<ProfileActivateResponse, SwitchboardError> {
    let _transition = state.session_transition.lock().await;
    let Some(snapshot) = state.paused_session_snapshot() else {
        return Err(SwitchboardError::Conflict(
            "no paused session to resume".to_string(),
        ));
    };

    let preset_id = snapshot
        .profile_id
        .clone()
        .unwrap_or_else(|| "paused-session".to_string());
    let synth_preset = WorkstationPreset {
        id: preset_id.clone(),
        name: snapshot.name.clone(),
        description: "Paused session snapshot".to_string(),
        slots: snapshot.slots.clone(),
        routing_config: snapshot.routing_config.clone(),
    };

    // 1. Re-deploy paused workers in parallel & restore slot bindings / routing config.
    let applied = apply_preset_diff(state, &synth_preset).await;
    // Keep the original snapshot intact on partial failure. A retry uses the
    // live worker diff above to reuse workers already restored successfully.
    let mut failures = applied.errors.clone();
    for worker in &applied.deployed {
        if worker.state != WorkerState::Healthy {
            failures.push(format!("{} is not ready", worker.model_name));
        }
    }
    if !failures.is_empty() {
        return Err(SwitchboardError::Upstream(format!(
            "Resume incomplete. Your saved setup is still available. Retry after fixing the following problem. {}",
            failures.join(". ")
        )));
    }

    // 2. Clear paused state & restore checkpointed prefixes into live memory.
    let (checkpoint_enabled, restored_prefixes, restored_chat_messages) =
        state.finalize_resume_state(&snapshot);

    // 3. Silently pre-warm GPU KV prefix cache (`max_tokens: 1, stream: false`).
    let (prewarmed_slots, prewarm_ms) = if checkpoint_enabled && !restored_prefixes.is_empty() {
        prewarm_slot_prefixes(state, &restored_prefixes).await
    } else {
        (Vec::new(), 0)
    };

    let checkpoint_restored =
        checkpoint_enabled && (!restored_prefixes.is_empty() || !restored_chat_messages.is_empty());

    Ok(ProfileActivateResponse {
        profile_id: preset_id,
        profile_name: snapshot.name,
        diff: applied.diff,
        kept_warm: applied.kept_warm,
        unloaded: applied.unloaded,
        deployed: applied.deployed,
        errors: applied.errors,
        checkpoint_restored,
        prewarmed_slots,
        prewarm_ms,
        restored_chat_messages,
        state: state.profiles_state(),
    })
}

/// `POST /api/profiles/resume` — re-deploy paused profile/session in parallel,
/// restore slots & routing config, and silently pre-warm checkpointed GPU KV
/// prefix cache (`max_tokens: 1`). Returns `409 Conflict` if not paused.
pub async fn resume_profile(State(state): State<GatewayState>) -> Response {
    match resume_profile_inner(&state).await {
        Ok(response) => (StatusCode::OK, Json(response)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchboard_core::invram_flags::{EngramMode, EngramSelection};
    use switchboard_core::provider::{ProviderCapabilities, ProviderKind};

    fn live_worker(
        node_id: &str,
        id: &str,
        model_name: &str,
        engram: EngramSelection,
    ) -> LiveWorkerSnapshot {
        LiveWorkerSnapshot {
            node_id: node_id.to_string(),
            worker: WorkerInfo {
                worker_id: id.to_string(),
                provider: ProviderKind::InvramNative,
                model_name: model_name.to_string(),
                model_path: format!("/models/{model_name}.g8d"),
                slot: Some(SlotAlias::Coder),
                gpu_index: 0,
                gpu_indices: Vec::new(),
                host: "127.0.0.1".to_string(),
                port: 18100,
                pid: Some(42),
                state: WorkerState::Healthy,
                engram,
                engram_gpu_vram_mib: 0,
                max_seq_len: 32768,
                mtp_enabled: true,
                thinking_enabled: true,
                capabilities: ProviderCapabilities::default(),
                vram_weights_mib: 4000.0,
                vram_kv_mib: 256.0,
                uva_host_mib: 0.0,
                queue_depth: 0,
                in_flight: 0,
                tok_per_sec: None,
                ttft_ms: None,
                started_at_ms: 1,
                last_error: None,
            },
        }
    }

    #[test]
    fn minimal_diff_keeps_matching_warm_workers_and_displaces_mismatches() {
        let live = vec![
            live_worker("local", "w-keep", "coder-35b", EngramSelection::None),
            live_worker(
                "local",
                "w-old",
                "old-model",
                EngramSelection::File {
                    path: "/engrams/prose.bin".into(),
                    mode: EngramMode::Ram,
                },
            ),
        ];

        let preset = WorkstationPreset {
            id: "dev-stack".into(),
            name: "Dev Stack".into(),
            description: "Coder + Vision".into(),
            slots: vec![
                PresetSlotSpec {
                    slot: SlotAlias::Coder,
                    node_id: "local".into(),
                    gpu_index: 0,
                    gpu_indices: Vec::new(),
                    provider: ProviderKind::InvramNative,
                    model_path: "/models/coder-35b.g8d".into(),
                    model_name: "coder-35b".into(),
                    engram: EngramSelection::None,
                    max_seq_len: 32768,
                    mtp: true,
                    no_think: false,
                },
                PresetSlotSpec {
                    slot: SlotAlias::Vision,
                    node_id: "rig-2".into(),
                    gpu_index: 1,
                    gpu_indices: Vec::new(),
                    provider: ProviderKind::InvramNative,
                    model_path: "/models/vision-8b.g8d".into(),
                    model_name: "vision-8b".into(),
                    engram: EngramSelection::None,
                    max_seq_len: 32768,
                    mtp: false,
                    no_think: true,
                },
            ],
            routing_config: None,
        };

        let (diff, bindings) = compute_preset_diff(&preset, &live);
        assert_eq!(diff.preset_id, "dev-stack");
        assert_eq!(diff.keep_warm, vec!["w-keep"]);
        assert_eq!(diff.unload_workers, vec!["w-old"]);
        assert_eq!(diff.deploy_specs.len(), 1);
        assert_eq!(diff.deploy_specs[0].model_name, "vision-8b");
        assert_eq!(bindings, vec![(SlotAlias::Coder, "w-keep".to_string())]);
    }

    #[test]
    fn preset_diff_and_deploy_request_preserve_pooled_gpu_indices() {
        let mut pooled_live = live_worker("local", "w-pooled", "qwen-72b", EngramSelection::None);
        pooled_live.worker.gpu_index = 0;
        pooled_live.worker.gpu_indices = vec![0, 1];

        let matching_spec = PresetSlotSpec {
            slot: SlotAlias::Coder,
            node_id: "local".into(),
            gpu_index: 0,
            gpu_indices: vec![0, 1],
            provider: ProviderKind::InvramNative,
            model_path: "/models/qwen-72b.g8d".into(),
            model_name: "qwen-72b".into(),
            engram: EngramSelection::None,
            max_seq_len: 32768,
            mtp: true,
            no_think: false,
        };
        let single_gpu_spec = PresetSlotSpec {
            gpu_indices: Vec::new(),
            ..matching_spec.clone()
        };

        assert!(worker_matches_spec(&pooled_live, &matching_spec));
        assert!(!worker_matches_spec(&pooled_live, &single_gpu_spec));

        let req = spec_to_deploy_request(&matching_spec);
        assert_eq!(req.gpu_index, 0);
        assert_eq!(req.gpu_indices, vec![0, 1]);

        let single_req = spec_to_deploy_request(&single_gpu_spec);
        assert_eq!(single_req.gpu_index, 0);
        assert!(single_req.gpu_indices.is_empty());
    }

    #[test]
    fn slot_context_prefix_enforces_64_message_and_256kib_bounds() {
        let mut msgs = Vec::new();
        msgs.push(ChatMessage {
            role: "system".into(),
            content: Some(ChatContent::Text("System instruction".into())),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        });
        for i in 0..90 {
            msgs.push(ChatMessage {
                role: if i % 2 == 0 { "user" } else { "assistant" }.into(),
                content: Some(ChatContent::Text(format!("turn-{i} {}", "x".repeat(6000)))),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }

        let prefix = SlotContextPrefix::bounded(msgs, None, 1234).expect("bounded prefix");
        assert!(prefix.messages.len() <= MAX_SLOT_PREFIX_MESSAGES);
        assert_eq!(prefix.messages[0].role, "system");
        let size = serde_json::to_vec(&prefix).expect("ser").len();
        assert!(size <= MAX_SLOT_PREFIX_BYTES, "size {size} exceeded 256 KiB");
    }

    #[test]
    fn persisted_profiles_atomic_save_load_and_corrupt_fallback() {
        let tmp = std::env::temp_dir().join(format!(
            "sw-profiles-unit-{}",
            Uuid::new_v4().simple()
        ));
        let path = tmp.join("profiles_state.json");

        let mut st = PersistedProfilesState {
            checkpoint_context_enabled: false,
            ..PersistedProfilesState::default()
        };
        st.profiles.push(StoredProfile::from_preset(
            WorkstationPreset {
                id: "p1".into(),
                name: "Free GPU".into(),
                description: "Zero models".into(),
                slots: vec![],
                routing_config: None,
            },
            999,
        ));

        save_persisted_profiles(&path, &st).expect("save");
        let loaded = load_persisted_profiles(&path);
        assert!(!loaded.checkpoint_context_enabled);
        assert_eq!(loaded.profiles.len(), 1);
        assert_eq!(loaded.profiles[0].preset.name, "Free GPU");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "expected 0600 file permissions, got {mode:o}");
        }

        // Corrupt JSON degrades gracefully to default.
        std::fs::write(&path, b"{not valid json").expect("corrupt");
        let fallback = load_persisted_profiles(&path);
        assert!(fallback.checkpoint_context_enabled);
        assert!(fallback.profiles.is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
