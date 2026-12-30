//! Smart-Switch slot aliases, routing rules, live decision feed, and
//! diff-based workstation presets (`REQ-03`, `REQ-17`..`REQ-20`).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::constants::{
    DEFAULT_CASCADE_MAX_LATENCY_MS, DEFAULT_CASCADE_STOP1_DEPTH_PCT,
    DEFAULT_CASCADE_STOP2_DEPTH_PCT, DEFAULT_CASCADE_THRESHOLD_MILLI,
    DEFAULT_GRACE_QUEUE_TIMEOUT_SECS,
};
use crate::invram_flags::EngramSelection;
use crate::provider::ProviderKind;

/// The 10 stable logical routing slot aliases exposed by InVRAM Switchboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SlotAlias {
    Default,
    Smart,
    Coder,
    Planner,
    Fast,
    Vision,
    Embed,
    Ocr,
    Tts,
    Stt,
}

impl SlotAlias {
    /// Complete ordered list of all 10 stable slot aliases.
    pub const ALL: [Self; 10] = [
        Self::Default,
        Self::Smart,
        Self::Coder,
        Self::Planner,
        Self::Fast,
        Self::Vision,
        Self::Embed,
        Self::Ocr,
        Self::Tts,
        Self::Stt,
    ];

    /// Canonical lowercase wire string for this slot alias.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Smart => "smart",
            Self::Coder => "coder",
            Self::Planner => "planner",
            Self::Fast => "fast",
            Self::Vision => "vision",
            Self::Embed => "embed",
            Self::Ocr => "ocr",
            Self::Tts => "tts",
            Self::Stt => "stt",
        }
    }

    /// Parse a case-insensitive slot alias string, returning `None` for non-alias model names.
    #[must_use]
    pub fn parse_opt(input: &str) -> Option<Self> {
        input.parse::<Self>().ok()
    }
}

impl fmt::Display for SlotAlias {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SlotAlias {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "smart" => Ok(Self::Smart),
            "coder" => Ok(Self::Coder),
            "planner" => Ok(Self::Planner),
            "fast" => Ok(Self::Fast),
            "vision" => Ok(Self::Vision),
            "embed" => Ok(Self::Embed),
            "ocr" => Ok(Self::Ocr),
            "tts" => Ok(Self::Tts),
            "stt" => Ok(Self::Stt),
            other => Err(format!("unknown slot alias `{other}`")),
        }
    }
}

/// Routing policy mode: manual static pin vs deterministic Smart Switching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingMode {
    ManualPin,
    #[default]
    Smart,
}

/// Calibrated cascade confidence threshold in milli-units (`50..=990`, i.e., `0.05..=0.99`).
///
/// Stored as integer milli-units so `SmartRoutingConfig`, `RouteDecision`, and
/// `WorkstationPreset` retain exact `PartialEq` and `Eq`, while serializing on
/// the wire as a JSON float (e.g., `0.85`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConfidenceThreshold(u16);

impl ConfidenceThreshold {
    /// Minimum allowed threshold in milli-units (`0.05`).
    pub const MIN_MILLI: u16 = 50;
    /// Maximum allowed threshold in milli-units (`0.99`).
    pub const MAX_MILLI: u16 = 990;

    /// Construct from exact milli-units in `50..=990`.
    #[must_use]
    pub const fn from_milli(milli: u16) -> Option<Self> {
        if milli >= Self::MIN_MILLI && milli <= Self::MAX_MILLI {
            Some(Self(milli))
        } else {
            None
        }
    }

    /// Construct from milli-units clamped into `50..=990`.
    #[must_use]
    pub const fn from_milli_clamped(milli: u16) -> Self {
        if milli < Self::MIN_MILLI {
            Self(Self::MIN_MILLI)
        } else if milli > Self::MAX_MILLI {
            Self(Self::MAX_MILLI)
        } else {
            Self(milli)
        }
    }

    /// Construct from a unit probability (`0.05..=0.99`) or percentage (`5.0..=99.0`).
    ///
    /// Rejects `NaN`, infinities, and out-of-range values.
    #[must_use]
    pub fn from_f64(v: f64) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        let milli = if (0.05..=0.99).contains(&v) {
            (v * 1000.0).round() as u16
        } else if (5.0..=99.0).contains(&v) {
            (v * 10.0).round() as u16
        } else {
            return None;
        };
        Self::from_milli(milli)
    }

    /// Return the threshold in integer milli-units (`50..=990`).
    #[must_use]
    pub const fn as_milli(self) -> u16 {
        self.0
    }

    /// Return the threshold as `f32` in `0.05..=0.99`.
    #[must_use]
    pub fn as_f32(self) -> f32 {
        f32::from(self.0) / 1000.0
    }

    /// Return the threshold as `f64` in `0.05..=0.99`.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / 1000.0
    }
}

impl Default for ConfidenceThreshold {
    fn default() -> Self {
        Self(DEFAULT_CASCADE_THRESHOLD_MILLI)
    }
}

impl fmt::Display for ConfidenceThreshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 % 10 == 0 {
            write!(f, "{:.2}", self.as_f64())
        } else {
            write!(f, "{:.3}", self.as_f64())
        }
    }
}

impl FromStr for ConfidenceThreshold {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some(pct_raw) = trimmed.strip_suffix('%') {
            let pct = pct_raw
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid confidence percentage `{trimmed}`"))?;
            if !pct.is_finite() || !(5.0..=99.0).contains(&pct) {
                return Err(format!(
                    "confidence percentage `{trimmed}` must be within 5%..=99%"
                ));
            }
            let milli = (pct * 10.0).round() as u16;
            return Self::from_milli(milli).ok_or_else(|| {
                format!("confidence percentage `{trimmed}` is outside supported range 5%..=99%")
            });
        }

        let val = trimmed
            .parse::<f64>()
            .map_err(|_| format!("invalid confidence threshold `{trimmed}`"))?;
        Self::from_f64(val).ok_or_else(|| {
            format!("confidence threshold `{trimmed}` must be within 0.05..=0.99 or 5%..=99%")
        })
    }
}

impl Serialize for ConfidenceThreshold {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(self.as_f64())
    }
}

struct ConfidenceThresholdVisitor;

impl serde::de::Visitor<'_> for ConfidenceThresholdVisitor {
    type Value = ConfidenceThreshold;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a float in 0.05..=0.99, percentage in 5..=99, or string like \"0.85\" / \"85%\"")
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        ConfidenceThreshold::from_f64(v).ok_or_else(|| {
            E::custom(format!(
                "confidence threshold {v} must be within 0.05..=0.99 or 5..=99"
            ))
        })
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        ConfidenceThreshold::from_f64(v as f64).ok_or_else(|| {
            E::custom(format!(
                "confidence threshold {v} must be within 0.05..=0.99 or 5..=99"
            ))
        })
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        if v < 0 {
            return Err(E::custom(format!(
                "confidence threshold {v} must be non-negative"
            )));
        }
        ConfidenceThreshold::from_f64(v as f64).ok_or_else(|| {
            E::custom(format!(
                "confidence threshold {v} must be within 0.05..=0.99 or 5..=99"
            ))
        })
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        v.parse::<ConfidenceThreshold>().map_err(E::custom)
    }
}

impl<'de> Deserialize<'de> for ConfidenceThreshold {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ConfidenceThresholdVisitor)
    }
}

/// Deterministic `0 ms` routing rule identifier recorded in the Request Routing Feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartRuleId {
    ManualPin,
    EndpointModality,
    MultimodalVision,
    ToolCallingCapability,
    ContextLengthEscalation,
    CodingVsPlanningHeuristic,
    CalibratedCascade,
    QueueDepthSpillover,
    NodeFailover,
}

/// Binding of a logical `SlotAlias` to a primary worker and ordered fallback chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotBinding {
    pub slot: SlotAlias,
    pub node_id: String,
    pub worker_id: String,
    pub model_name: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_override: Option<RoutingMode>,
}

/// Explainable outcome of routing a single incoming API request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub requested_model: String,
    pub resolved_slot: SlotAlias,
    pub target_node_id: String,
    pub target_worker_id: String,
    pub target_model: String,
    pub rule_id: SmartRuleId,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spillover_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failover_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_confidence: Option<ConfidenceThreshold>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_latency_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_stop_reached: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_tap_depth_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_tap_layer: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_coding_engram_recommended: Option<bool>,
}

/// Single entry inside the live last-50 Request Routing Feed ring buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingFeedEntry {
    pub id: String,
    pub timestamp_ms: u64,
    pub endpoint: String,
    pub decision: RouteDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    pub status: String,
}

const fn default_cascade_max_latency_ms() -> u32 {
    DEFAULT_CASCADE_MAX_LATENCY_MS
}

const fn default_cascade_two_stop_enabled() -> bool {
    true
}

const fn default_cascade_stop1_depth_pct() -> u8 {
    DEFAULT_CASCADE_STOP1_DEPTH_PCT
}

const fn default_cascade_stop2_depth_pct() -> u8 {
    DEFAULT_CASCADE_STOP2_DEPTH_PCT
}

/// User-configurable Smart Switching & resilience controls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartRoutingConfig {
    pub global_mode: RoutingMode,
    pub enable_vision_rule: bool,
    pub enable_tool_calling_rule: bool,
    pub enable_context_escalation_rule: bool,
    pub enable_coding_planning_heuristic: bool,
    pub enable_queue_spillover: bool,
    pub queue_spillover_threshold: u32,
    pub enable_failover: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_sleep_minutes: Option<u32>,
    pub grace_queue_timeout_secs: u64,
    #[serde(default)]
    pub enable_calibrated_cascade: bool,
    #[serde(default)]
    pub cascade_confidence_threshold: ConfidenceThreshold,
    #[serde(default = "default_cascade_max_latency_ms")]
    pub cascade_max_latency_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_fast_slot: Option<SlotAlias>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_escalate_slot: Option<SlotAlias>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade_classifier_url: Option<String>,
    #[serde(default = "default_cascade_two_stop_enabled")]
    pub cascade_two_stop_enabled: bool,
    #[serde(default = "default_cascade_stop1_depth_pct")]
    pub cascade_stop1_depth_pct: u8,
    #[serde(default = "default_cascade_stop2_depth_pct")]
    pub cascade_stop2_depth_pct: u8,
}

impl Default for SmartRoutingConfig {
    fn default() -> Self {
        Self {
            global_mode: RoutingMode::Smart,
            enable_vision_rule: true,
            enable_tool_calling_rule: true,
            enable_context_escalation_rule: true,
            enable_coding_planning_heuristic: true,
            enable_queue_spillover: true,
            queue_spillover_threshold: 4,
            enable_failover: true,
            idle_sleep_minutes: None,
            grace_queue_timeout_secs: DEFAULT_GRACE_QUEUE_TIMEOUT_SECS,
            enable_calibrated_cascade: false,
            cascade_confidence_threshold: ConfidenceThreshold::default(),
            cascade_max_latency_ms: DEFAULT_CASCADE_MAX_LATENCY_MS,
            cascade_fast_slot: None,
            cascade_escalate_slot: None,
            cascade_classifier_url: None,
            cascade_two_stop_enabled: true,
            cascade_stop1_depth_pct: DEFAULT_CASCADE_STOP1_DEPTH_PCT,
            cascade_stop2_depth_pct: DEFAULT_CASCADE_STOP2_DEPTH_PCT,
        }
    }
}

/// Single desired worker specification inside a saved `WorkstationPreset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetSlotSpec {
    pub slot: SlotAlias,
    pub node_id: String,
    pub gpu_index: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_indices: Vec<u32>,
    pub provider: ProviderKind,
    pub model_path: String,
    pub model_name: String,
    #[serde(default)]
    pub engram: EngramSelection,
    pub max_seq_len: u32,
    pub mtp: bool,
    pub no_think: bool,
}

/// Named multi-node / multi-GPU workstation stack preset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkstationPreset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub slots: Vec<PresetSlotSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_config: Option<SmartRoutingConfig>,
}

/// Minimal diff computed when activating a `WorkstationPreset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetDiff {
    pub preset_id: String,
    /// Existing warm worker IDs that already match the target preset and stay untouched.
    pub keep_warm: Vec<String>,
    /// Displaced worker IDs that must be unloaded before deploying replacements.
    pub unload_workers: Vec<String>,
    /// New slot specifications to deploy in parallel.
    pub deploy_specs: Vec<PresetSlotSpec>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ten_slot_aliases_roundtrip_str_and_json() {
        assert_eq!(SlotAlias::ALL.len(), 10);
        for slot in SlotAlias::ALL {
            let s = slot.as_str();
            assert_eq!(s.parse::<SlotAlias>().expect("parse slot"), slot);
            let encoded = serde_json::to_string(&slot).expect("encode slot");
            assert_eq!(encoded, format!("\"{s}\""));
            let decoded: SlotAlias = serde_json::from_str(&encoded).expect("decode slot");
            assert_eq!(decoded, slot);
        }
        assert!("unknown-model-v1".parse::<SlotAlias>().is_err());
    }

    #[test]
    fn confidence_threshold_serde_and_cascade_routing_backwards_compat() {
        let def = ConfidenceThreshold::default();
        assert_eq!(def.as_milli(), DEFAULT_CASCADE_THRESHOLD_MILLI);
        assert!((def.as_f64() - 0.85).abs() < 1e-9);
        assert!((def.as_f32() - 0.85).abs() < 1e-6);
        assert_eq!(serde_json::to_string(&def).expect("ser"), "0.85");

        for raw in ["0.85", "85", "\"0.85\"", "\"85%\"", "\"85\""] {
            let parsed: ConfidenceThreshold =
                serde_json::from_str(raw).unwrap_or_else(|e| panic!("failed {raw}: {e}"));
            assert_eq!(parsed, def, "input {raw}");
        }

        assert_eq!(ConfidenceThreshold::from_milli(50).map(|t| t.as_milli()), Some(50));
        assert_eq!(ConfidenceThreshold::from_milli(990).map(|t| t.as_milli()), Some(990));
        assert!(ConfidenceThreshold::from_milli(49).is_none());
        assert!(ConfidenceThreshold::from_milli(991).is_none());
        assert_eq!(ConfidenceThreshold::from_milli_clamped(0).as_milli(), 50);
        assert_eq!(ConfidenceThreshold::from_milli_clamped(2000).as_milli(), 990);
        assert!(ConfidenceThreshold::from_f64(f64::NAN).is_none());
        assert!(ConfidenceThreshold::from_f64(f64::INFINITY).is_none());
        assert!(ConfidenceThreshold::from_f64(0.01).is_none());
        assert!(ConfidenceThreshold::from_f64(1.0).is_none());
        assert!(ConfidenceThreshold::from_f64(100.0).is_none());
        assert!(serde_json::from_str::<ConfidenceThreshold>("\"100%\"").is_err());
        assert!(serde_json::from_str::<ConfidenceThreshold>("-5").is_err());

        // Legacy SmartRoutingConfig JSON without cascade fields still deserializes cleanly.
        let legacy = r#"{
            "global_mode": "smart",
            "enable_vision_rule": true,
            "enable_tool_calling_rule": true,
            "enable_context_escalation_rule": true,
            "enable_coding_planning_heuristic": true,
            "enable_queue_spillover": true,
            "queue_spillover_threshold": 4,
            "enable_failover": true,
            "grace_queue_timeout_secs": 20
        }"#;
        let cfg: SmartRoutingConfig = serde_json::from_str(legacy).expect("legacy cfg");
        assert!(!cfg.enable_calibrated_cascade);
        assert_eq!(cfg.cascade_confidence_threshold, ConfidenceThreshold::default());
        assert_eq!(cfg.cascade_max_latency_ms, DEFAULT_CASCADE_MAX_LATENCY_MS);
        assert_eq!(cfg.cascade_fast_slot, None);
        assert_eq!(cfg.cascade_escalate_slot, None);
        assert_eq!(cfg.cascade_classifier_url, None);
        assert!(cfg.cascade_two_stop_enabled);
        assert_eq!(cfg.cascade_stop1_depth_pct, DEFAULT_CASCADE_STOP1_DEPTH_PCT);
        assert_eq!(cfg.cascade_stop2_depth_pct, DEFAULT_CASCADE_STOP2_DEPTH_PCT);

        // CalibratedCascade rule & RouteDecision optional cascade fields roundtrip.
        let decision = RouteDecision {
            requested_model: "smart".to_string(),
            resolved_slot: SlotAlias::Planner,
            target_node_id: "local".to_string(),
            target_worker_id: "w-1".to_string(),
            target_model: "planner-32b".to_string(),
            rule_id: SmartRuleId::CalibratedCascade,
            reason: "p=0.62 < 0.85 -> escalated".to_string(),
            estimated_tokens: Some(420),
            spillover_from: None,
            failover_from: None,
            cascade_confidence: ConfidenceThreshold::from_f64(0.62),
            cascade_latency_us: Some(28),
            cascade_stop_reached: None,
            cascade_tap_depth_pct: None,
            cascade_tap_layer: None,
            cascade_coding_engram_recommended: None,
        };
        let encoded = serde_json::to_string(&decision).expect("encode decision");
        assert!(encoded.contains("\"calibrated_cascade\""));
        assert!(encoded.contains("\"cascade_confidence\":0.62"));
        assert!(encoded.contains("\"cascade_latency_us\":28"));
        assert!(!encoded.contains("cascade_stop_reached"));
        let decoded: RouteDecision = serde_json::from_str(&encoded).expect("decode decision");
        assert_eq!(decoded, decision);
    }

    #[test]
    fn two_stop_cascade_defaults_and_route_decision_roundtrip() {
        let def = SmartRoutingConfig::default();
        assert_eq!(def.cascade_max_latency_ms, DEFAULT_CASCADE_MAX_LATENCY_MS);
        assert!(def.cascade_two_stop_enabled);
        assert_eq!(def.cascade_stop1_depth_pct, 33);
        assert_eq!(def.cascade_stop2_depth_pct, 50);

        // ORD-023 JSON without two-stop fields deserializes cleanly with defaults (true, 33, 50).
        let ord023_json = r#"{
            "global_mode": "smart",
            "enable_vision_rule": true,
            "enable_tool_calling_rule": true,
            "enable_context_escalation_rule": true,
            "enable_coding_planning_heuristic": true,
            "enable_queue_spillover": true,
            "queue_spillover_threshold": 4,
            "enable_failover": true,
            "grace_queue_timeout_secs": 20,
            "enable_calibrated_cascade": true,
            "cascade_confidence_threshold": 0.85,
            "cascade_max_latency_ms": 5
        }"#;
        let cfg: SmartRoutingConfig =
            serde_json::from_str(ord023_json).expect("deserialize ORD-023 config");
        assert!(cfg.enable_calibrated_cascade);
        assert!(cfg.cascade_two_stop_enabled);
        assert_eq!(cfg.cascade_stop1_depth_pct, 33);
        assert_eq!(cfg.cascade_stop2_depth_pct, 50);
        assert_eq!(cfg.cascade_max_latency_ms, DEFAULT_CASCADE_MAX_LATENCY_MS);

        // RouteDecision roundtrips all four ORD-024 two-stop telemetry fields.
        let decision = RouteDecision {
            requested_model: "smart".to_string(),
            resolved_slot: SlotAlias::Planner,
            target_node_id: "local".to_string(),
            target_worker_id: "w-heavy".to_string(),
            target_model: "heavy-32b".to_string(),
            rule_id: SmartRuleId::CalibratedCascade,
            reason: "Stop 2 (50%): p=0.64 < 0.85; escalated".to_string(),
            estimated_tokens: Some(820),
            spillover_from: None,
            failover_from: None,
            cascade_confidence: ConfidenceThreshold::from_f64(0.64),
            cascade_latency_us: Some(16_900),
            cascade_stop_reached: Some(2),
            cascade_tap_depth_pct: Some(50),
            cascade_tap_layer: Some(16),
            cascade_coding_engram_recommended: Some(true),
        };
        let encoded = serde_json::to_string(&decision).expect("encode two-stop decision");
        assert!(encoded.contains("\"cascade_stop_reached\":2"));
        assert!(encoded.contains("\"cascade_tap_depth_pct\":50"));
        assert!(encoded.contains("\"cascade_tap_layer\":16"));
        assert!(encoded.contains("\"cascade_coding_engram_recommended\":true"));
        let decoded: RouteDecision =
            serde_json::from_str(&encoded).expect("decode two-stop decision");
        assert_eq!(decoded, decision);
    }
}
