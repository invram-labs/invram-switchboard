//! Locked compile-time constants for InVRAM Switchboard.

/// Default loopback bind address for the Switchboard Gateway.
pub const GATEWAY_DEFAULT_HOST: &str = "127.0.0.1";

/// Default port owned exclusively by the Switchboard Gateway.
pub const GATEWAY_DEFAULT_PORT: u16 = 8088;

/// Default loopback bind address for the Switchboard Node Agent.
pub const AGENT_DEFAULT_HOST: &str = "127.0.0.1";

/// Default port owned exclusively by the Switchboard Node Agent.
pub const AGENT_DEFAULT_PORT: u16 = 8089;

/// Lowest allowed loopback port for managed `invram-run serve` worker processes.
pub const MANAGED_WORKER_PORT_MIN: u16 = 18100;

/// Highest allowed loopback port for managed `invram-run serve` worker processes.
pub const MANAGED_WORKER_PORT_MAX: u16 = 18199;

/// Default bounded wait timeout (seconds) for holding incoming requests during
/// an active-slot Engram switch or model reload.
pub const DEFAULT_GRACE_QUEUE_TIMEOUT_SECS: u64 = 20;

/// Sentinel value (`0`) requesting `invram-run --max-seq-len auto` dynamic KV sizing.
pub const MAX_SEQ_LEN_AUTO: u32 = 0;

/// Minimum supported explicit `--max-seq-len` value for `invram-run v0.3.0`.
pub const MAX_SEQ_LEN_MIN: u32 = 4096;

/// Maximum supported `--max-seq-len` value for `invram-run v0.3.0`.
pub const MAX_SEQ_LEN_MAX: u32 = 1_048_576;

/// Default calibrated cascade confidence threshold in milli-units (`850` = `0.85`).
pub const DEFAULT_CASCADE_THRESHOLD_MILLI: u16 = 850;

/// Default maximum external cascade classifier latency budget in milliseconds (`5 ms`).
pub const DEFAULT_CASCADE_MAX_LATENCY_MS: u32 = 5;

/// Minimum permitted Stop 1 ("Early Peek") tap depth percentage (`15%`, Layer ~4).
pub const MIN_CASCADE_STOP1_DEPTH_PCT: u8 = 15;

/// Maximum permitted Stop 1 ("Early Peek") tap depth percentage (`33%`, Layer ~12).
pub const MAX_CASCADE_STOP1_DEPTH_PCT: u8 = 33;

/// Default Stop 1 ("Early Peek") tap depth percentage (`33%`).
pub const DEFAULT_CASCADE_STOP1_DEPTH_PCT: u8 = 33;

/// Minimum permitted Stop 2 ("Murky Deep Check") tap depth percentage (`34%`).
pub const MIN_CASCADE_STOP2_DEPTH_PCT: u8 = 34;

/// Maximum permitted Stop 2 ("Murky Deep Check") tap depth percentage (`67%` hard ceiling).
pub const MAX_CASCADE_STOP2_DEPTH_PCT: u8 = 67;

/// Default Stop 2 ("Murky Deep Check") tap depth percentage (`50%`).
pub const DEFAULT_CASCADE_STOP2_DEPTH_PCT: u8 = 50;

/// Default MTP draft depth (`--mtp-k`) in `invram-run v0.3.0`.
pub const DEFAULT_MTP_K: u32 = 4;

/// Default MTP vocabulary narrowing limit (`--mtp-vocab-limit`) in `invram-run v0.3.0`.
pub const DEFAULT_MTP_VOCAB_LIMIT: u32 = 65536;

/// Maximum number of recent routing decisions retained in the live feed ring buffer.
pub const ROUTING_FEED_CAPACITY: usize = 50;

/// Interval (seconds) between remote Node Agent heartbeat probes.
pub const AGENT_HEARTBEAT_INTERVAL_SECS: u64 = 3;

/// Strict Content-Security-Policy header applied to `GET /ui` so the embedded
/// offline dashboard never performs unauthorized external fetches.
pub const UI_CSP_HEADER: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; manifest-src 'self'";

/// Workspace semantic version.
pub const SWITCHBOARD_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Public InVRAM Labs homepage URL.
pub const PUBLIC_HOME_URL: &str = "https://invram.ai";

/// Public Hugging Face catalog URL for native `.g8d` model drops.
pub const PUBLIC_HF_MODELS_URL: &str = "https://huggingface.co/InVRAM-Labs";

/// Public enterprise contact email.
pub const PUBLIC_ENTERPRISE_EMAIL: &str = "enterprise@invram.ai";
