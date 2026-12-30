//! Pure-JSON and human-readable CLI control client for the `:8088` Switchboard Gateway (`ORD-020`).
//!
//! Zero tracing/log emission to `stdout`: when `--json` (or `schema`/`act`) is active,
//! `stdout` is guaranteed to contain strictly valid JSON on both success and failure.

use std::time::Duration;

use serde_json::{json, Map, Value};

/// Timeout for CLI control HTTP requests to the local/remote Gateway.
const CTL_HTTP_TIMEOUT: Duration = Duration::from_secs(180);

/// Plain control command enum constructed by `src/main.rs` from `clap` arguments.
#[derive(Debug, Clone)]
pub enum CtlCommand {
    Status,
    Schema,
    Models {
        node_id: String,
    },
    Preflight {
        model: String,
        gpu: u32,
        gpus: Option<Vec<u32>>,
        ctx: Option<u32>,
        engram: Option<String>,
        engram_mode: Option<String>,
        node_id: String,
    },
    Load {
        model: String,
        provider: String,
        model_name: Option<String>,
        role: Option<String>,
        gpu: u32,
        gpus: Option<Vec<u32>>,
        ctx: Option<u32>,
        thinking: Option<bool>,
        mtp: Option<bool>,
        engram: Option<String>,
        engram_mode: Option<String>,
        allow_multi_model: bool,
        node_id: String,
    },
    Unload {
        target: String,
    },
    Park {
        target: String,
    },
    Wake {
        target: String,
    },
    Set {
        model_or_role: Option<String>,
        enforce: Option<bool>,
        temperature: Option<f32>,
        top_p: Option<f32>,
        max_tokens: Option<u32>,
        system_prompt: Option<String>,
        thinking: Option<bool>,
        num_ctx: Option<u32>,
        engram: Option<String>,
        engram_mode: Option<String>,
        mtp: Option<bool>,
        reset: bool,
    },
    Mode {
        ui_mode: Option<String>,
        auto_follow: Option<bool>,
        checkpoint: Option<bool>,
        smart_routing: Option<bool>,
        cascade: Option<bool>,
        cascade_threshold: Option<f64>,
        cascade_max_ms: Option<u32>,
        cascade_fast_role: Option<String>,
        cascade_escalate_role: Option<String>,
        cascade_url: Option<String>,
        cascade_two_stop: Option<bool>,
        cascade_stop1_pct: Option<u8>,
        cascade_stop2_pct: Option<u8>,
    },
    Role {
        role: String,
        target: String,
    },
    ProfileList,
    ProfileSave {
        name: String,
        description: Option<String>,
        free_gpu: bool,
    },
    ProfileActivate {
        profile: String,
    },
    ProfileDelete {
        profile: String,
    },
    Pause,
    Resume,
    Act {
        raw_json: String,
    },
}

/// Validate and normalize a Gateway base URL (`http://` or `https://`, no userinfo/query/fragment).
pub fn validate_gateway_url(raw: &str) -> Result<String, String> {
    if raw.chars().any(char::is_control) {
        return Err("gateway URL must not contain control characters".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("gateway URL must not be empty".to_string());
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err("gateway URL must not contain whitespace".to_string());
    }

    let parsed =
        reqwest::Url::parse(trimmed).map_err(|err| format!("invalid gateway URL `{trimmed}`: {err}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "unsupported gateway URL scheme `{}`: expected `http` or `https`",
            parsed.scheme()
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("gateway URL must not contain embedded credentials".to_string());
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err("gateway URL must not contain query or fragment components".to_string());
    }
    if parsed.host_str().is_none() {
        return Err("gateway URL must include a host".to_string());
    }

    Ok(trimmed.trim_end_matches('/').to_string())
}

/// Build a pure-Rust `reqwest::Client` configured for CLI control requests.
#[must_use]
pub fn build_ctl_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .connect_timeout(Duration::from_secs(5))
        .timeout(CTL_HTTP_TIMEOUT)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Perform `GET <base_url><path>` and parse the JSON response.
pub async fn ctl_get_json(
    client: &reqwest::Client,
    base_url: &str,
    path: &str,
) -> Result<Value, String> {
    let normalized = validate_gateway_url(base_url)?;
    let url = format!("{normalized}{path}");
    let resp = client.get(&url).send().await.map_err(|err| {
        format!("cannot reach Switchboard Gateway at `{normalized}` ({err}); is `switchboard` running?")
    })?;
    let status = resp.status();
    let bytes = resp
        .bytes()
        .await
        .map_err(|err| format!("failed reading response from `{url}`: {err}"))?;

    if !status.is_success() {
        return Err(extract_http_error(status, &bytes));
    }

    serde_json::from_slice::<Value>(&bytes)
        .map_err(|err| format!("invalid JSON returned by `{url}`: {err}"))
}

/// Perform `POST <base_url>/api/agent/act` with a JSON action payload.
pub async fn ctl_post_action(
    client: &reqwest::Client,
    base_url: &str,
    payload: &Value,
) -> Result<Value, String> {
    let normalized = validate_gateway_url(base_url)?;
    let url = format!("{normalized}/api/agent/act");
    let resp = client
        .post(&url)
        .json(payload)
        .send()
        .await
        .map_err(|err| {
            format!("cannot reach Switchboard Gateway at `{normalized}` ({err}); is `switchboard` running?")
        })?;
    let status = resp.status();
    let bytes = resp
        .bytes()
        .await
        .map_err(|err| format!("failed reading response from `{url}`: {err}"))?;

    if !status.is_success() {
        return Err(extract_http_error(status, &bytes));
    }

    let val: Value = serde_json::from_slice(&bytes)
        .map_err(|err| format!("invalid JSON returned by `{url}`: {err}"))?;
    if val.get("ok") == Some(&Value::Bool(false)) {
        let msg = val
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("gateway action failed");
        return Err(msg.to_string());
    }
    Ok(val)
}

/// Execute a CLI control command and print pure JSON (when `json_mode`, `Schema`,
/// or `Act`) or clean human-readable output.
///
/// Returns `true` on success or `false` after emitting the formatted error.
pub async fn run_ctl_command(url: &str, json_mode: bool, cmd: CtlCommand) -> bool {
    let force_json = json_mode || matches!(cmd, CtlCommand::Schema | CtlCommand::Act { .. });
    let client = build_ctl_http_client();

    let result: Result<(Value, &'static str), String> = match &cmd {
        CtlCommand::Schema => ctl_get_json(&client, url, "/api/agent")
            .await
            .map(|v| (v, "schema")),
        CtlCommand::Act { raw_json } => {
            let parsed: Result<Value, String> = serde_json::from_str::<Value>(raw_json)
                .map_err(|err| format!("invalid JSON argument to `act`: {err}"))
                .and_then(|v| {
                    if v.is_object() {
                        Ok(v)
                    } else {
                        Err("`act` argument must be a JSON object with an \"action\" field"
                            .to_string())
                    }
                });
            match parsed {
                Ok(payload) => ctl_post_action(&client, url, &payload)
                    .await
                    .map(|v| (v, "act")),
                Err(err) => Err(err),
            }
        }
        other => {
            let payload = build_action_payload(other);
            ctl_post_action(&client, url, &payload)
                .await
                .map(|v| (v, command_label(other)))
        }
    };

    match result {
        Ok((value, label)) => {
            if force_json {
                match serde_json::to_string_pretty(&value) {
                    Ok(text) => println!("{text}"),
                    Err(_) => println!("{value}"),
                }
            } else {
                print_human_output(label, &value);
            }
            true
        }
        Err(err) => {
            if force_json {
                let err_json = json!({
                    "ok": false,
                    "error": err,
                });
                println!("{err_json}");
            } else {
                eprintln!("error: {err}");
            }
            false
        }
    }
}

/// Build the exact `POST /api/agent/act` JSON payload for a [`CtlCommand`].
#[must_use]
pub fn build_action_payload(cmd: &CtlCommand) -> Value {
    match cmd {
        CtlCommand::Status => json!({ "action": "status" }),
        CtlCommand::Schema => json!({ "action": "status" }),
        CtlCommand::Models { node_id } => json!({
            "action": "list_models",
            "node_id": node_id,
        }),
        CtlCommand::Preflight {
            model,
            gpu,
            gpus,
            ctx,
            engram,
            engram_mode,
            node_id,
        } => {
            let mut m = Map::new();
            m.insert("action".into(), json!("preflight"));
            m.insert("model".into(), json!(model));
            m.insert("gpu".into(), json!(gpu));
            if let Some(ref g) = gpus {
                if !g.is_empty() {
                    m.insert("gpus".into(), json!(g));
                }
            }
            if let Some(c) = ctx {
                m.insert("max_seq_len".into(), json!(c));
            }
            m.insert("node_id".into(), json!(node_id));
            if let Some(ref e) = engram {
                m.insert("engram".into(), json!(e));
            }
            if let Some(ref em) = engram_mode {
                m.insert("engram_mode".into(), json!(em));
            }
            Value::Object(m)
        }
        CtlCommand::Load {
            model,
            provider,
            model_name,
            role,
            gpu,
            gpus,
            ctx,
            thinking,
            mtp,
            engram,
            engram_mode,
            allow_multi_model,
            node_id,
        } => {
            let mut m = Map::new();
            m.insert("action".into(), json!("load"));
            m.insert("model".into(), json!(model));
            m.insert("provider".into(), json!(provider));
            m.insert("gpu".into(), json!(gpu));
            if let Some(ref g) = gpus {
                if !g.is_empty() {
                    m.insert("gpus".into(), json!(g));
                }
            }
            if let Some(c) = ctx {
                m.insert("max_seq_len".into(), json!(c));
            }
            m.insert("allow_multi_model".into(), json!(allow_multi_model));
            m.insert("node_id".into(), json!(node_id));
            if let Some(ref n) = model_name {
                m.insert("model_name".into(), json!(n));
            }
            if let Some(ref r) = role {
                m.insert("role".into(), json!(r));
            }
            if let Some(th) = thinking {
                m.insert("thinking".into(), json!(th));
            }
            if let Some(v) = mtp {
                m.insert("mtp".into(), json!(v));
            }
            if let Some(ref e) = engram {
                m.insert("engram".into(), json!(e));
            }
            if let Some(ref em) = engram_mode {
                m.insert("engram_mode".into(), json!(em));
            }
            Value::Object(m)
        }
        CtlCommand::Unload { target } => json!({
            "action": "unload",
            "target": target,
        }),
        CtlCommand::Park { target } => json!({
            "action": "park",
            "target": target,
        }),
        CtlCommand::Wake { target } => json!({
            "action": "wake",
            "target": target,
        }),
        CtlCommand::Set {
            model_or_role,
            enforce,
            temperature,
            top_p,
            max_tokens,
            system_prompt,
            thinking,
            num_ctx,
            engram,
            engram_mode,
            mtp,
            reset,
        } => {
            let mut m = Map::new();
            m.insert("action".into(), json!("set_model_settings"));
            if let Some(ref sel) = model_or_role {
                m.insert("model_name".into(), json!(sel));
            }
            if let Some(v) = enforce {
                m.insert("enforce".into(), json!(v));
            }
            if let Some(v) = temperature {
                m.insert("temperature".into(), json!(v));
            }
            if let Some(v) = top_p {
                m.insert("top_p".into(), json!(v));
            }
            if let Some(v) = max_tokens {
                m.insert("max_tokens".into(), json!(v));
            }
            if let Some(ref v) = system_prompt {
                m.insert("system_prompt".into(), json!(v));
            }
            if let Some(v) = thinking {
                m.insert("thinking_enabled".into(), json!(v));
            }
            if let Some(v) = num_ctx {
                m.insert("num_ctx".into(), json!(v));
            }
            if let Some(ref v) = engram {
                m.insert("engram".into(), json!(v));
            }
            if let Some(ref v) = engram_mode {
                m.insert("engram_mode".into(), json!(v));
            }
            if let Some(v) = mtp {
                m.insert("mtp".into(), json!(v));
            }
            if *reset {
                m.insert("reset".into(), json!(true));
            }
            Value::Object(m)
        }
        CtlCommand::Mode {
            ui_mode,
            auto_follow,
            checkpoint,
            smart_routing,
            cascade,
            cascade_threshold,
            cascade_max_ms,
            cascade_fast_role,
            cascade_escalate_role,
            cascade_url,
            cascade_two_stop,
            cascade_stop1_pct,
            cascade_stop2_pct,
        } => {
            let mut m = Map::new();
            m.insert("action".into(), json!("set_mode"));
            if let Some(ref v) = ui_mode {
                m.insert("ui_mode".into(), json!(v));
            }
            if let Some(v) = auto_follow {
                m.insert("enforce_active_model".into(), json!(v));
            }
            if let Some(v) = checkpoint {
                m.insert("checkpoint_context_enabled".into(), json!(v));
            }
            if let Some(v) = smart_routing {
                m.insert("smart_routing".into(), json!(v));
            }
            if let Some(v) = cascade {
                m.insert("cascade".into(), json!(v));
            }
            if let Some(v) = cascade_threshold {
                m.insert("cascade_threshold".into(), json!(v));
            }
            if let Some(v) = cascade_max_ms {
                m.insert("cascade_max_ms".into(), json!(v));
            }
            if let Some(ref v) = cascade_fast_role {
                m.insert("cascade_fast_role".into(), json!(v));
            }
            if let Some(ref v) = cascade_escalate_role {
                m.insert("cascade_escalate_role".into(), json!(v));
            }
            if let Some(ref v) = cascade_url {
                m.insert("cascade_url".into(), json!(v));
            }
            if let Some(v) = cascade_two_stop {
                m.insert("cascade_two_stop".into(), json!(v));
            }
            if let Some(v) = cascade_stop1_pct {
                m.insert("cascade_stop1_pct".into(), json!(v));
            }
            if let Some(v) = cascade_stop2_pct {
                m.insert("cascade_stop2_pct".into(), json!(v));
            }
            Value::Object(m)
        }
        CtlCommand::Role { role, target } => json!({
            "action": "bind_role",
            "role": role,
            "target": target,
        }),
        CtlCommand::ProfileList => json!({ "action": "list_profiles" }),
        CtlCommand::ProfileSave {
            name,
            description,
            free_gpu,
        } => {
            let mut m = Map::new();
            m.insert("action".into(), json!("save_profile"));
            m.insert("name".into(), json!(name));
            if let Some(ref desc) = description {
                m.insert("description".into(), json!(desc));
            }
            m.insert("free_gpu".into(), json!(free_gpu));
            Value::Object(m)
        }
        CtlCommand::ProfileActivate { profile } => json!({
            "action": "activate_profile",
            "profile": profile,
        }),
        CtlCommand::ProfileDelete { profile } => json!({
            "action": "delete_profile",
            "profile": profile,
        }),
        CtlCommand::Pause => json!({ "action": "pause" }),
        CtlCommand::Resume => json!({ "action": "resume" }),
        CtlCommand::Act { .. } => json!({}),
    }
}

fn command_label(cmd: &CtlCommand) -> &'static str {
    match cmd {
        CtlCommand::Status => "status",
        CtlCommand::Schema => "schema",
        CtlCommand::Models { .. } => "models",
        CtlCommand::Preflight { .. } => "preflight",
        CtlCommand::Load { .. } => "load",
        CtlCommand::Unload { .. } => "unload",
        CtlCommand::Park { .. } => "park",
        CtlCommand::Wake { .. } => "wake",
        CtlCommand::Set { .. } => "set",
        CtlCommand::Mode { .. } => "mode",
        CtlCommand::Role { .. } => "role",
        CtlCommand::ProfileList => "profile_list",
        CtlCommand::ProfileSave { .. } => "profile_save",
        CtlCommand::ProfileActivate { .. } => "profile_activate",
        CtlCommand::ProfileDelete { .. } => "profile_delete",
        CtlCommand::Pause => "pause",
        CtlCommand::Resume => "resume",
        CtlCommand::Act { .. } => "act",
    }
}

fn format_gpu_label(obj: &Value) -> String {
    if let Some(arr) = obj.get("gpu_indices").and_then(Value::as_array) {
        let parts: Vec<String> = arr
            .iter()
            .filter_map(Value::as_u64)
            .map(|n| n.to_string())
            .collect();
        if parts.len() > 1 {
            return format!("GPUs {}", parts.join(","));
        }
        if let Some(only) = parts.first() {
            return format!("GPU {only}");
        }
    }
    format!("GPU {}", obj["gpu_index"].as_u64().unwrap_or(0))
}

fn print_human_output(label: &str, val: &Value) {
    match label {
        "status" => {
            if let Some(summary) = val.get("quick_summary").and_then(Value::as_str) {
                println!("{summary}");
            } else {
                println!("{val}");
            }
        }
        "models" => {
            let node = val.get("node_id").and_then(Value::as_str).unwrap_or("local");
            let active = val
                .get("active_workers")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let parked = val
                .get("parked_workers")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let discovered = val
                .get("discovered_models")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let engrams = val
                .get("discovered_engrams")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            println!(
                "Node `{node}`: {active} active worker(s), {parked} parked, {discovered} discovered model(s), {engrams} engram(s)"
            );
            if let Some(arr) = val.get("active_workers").and_then(Value::as_array) {
                for item in arr {
                    let w = &item["worker"];
                    println!(
                        "  [active] {} ({}) on {} [{}]",
                        w["model_name"].as_str().unwrap_or("?"),
                        w["worker_id"].as_str().unwrap_or("?"),
                        format_gpu_label(w),
                        w["provider"].as_str().unwrap_or("?"),
                    );
                }
            }
            if let Some(arr) = val.get("parked_workers").and_then(Value::as_array) {
                for p in arr {
                    println!(
                        "  [parked] {} ({}) on {}",
                        p["model_name"].as_str().unwrap_or("?"),
                        p["worker_id"].as_str().unwrap_or("?"),
                        format_gpu_label(p),
                    );
                }
            }
            if let Some(arr) = val.get("discovered_models").and_then(Value::as_array) {
                for m in arr {
                    println!(
                        "  [discovered] {} ({}) -> {}",
                        m["name"].as_str().unwrap_or("?"),
                        m["provider"].as_str().unwrap_or("?"),
                        m["path"].as_str().unwrap_or("?"),
                    );
                }
            }
        }
        "preflight" => {
            let pf = &val["preflight"];
            println!(
                "Preflight [{}] {}: {} (projected free: {} MiB)",
                pf["level"].as_str().unwrap_or("?").to_uppercase(),
                format_gpu_label(pf),
                pf["message"].as_str().unwrap_or(""),
                pf["projected_free_mib"].as_i64().unwrap_or(0),
            );
        }
        "load" => {
            let w = &val["worker"];
            println!(
                "Loaded `{}` (worker_id={}, provider={}, {})",
                w["model_name"].as_str().unwrap_or("?"),
                w["worker_id"].as_str().unwrap_or("?"),
                w["provider"].as_str().unwrap_or("?"),
                format_gpu_label(w),
            );
        }
        "unload" => {
            let ids: Vec<&str> = val
                .get("unloaded_worker_ids")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            println!(
                "Unloaded {} worker(s): {}",
                ids.len(),
                if ids.is_empty() {
                    "none".to_string()
                } else {
                    ids.join(", ")
                }
            );
        }
        "park" => {
            let p = &val["parked"];
            println!(
                "Parked `{}` ({}) — released ~{} MiB VRAM",
                p["model_name"].as_str().unwrap_or("?"),
                p["worker_id"].as_str().unwrap_or("?"),
                val["released_vram_mib"].as_u64().unwrap_or(0),
            );
        }
        "wake" => {
            let w = &val["worker"];
            println!(
                "Woke `{}` (worker_id={}, {})",
                w["model_name"].as_str().unwrap_or("?"),
                w["worker_id"].as_str().unwrap_or("?"),
                format_gpu_label(w),
            );
        }
        "set" => {
            let model = val
                .get("model_name")
                .and_then(Value::as_str)
                .unwrap_or("?");
            if val.get("reset") == Some(&Value::Bool(true)) {
                println!("Reset model settings for `{model}`.");
            } else {
                println!("Updated settings for `{model}`.");
            }
            if let Some(warn) = val.get("reconfigure_warning").and_then(Value::as_str) {
                eprintln!("warning: {warn}");
            }
        }
        "mode" => {
            let p = &val["profiles_and_settings"];
            let r = &val["routing"]["config"];
            println!(
                "Mode updated: ui_mode={}, enforce_active_model={}, checkpoint={}, routing={}, cascade={} (threshold={}, max_ms={}, two_stop={}, stop1={}%, stop2={}%)",
                p["ui_mode"].as_str().unwrap_or("?"),
                p["enforce_active_model"].as_bool().unwrap_or(false),
                p["checkpoint_context_enabled"].as_bool().unwrap_or(false),
                r["global_mode"].as_str().unwrap_or("?"),
                r["enable_calibrated_cascade"].as_bool().unwrap_or(false),
                r["cascade_confidence_threshold"].as_f64().unwrap_or(0.85),
                r["cascade_max_latency_ms"].as_u64().unwrap_or(5),
                r["cascade_two_stop_enabled"].as_bool().unwrap_or(true),
                r["cascade_stop1_depth_pct"].as_u64().unwrap_or(33),
                r["cascade_stop2_depth_pct"].as_u64().unwrap_or(50),
            );
        }
        "role" => {
            println!(
                "Bound role `{}` -> worker `{}`",
                val["role"].as_str().unwrap_or("?"),
                val["worker_id"].as_str().unwrap_or("?"),
            );
        }
        "profile_list" => {
            let p = &val["profiles_and_settings"];
            let profiles = p["profiles"].as_array().map_or(0, Vec::len);
            println!(
                "Saved profiles ({profiles}) | paused={}",
                p["is_paused"].as_bool().unwrap_or(false)
            );
            if let Some(arr) = p["profiles"].as_array() {
                for item in arr {
                    println!(
                        "  - {} (id={}, slots={})",
                        item["preset"]["name"].as_str().unwrap_or("?"),
                        item["preset"]["id"].as_str().unwrap_or("?"),
                        item["preset"]["slots"]
                            .as_array()
                            .map_or(0, Vec::len),
                    );
                }
            }
        }
        "profile_save" => {
            println!(
                "Saved profile `{}`.",
                val["profile_name"].as_str().unwrap_or("?")
            );
        }
        "profile_activate" => {
            let act = &val["activation"];
            println!(
                "Activated profile `{}` (deployed={}, kept_warm={}, unloaded={})",
                act["profile_name"].as_str().unwrap_or("?"),
                act["deployed"].as_array().map_or(0, Vec::len),
                act["kept_warm"].as_array().map_or(0, Vec::len),
                act["unloaded"].as_array().map_or(0, Vec::len),
            );
        }
        "profile_delete" => {
            println!(
                "Deleted profile `{}` ({}).",
                val["deleted_profile_name"].as_str().unwrap_or("?"),
                val["deleted_profile_id"].as_str().unwrap_or("?"),
            );
        }
        "pause" => {
            let p = &val["pause"];
            println!(
                "Paused `{}` (unloaded {} worker(s), checkpoint_saved={}).",
                p["paused_profile_name"].as_str().unwrap_or("?"),
                p["unloaded_workers"].as_array().map_or(0, Vec::len),
                p["checkpoint_saved"].as_bool().unwrap_or(false),
            );
        }
        "resume" => {
            let r = &val["resume"];
            println!(
                "Resumed `{}` (deployed {} worker(s), checkpoint_restored={}).",
                r["profile_name"].as_str().unwrap_or("?"),
                r["deployed"].as_array().map_or(0, Vec::len),
                r["checkpoint_restored"].as_bool().unwrap_or(false),
            );
        }
        _ => {
            if let Ok(pretty) = serde_json::to_string_pretty(val) {
                println!("{pretty}");
            } else {
                println!("{val}");
            }
        }
    }
}

fn extract_http_error(status: reqwest::StatusCode, bytes: &[u8]) -> String {
    if let Ok(val) = serde_json::from_slice::<Value>(bytes) {
        if let Some(msg) = val
            .get("error")
            .and_then(Value::as_str)
            .or_else(|| val.pointer("/error/message").and_then(Value::as_str))
            .or_else(|| val.get("message").and_then(Value::as_str))
        {
            return format!("HTTP {}: {msg}", status.as_u16());
        }
    }
    let text = String::from_utf8_lossy(bytes).trim().to_string();
    if text.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {}: {text}", status.as_u16())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_gateway_url_accepts_clean_http_and_rejects_bad_inputs() {
        assert_eq!(
            validate_gateway_url("http://127.0.0.1:8088/").unwrap(),
            "http://127.0.0.1:8088"
        );
        assert_eq!(
            validate_gateway_url("  http://localhost:8088  ").unwrap(),
            "http://localhost:8088"
        );
        assert!(validate_gateway_url("").is_err());
        assert!(validate_gateway_url("ftp://127.0.0.1:8088").is_err());
        assert!(validate_gateway_url("http://user:pass@127.0.0.1:8088").is_err());
        assert!(validate_gateway_url("http://127.0.0.1:8088?foo=1").is_err());
        assert!(validate_gateway_url("http://127.0.0.1:8088#frag").is_err());
        assert!(validate_gateway_url("http://127.0.0.1:8088\n").is_err());
    }

    #[test]
    fn build_action_payload_maps_set_and_mode_cleanly() {
        let set_payload = build_action_payload(&CtlCommand::Set {
            model_or_role: Some("active".into()),
            enforce: Some(true),
            temperature: Some(0.25),
            top_p: None,
            max_tokens: Some(4096),
            system_prompt: None,
            thinking: Some(false),
            num_ctx: Some(32768),
            engram: Some("coding".into()),
            engram_mode: Some("ram".into()),
            mtp: Some(true),
            reset: false,
        });
        assert_eq!(set_payload["action"], "set_model_settings");
        assert_eq!(set_payload["thinking_enabled"], false);
        assert_eq!(set_payload["num_ctx"], 32768);
        assert_eq!(set_payload["engram"], "coding");

        let mode_payload = build_action_payload(&CtlCommand::Mode {
            ui_mode: Some("dev".into()),
            auto_follow: Some(true),
            checkpoint: Some(false),
            smart_routing: Some(true),
            cascade: Some(true),
            cascade_threshold: Some(0.85),
            cascade_max_ms: Some(5),
            cascade_fast_role: Some("fast".into()),
            cascade_escalate_role: Some("planner".into()),
            cascade_url: Some("http://127.0.0.1:9090/score".into()),
            cascade_two_stop: Some(true),
            cascade_stop1_pct: Some(25),
            cascade_stop2_pct: Some(55),
        });
        assert_eq!(mode_payload["action"], "set_mode");
        assert_eq!(mode_payload["ui_mode"], "dev");
        assert_eq!(mode_payload["enforce_active_model"], true);
        assert_eq!(mode_payload["checkpoint_context_enabled"], false);
        assert_eq!(mode_payload["smart_routing"], true);
        assert_eq!(mode_payload["cascade"], true);
        assert_eq!(mode_payload["cascade_threshold"], 0.85);
        assert_eq!(mode_payload["cascade_max_ms"], 5);
        assert_eq!(mode_payload["cascade_fast_role"], "fast");
        assert_eq!(mode_payload["cascade_escalate_role"], "planner");
        assert_eq!(mode_payload["cascade_url"], "http://127.0.0.1:9090/score");
        assert_eq!(mode_payload["cascade_two_stop"], true);
        assert_eq!(mode_payload["cascade_stop1_pct"], 25);
        assert_eq!(mode_payload["cascade_stop2_pct"], 55);
    }

    #[test]
    fn build_action_payload_handles_optional_gpus_and_formats_labels() {
        let single_pf = build_action_payload(&CtlCommand::Preflight {
            model: "qwen".into(),
            gpu: 0,
            gpus: None,
            ctx: Some(32768),
            engram: None,
            engram_mode: None,
            node_id: "local".into(),
        });
        assert!(single_pf.get("gpus").is_none());
        assert_eq!(single_pf["max_seq_len"], 32768);

        let auto_pf = build_action_payload(&CtlCommand::Preflight {
            model: "qwen.g8d".into(),
            gpu: 0,
            gpus: Some(vec![]),
            ctx: Some(0),
            engram: None,
            engram_mode: None,
            node_id: "local".into(),
        });
        assert!(auto_pf.get("gpus").is_none());
        assert_eq!(auto_pf["max_seq_len"], 0);

        let pooled_pf = build_action_payload(&CtlCommand::Preflight {
            model: "qwen".into(),
            gpu: 0,
            gpus: Some(vec![0, 1]),
            ctx: None,
            engram: None,
            engram_mode: None,
            node_id: "local".into(),
        });
        assert_eq!(pooled_pf["gpus"], json!([0, 1]));
        assert!(pooled_pf.get("max_seq_len").is_none());

        let pooled_load = build_action_payload(&CtlCommand::Load {
            model: "qwen".into(),
            provider: "auto".into(),
            model_name: None,
            role: Some("default".into()),
            gpu: 0,
            gpus: Some(vec![0, 1]),
            ctx: Some(0),
            thinking: None,
            mtp: None,
            engram: None,
            engram_mode: None,
            allow_multi_model: true,
            node_id: "local".into(),
        });
        assert_eq!(pooled_load["gpus"], json!([0, 1]));
        assert_eq!(pooled_load["max_seq_len"], 0);

        assert_eq!(format_gpu_label(&json!({"gpu_index": 0})), "GPU 0");
        assert_eq!(
            format_gpu_label(&json!({"gpu_index": 0, "gpu_indices": [0, 1]})),
            "GPUs 0,1"
        );
    }
}
