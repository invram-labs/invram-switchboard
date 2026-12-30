//! InVRAM Switchboard CLI entrypoint (`switchboard` / `invram-switchboard`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use switchboard_agent::{run_agent_with_shutdown, AgentServerConfig};
use switchboard_core::constants::{
    AGENT_DEFAULT_HOST, AGENT_DEFAULT_PORT, DEFAULT_GRACE_QUEUE_TIMEOUT_SECS, GATEWAY_DEFAULT_HOST,
    GATEWAY_DEFAULT_PORT, SWITCHBOARD_VERSION,
};
use switchboard_core::invram_flags::parse_max_seq_len_str;
use switchboard_core::routing::ConfidenceThreshold;
use switchboard_gateway::cli_ctl::{run_ctl_command, CtlCommand};
use switchboard_gateway::desktop_app::{
    self, BackgroundAgentOptions, BackgroundDaemonOptions,
};
use switchboard_gateway::mcp_stdio::run_mcp_stdio;
use switchboard_gateway::{run_gateway_with_shutdown, GatewayServerConfig};
use tokio::sync::Notify;
use tracing_subscriber::EnvFilter;

/// Embedded 100% offline single-file HTML control panel served at `GET /ui`.
pub const EMBEDDED_UI_HTML: &str = include_str!("../ui/index.html");

const DEFAULT_SWITCHBOARD_URL: &str = "http://127.0.0.1:8088";

const VERSION_BANNER: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (InVRAM Switchboard - Pure Native Rust, Zero Python)"
);

#[derive(Debug, Parser)]
#[command(
    name = "switchboard",
    version = VERSION_BANNER,
    about = "InVRAM Switchboard - Pure Native Rust Local & Multi-Node AI Router"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch Switchboard in the background and open its standalone chromeless Desktop App window (default on desktop GUI sessions).
    App(AppArgs),
    /// Start Switchboard Gateway (:8088) and Node Agent (:8089) in the background without opening a browser window.
    Start(UpArgs),
    /// Gracefully stop the background Switchboard server and release local GPU workers.
    Stop(UrlOnlyArgs),
    /// Install or refresh the 3-OS Dock / Panel / Start Menu Desktop App launcher and icons.
    #[command(name = "install-app")]
    InstallApp(InstallAppArgs),
    /// Remove the installed 3-OS Desktop App launcher, icons, and installed binary copy.
    #[command(name = "uninstall-app")]
    UninstallApp(InstallAppArgs),
    /// Print recent lines from the background Switchboard daemon log file.
    Logs(LogsArgs),
    /// Start the local Node Agent (:8089) and Gateway (:8088) together in the foreground.
    Up(UpArgs),
    /// Start only the Switchboard Gateway (:8088).
    Gateway(GatewayArgs),
    /// Start only the Switchboard Node Agent (:8089).
    Agent(AgentArgs),
    /// Print build and runtime version metadata.
    Version,

    // --- Machine-Readable CLI Control & Native MCP Subcommands (ORD-020) ---
    /// Inspect live Switchboard fleet GPUs, workers, routing, and mode.
    Status(CtlCommonArgs),
    /// Print the self-describing machine-readable manifest (`GET /api/agent`).
    Schema(UrlOnlyArgs),
    /// List active workers, parked workers, discovered models, and Engrams.
    Models(ModelsArgs),
    /// Run a stacked GPU VRAM headroom preflight check before loading a model.
    Preflight(PreflightArgs),
    /// Load or attach a model worker with automatic provider detection.
    Load(LoadArgs),
    /// Unload a worker (`all`, worker_id, model_name, or role alias).
    Unload(TargetArgs),
    /// Park a native `.g8d` worker to free 100% GPU VRAM (auto-wakes on request).
    Park(TargetArgs),
    /// Wake a zero-VRAM parked `.g8d` worker back onto the GPU.
    Wake(TargetArgs),
    /// Update enforced per-model generation settings and live `.g8d` knobs.
    Set(SetArgs),
    /// Toggle global Switchboard modes (UI mode, auto-follow, checkpointing, smart routing).
    Mode(ModeArgs),
    /// Atomically bind a logical routing role (`default`, `coder`, `planner`, etc.) to a worker.
    Role(RoleArgs),
    /// List, save, activate, or delete named Switchboard workstation profiles.
    Profile(ProfileArgs),
    /// Pause Switchboard and unload all models to free 100% GPU VRAM.
    Pause(CtlCommonArgs),
    /// Resume the paused Switchboard session and pre-warm checkpointed KV prefixes.
    Resume(CtlCommonArgs),
    /// Execute a raw JSON action object against `POST /api/agent/act` (pure JSON output).
    Act(ActArgs),
    /// Run the built-in pure-Rust `stdio` MCP server (`switchboard mcp`).
    Mcp(UrlOnlyArgs),
}

#[derive(Debug, Args)]
struct UrlOnlyArgs {
    /// Switchboard Gateway base URL.
    #[arg(long, env = "SWITCHBOARD_URL", default_value = DEFAULT_SWITCHBOARD_URL)]
    url: String,
}

#[derive(Debug, Args)]
struct CtlCommonArgs {
    /// Switchboard Gateway base URL.
    #[arg(long, env = "SWITCHBOARD_URL", default_value = DEFAULT_SWITCHBOARD_URL)]
    url: String,

    /// Emit pure machine-readable JSON to stdout (zero log noise).
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    /// Target compute node ID.
    #[arg(long, default_value = "local")]
    node: String,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct PreflightArgs {
    /// Model name/ID, allow-listed file path, Ollama tag, or HTTP endpoint URL.
    model: String,

    /// GPU ordinal index.
    #[arg(long, default_value_t = 0)]
    gpu: u32,

    /// Pool across multiple GPUs on the same single workstation (e.g. `--gpus 0,1`).
    #[arg(long, value_delimiter = ',')]
    gpus: Option<Vec<u32>>,

    /// Target context window length (`auto`, `0`, or `4096..=1048576`).
    #[arg(long, value_parser = parse_ctx_arg)]
    ctx: Option<u32>,

    /// Optional Engram selection (`none`, `coding`, `prose`, or allow-listed `.bin` path).
    #[arg(long)]
    engram: Option<String>,

    /// Engram storage mode (`ram` or `nvme`).
    #[arg(long = "engram-mode")]
    engram_mode: Option<String>,

    /// Target compute node ID.
    #[arg(long, default_value = "local")]
    node: String,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct LoadArgs {
    /// Model name/ID, allow-listed file path, Ollama tag, or HTTP endpoint URL.
    model: String,

    /// Provider backend (`auto`, `invram_native`, `ollama`, `llama_cpp`, `vllm`, `mlx`).
    #[arg(long, default_value = "auto")]
    provider: String,

    /// Optional display/API model name override.
    #[arg(long)]
    name: Option<String>,

    /// Optional logical role alias to bind (`default`, `smart`, `coder`, `planner`, `fast`, `vision`, `embed`, `ocr`, `tts`, `stt`).
    #[arg(long)]
    role: Option<String>,

    /// GPU ordinal index.
    #[arg(long, default_value_t = 0)]
    gpu: u32,

    /// Pool across multiple GPUs on the same single workstation (e.g. `--gpus 0,1`).
    #[arg(long, value_delimiter = ',')]
    gpus: Option<Vec<u32>>,

    /// Context window length (`auto`, `0`, or `4096..=1048576`).
    #[arg(long, value_parser = parse_ctx_arg)]
    ctx: Option<u32>,

    /// Enable or disable thinking/reasoning (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    thinking: Option<bool>,

    /// Enable or disable speculative MTP on native `.g8d` workers (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    mtp: Option<bool>,

    /// Optional Engram selection (`none`, `coding`, `prose`, or allow-listed `.bin` path).
    #[arg(long)]
    engram: Option<String>,

    /// Engram storage mode (`ram` or `nvme`).
    #[arg(long = "engram-mode")]
    engram_mode: Option<String>,

    /// Disallow stacking alongside existing models on the same GPU.
    #[arg(long = "no-multi-model")]
    no_multi_model: bool,

    /// Target compute node ID.
    #[arg(long, default_value = "local")]
    node: String,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct TargetArgs {
    /// Target worker_id, model_name, role alias, or `all` (for unload).
    target: String,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct SetArgs {
    /// Optional model name, role alias, worker_id, or `active` (defaults to active model).
    model_or_role: Option<String>,

    /// Enable or disable per-model enforcement (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    enforce: Option<bool>,

    /// Enforced sampling temperature (`0.0..=2.0`).
    #[arg(long)]
    temp: Option<f32>,

    /// Enforced nucleus sampling top_p (`0.01..=1.0`).
    #[arg(long = "top-p")]
    top_p: Option<f32>,

    /// Enforced max output tokens (`16..=131072`).
    #[arg(long = "max-tokens")]
    max_tokens: Option<u32>,

    /// Enforced system prompt text.
    #[arg(long)]
    system: Option<String>,

    /// Enable or disable thinking/reasoning (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    thinking: Option<bool>,

    /// Enforced context window size (`auto`, `0`, or `4096..=1048576`).
    #[arg(long, value_parser = parse_ctx_arg)]
    ctx: Option<u32>,

    /// Optional Engram cartridge for live native `.g8d` reconfigure (`none`, `coding`, `prose`, or `.bin` path).
    #[arg(long)]
    engram: Option<String>,

    /// Engram storage tier (`ram` or `nvme`).
    #[arg(long = "engram-mode")]
    engram_mode: Option<String>,

    /// Toggle speculative MTP on live native `.g8d` workers (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    mtp: Option<bool>,

    /// Reset/clear all saved per-model overrides.
    #[arg(long)]
    reset: bool,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct ModeArgs {
    /// Dashboard UI mode (`friendly` | `dev`).
    #[arg(long)]
    ui: Option<String>,

    /// Enable or disable active-model auto-follow (`on` | `off`).
    #[arg(long = "auto-follow", value_parser = parse_on_off)]
    auto_follow: Option<bool>,

    /// Enable or disable sticky context checkpointing (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    checkpoint: Option<bool>,

    /// Enable or disable Smart Auto-Routing (`on` | `off`).
    #[arg(long = "smart-routing", value_parser = parse_on_off)]
    smart_routing: Option<bool>,

    /// Enable or disable Calibrated Cascade Routing (`on` | `off`).
    #[arg(long, value_parser = parse_on_off)]
    cascade: Option<bool>,

    /// Calibrated cascade confidence threshold (`0.05..=0.99` or `5%..=99%`, default `0.85`).
    #[arg(long = "cascade-threshold", value_parser = parse_cascade_threshold_arg)]
    cascade_threshold: Option<f64>,

    /// Maximum external cascade classifier timeout in milliseconds (`1..=250`, default `5`).
    #[arg(long = "cascade-max-ms", value_parser = clap::value_parser!(u32).range(1..=250))]
    cascade_max_ms: Option<u32>,

    /// Fast-tier slot alias for Calibrated Cascade (`fast`, `default`, etc., or `auto`/`none` to clear).
    #[arg(long = "cascade-fast-role")]
    cascade_fast_role: Option<String>,

    /// Heavy escalation slot alias for Calibrated Cascade (`planner`, `coder`, etc., or `auto`/`none` to clear).
    #[arg(long = "cascade-escalate-role")]
    cascade_escalate_role: Option<String>,

    /// Optional external http(s):// classifier endpoint URL (or `none` to clear).
    #[arg(long = "cascade-url")]
    cascade_url: Option<String>,

    /// Enable or disable Two-Stop Single-Pass Calibrated Cascade (`on` | `off`, default `on`).
    #[arg(long = "cascade-two-stop", value_parser = parse_on_off)]
    cascade_two_stop: Option<bool>,

    /// Stop 1 ("Early Peek") tap depth percentage (`15..=33`, default `33`).
    #[arg(long = "cascade-stop1-pct", value_parser = clap::value_parser!(u8).range(15..=33))]
    cascade_stop1_pct: Option<u8>,

    /// Stop 2 ("Murky Deep Check") tap depth percentage (`34..=67`, default `50`).
    #[arg(long = "cascade-stop2-pct", value_parser = clap::value_parser!(u8).range(34..=67))]
    cascade_stop2_pct: Option<u8>,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct RoleArgs {
    /// Logical routing slot alias (`default`, `smart`, `coder`, `planner`, `fast`, `vision`, `embed`, `ocr`, `tts`, `stt`).
    role: String,

    /// Target live worker_id or model_name.
    target: String,

    #[command(flatten)]
    common: CtlCommonArgs,
}

#[derive(Debug, Args)]
struct ProfileArgs {
    /// Switchboard Gateway base URL.
    #[arg(
        long,
        env = "SWITCHBOARD_URL",
        default_value = DEFAULT_SWITCHBOARD_URL,
        global = true
    )]
    url: String,

    /// Emit pure machine-readable JSON to stdout (zero log noise).
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    action: ProfileSubcommand,
}

#[derive(Debug, Subcommand)]
enum ProfileSubcommand {
    /// List saved workstation profiles.
    List,
    /// Save the current live stack (or an empty Free All GPUs profile).
    Save {
        /// Profile name.
        name: String,
        /// Optional profile description.
        #[arg(long)]
        desc: Option<String>,
        /// Save as a 0-worker "Free All GPUs" profile.
        #[arg(long = "free-gpu")]
        free_gpu: bool,
    },
    /// Hot-swap to a saved profile by name or ID.
    Activate {
        /// Profile name (case-insensitive) or ID.
        name_or_id: String,
    },
    /// Delete a saved profile by name or ID.
    Delete {
        /// Profile name (case-insensitive) or ID.
        name_or_id: String,
    },
}

#[derive(Debug, Args)]
struct ActArgs {
    /// Raw JSON action object (e.g. `{"action":"status"}`).
    json_payload: String,

    /// Switchboard Gateway base URL.
    #[arg(long, env = "SWITCHBOARD_URL", default_value = DEFAULT_SWITCHBOARD_URL)]
    url: String,
}

#[derive(Debug, Args)]
struct AppArgs {
    /// Gateway bind host.
    #[arg(long, env = "SWITCHBOARD_HOST", default_value = GATEWAY_DEFAULT_HOST)]
    host: String,

    /// Gateway bind port.
    #[arg(long, env = "SWITCHBOARD_PORT", default_value_t = GATEWAY_DEFAULT_PORT)]
    port: u16,

    /// Local Node Agent bind host.
    #[arg(long, env = "SWITCHBOARD_AGENT_HOST", default_value = AGENT_DEFAULT_HOST)]
    agent_host: String,

    /// Local Node Agent bind port.
    #[arg(long, env = "SWITCHBOARD_AGENT_PORT", default_value_t = AGENT_DEFAULT_PORT)]
    agent_port: u16,

    /// Allow-listed model directories (may be passed multiple times).
    #[arg(long = "model-dir")]
    model_dirs: Vec<PathBuf>,

    /// Allow-listed Engram directories (may be passed multiple times).
    #[arg(long = "engram-dir")]
    engram_dirs: Vec<PathBuf>,

    /// Explicit path to the `invram-run` binary.
    #[arg(long, env = "SWITCHBOARD_INVRAM_BIN")]
    invram_bin: Option<PathBuf>,

    /// Skip automatic OS Dock/Panel/Start Menu desktop app installation.
    #[arg(long = "no-install")]
    no_install: bool,
}

impl Default for AppArgs {
    fn default() -> Self {
        Self {
            host: GATEWAY_DEFAULT_HOST.to_string(),
            port: GATEWAY_DEFAULT_PORT,
            agent_host: AGENT_DEFAULT_HOST.to_string(),
            agent_port: AGENT_DEFAULT_PORT,
            model_dirs: Vec::new(),
            engram_dirs: Vec::new(),
            invram_bin: None,
            no_install: false,
        }
    }
}

#[derive(Debug, Args)]
struct InstallAppArgs {
    /// Optional isolated target root directory (for packaging or automated testing).
    #[arg(long)]
    root: Option<PathBuf>,

    /// Emit pure machine-readable JSON to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct LogsArgs {
    /// Number of trailing log lines to display.
    #[arg(long, default_value_t = 60)]
    lines: usize,
}

#[derive(Debug, Args)]
struct UpArgs {
    /// Gateway bind host.
    #[arg(long, env = "SWITCHBOARD_HOST", default_value = GATEWAY_DEFAULT_HOST)]
    host: String,

    /// Gateway bind port.
    #[arg(long, env = "SWITCHBOARD_PORT", default_value_t = GATEWAY_DEFAULT_PORT)]
    port: u16,

    /// Local Node Agent bind host.
    #[arg(long, env = "SWITCHBOARD_AGENT_HOST", default_value = AGENT_DEFAULT_HOST)]
    agent_host: String,

    /// Local Node Agent bind port.
    #[arg(long, env = "SWITCHBOARD_AGENT_PORT", default_value_t = AGENT_DEFAULT_PORT)]
    agent_port: u16,

    /// Bounded grace queue wait timeout in seconds during active-slot reloads.
    #[arg(
        long,
        env = "SWITCHBOARD_GRACE_TIMEOUT_SECS",
        default_value_t = DEFAULT_GRACE_QUEUE_TIMEOUT_SECS
    )]
    grace_timeout_secs: u64,

    /// Optional path to read or persist the Node Agent Bearer token.
    #[arg(long, env = "SWITCHBOARD_AGENT_TOKEN_FILE")]
    token_file: Option<PathBuf>,

    /// Allow-listed model directories (may be passed multiple times).
    #[arg(long = "model-dir")]
    model_dirs: Vec<PathBuf>,

    /// Allow-listed Engram directories (may be passed multiple times).
    #[arg(long = "engram-dir")]
    engram_dirs: Vec<PathBuf>,

    /// Explicit path to the `invram-run` binary.
    #[arg(long, env = "SWITCHBOARD_INVRAM_BIN")]
    invram_bin: Option<PathBuf>,

    /// Open a standalone chromeless Desktop App window once the foreground server is ready.
    #[arg(long)]
    open: bool,
}

impl Default for UpArgs {
    fn default() -> Self {
        Self {
            host: GATEWAY_DEFAULT_HOST.to_string(),
            port: GATEWAY_DEFAULT_PORT,
            agent_host: AGENT_DEFAULT_HOST.to_string(),
            agent_port: AGENT_DEFAULT_PORT,
            grace_timeout_secs: DEFAULT_GRACE_QUEUE_TIMEOUT_SECS,
            token_file: None,
            model_dirs: Vec::new(),
            engram_dirs: Vec::new(),
            invram_bin: None,
            open: false,
        }
    }
}

#[derive(Debug, Args)]
struct GatewayArgs {
    /// Gateway bind host.
    #[arg(long, env = "SWITCHBOARD_HOST", default_value = GATEWAY_DEFAULT_HOST)]
    host: String,

    /// Gateway bind port.
    #[arg(long, env = "SWITCHBOARD_PORT", default_value_t = GATEWAY_DEFAULT_PORT)]
    port: u16,

    /// Base URL of the local Switchboard Node Agent.
    #[arg(
        long,
        env = "SWITCHBOARD_LOCAL_AGENT_URL",
        default_value = "http://127.0.0.1:8089"
    )]
    local_agent_url: String,

    /// Optional Bearer token for authenticating to the local Node Agent.
    #[arg(long, env = "SWITCHBOARD_LOCAL_AGENT_TOKEN")]
    local_agent_token: Option<String>,

    /// Bounded grace queue wait timeout in seconds during active-slot reloads.
    #[arg(
        long,
        env = "SWITCHBOARD_GRACE_TIMEOUT_SECS",
        default_value_t = DEFAULT_GRACE_QUEUE_TIMEOUT_SECS
    )]
    grace_timeout_secs: u64,
}

#[derive(Debug, Args)]
struct AgentArgs {
    /// Node Agent bind host.
    #[arg(long, env = "SWITCHBOARD_AGENT_HOST", default_value = AGENT_DEFAULT_HOST)]
    host: String,

    /// Node Agent bind port.
    #[arg(long, env = "SWITCHBOARD_AGENT_PORT", default_value_t = AGENT_DEFAULT_PORT)]
    port: u16,

    /// Optional explicit Bearer token (auto-generated when binding non-loopback).
    #[arg(long, env = "SWITCHBOARD_AGENT_TOKEN")]
    bearer_token: Option<String>,

    /// Optional path to read or persist the Node Agent Bearer token.
    #[arg(long, env = "SWITCHBOARD_AGENT_TOKEN_FILE")]
    token_file: Option<PathBuf>,

    /// Allow-listed model directories (may be passed multiple times).
    #[arg(long = "model-dir")]
    model_dirs: Vec<PathBuf>,

    /// Allow-listed Engram directories (may be passed multiple times).
    #[arg(long = "engram-dir")]
    engram_dirs: Vec<PathBuf>,

    /// Explicit path to the `invram-run` binary.
    #[arg(long, env = "SWITCHBOARD_INVRAM_BIN")]
    invram_bin: Option<PathBuf>,

    /// Start the Node Agent detached in the background and return the shell prompt immediately.
    #[arg(long)]
    daemon: bool,

    /// Gracefully stop a detached background Node Agent started with `--daemon`.
    #[arg(long)]
    stop: bool,
}

fn parse_on_off(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(format!("invalid boolean `{other}`; expected `on` or `off`")),
    }
}

fn parse_ctx_arg(raw: &str) -> Result<u32, String> {
    parse_max_seq_len_str(raw).map_err(|err| err.to_string())
}

fn parse_cascade_threshold_arg(raw: &str) -> Result<f64, String> {
    raw.parse::<ConfidenceThreshold>().map(|t| t.as_f64())
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,hyper=warn,reqwest=warn"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

fn display_connect_host(bind_host: &str) -> &str {
    match bind_host.trim() {
        "" | "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
        other => other,
    }
}

fn print_foreground_up_banner(host: &str, port: u16, agent_host: &str, agent_port: u16) {
    let connect = display_connect_host(host);
    eprintln!(
        "\n============================================================\n\
         InVRAM Switchboard v{SWITCHBOARD_VERSION} (Foreground Mode)\n\
         Dashboard URL:   http://{connect}:{port}/ui\n\
         API Endpoint:    http://{connect}:{port}/v1\n\
         Node Agent:      http://{agent_host}:{agent_port}\n\
         Background Mode: ./switchboard start\n\
         Remote GPU Node: ./switchboard agent --daemon --host 0.0.0.0 --port 8089\n\
         Press Ctrl+C to stop cleanly.\n\
         ============================================================\n"
    );
}

fn print_foreground_agent_banner(host: &str, port: u16) {
    eprintln!(
        "\n============================================================\n\
         InVRAM Switchboard Node Agent v{SWITCHBOARD_VERSION}\n\
         Listening on:    http://{host}:{port}\n\
         Health Check:    http://{host}:{port}/health\n\
         Press Ctrl+C to stop cleanly.\n\
         ============================================================\n"
    );
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let resolved_command = match cli.command {
        Some(cmd) => cmd,
        None => {
            if desktop_app::has_desktop_gui_session() {
                Commands::App(AppArgs::default())
            } else {
                Commands::Up(UpArgs::default())
            }
        }
    };

    match resolved_command {
        Commands::Version => {
            println!(
                "switchboard {} (InVRAM Switchboard - Pure Native Rust, Zero Python)",
                SWITCHBOARD_VERSION
            );
            ExitCode::SUCCESS
        }

        // Non-blocking standalone Desktop App launch (`ORD-025`).
        Commands::App(args) => {
            if !args.no_install {
                let _ = desktop_app::install_desktop_app(None, None);
            }
            let daemon_opts = BackgroundDaemonOptions {
                host: args.host.clone(),
                port: args.port,
                agent_host: args.agent_host,
                agent_port: args.agent_port,
                grace_timeout_secs: DEFAULT_GRACE_QUEUE_TIMEOUT_SECS,
                token_file: None,
                model_dirs: args.model_dirs,
                engram_dirs: args.engram_dirs,
                invram_bin: args.invram_bin,
            };
            let started = match desktop_app::ensure_background_daemon(&daemon_opts).await {
                Ok(res) => res,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let window_info = match desktop_app::open_standalone_app_window(&started.dashboard_url)
            {
                Ok(launcher) => launcher,
                Err(err) => {
                    eprintln!("warning: could not auto-open app window ({err}); open the URL below manually.");
                    "manual-browser".to_string()
                }
            };
            let daemon_state = if started.already_running {
                "reused running server"
            } else {
                "started background server"
            };
            println!("✓ InVRAM Switchboard v{SWITCHBOARD_VERSION} is running in the background!");
            println!("  App Window:    {window_info} ({daemon_state})");
            println!("  Dashboard URL: {}", started.dashboard_url);
            println!("  API Endpoint:  {}", started.api_url);
            println!("  Manage:        switchboard status | switchboard stop | switchboard logs");
            ExitCode::SUCCESS
        }

        Commands::Start(args) => {
            let daemon_opts = BackgroundDaemonOptions {
                host: args.host,
                port: args.port,
                agent_host: args.agent_host,
                agent_port: args.agent_port,
                grace_timeout_secs: args.grace_timeout_secs,
                token_file: args.token_file,
                model_dirs: args.model_dirs,
                engram_dirs: args.engram_dirs,
                invram_bin: args.invram_bin,
            };
            match desktop_app::ensure_background_daemon(&daemon_opts).await {
                Ok(started) => {
                    let status_label = if started.already_running {
                        "already running in the background"
                    } else {
                        "started in the background"
                    };
                    println!("✓ InVRAM Switchboard v{SWITCHBOARD_VERSION} {status_label}.");
                    if let Some(pid) = started.pid {
                        println!("  PID:           {pid}");
                    }
                    println!("  Dashboard URL: {}", started.dashboard_url);
                    println!("  API Endpoint:  {}", started.api_url);
                    println!("  Log File:      {}", started.log_path);
                    println!("  Manage:        switchboard status | switchboard stop | switchboard logs");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Stop(args) => match desktop_app::stop_background_daemon(&args.url).await {
            Ok(res) => {
                println!("{}", res.message);
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },

        Commands::InstallApp(args) => {
            match desktop_app::install_desktop_app(args.root.as_deref(), None) {
                Ok(status) => {
                    if args.json {
                        println!("{}", desktop_app::format_status_json(&status));
                    } else if status.installed {
                        println!("✓ InVRAM Switchboard Desktop App installed ({}).", status.os);
                        if let Some(bin) = status.binary_path {
                            println!("  Binary:   {bin}");
                        }
                        if let Some(launcher) = status.launcher_path {
                            println!("  Launcher: {launcher}");
                        }
                        println!("  Pin Tip:  {}", status.pin_instructions);
                    } else {
                        println!("InVRAM Switchboard Desktop App install skipped ({}).", status.os);
                        println!("  Note: {}", status.pin_instructions);
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::UninstallApp(args) => {
            match desktop_app::uninstall_desktop_app(args.root.as_deref()) {
                Ok(status) => {
                    if args.json {
                        println!("{}", desktop_app::format_status_json(&status));
                    } else {
                        println!("✓ InVRAM Switchboard Desktop App removed ({}).", status.os);
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Logs(args) => match desktop_app::read_last_log_lines(args.lines) {
            Ok(lines) => {
                if lines.is_empty() {
                    println!(
                        "No Switchboard daemon logs yet ({}).",
                        desktop_app::log_file_path().display()
                    );
                } else {
                    for line in lines {
                        println!("{line}");
                    }
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error reading logs: {err}");
                ExitCode::FAILURE
            }
        },

        // Server modes ONLY initialize tracing (`ORD-020` zero-noise guarantee for CLI/MCP).
        Commands::Up(args) => {
            print_foreground_up_banner(&args.host, args.port, &args.agent_host, args.agent_port);
            init_tracing();
            let connect_host = display_connect_host(&args.host).to_string();
            let port = args.port;
            let open_window = args.open;
            let local_agent_url = format!("http://{}:{}", args.agent_host, args.agent_port);
            let agent_cfg = AgentServerConfig {
                host: args.agent_host,
                port: args.agent_port,
                bearer_token: None,
                token_file: args.token_file,
                model_dirs: args.model_dirs,
                engram_dirs: args.engram_dirs,
                invram_bin: args.invram_bin,
            };
            let gateway_cfg = GatewayServerConfig {
                host: args.host,
                port: args.port,
                local_agent_url,
                local_agent_token: None,
                grace_queue_timeout_secs: args.grace_timeout_secs,
                ui_html: EMBEDDED_UI_HTML,
            };

            let shutdown_notify = Arc::new(Notify::new());
            let ctrl_c_notify = Arc::clone(&shutdown_notify);
            let ctrl_c_handle = tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    ctrl_c_notify.notify_waiters();
                }
            });

            let open_handle = if open_window {
                Some(tokio::spawn(async move {
                    let base_url = format!("http://{connect_host}:{port}");
                    let ui_url = format!("{base_url}/ui");
                    for _ in 0..100 {
                        if desktop_app::is_gateway_healthy(&base_url, Duration::from_millis(200))
                            .await
                        {
                            let _ = desktop_app::open_standalone_app_window(&ui_url);
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }))
            } else {
                None
            };

            let agent_shutdown = Arc::clone(&shutdown_notify);
            let run_result = tokio::try_join!(
                run_agent_with_shutdown(agent_cfg, async move {
                    agent_shutdown.notified().await;
                }),
                run_gateway_with_shutdown(gateway_cfg, Arc::clone(&shutdown_notify)),
            );

            ctrl_c_handle.abort();
            if let Some(h) = open_handle {
                h.abort();
            }

            match run_result {
                Ok(_) => ExitCode::SUCCESS,
                Err(err) => {
                    tracing::error!(error = %err, "switchboard exited with error");
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Gateway(args) => {
            init_tracing();
            let gateway_cfg = GatewayServerConfig {
                host: args.host,
                port: args.port,
                local_agent_url: args.local_agent_url,
                local_agent_token: args.local_agent_token,
                grace_queue_timeout_secs: args.grace_timeout_secs,
                ui_html: EMBEDDED_UI_HTML,
            };
            let shutdown_notify = Arc::new(Notify::new());
            let ctrl_c_notify = Arc::clone(&shutdown_notify);
            let ctrl_c_handle = tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    ctrl_c_notify.notify_waiters();
                }
            });
            let res = run_gateway_with_shutdown(gateway_cfg, shutdown_notify).await;
            ctrl_c_handle.abort();
            match res {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    tracing::error!(error = %err, "switchboard gateway exited with error");
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Agent(args) => {
            if args.stop {
                return match desktop_app::stop_background_agent().await {
                    Ok(res) => {
                        println!("{}", res.message);
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        ExitCode::FAILURE
                    }
                };
            }

            if args.daemon {
                let agent_opts = BackgroundAgentOptions {
                    host: args.host,
                    port: args.port,
                    bearer_token: args.bearer_token,
                    token_file: args.token_file,
                    model_dirs: args.model_dirs,
                    engram_dirs: args.engram_dirs,
                    invram_bin: args.invram_bin,
                };
                return match desktop_app::ensure_background_agent(&agent_opts).await {
                    Ok(started) => {
                        let status_label = if started.already_running {
                            "already running in the background"
                        } else {
                            "started in the background"
                        };
                        println!(
                            "✓ InVRAM Switchboard Node Agent v{SWITCHBOARD_VERSION} {status_label}."
                        );
                        if let Some(pid) = started.pid {
                            println!("  PID:           {pid}");
                        }
                        println!("  Listening on:  {}", started.listen_url);
                        println!("  Health Check:  {}", started.health_url);
                        println!("  Log File:      {}", started.log_path);
                        println!("  Stop:          switchboard agent --stop");
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        ExitCode::FAILURE
                    }
                };
            }

            print_foreground_agent_banner(&args.host, args.port);
            init_tracing();
            let agent_cfg = AgentServerConfig {
                host: args.host,
                port: args.port,
                bearer_token: args.bearer_token,
                token_file: args.token_file,
                model_dirs: args.model_dirs,
                engram_dirs: args.engram_dirs,
                invram_bin: args.invram_bin,
            };
            let shutdown_notify = Arc::new(Notify::new());
            let ctrl_c_notify = Arc::clone(&shutdown_notify);
            let ctrl_c_handle = tokio::spawn(async move {
                #[cfg(unix)]
                {
                    let mut sigterm =
                        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                            .ok();
                    tokio::select! {
                        res = tokio::signal::ctrl_c() => {
                            if res.is_ok() {
                                ctrl_c_notify.notify_waiters();
                            }
                        }
                        _ = async {
                            if let Some(ref mut s) = sigterm {
                                let _ = s.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {
                            ctrl_c_notify.notify_waiters();
                        }
                    }
                }
                #[cfg(not(unix))]
                {
                    if tokio::signal::ctrl_c().await.is_ok() {
                        ctrl_c_notify.notify_waiters();
                    }
                }
            });
            let agent_shutdown = Arc::clone(&shutdown_notify);
            let res = run_agent_with_shutdown(agent_cfg, async move {
                agent_shutdown.notified().await;
            })
            .await;
            ctrl_c_handle.abort();
            if desktop_app::read_agent_pid_file() == Some(std::process::id()) {
                desktop_app::remove_agent_pid_file();
            }
            match res {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    tracing::error!(error = %err, "switchboard agent exited with error");
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }

        // Native pure-Rust stdio MCP server (ZERO tracing on stdout!)
        Commands::Mcp(args) => match run_mcp_stdio(args.url).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },

        // Machine-readable CLI control subcommands (ZERO tracing on stdout!)
        Commands::Status(common) => ctl_exit(run_ctl_command(&common.url, common.json, CtlCommand::Status).await),
        Commands::Schema(args) => ctl_exit(run_ctl_command(&args.url, true, CtlCommand::Schema).await),
        Commands::Models(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Models { node_id: args.node },
            )
            .await,
        ),
        Commands::Preflight(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Preflight {
                    model: args.model,
                    gpu: args.gpu,
                    gpus: args.gpus,
                    ctx: args.ctx,
                    engram: args.engram,
                    engram_mode: args.engram_mode,
                    node_id: args.node,
                },
            )
            .await,
        ),
        Commands::Load(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Load {
                    model: args.model,
                    provider: args.provider,
                    model_name: args.name,
                    role: args.role,
                    gpu: args.gpu,
                    gpus: args.gpus,
                    ctx: args.ctx,
                    thinking: args.thinking,
                    mtp: args.mtp,
                    engram: args.engram,
                    engram_mode: args.engram_mode,
                    allow_multi_model: !args.no_multi_model,
                    node_id: args.node,
                },
            )
            .await,
        ),
        Commands::Unload(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Unload { target: args.target },
            )
            .await,
        ),
        Commands::Park(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Park { target: args.target },
            )
            .await,
        ),
        Commands::Wake(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Wake { target: args.target },
            )
            .await,
        ),
        Commands::Set(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Set {
                    model_or_role: args.model_or_role,
                    enforce: args.enforce,
                    temperature: args.temp,
                    top_p: args.top_p,
                    max_tokens: args.max_tokens,
                    system_prompt: args.system,
                    thinking: args.thinking,
                    num_ctx: args.ctx,
                    engram: args.engram,
                    engram_mode: args.engram_mode,
                    mtp: args.mtp,
                    reset: args.reset,
                },
            )
            .await,
        ),
        Commands::Mode(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Mode {
                    ui_mode: args.ui,
                    auto_follow: args.auto_follow,
                    checkpoint: args.checkpoint,
                    smart_routing: args.smart_routing,
                    cascade: args.cascade,
                    cascade_threshold: args.cascade_threshold,
                    cascade_max_ms: args.cascade_max_ms,
                    cascade_fast_role: args.cascade_fast_role,
                    cascade_escalate_role: args.cascade_escalate_role,
                    cascade_url: args.cascade_url,
                    cascade_two_stop: args.cascade_two_stop,
                    cascade_stop1_pct: args.cascade_stop1_pct,
                    cascade_stop2_pct: args.cascade_stop2_pct,
                },
            )
            .await,
        ),
        Commands::Role(args) => ctl_exit(
            run_ctl_command(
                &args.common.url,
                args.common.json,
                CtlCommand::Role {
                    role: args.role,
                    target: args.target,
                },
            )
            .await,
        ),
        Commands::Profile(args) => {
            let cmd = match args.action {
                ProfileSubcommand::List => CtlCommand::ProfileList,
                ProfileSubcommand::Save {
                    name,
                    desc,
                    free_gpu,
                } => CtlCommand::ProfileSave {
                    name,
                    description: desc,
                    free_gpu,
                },
                ProfileSubcommand::Activate { name_or_id } => {
                    CtlCommand::ProfileActivate { profile: name_or_id }
                }
                ProfileSubcommand::Delete { name_or_id } => {
                    CtlCommand::ProfileDelete { profile: name_or_id }
                }
            };
            ctl_exit(run_ctl_command(&args.url, args.json, cmd).await)
        }
        Commands::Pause(common) => ctl_exit(run_ctl_command(&common.url, common.json, CtlCommand::Pause).await),
        Commands::Resume(common) => ctl_exit(run_ctl_command(&common.url, common.json, CtlCommand::Resume).await),
        Commands::Act(args) => ctl_exit(
            run_ctl_command(
                &args.url,
                true,
                CtlCommand::Act {
                    raw_json: args.json_payload,
                },
            )
            .await,
        ),
    }
}

fn ctl_exit(ok: bool) -> ExitCode {
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
