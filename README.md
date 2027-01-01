# InVRAM Switchboard

> **Bring your own engines. Run them together.**

Connect your apps once. Run InVRAM, Ollama, llama.cpp, vLLM, and LM Studio side by side through one dashboard and API. Mix and match models across GPUs and computers.

**The InVRAM engine (`invram-run`) is optional.** You only need it for native `.g8d` models, and you can keep your other engines running alongside it.

**A Harness Before Your Harness** — a single-binary, pure native Rust local & multi-node AI router, node agent, and 100% offline control panel (`about 5.3 MiB` Linux binary, `0` Python, `0` telemetry). Point Claude Code, Cursor, Aider, OpenCode, or browser chat front-ends once at `http://127.0.0.1:8088`, and hot-swap models, GPUs, transports, and engines without ever breaking a session.

`Pure Native Rust` · `Zero Python` · `100% Offline Embedded UI` · `OpenAI + Native Anthropic /v1/messages` · `Patent Pending`

---

## At a Glance

| Capability | What Switchboard Ships |
| :--- | :--- |
| **Unified `:8088` Gateway** | OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`) **+** native Anthropic Messages API (`/v1/messages` with full 6-event SSE lifecycle, `thinking`, `tool_use`, `tool_result`, images, and `/v1/messages/count_tokens`). |
| **`switchboard` Auto-Follow & Settings Enforcement** | Virtual `"switchboard"` model at index `0` of `GET /v1/models` plus sticky Active-Model Enforcement (`enforce_active_model`) automatically follow your live dashboard selection across connected apps. Universal per-model settings enforcement (`/api/models/settings`) overrides `temperature`, `top_p`, `max_tokens`, `system_prompt`, `thinking_enabled` (Ollama `think` & vLLM/llama.cpp/MLX `enable_thinking` + `chat_template_kwargs`), and Ollama `options.num_ctx` across both OpenAI and Anthropic requests. |
| **Scoped Front-End CORS + CSRF Guard** | Wildcard browser CORS strictly on `/v1/*` and `GET /health` for Open WebUI, LobeChat, SillyTavern, AnythingLLM, Msty, and Magnitude UI. Control-plane `/api/*` never emits wildcard CORS and enforces a strict `Origin` CSRF guard. |
| **Sticky `Friendly \| Dev Mode`** | Top-right pill toggle persisted across sessions. **Friendly Mode** (default) presents a clean single-CTA welcome, Recommended Configuration model loading drawer, and 5 everyday Task Cards (`Main Chat & Coding`, `Deep Reasoning & Planning`, `Images, Screenshots & OCR`, `Codebase Search`, `Voice`) + 1-click Smart Helper Auto-Routing. **Dev Mode** unlocks the full 10-slot alias matrix, 6 deterministic `0 ms` routing rules, queue spillover thresholds, live 50-entry Request Routing Feed, and raw worker controls. |
| **4-Transport Multi-Node Fleet & 1-Click SSH Auto-Connect** | Unifies **Local** (`:8089`), **LAN**, **Tailscale** (auto-discovery), and **Managed SSH Tunnel** (`-N -L` with safe argv separation) through an authenticated single-port `:8089` remote worker proxy — plus **1-Click SSH/Tailscale Auto-Connect** (`GET /api/peers/discover` + `POST /api/nodes/bootstrap-ssh`) that scans `~/.ssh/config` and Tailscale peers, streams a matching `switchboard` binary over SSH when needed, launches `agent --daemon` on `127.0.0.1:8089`, opens the encrypted tunnel, and deduplicates nodes automatically. |
| **Zero-CLI Model & `invram-run` Auto-Discovery** | Automatically discovers saved local `.g8d`, `.gguf`, and HuggingFace/Safetensors model folders (including safe symlinked model packs) plus native `invram-run` binaries (`/models`, `/opt`, `~/.cache/invram`, `~/.local/bin`, `$PATH`, and user folders with isolated per-root walk budgets) out of the box without `--model-dir` or `--invram-bin` flags, alongside a live **`+ Add Folder`** control (`GET`/`POST /api/nodes/:node_id/model-dirs`) persisted across restarts. |
| **Run multiple engines together** | Auto-detects running local servers (`250 ms` concurrent loopback probes) and attaches **Ollama (`:11434`)**, **vLLM (`:8000`)**, **LM Studio (`:1234`)**, **Magnitude (`:10100/inference`)**, **`llama.cpp` (GGUF)**, **Apple Silicon MLX**, **Jan (`:1337`)**, **SGLang (`:30000`)**, **LocalAI / TabbyAPI (`:5000`)**, **KoboldCpp (`:5001`)**, and **Exo (`:52415`)** — while idling at `0 MB` GPU VRAM held by Switchboard. |
| **Live Striped Fit Meter & Multi-Model Load Stack** | Live **GPU Memory Fit Meter** anchored to real `free_vram_mib` (excluding memory reserved by the NVIDIA driver across `8 GB` / `12 GB` / `24 GB` tiers) with diagonal-striped **KV Cache + Settings** and **Auto-KV Elastic Pool** bars reacting instantly (`0 ms`) to context length, MTP, thinking mode, **`1×..4×` Replicas**, and queued models — honoring single-GPU tier-matched `.g8d` elastic host-RAM spill alongside **`+ Add Model to Load Stack`** sequential batch deployment and model-size-proportional non-`.g8d` KV cache preflight. |
| **Single-Workstation Multi-GPU Pooling** | Pool 2+ GPUs on the **same single workstation** (`--gpus 0,1`, MCP `gpus: [0, 1]`, or UI `"Pool Across Multiple GPUs on This Computer"`) with per-node Multi-GPU capability detection (`GET /api/runtime/status?node_id=<node_id>`) and strict per-GPU `>= 256 MiB` + pooled stacked VRAM preflight across **`GGUF / llama.cpp`**, local **`vLLM`**, **`Ollama`**, and native engines that expose **`--devices`**. Multi-node cluster model sharding stays commercial **`Crusher Pro™`** (`https://invram.ai` / `enterprise@invram.ai`). |
| **Two-Stop Cascade Routing & Zero-JSON-Error Sanitizer** | Optional **Two-Stop Single-Pass Cascade Routing** (`Stop 1 @ 15%–33% [Layer 4–12]` early exit when `p >= 0.85` -> `Stop 2 @ 50% [Layer 14–18, <= 67% ceiling]` only on murky prompts) auto-escalating low-confidence requests from the Fast local tier to the Heavy/remote tier and waking sleeping/parked escalation slots cleanly. Ships a **Built-in Rule-Based Heuristic Scorer** (`0` extra VRAM, `<50 µs`, zero neural weights) by default plus an **Optional External HTTP Neural Classifier (`http://`)** — including **Mid-Layer `POST /v1/decision`** when the runtime supports the endpoint and the model has a compatible decision head (1-click **`Use Active Native Worker (/v1/decision)`** helper, `1..=250 ms` budget, `T_cal >= 1.0` calibration floor, explicit warning + routing-feed fallback provenance when unreachable). Non-streaming `json_object`/`json_schema` completions also pass through a non-destructive **Zero-JSON-Error sanitizer** stripping stray `<think>...</think>` blocks and outer ```` ```json ```` fences only when valid JSON results. |
| **Exclusive Native `.g8d` Controls** | Paired with `invram-run`, unlocks on-card **Multi-Model GPU Packing** (`+ Pack Replica` with least-busy + round-robin load balancing), **`0 MiB` GPU VRAM Engram cartridges** (`--engram-mode ram|nvme|auto`, including per-prompt **Auto-Engram** gating on `invram-run v0.3.6+`), **`--max-seq-len auto`** (`--ctx auto`) dynamic KV sizing alongside live **MTP** toggle & **`4K..1M` KV** context resize with Grace Queue protection, and zero-VRAM **`--park` (`Park / Wake`)** auto-wake on incoming requests. |
| **Named Hot-Swap Profiles & KV Pre-Warm** | 1-click **`Pause & Free GPUs`** (`0`-worker empty GPU state) and **`Resume`**, plus named workstation profiles (e.g. `Coding` <-> `Video Editing`). Sticky **`"Checkpoint Context to Resume later?"`** toggle captures bounded slot prefixes and fires silent concurrent GPU KV prefix pre-warm on resume — and immediately wipes all stored prefixes from memory and disk (`0`-retention) when toggled off. |
| **Engine setup on each computer** | For native `.g8d` models, choose **Install & Load**. The selected computer verifies the official package and license, installs the engine, and continues the same load. Each computer has its own **Check Engine Updates** button. |

---

## 30-Second Zero-Python Quickstart

### 1. Run Switchboard

The engine setup instructions and filenames below are for **v0.1.2**. Use the matching build on each computer. Check [Releases](https://github.com/invram-labs/invram-switchboard/releases) for published builds or build from source. For **Linux x86_64** and **experimental Windows x64**, get the archive for your computer and `SHA256SUMS.txt`. Compare the archive's SHA-256 with its entry before extracting it. If the values differ, discard the file.

#### Linux `x86_64`

```bash
sha256sum --check --ignore-missing SHA256SUMS.txt
tar -xzf invram-switchboard-v0.1.2-linux-x86_64.tar.gz
./switchboard
```

#### Build from source on Linux or macOS

Linux ARM64 (`aarch64`), Apple Silicon and Intel Mac users need a source build for v0.1.2. Install a current stable Rust toolchain and the system linker for your platform. The locked dependencies require Rust **1.89 or newer**. The Linux build was tested with **Rust 1.101.0**. Run these commands from the source checkout.

```bash
rustc --version
cargo build --release --locked --bin switchboard
./target/release/switchboard
```

#### Windows `x64` — **Experimental**
> **Experimental — cross-compiled, untested on live Windows GPU hardware.**
> Switchboard compiles natively for Windows `x64` (`switchboard.exe`, including Win32 Job Object worker supervision, dynamic `nvml.dll` telemetry, and native OpenSSH/Tailscale support), but release archives have not yet been validated on a live physical Windows GPU workstation.

```powershell
Get-FileHash invram-switchboard-v0.1.2-win64-x86_64-experimental.zip -Algorithm SHA256
Expand-Archive invram-switchboard-v0.1.2-win64-x86_64-experimental.zip -DestinationPath .\switchboard
.\switchboard\switchboard.exe
```

On a desktop GUI session (Linux, macOS, or Windows), running **`./switchboard`** starts the local Node Agent (`127.0.0.1:8089`) and Gateway (`127.0.0.1:8088`) quietly in the background, installs a Dock/Panel/Start Menu app shortcut, opens Switchboard in its own **standalone chromeless desktop app window** (`--app=http://127.0.0.1:8088/ui`) that you can pin right to your Dock, Panel, or Taskbar, and **returns your terminal immediately**. (On headless servers/SSH with no GUI display, `./switchboard` prints a startup banner and runs in the foreground.) You can also visit **`http://127.0.0.1:8088/ui`** in any browser (`GET /` redirects to `/ui`).

#### Connect one or more inference engines

Start with any of these options and add more as you go.

- **Use an existing server.** Leave Ollama, LM Studio, or another server running and select **Connect a Running Server**.
- **Load a local model.** Select **Add a Model** and choose the model and its engine.
- **Add native `.g8d` support.** Select **Install Inference Engine** on the welcome screen or pick a model and choose **Install & Load**. Review the computer, package, install location, SHA-256 and engine license. Confirm once to install. Switchboard checks the engine version and continues your load with the same model, GPU and settings. Canceling leaves your selection in place.
- **Use another computer.** Choose **Connect Another Computer**, then **Install Engine** on its card if needed. Setup runs on that computer. It needs Switchboard v0.1.2 or later, internet access to GitHub, `curl`, and an archive extractor. For an offline machine, copy the verified engine bundle there and start its agent with `--invram-bin` pointing to the executable. An existing agent from an older version needs an upgrade before it can install remotely.

##### Run Switchboard on two computers

You can open a separate dashboard on each computer, or control both from one dashboard. Each computer running native `.g8d` models needs one engine installation. A computer that only controls another machine can skip engine setup. If one dashboard installs the engine, select **Refresh** in the other to see the change. Running Switchboard on two computers does not pool their GPU memory.

##### Use Ollama for code and InVRAM for chat

1. When loading each model, open **Customize Settings...** if **Assign App Role** is hidden. Assign `coder` to the Ollama model and `default` to the InVRAM `.g8d` model.
2. In your coding assistant and chat app, set the OpenAI-compatible API base URL to `http://127.0.0.1:8088/v1`.
3. Select `coder` in your coding assistant and `default` in your chat app. Both models can serve requests at the same time if they fit in memory.

#### Check for updates

Use **Check Engine Updates** on a computer’s card to compare its installed engine against the latest compatible release. Select **Update Engine** to approve a newer version. Running models stay active. New loads use the newly paired engine. An explicit `--invram-bin` or `SWITCHBOARD_INVRAM_BIN` still takes priority when the agent restarts.

**Check for Updates** checks Switchboard and the local engine. Startup checks connected computers for existing engines without contacting GitHub. Only a setup or update request fetches release information. The engine package downloads after approval. If your platform has no compatible release, you can still use other engines.

#### Useful CLI subcommands and flags

```bash
switchboard                                                  # Desktop GUI: background daemon + chromeless pinnable App Window (returns prompt immediately)
switchboard app                                              # Explicitly launch/focus the standalone Desktop App window
switchboard start                                            # Start Switchboard daemon in the background (headless / no window)
switchboard stop                                             # Gracefully stop the background daemon & release local GPU workers
switchboard logs --lines 60                                  # Inspect recent background daemon logs
switchboard install-app                                      # Install/refresh 3-OS Dock/Panel/Start Menu shortcut & icons (uninstall via `uninstall-app`)
switchboard up --model-dir ~/models --engram-dir ~/engrams   # Foreground server mode (systemd/Docker/dev; add `--open` to open the app window)
switchboard agent --daemon --host 0.0.0.0 --port 8089        # Detached background remote GPU node agent (stop via `switchboard agent --stop`)
switchboard gateway --local-agent-url http://127.0.0.1:8089  # Gateway-only mode
switchboard version                                          # Print native Rust build metadata
```

---

### 2. Wire Your Coding Harness or Chat Front-End Once

Point your tools at the virtual **`switchboard`** auto-follow model (always listed first in `GET /v1/models`) or Switchboard's stable slot aliases (`default`, `smart`, `coder`, `planner`, `fast`, `vision`, `embed`, `ocr`, `tts`, `stt`) — then swap models, GPUs, profiles, or enforced per-model generation settings live in the dashboard without restarting your tools.

#### Claude Code (Native Anthropic `/v1/messages`)
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8088"
export ANTHROPIC_AUTH_TOKEN="local-switchboard"
claude --model coder
```

#### Cursor
1. Open **Settings -> Models -> Override OpenAI Base URL** and set:
   ```text
   http://127.0.0.1:8088/v1
   ```
2. Add custom model names such as `smart`, `coder`, or `planner` with any placeholder API key (e.g. `local-switchboard`).

#### Aider
```bash
export OPENAI_API_BASE="http://127.0.0.1:8088/v1"
export OPENAI_API_KEY="local-switchboard"
aider --model openai/coder
```

#### OpenCode
Configure an OpenAI-compatible provider pointing to `http://127.0.0.1:8088/v1` (or an Anthropic-compatible provider pointing to `http://127.0.0.1:8088`) and select `coder` or `smart`.

#### Open WebUI / LobeChat / Browser Front-Ends
Set the OpenAI-compatible API endpoint to:
```text
http://127.0.0.1:8088/v1
```
Switchboard serves scoped browser CORS headers strictly on `/v1/*` and `GET /health` so web chat apps connect out of the box while keeping `/api/*` management routes locked against cross-origin scripts.

---

## End-to-End Workflow: Local Coding -> Remote Escalation -> Hot-Swap -> Pause & Resume

Run an uninterrupted 4-step daily workflow without ever restarting Claude Code, Cursor, Aider, or Open WebUI:

1. **Local Coding on a `12 GB` RTX 3060:** Launch `./switchboard` and click **`+ Add a Model`** to load your local model (including tier-matched `12 GB` `.g8d` packs with `free_vram_mib`-anchored Fit Meter headroom and single-GPU elastic host-RAM spill around desktop background VRAM). Point your coding harness once at `http://127.0.0.1:8088` (`model = "switchboard"` or `"smart"`).
2. **Escalate Hard Prompts to a Second Machine:** Click **`Add Computer`** and use **1-Click Auto-Connect** over SSH or Tailscale to link a second workstation or server, load a larger reasoning model into `planner` (even parked at `0 MiB` until needed), and enable **Cascade Routing**. Everyday completions stay local on your `12 GB` card, while deep multi-tool, strict JSON-schema, architecture, or traceback prompts (`p < 0.85`) automatically wake and escalate to the second machine.
3. **Mid-Session Model & Engram Hot-Swap (`0` Dropped Streams):** Swap the active model, attach or switch a `0 MiB` GPU-VRAM Coding Engram cartridge, or resize KV context (`4K..1M` or `auto`) live in the dashboard while your IDE session keeps running. Active streams finish cleanly via immutable `Arc<WorkerTarget>` handles while new overlapping requests wait transparently in the bounded Grace Queue.
4. **Pause and resume your setup.** Use **Pause & Free GPUs** (`switchboard pause`) to stop managed workers. Switchboard disconnects from external servers, which keep running and managing their own memory. If a worker cannot stop, **Retry Pause** keeps the original setup. Use **Resume** (`switchboard resume`) to restore the workers and any saved chat. If a server is offline, bring it back and retry.

---

## AI Agent Control (`--json` CLI, `/api/agent`, & Native MCP)

External AI agents (Hermes, Skydive, Claude Code, Codex, Cursor, OpenClaw, or local models) can inspect live Switchboard GPUs/workers/settings and toggle every knob directly without schema guessing:

### 1. Pure-JSON CLI Control Subcommands (Zero Stdout Log Noise)
```bash
# Inspect live GPUs, active/parked workers, routing, and mode
switchboard status --json

# Print the complete self-describing manifest & action schemas
switchboard schema

# Flip active model settings (and live-reconfigure native .g8d workers, including --ctx auto)
switchboard set --thinking off --temp 0.2 --ctx auto --json

# Load, pool GPUs on one workstation, park, wake, bind roles, or switch global modes
switchboard preflight demo.g8d --gpu 0 --ctx auto --json
switchboard preflight llama3-70b.gguf --gpus 0,1 --ctx 32768 --json
switchboard load demo.g8d --role default --ctx auto --json
switchboard load llama3-70b.gguf --gpus 0,1 --role default --json
switchboard mode --ui friendly --auto-follow on --smart-routing on \
  --cascade on --cascade-threshold 0.85 --cascade-max-ms 5 \
  --cascade-two-stop on --cascade-stop1-pct 33 --cascade-stop2-pct 50 \
  --cascade-fast-role fast --cascade-escalate-role planner --json
switchboard pause --json && switchboard resume --json
```

### Two-Stop Cascade Routing: Built-in Heuristic Scorer vs. Optional External HTTP Neural Classifier

Enable progressive Fast-to-Heavy escalation via the dashboard, `POST /api/routing`, `switchboard mode --cascade on`, or MCP `switchboard_set_global_mode`. Switchboard separates its zero-weight built-in rule engine from optional external neural classifier endpoints:

- **Default — Built-in Rule-Based Heuristic Scorer (`0` extra VRAM, `<50 µs`, zero neural weights):** Runs entirely inside the Rust gateway with deterministic fixed-penalty rules over reasoning/traceback/diff keywords, tool count and JSON-schema nesting depth (`<= 16`), `json_object`/`json_schema` response modes, multi-turn conversation depth, and context saturation (`> 75%` of the fast worker's `max_seq_len`). Logged in the Request Routing Feed as **`"built-in heuristic scorer"`**.
- **Optional — External HTTP Neural Classifier & Mid-Layer `/v1/decision` (`http://` only, `1..=250 ms`):** Attach a single-pass neural decision head or classifier endpoint (`--cascade-url http://127.0.0.1:18100/v1/decision` for a compatible `invram-run` build and a model with a decision head supporting **Mid-Layer `POST /v1/decision`** via the 1-click **`Use Active Native Worker (/v1/decision)`** UI button, `--cascade-url http://127.0.0.1:9090/score`, or over Tailscale, Managed SSH Tunnel, authenticated `:8089` worker proxy `POST /agent/workers/:id/proxy/v1/decision`, or a local TLS proxy; `https://` URLs are rejected explicitly with `HTTP 400` because Switchboard ships a zero-OpenSSL runtime). Switchboard sends `"threshold"` and `"two_stop"` in one `POST` so GPU decision heads run a single forward pass with zero duplicate prefill and enforces the `T_cal >= 1.0` calibration floor (`"external classifier"` / `"external classifier, T_cal>=1.0 floor"`). If the external endpoint times out, refuses connection, returns non-2xx HTTP, or emits invalid JSON, Switchboard **fails open non-silently** — logging an explicit `WARN` with the URL and failure reason and tagging the Request Routing Feed with **`"built-in heuristic fallback (external classifier unavailable)"`** so `0` user requests ever fail.
- **Stop 1 (`15%–33%` Early Peek, Layer `4–12`, default `33%`) -> Stop 2 (`34%–67%` Murky Deep Check, Layer `14–18`, default `50%`, hard `<= 67%` ceiling):** Clean high-confidence requests (`p >= threshold`, default `0.85`) exit immediately at Stop 1 onto the Fast worker; murky prompts advance to Stop 2 (clamped `<= 67%` so late decoder layers never overwrite routing signals with next-token logits) and surface an optional Coding Engram hint (`cascade_coding_engram_recommended`).
- **Auto-Escalation & Wake-on-Demand:** Requests with `p >= threshold` stay on the Fast tier (`cascade_fast_slot` -> `fast` -> `default`); requests with `p < threshold` auto-escalate to the Heavy tier (`cascade_escalate_slot` -> `planner` -> `coder` -> highest-VRAM / remote `LAN`/`Tailscale`/`SSH` capable worker), automatically waking sleeping or zero-VRAM parked escalation slots.
- **Zero-JSON-Error Sanitizer:** On non-streaming `/v1/chat/completions` with `response_format` (`json_object` or `json_schema`), already-valid JSON passes through untouched byte-for-byte; otherwise stray leading `<think>...</think>` blocks and outer ```` ```json ... ``` ```` fences are stripped only when the extracted body parses as valid JSON.

### Single-Workstation Multi-GPU Pooled Loading

On multi-GPU workstations (2–16 GPUs installed in the **same single computer**), Switchboard can pool combined VRAM across selected GPUs via:
- **Dashboard UI:** Select **`"Pool Across Multiple GPUs on This Computer"`** in the Load Model drawer (pooled stacked VRAM preflight checks both aggregate headroom and per-GPU floor).
- **CLI / Agent Control Plane / MCP:** Pass `--gpus 0,1` on `switchboard preflight` / `switchboard load`, `"gpus": [0, 1]` (or `"0,1"`) on `POST /api/agent/act`, or `"gpus": [0, 1]` on MCP `switchboard_preflight_model` / `switchboard_load_model`.
- **Engine Support:**
  - **`GGUF / llama.cpp`:** Sets scoped `CUDA_VISIBLE_DEVICES` and splits layers across the chosen workstation GPUs.
  - **Local managed `vLLM`:** Sets scoped `CUDA_VISIBLE_DEVICES` and `--tensor-parallel-size <N>`.
  - **`Ollama`:** Passes pooled GPU assignment cleanly alongside stacked VRAM preflight.
  - **Native `.g8d`** pooling requires an engine that lists `--devices` in its help output. Switchboard checks this for each computer through `GET /api/runtime/status?node_id=<node_id>`. The public `invram-run v2.0.0` binary offers `--device` for a single GPU. Choose one GPU for that engine.
- **Single-Workstation Boundary:** Multi-GPU pooling is strictly **intra-node / single workstation** (pooling GPUs inside one `node_id`). Named Hot-Swap Profiles, `Pause & Free GPUs`, `Resume`, and `Park / Wake` preserve pooled `gpu_indices` automatically. Multi-node cluster model sharding across networked machines remains commercial **`Crusher Pro™`** — see [https://invram.ai](https://invram.ai) or contact [enterprise@invram.ai](mailto:enterprise@invram.ai).

### 2. Self-Describing HTTP Control Plane (`GET /api/agent` + `POST /api/agent/act`)
```bash
# One-call live state + JSON Schema for every supported action (alias: GET /api/schema)
curl -s http://127.0.0.1:8088/api/agent

# Single forgiving intent endpoint (protected by /api/* Origin CSRF guard; zero wildcard CORS)
curl -s -X POST http://127.0.0.1:8088/api/agent/act \
  -H "Content-Type: application/json" \
  -d '{"action":"set_model_settings","model_name":"active","thinking_enabled":false,"temperature":0.2}'
```

### 3. Built-In Zero-Dependency `stdio` MCP Server (`switchboard mcp`)
Add Switchboard directly to Hermes, Skydive, Claude Code, Cursor, or Codex MCP configuration to expose all 12 typed Switchboard control tools over `stdin`/`stdout`:

```json
{
  "mcpServers": {
    "invram-switchboard": {
      "command": "switchboard",
      "args": ["mcp", "--url", "http://127.0.0.1:8088"]
    }
  }
}
```

---

## Verified Linux Binary Purity & Architecture

### Linux binary verification

The Linux x86_64 release build uses `cargo build --release --locked` with `opt-level = "z"`, LTO and stripped symbols. Use `ldd ./switchboard` to inspect the local dependencies. The verified binary links the Linux system loader, libc, libm and libgcc_s, with no Python, OpenSSL or Node runtime dependency. Use the release's `SHA256SUMS.txt` to identify the exact archives.

### Cross-Platform Build Matrix

| Platform | Target Triple | Status |
| :--- | :--- | :--- |
| Linux `x86_64` | `x86_64-unknown-linux-gnu` | Prebuilt archive and native tests |
| Linux `aarch64` | `aarch64-unknown-linux-gnu` | Source build only |
| macOS Apple Silicon | `aarch64-apple-darwin` | Source build only |
| macOS Intel | `x86_64-apple-darwin` | Source build only |
| Windows `x64` | `x86_64-pc-windows-gnu` | **Experimental — cross-compiled, untested on live Windows GPU hardware** |

### Zero-Bloat Dependency & Offline UI Guarantees

- **Zero Python / Zero Node / Zero C-Build Scripts:** `Cargo.lock` contains `0` C/C++ build-script dependencies (`cc`, `cmake`, `ring`, `aws-lc-sys`, and `openssl-sys` are strictly forbidden and checked in CI).
- **100% Offline Embedded Dashboard:** `ui/index.html` is compiled directly into the Rust binary via `include_str!`. Zero external CDNs, zero Google Fonts, zero `<script src=...>`, zero background telemetry.
- **Strict `Content-Security-Policy`:** `GET /ui` enforces `default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; manifest-src 'self'`.

### Workspace Architecture

```text
  Claude Code / Cursor / Aider / OpenCode / Open WebUI / LobeChat
                             │
           OpenAI (/v1/*) & Native Anthropic (/v1/messages)
                             ▼
            ┌────────────────────────────────────────┐
            │    InVRAM Switchboard Gateway (:8088)  │
            │  • Smart Router (10 slots, 0 ms rules) │
            │  • Multi-Replica Least-Busy Balancer   │
            │  • Grace Queue + Named Profiles        │
            │  • Embedded Offline UI (GET /ui)       │
            └──────────────────┬─────────────────────┘
                               │ Local / LAN / Tailscale / SSH Tunnel
                               ▼
            ┌────────────────────────────────────────┐
            │   Switchboard Node Agent (:8089)       │
            │  • Bearer Auth + Allow-Listed Proxy    │
            │  • Live GPU Telemetry (NVML / sysctl)  │
            │  • PathGuard + Zero-Orphan Supervisor  │
            └──────────┬───────────────────┬─────────┘
                       │                   │
       Managed Loopback Workers     Sibling / External Engines
      (127.0.0.1:18100..=18199)    (Ollama, vLLM, LM Studio,
       • invram-run (.g8d)          Magnitude :10100/inference,
       • llama.cpp (.gguf)          Jan, SGLang, LocalAI,
                                    KoboldCpp, Exo, MLX)
```

Workspace crates:
- `crates/switchboard-core` — shared wire schemas (OpenAI, Anthropic, Agent, UI), CLI flag validation, `PathGuard`, SSH spec validator, and constants.
- `crates/switchboard-gateway` — `:8088` Axum gateway, Anthropic-to-OpenAI streaming translator, deterministic Smart Router, Named Hot-Swap Profiles, KV pre-warm, Grace Queue, and gated update drawer.
- `crates/switchboard-agent` — `:8089` Node Agent, GPU telemetry (`libnvidia-ml.so.1` / `nvml.dll` / `sysctl`), universal model/engine discovery, `G8D1` VRAM preflight, and zero-orphan worker supervision.
- `ui/index.html` — single-file offline cockpit embedded directly into the binary.

---

## Security Architecture & Open Outer Shell Boundary

### Defense-in-Depth Controls
- **Loopback-First Bindings:** Gateway (`127.0.0.1:8088`), local Node Agent (`127.0.0.1:8089`), and all managed inference workers (`127.0.0.1:18100..=18199`) bind to loopback by default.
- **Authenticated Single-Port Remote Proxy:** Non-loopback Node Agents require a 32-byte CSPRNG Bearer token (verified in constant time) and proxy strictly allow-listed inference routes (`/v1/chat/completions`, `/v1/decision`, `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`) to registered worker IDs only — rejecting any other path with `403 Forbidden` (zero SSRF).
- **Canonical Path Containment (`PathGuard`):** All model and Engram file paths are canonicalized against explicit allow-listed roots, blocking `../` traversal, sibling prefix tricks, and symlink escapes with `403`.
- **Safe SSH Tunneling:** SSH arguments are built programmatically with `BatchMode=yes`, `ExitOnForwardFailure=yes`, and `-- <target>` separation; leading dashes, whitespace, control characters, and shell metacharacters are rejected before spawn.
- **Zero-Orphan Process Supervision:** Managed workers terminate cleanly with the parent agent via Linux `PR_SET_PDEATHSIG(SIGKILL)` + process groups, Windows Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), and macOS process groups.
- **Zero-Retention Profile Privacy:** Private profile state is persisted atomically with `0700`/`0600` Unix permissions; toggling `"Checkpoint Context to Resume later?"` off immediately purges all stored conversation prefixes and chat transcripts from memory and disk.

### Open Outer Shell vs. Paired `invram-run` Engine
`InVRAM Switchboard` is strictly the **open outer shell**: the pure-Rust router, node agent, transport manager, engine adapter layer, and offline control panel. It contains **zero** quantization math, **zero** GPU kernels, and **zero** proprietary model compression code.

When paired with the separate **`invram-run`** native inference engine binary and `.g8d` model packs from [InVRAM Labs on Hugging Face](https://huggingface.co/InVRAM-Labs), Switchboard unlocks native `.g8d` multi-model GPU packing, `0 MiB` GPU VRAM Engram cartridges (`--engram-mode ram|nvme|auto`), MTP, `1M` KV resizing, and `--park` auto-wake where supported. Optional mid-layer `/v1/decision` routing requires both a compatible runtime and a model with a decision head. If the worker returns HTTP 501, leave the classifier URL blank to use built-in routing.

---

## License & Enterprise

Each download includes [THIRD-PARTY-NOTICES.txt](./THIRD-PARTY-NOTICES.txt) with upstream copyright notices and license terms. Keep it with the executables. When changing dependencies, refresh the notices for both release targets and check the lockfile digest before packaging.

- **Switchboard License:** `InVRAM Labs Free Local / Source-Available & Binary License (Non-Converting)` (`LicenseRef-InVRAM-Free-Local-Source-Available`) — see [`LICENSE`](./LICENSE). You can run Switchboard on personal workstations, in home labs, and on internal corporate development or evaluation machines. Section 2 of the license describes the separate rights to inspect, compile, and modify the source. See Section 3 for commercial restrictions. **Patent Pending** (no Apache-2.0 or MIT patent grant; perpetually non-converting).
- **Paired Runtime & Model Packs:** `invram-run`, `libinvram_engine`, precompiled GPU kernel archives, and `.g8d` model files are licensed separately under `LicenseRef-InVRAM-Free-Local-Commercial-Binary`.
- **Website:** [https://invram.ai](https://invram.ai)
- **Native `.g8d` Models:** [https://huggingface.co/InVRAM-Labs](https://huggingface.co/InVRAM-Labs)
- **Commercial, Hosted & Enterprise Licensing:** [enterprise@invram.ai](mailto:enterprise@invram.ai)
