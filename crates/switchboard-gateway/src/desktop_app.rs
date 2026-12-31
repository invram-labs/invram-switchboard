//! Standalone chromeless desktop app window, 3-OS Dock/Panel/Taskbar pinning,
//! pure-Rust PNG/SVG/ICO icons + Web App Manifest, background daemon lifecycle,
//! and loopback-guarded `/api/app/*` control endpoints (`ORD-025`).
//!
//! 100% pure safe Rust (`std`), ZERO `unsafe` blocks, ZERO new external crates.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::json;
use switchboard_core::constants::SWITCHBOARD_VERSION;
use switchboard_core::SwitchboardError;
use uuid::Uuid;

use crate::is_loopback_host;
use crate::presets::unload_workers_parallel;
use crate::state::{gateway_error_response, json_error_response, GatewayState};

/// Crisp `#06090f` rounded-square InVRAM Switchboard SVG emblem with cyan
/// (`#22d3ee`) and emerald (`#10b981`) routing nodes.
pub const ICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256" fill="none">
  <rect x="8" y="8" width="240" height="240" rx="52" fill="#06090f" stroke="#1e293b" stroke-width="6"/>
  <circle cx="128" cy="128" r="78" fill="#0b1523"/>
  <path d="M68 82 L108 112 M188 82 L148 112 M68 174 L108 144 M188 174 L148 144 M54 128 L96 128 M160 128 L202 128" stroke="#22d3ee" stroke-width="8" stroke-linecap="round"/>
  <circle cx="68" cy="82" r="14" fill="#06090f" stroke="#22d3ee" stroke-width="6"/>
  <circle cx="188" cy="82" r="14" fill="#06090f" stroke="#22d3ee" stroke-width="6"/>
  <circle cx="68" cy="174" r="14" fill="#06090f" stroke="#22d3ee" stroke-width="6"/>
  <circle cx="188" cy="174" r="14" fill="#06090f" stroke="#22d3ee" stroke-width="6"/>
  <circle cx="54" cy="128" r="10" fill="#10b981"/>
  <circle cx="202" cy="128" r="10" fill="#10b981"/>
  <circle cx="128" cy="128" r="34" fill="#10b981"/>
  <circle cx="128" cy="128" r="20" fill="#06090f"/>
  <circle cx="128" cy="128" r="10" fill="#22d3ee"/>
</svg>
"##;

/// Embedded Web App Manifest (`GET /manifest.webmanifest`) enabling standalone
/// chromeless desktop app framing and Dock/Taskbar icons.
pub const WEB_MANIFEST_JSON: &str = r##"{
  "name": "InVRAM Switchboard",
  "short_name": "Switchboard",
  "description": "Pure Native Rust Local & Multi-Node AI Router and Control Panel",
  "start_url": "/ui",
  "scope": "/",
  "display": "standalone",
  "background_color": "#06090f",
  "theme_color": "#06090f",
  "icons": [
    {
      "src": "/icon-256.png",
      "sizes": "256x256",
      "type": "image/png",
      "purpose": "any"
    },
    {
      "src": "/icon.svg",
      "sizes": "any",
      "type": "image/svg+xml",
      "purpose": "any"
    }
  ]
}
"##;

static ICON_PNG_256_CACHE: OnceLock<Vec<u8>> = OnceLock::new();

/// Pure-Rust generated `256x256` RGBA PNG emblem (cached via [`OnceLock`]).
#[must_use]
pub fn generate_icon_png_256() -> &'static [u8] {
    ICON_PNG_256_CACHE.get_or_init(render_icon_png_256).as_slice()
}

/// Pure-Rust Windows `.ico` file (22-byte `ICONDIR` + `ICONDIRENTRY` header
/// wrapping the `256x256` 32-bpp PNG payload).
#[must_use]
pub fn generate_icon_ico_256() -> Vec<u8> {
    let png = generate_icon_png_256();
    let mut ico = Vec::with_capacity(22 + png.len());
    // ICONDIR (6 bytes): reserved=0, type=1 (ICO), count=1
    ico.extend_from_slice(&0u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    // ICONDIRENTRY (16 bytes): width=0 (256), height=0 (256), colors=0, reserved=0,
    // planes=1, bit_count=32, bytes_in_res, image_offset=22
    ico.push(0);
    ico.push(0);
    ico.push(0);
    ico.push(0);
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&32u16.to_le_bytes());
    ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
    ico.extend_from_slice(&22u32.to_le_bytes());
    ico.extend_from_slice(png);
    ico
}

fn render_icon_png_256() -> Vec<u8> {
    const SIZE: usize = 256;
    let mut rgba = vec![0u8; SIZE * SIZE * 4];

    // Precompute segment endpoints for the 6 routing traces.
    let traces: [((f32, f32), (f32, f32)); 6] = [
        ((68.0, 82.0), (112.0, 116.0)),
        ((188.0, 82.0), (144.0, 116.0)),
        ((68.0, 174.0), (112.0, 140.0)),
        ((188.0, 174.0), (144.0, 140.0)),
        ((54.0, 128.0), (96.0, 128.0)),
        ((160.0, 128.0), (202.0, 128.0)),
    ];
    let outer_nodes: [(f32, f32); 4] = [
        (68.0, 82.0),
        (188.0, 82.0),
        (68.0, 174.0),
        (188.0, 174.0),
    ];
    let side_nodes: [(f32, f32); 2] = [(54.0, 128.0), (202.0, 128.0)];

    for y in 0..SIZE {
        let py = y as f32 + 0.5;
        for x in 0..SIZE {
            let px = x as f32 + 0.5;
            let sd_box = sdf_rounded_box(px - 128.0, py - 128.0, 120.0, 120.0, 52.0);
            if sd_box > 1.5 {
                continue;
            }

            let outer_alpha = (1.0 - (sd_box + 0.5)).clamp(0.0, 1.0);
            // Base obsidian `#06090f` with subtle center glow `#0c1828`.
            let dc = ((px - 128.0).powi(2) + (py - 128.0).powi(2)).sqrt();
            let glow = (1.0 - (dc / 96.0)).clamp(0.0, 1.0);
            let mut r = 6.0 + 9.0 * glow;
            let mut g = 9.0 + 18.0 * glow;
            let mut b = 15.0 + 28.0 * glow;

            // Subtle slate border `#1e293b` (width ~5px inside outer edge).
            let border_cov = ((sd_box + 5.5).clamp(0.0, 1.0)) * outer_alpha;
            blend_over(&mut r, &mut g, &mut b, 30.0, 41.0, 59.0, border_cov);

            // Cyan routing traces `#22d3ee` (width 8px -> half-width 4px).
            let mut min_trace_d = f32::MAX;
            for &(a, c) in &traces {
                let d = dist_to_segment(px, py, a.0, a.1, c.0, c.1);
                if d < min_trace_d {
                    min_trace_d = d;
                }
            }
            let trace_cov = (4.5 - min_trace_d).clamp(0.0, 1.0);
            blend_over(&mut r, &mut g, &mut b, 34.0, 211.0, 238.0, trace_cov);

            // Outer 4 nodes: cyan ring with obsidian center.
            for &(nx, ny) in &outer_nodes {
                let d = ((px - nx).powi(2) + (py - ny).powi(2)).sqrt();
                if d <= 18.0 {
                    let ring_cov = (17.0 - d).clamp(0.0, 1.0);
                    blend_over(&mut r, &mut g, &mut b, 34.0, 211.0, 238.0, ring_cov);
                    let core_cov = (10.5 - d).clamp(0.0, 1.0);
                    blend_over(&mut r, &mut g, &mut b, 6.0, 9.0, 15.0, core_cov);
                }
            }

            // Side 2 emerald terminals `#10b981`.
            for &(nx, ny) in &side_nodes {
                let d = ((px - nx).powi(2) + (py - ny).powi(2)).sqrt();
                if d <= 12.0 {
                    let cov = (10.5 - d).clamp(0.0, 1.0);
                    blend_over(&mut r, &mut g, &mut b, 16.0, 185.0, 129.0, cov);
                }
            }

            // Center emerald hub (`r=34`), obsidian inner ring (`r=20`), cyan core (`r=10`).
            if dc <= 36.0 {
                let hub_cov = (34.5 - dc).clamp(0.0, 1.0);
                blend_over(&mut r, &mut g, &mut b, 16.0, 185.0, 129.0, hub_cov);
                let inner_cov = (20.5 - dc).clamp(0.0, 1.0);
                blend_over(&mut r, &mut g, &mut b, 6.0, 9.0, 15.0, inner_cov);
                let dot_cov = (10.5 - dc).clamp(0.0, 1.0);
                blend_over(&mut r, &mut g, &mut b, 34.0, 211.0, 238.0, dot_cov);
            }

            let idx = (y * SIZE + x) * 4;
            rgba[idx] = r.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (outer_alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    encode_rgba_png(SIZE as u32, SIZE as u32, &rgba)
}

fn blend_over(r: &mut f32, g: &mut f32, b: &mut f32, sr: f32, sg: f32, sb: f32, alpha: f32) {
    if alpha <= 0.0 {
        return;
    }
    let inv = 1.0 - alpha;
    *r = sr * alpha + *r * inv;
    *g = sg * alpha + *g * inv;
    *b = sb * alpha + *b * inv;
}

fn sdf_rounded_box(px: f32, py: f32, bx: f32, by: f32, radius: f32) -> f32 {
    let qx = px.abs() - bx + radius;
    let qy = py.abs() - by + radius;
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - radius
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let len_sq = vx * vx + vy * vy;
    if len_sq <= f32::EPSILON {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * vx + (py - ay) * vy) / len_sq).clamp(0.0, 1.0);
    let cx = ax + t * vx;
    let cy = ay + t * vy;
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

/// Encode an 8-bit RGBA pixel buffer into a standards-compliant PNG using
/// zlib `0x78, 0x01` + uncompressed stored DEFLATE (`BTYPE=00`) blocks,
/// big-endian Adler-32, and IEEE CRC-32 on every chunk.
pub(crate) fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    debug_assert_eq!(rgba.len(), row_bytes * (height as usize));

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in rgba.chunks_exact(row_bytes) {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        raw_scanlines.extend_from_slice(row);
    }

    let zlib_payload = zlib_stored(&raw_scanlines);

    let mut png = Vec::with_capacity(8 + 25 + 12 + zlib_payload.len() + 12);
    // PNG magic signature
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // IHDR chunk (13 bytes): width, height, 8-bit depth, RGBA (6), deflate, filter 0, non-interlaced
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type RGBA
    ihdr[10] = 0; // compression method
    ihdr[11] = 0; // filter method
    ihdr[12] = 0; // interlace method
    append_png_chunk(&mut png, *b"IHDR", &ihdr);

    // IDAT chunk
    append_png_chunk(&mut png, *b"IDAT", &zlib_payload);

    // IEND chunk
    append_png_chunk(&mut png, *b"IEND", &[]);
    png
}

fn append_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee_parts(&chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65_535;
    let num_blocks = data.len().div_ceil(MAX_BLOCK).max(1);
    let mut out = Vec::with_capacity(2 + data.len() + num_blocks * 5 + 4);
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (FCHECK makes 0x7801 % 31 == 0)
    out.push(0x78);
    out.push(0x01);

    if data.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let mut offset = 0usize;
        while offset < data.len() {
            let end = (offset + MAX_BLOCK).min(data.len());
            let chunk = &data[offset..end];
            let is_final = end == data.len();
            out.push(u8::from(is_final)); // BFINAL | BTYPE=00
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
            offset = end;
        }
    }

    let adler = adler32(data);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

pub(crate) fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

pub(crate) fn crc32_ieee_parts(prefix: &[u8], data: &[u8]) -> u32 {
    const POLY: u32 = 0xEDB8_8320;
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in prefix.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// `GET /icon.svg` — embedded InVRAM Switchboard SVG icon.
pub async fn serve_icon_svg() -> Response {
    let mut resp = (StatusCode::OK, ICON_SVG).into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("image/svg+xml; charset=utf-8"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    resp
}

/// `GET /icon-256.png` — pure-Rust generated `256x256` RGBA PNG icon.
pub async fn serve_icon_png() -> Response {
    let mut resp = (StatusCode::OK, generate_icon_png_256()).into_response();
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    resp
}

/// `GET /favicon.ico` — pure-Rust generated 256×256 PNG-in-ICO favicon.
pub async fn serve_favicon() -> Response {
    let mut resp = (StatusCode::OK, generate_icon_ico_256()).into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("image/x-icon"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    resp
}

/// `GET /manifest.webmanifest` — standalone desktop Web App Manifest.
pub async fn serve_web_manifest() -> Response {
    let mut resp = (StatusCode::OK, WEB_MANIFEST_JSON).into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/manifest+json; charset=utf-8"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=3600"),
    );
    resp
}

fn env_is_truthy(var_name: &str) -> bool {
    std::env::var_os(var_name).is_some_and(|v| {
        v.to_str()
            .map(str::trim)
            .is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("true"))
    })
}

/// Returns `true` when GUI app window launches and user-home desktop installs
/// must be suppressed (unit/integration tests, `SWITCHBOARD_NO_GUI_APP=1`,
/// `SWITCHBOARD_NO_GUI_TERMINAL=1`, or `CI=1`/`CI=true`).
#[must_use]
pub fn is_gui_app_suppressed() -> bool {
    crate::terminal::is_gui_terminal_suppressed()
        || env_is_truthy("SWITCHBOARD_NO_GUI_APP")
        || env_is_truthy("CI")
}

/// Returns `true` when running inside an interactive GUI desktop session where
/// bare `./switchboard` should launch the standalone chromeless app window.
#[must_use]
pub fn has_desktop_gui_session() -> bool {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        !is_gui_app_suppressed()
            && (std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
                || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty()))
    }
    #[cfg(any(target_os = "macos", windows))]
    {
        !is_gui_app_suppressed()
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

fn user_home_dir() -> PathBuf {
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h);
    }
    if let Some(h) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return PathBuf::from(h);
    }
    std::env::temp_dir().join("invram-switchboard-home")
}

/// State directory for PID, background daemon logs, and isolated browser app profile.
/// Honors `SWITCHBOARD_STATE_DIR` override for isolated automated tests.
#[must_use]
pub fn state_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("SWITCHBOARD_STATE_DIR").filter(|v| !v.is_empty())
    {
        return PathBuf::from(override_dir);
    }

    #[cfg(target_os = "macos")]
    {
        user_home_dir()
            .join("Library")
            .join("Application Support")
            .join("InVRAM-Switchboard")
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home_dir().join("AppData").join("Local"));
        base.join("InVRAM").join("Switchboard")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("invram-switchboard");
        }
        user_home_dir()
            .join(".local")
            .join("state")
            .join("invram-switchboard")
    }
    #[cfg(not(any(unix, windows)))]
    {
        std::env::temp_dir().join("invram-switchboard")
    }
}

/// Path to the background daemon PID file (`switchboard.pid`).
#[must_use]
pub fn pid_file_path() -> PathBuf {
    state_dir().join("switchboard.pid")
}

/// Path to the background daemon log file (`switchboard.log`).
#[must_use]
pub fn log_file_path() -> PathBuf {
    state_dir().join("switchboard.log")
}

/// Path to the detached background Node Agent PID file (`agent.pid`, `ORD-028`).
#[must_use]
pub fn agent_pid_file_path() -> PathBuf {
    state_dir().join("agent.pid")
}

/// Path to the detached background Node Agent log file (`agent.log`, `ORD-028`).
#[must_use]
pub fn agent_log_file_path() -> PathBuf {
    state_dir().join("agent.log")
}

/// Isolated user-data directory for the standalone chromeless app window profile.
#[must_use]
pub fn window_profile_dir() -> PathBuf {
    state_dir().join("window-profile")
}

fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn set_nested_pref_bool(
    root: &mut serde_json::Map<String, serde_json::Value>,
    section: &str,
    field: &str,
    value: bool,
) {
    let mut obj = match root.remove(section) {
        Some(serde_json::Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    obj.insert(field.to_string(), serde_json::Value::Bool(value));
    root.insert(section.to_string(), serde_json::Value::Object(obj));
}

/// Seed or update `<profile_dir>/Default/Preferences` for Chromium-family
/// standalone `--app=` windows so native Password Manager ("Save this
/// password?"), Autofill, and Translate prompts stay disabled (`ORD-026`).
///
/// Preserves unrelated keys if `Default/Preferences` already exists and writes
/// atomically via a private `0600` temp file + `fs::rename`.
pub fn seed_chromium_app_preferences(profile_dir: &Path) -> std::io::Result<()> {
    let default_dir = profile_dir.join("Default");
    ensure_private_dir(&default_dir)?;

    let prefs_path = default_dir.join("Preferences");
    let mut root = match fs::read(&prefs_path) {
        Ok(bytes) => match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(serde_json::Value::Object(map)) => map,
            _ => serde_json::Map::new(),
        },
        Err(_) => serde_json::Map::new(),
    };

    root.insert(
        "credentials_enable_service".to_string(),
        serde_json::Value::Bool(false),
    );
    root.insert(
        "credentials_enable_autosignin".to_string(),
        serde_json::Value::Bool(false),
    );
    set_nested_pref_bool(&mut root, "profile", "password_manager_enabled", false);
    set_nested_pref_bool(
        &mut root,
        "profile",
        "password_manager_leak_detection",
        false,
    );
    set_nested_pref_bool(&mut root, "autofill", "profile_enabled", false);
    set_nested_pref_bool(&mut root, "autofill", "credit_card_enabled", false);
    set_nested_pref_bool(&mut root, "translate", "enabled", false);

    let payload = serde_json::to_vec_pretty(&serde_json::Value::Object(root))
        .map_err(std::io::Error::other)?;

    let tmp = default_dir.join(format!(".Preferences.tmp.{}", Uuid::new_v4()));
    {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        if let Err(err) = f.write_all(&payload).and_then(|()| f.sync_all()) {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    }

    if let Err(err) = fs::rename(&tmp, &prefs_path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    Ok(())
}

/// Atomically persist the background daemon PID with `0600` permissions on Unix.
pub fn write_pid_file(pid: u32) -> std::io::Result<PathBuf> {
    let dir = state_dir();
    ensure_private_dir(&dir)?;
    let target = pid_file_path();
    let tmp = dir.join(format!("switchboard.pid.tmp.{}", Uuid::new_v4()));
    {
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        writeln!(f, "{pid}")?;
        f.sync_all()?;
    }
    if let Err(err) = fs::rename(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(target)
}

/// Read the persisted background daemon PID, if present and valid.
#[must_use]
pub fn read_pid_file() -> Option<u32> {
    let raw = fs::read_to_string(pid_file_path()).ok()?;
    raw.trim().parse::<u32>().ok().filter(|&pid| pid > 0)
}

/// Best-effort removal of `switchboard.pid`.
pub fn remove_pid_file() {
    let _ = fs::remove_file(pid_file_path());
}

/// Atomically persist the background Node Agent PID (`agent.pid`) with `0600` Unix permissions (`ORD-028`).
pub fn write_agent_pid_file(pid: u32) -> std::io::Result<PathBuf> {
    let dir = state_dir();
    ensure_private_dir(&dir)?;
    let target = agent_pid_file_path();
    let tmp = dir.join(format!("agent.pid.tmp.{}", Uuid::new_v4()));
    {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        writeln!(f, "{pid}")?;
        f.sync_all()?;
    }
    if let Err(err) = fs::rename(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(target)
}

/// Read the persisted background Node Agent PID (`agent.pid`), if present and valid.
#[must_use]
pub fn read_agent_pid_file() -> Option<u32> {
    let raw = fs::read_to_string(agent_pid_file_path()).ok()?;
    raw.trim().parse::<u32>().ok().filter(|&pid| pid > 0)
}

/// Best-effort removal of `agent.pid`.
pub fn remove_agent_pid_file() {
    let _ = fs::remove_file(agent_pid_file_path());
}

fn read_last_lines_from_path(path: &Path, lines: usize) -> std::io::Result<Vec<String>> {
    if lines == 0 {
        return Ok(Vec::new());
    }
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(lines);
    Ok(all[start..].iter().map(|s| (*s).to_string()).collect())
}

/// Read the last `lines` lines from `agent.log` (returns empty vec if absent).
pub fn read_last_agent_log_lines(lines: usize) -> std::io::Result<Vec<String>> {
    read_last_lines_from_path(&agent_log_file_path(), lines)
}

/// Read the last `lines` lines from `switchboard.log` (returns empty vec if absent).
pub fn read_last_log_lines(lines: usize) -> std::io::Result<Vec<String>> {
    if lines == 0 {
        return Ok(Vec::new());
    }
    let path = log_file_path();
    let content = match fs::read_to_string(&path) {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(lines);
    Ok(all[start..].iter().map(|s| (*s).to_string()).collect())
}

/// JSON payload returned by `GET /api/app/status`, `POST /api/app/install`, and
/// `switchboard install-app --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopAppStatus {
    pub ok: bool,
    pub installed: bool,
    pub os: String,
    pub binary_path: Option<String>,
    pub launcher_path: Option<String>,
    pub log_path: String,
    pub pin_instructions: String,
}

#[must_use]
pub fn default_pin_instructions_for_os(os: &str) -> &'static str {
    match os {
        "macos" => "Open ~/Applications/InVRAM Switchboard.app or drag it onto your Dock (or right-click its Dock icon -> Options -> Keep in Dock).",
        "windows" => "Search \"InVRAM Switchboard\" in the Start Menu and right-click -> Pin to taskbar or Pin to Start.",
        _ => "Search \"InVRAM Switchboard\" in your Application Launcher, or right-click the Switchboard icon on your panel/dock -> Pin to Panel / Add to Favorites.",
    }
}

fn validate_no_control_chars(label: &str, value: &str) -> Result<(), SwitchboardError> {
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err(SwitchboardError::InvalidFlag {
            flag: label.to_string(),
            reason: format!("{label} must be non-empty and must not contain control characters"),
        });
    }
    Ok(())
}

/// Escape an executable path for a FreeDesktop `.desktop` `Exec="..."` argument.
pub fn escape_desktop_exec_arg(raw: &str) -> Result<String, SwitchboardError> {
    validate_no_control_chars("exec_path", raw)?;
    let mut escaped = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '\\' | '"' | '`' | '$' => {
                escaped.push('\\');
                escaped.push(ch);
            }
            '%' => escaped.push_str("%%"),
            _ => escaped.push(ch),
        }
    }
    Ok(escaped)
}

fn atomic_copy_executable(src: &Path, dst: &Path) -> Result<(), SwitchboardError> {
    let src_str = src.to_string_lossy();
    let dst_str = dst.to_string_lossy();
    validate_no_control_chars("source_exe", &src_str)?;
    validate_no_control_chars("dest_exe", &dst_str)?;

    if !src.is_file() {
        return Err(SwitchboardError::NotFound(format!(
            "source executable not found: {}",
            src.display()
        )));
    }

    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    // Skip copy when source and destination already point to the exact same canonical file.
    if let (Ok(c_src), Ok(c_dst)) = (fs::canonicalize(src), fs::canonicalize(dst)) {
        if c_src == c_dst {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(dst, fs::Permissions::from_mode(0o755));
            }
            return Ok(());
        }
    }

    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let file_name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("invram-switchboard");
    let tmp = parent.join(format!(".{file_name}.tmp.{}", Uuid::new_v4()));

    if let Err(err) = fs::copy(src, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
    }
    if let Err(err) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn atomic_write_bytes(dst: &Path, content: &[u8], executable: bool) -> Result<(), SwitchboardError> {
    let dst_str = dst.to_string_lossy();
    validate_no_control_chars("dest_path", &dst_str)?;
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let file_name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("switchboard-asset");
    let tmp = parent.join(format!(".{file_name}.tmp.{}", Uuid::new_v4()));
    if let Err(err) = fs::write(&tmp, content) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if executable { 0o755 } else { 0o644 };
        if let Err(err) = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode)) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
    }
    #[cfg(not(unix))]
    let _ = executable;

    if let Err(err) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn linux_paths(root: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let bin = root.join(".local").join("bin").join("invram-switchboard");
    let svg = root
        .join(".local")
        .join("share")
        .join("icons")
        .join("hicolor")
        .join("scalable")
        .join("apps")
        .join("invram-switchboard.svg");
    let png = root
        .join(".local")
        .join("share")
        .join("icons")
        .join("hicolor")
        .join("256x256")
        .join("apps")
        .join("invram-switchboard.png");
    let desktop = root
        .join(".local")
        .join("share")
        .join("applications")
        .join("invram-switchboard.desktop");
    (bin, svg, png, desktop)
}

fn macos_paths(root: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    let bundle = root.join("Applications").join("InVRAM Switchboard.app");
    let contents = bundle.join("Contents");
    let plist = contents.join("Info.plist");
    let bin = contents.join("MacOS").join("invram-switchboard-bin");
    let launcher = contents.join("MacOS").join("InVRAM Switchboard");
    let svg = contents.join("Resources").join("icon.svg");
    let png = contents.join("Resources").join("icon-256.png");
    (bundle, plist, bin, launcher, svg, png)
}

fn windows_paths(root_override: Option<&Path>) -> (PathBuf, PathBuf, PathBuf) {
    if let Some(root) = root_override {
        let app_dir = root
            .join("AppData")
            .join("Local")
            .join("InVRAM")
            .join("Switchboard");
        let bin = app_dir.join("invram-switchboard.exe");
        let ico = app_dir.join("invram-switchboard.ico");
        let lnk = root
            .join("AppData")
            .join("Roaming")
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("InVRAM Switchboard.lnk");
        (bin, ico, lnk)
    } else {
        let local_app_data = std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home_dir().join("AppData").join("Local"));
        let app_data = std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home_dir().join("AppData").join("Roaming"));
        let app_dir = local_app_data.join("InVRAM").join("Switchboard");
        let bin = app_dir.join("invram-switchboard.exe");
        let ico = app_dir.join("invram-switchboard.ico");
        let lnk = app_data
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("InVRAM Switchboard.lnk");
        (bin, ico, lnk)
    }
}

/// Build the FreeDesktop `.desktop` file content for Linux panels/docks.
pub fn render_linux_desktop_entry(bin_path: &Path) -> Result<String, SwitchboardError> {
    let raw_bin = bin_path.to_string_lossy();
    validate_no_control_chars("try_exec", &raw_bin)?;
    let escaped_exec = escape_desktop_exec_arg(&raw_bin)?;
    Ok(format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Version=1.0\n\
         Name=InVRAM Switchboard\n\
         GenericName=Local AI Model Router\n\
         Comment=Pure Native Rust Local & Multi-Node AI Router and Control Panel\n\
         Exec=\"{escaped_exec}\" app\n\
         TryExec={raw_bin}\n\
         Icon=invram-switchboard\n\
         Terminal=false\n\
         Categories=Development;Utility;\n\
         Keywords=AI;LLM;OpenAI;Anthropic;GPU;Switchboard;InVRAM;\n\
         StartupWMClass=invram-switchboard\n\
         StartupNotify=true\n"
    ))
}

/// Build the macOS `Info.plist` file content for `InVRAM Switchboard.app`.
#[must_use]
pub fn render_macos_info_plist() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key>
  <string>ai.invram.switchboard</string>
  <key>CFBundleName</key>
  <string>InVRAM Switchboard</string>
  <key>CFBundleDisplayName</key>
  <string>InVRAM Switchboard</string>
  <key>CFBundleExecutable</key>
  <string>InVRAM Switchboard</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>{SWITCHBOARD_VERSION}</string>
  <key>CFBundleVersion</key>
  <string>{SWITCHBOARD_VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
"#
    )
}

const MACOS_LAUNCHER_SCRIPT: &str =
    "#!/bin/sh\nDIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nexec \"$DIR/invram-switchboard-bin\" app \"$@\"\n";

/// Inspect current desktop app / dock shortcut installation status.
#[must_use]
pub fn desktop_app_status(root_override: Option<&Path>) -> DesktopAppStatus {
    let os = std::env::consts::OS.to_string();
    let log_path = log_file_path().display().to_string();
    let pin_instructions = default_pin_instructions_for_os(&os).to_string();

    #[cfg(target_os = "macos")]
    let (bin, launcher) = {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        let (bundle, _plist, bin, launcher_script, _svg, _png) = macos_paths(&root);
        let launcher_target = if launcher_script.is_file() {
            bundle
        } else {
            launcher_script
        };
        (bin, launcher_target)
    };

    #[cfg(windows)]
    let (bin, launcher) = {
        let (bin, _ico, lnk) = windows_paths(root_override);
        (bin, lnk)
    };

    #[cfg(not(any(target_os = "macos", windows)))]
    let (bin, launcher) = {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        let (bin, _svg, _png, desktop) = linux_paths(&root);
        (bin, desktop)
    };

    let bin_exists = bin.is_file();
    let launcher_exists = launcher.exists();
    let installed = bin_exists && launcher_exists;

    DesktopAppStatus {
        ok: true,
        installed,
        os,
        binary_path: bin_exists.then(|| bin.display().to_string()),
        launcher_path: launcher_exists.then(|| launcher.display().to_string()),
        log_path,
        pin_instructions,
    }
}

/// Install or refresh the 3-OS Desktop App binary, icons, and Dock/Panel/Start Menu launcher.
///
/// When `root_override` is `None` and [`is_gui_app_suppressed()`] is `true`,
/// returns a clean no-op [`DesktopAppStatus`] without touching the user's real `$HOME`.
/// When `root_override` is `Some(dir)`, always performs the full install inside `dir`.
pub fn install_desktop_app(
    root_override: Option<&Path>,
    source_exe: Option<&Path>,
) -> Result<DesktopAppStatus, SwitchboardError> {
    if root_override.is_none() && is_gui_app_suppressed() {
        let os = std::env::consts::OS.to_string();
        return Ok(DesktopAppStatus {
            ok: true,
            installed: false,
            os: os.clone(),
            binary_path: None,
            launcher_path: None,
            log_path: log_file_path().display().to_string(),
            pin_instructions: format!(
                "{} (User-home install suppressed in automated/headless test mode.)",
                default_pin_instructions_for_os(&os)
            ),
        });
    }

    let resolved_exe = match source_exe {
        Some(p) => p.to_path_buf(),
        None => std::env::current_exe()?,
    };

    #[cfg(target_os = "macos")]
    {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        install_macos_desktop_app_in_root(&root, &resolved_exe)?;
    }

    #[cfg(windows)]
    {
        let create_shortcut = root_override.is_none() && !is_gui_app_suppressed();
        install_windows_desktop_app_in_root(root_override, &resolved_exe, create_shortcut)?;
    }

    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        let run_desktop_caches = root_override.is_none() && !is_gui_app_suppressed();
        install_linux_desktop_app_in_root(&root, &resolved_exe, run_desktop_caches)?;
    }

    Ok(desktop_app_status(root_override))
}

/// Remove the installed 3-OS Desktop App launcher, icons, and binary copy.
///
/// When `root_override` is `None` and [`is_gui_app_suppressed()`] is `true`,
/// returns a clean no-op [`DesktopAppStatus`] without touching the user's real `$HOME`.
pub fn uninstall_desktop_app(
    root_override: Option<&Path>,
) -> Result<DesktopAppStatus, SwitchboardError> {
    if root_override.is_none() && is_gui_app_suppressed() {
        let os = std::env::consts::OS.to_string();
        return Ok(DesktopAppStatus {
            ok: true,
            installed: false,
            os: os.clone(),
            binary_path: None,
            launcher_path: None,
            log_path: log_file_path().display().to_string(),
            pin_instructions: default_pin_instructions_for_os(&os).to_string(),
        });
    }

    #[cfg(target_os = "macos")]
    {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        uninstall_macos_desktop_app_in_root(&root);
    }

    #[cfg(windows)]
    {
        uninstall_windows_desktop_app_in_root(root_override);
    }

    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let root = root_override
            .map(PathBuf::from)
            .unwrap_or_else(user_home_dir);
        uninstall_linux_desktop_app_in_root(&root);
    }

    Ok(desktop_app_status(root_override))
}

#[allow(dead_code)]
pub(crate) fn install_linux_desktop_app_in_root(
    root: &Path,
    source_exe: &Path,
    run_desktop_caches: bool,
) -> Result<(), SwitchboardError> {
    let (bin, svg, png, desktop) = linux_paths(root);
    atomic_copy_executable(source_exe, &bin)?;
    atomic_write_bytes(&svg, ICON_SVG.as_bytes(), false)?;
    atomic_write_bytes(&png, generate_icon_png_256(), false)?;
    let desktop_content = render_linux_desktop_entry(&bin)?;
    atomic_write_bytes(&desktop, desktop_content.as_bytes(), true)?;

    if run_desktop_caches {
        if let Some(apps_dir) = desktop.parent() {
            spawn_detached_best_effort("update-desktop-database", &[apps_dir.as_os_str()]);
        }
        let hicolor_dir = root
            .join(".local")
            .join("share")
            .join("icons")
            .join("hicolor");
        spawn_detached_best_effort(
            "gtk-update-icon-cache",
            &[
                std::ffi::OsStr::new("-f"),
                std::ffi::OsStr::new("-t"),
                hicolor_dir.as_os_str(),
            ],
        );
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn uninstall_linux_desktop_app_in_root(root: &Path) {
    let (bin, svg, png, desktop) = linux_paths(root);
    for path in [&desktop, &svg, &png, &bin] {
        let _ = fs::remove_file(path);
    }
}

#[allow(dead_code)]
pub(crate) fn install_macos_desktop_app_in_root(
    root: &Path,
    source_exe: &Path,
) -> Result<(), SwitchboardError> {
    let (_bundle, plist, bin, launcher, svg, png) = macos_paths(root);
    atomic_copy_executable(source_exe, &bin)?;
    atomic_write_bytes(&launcher, MACOS_LAUNCHER_SCRIPT.as_bytes(), true)?;
    let plist_body = render_macos_info_plist();
    atomic_write_bytes(&plist, plist_body.as_bytes(), false)?;
    atomic_write_bytes(&svg, ICON_SVG.as_bytes(), false)?;
    atomic_write_bytes(&png, generate_icon_png_256(), false)?;
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn uninstall_macos_desktop_app_in_root(root: &Path) {
    let (bundle, plist, bin, launcher, svg, png) = macos_paths(root);
    for path in [&plist, &bin, &launcher, &svg, &png] {
        let _ = fs::remove_file(path);
    }
    let contents = bundle.join("Contents");
    let _ = fs::remove_dir(contents.join("MacOS"));
    let _ = fs::remove_dir(contents.join("Resources"));
    let _ = fs::remove_dir(&contents);
    let _ = fs::remove_dir(&bundle);
}

#[allow(dead_code)]
pub(crate) fn install_windows_desktop_app_in_root(
    root_override: Option<&Path>,
    source_exe: &Path,
    create_shortcut: bool,
) -> Result<(), SwitchboardError> {
    let (bin, ico, lnk) = windows_paths(root_override);
    atomic_copy_executable(source_exe, &bin)?;
    let ico_bytes = generate_icon_ico_256();
    atomic_write_bytes(&ico, &ico_bytes, false)?;

    #[cfg(windows)]
    if create_shortcut {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        if let Some(parent) = lnk.parent() {
            fs::create_dir_all(parent)?;
        }
        let lnk_str = lnk.to_string_lossy();
        let bin_str = bin.to_string_lossy();
        let ico_str = ico.to_string_lossy();
        validate_no_control_chars("lnk_path", &lnk_str)?;
        validate_no_control_chars("target_path", &bin_str)?;
        validate_no_control_chars("icon_path", &ico_str)?;

        // Static PowerShell script reading strictly from env vars (ZERO shell interpolation).
        const PS_SCRIPT: &str = "$ws = New-Object -ComObject WScript.Shell; \
            $sc = $ws.CreateShortcut($env:SW_LNK_PATH); \
            $sc.TargetPath = $env:SW_TARGET_PATH; \
            $sc.Arguments = 'app'; \
            $sc.IconLocation = $env:SW_ICON_PATH; \
            $sc.Description = 'InVRAM Switchboard'; \
            $sc.Save()";

        let status = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", PS_SCRIPT])
            .env("SW_LNK_PATH", lnk_str.as_ref())
            .env("SW_TARGET_PATH", bin_str.as_ref())
            .env("SW_ICON_PATH", ico_str.as_ref())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
        if let Err(err) = status {
            tracing::debug!(error = %err, "failed to create Windows Start Menu shortcut");
        }
    }
    #[cfg(not(windows))]
    let _ = (create_shortcut, &lnk);

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn uninstall_windows_desktop_app_in_root(root_override: Option<&Path>) {
    let (bin, ico, lnk) = windows_paths(root_override);
    for path in [&lnk, &ico, &bin] {
        let _ = fs::remove_file(path);
    }
}

fn spawn_detached_best_effort(program: &str, args: &[&std::ffi::OsStr]) {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(child) = cmd.spawn() {
        reap_child(child);
    }
}

fn reap_child(mut child: std::process::Child) {
    let _ = std::thread::Builder::new()
        .name("desktop-app-reaper".to_string())
        .spawn(move || {
            let _ = child.wait();
        });
}

/// Validate a Dashboard UI URL for standalone window launch (`http://` or `https://`,
/// zero whitespace, control chars, credentials, or shell metacharacters).
pub fn validate_app_ui_url(raw: &str) -> Result<String, SwitchboardError> {
    if raw.is_empty() || raw.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(SwitchboardError::InvalidFlag {
            flag: "ui_url".to_string(),
            reason: "URL must be non-empty and contain no whitespace or control characters"
                .to_string(),
        });
    }
    if raw
        .chars()
        .any(|c| matches!(c, '&' | '|' | '<' | '>' | '^' | '%' | '"' | '\'' | '`' | ';' | '$'))
    {
        return Err(SwitchboardError::InvalidFlag {
            flag: "ui_url".to_string(),
            reason: "URL contains disallowed shell metacharacters".to_string(),
        });
    }

    let parsed = reqwest::Url::parse(raw).map_err(|err| SwitchboardError::InvalidFlag {
        flag: "ui_url".to_string(),
        reason: format!("invalid URL `{raw}`: {err}"),
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(SwitchboardError::InvalidFlag {
            flag: "ui_url".to_string(),
            reason: format!("unsupported URL scheme `{}`; expected http or https", parsed.scheme()),
        });
    }
    if parsed.host_str().is_none() || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SwitchboardError::InvalidFlag {
            flag: "ui_url".to_string(),
            reason: "URL must specify a valid host and must not embed credentials".to_string(),
        });
    }
    Ok(parsed.to_string())
}

/// Open a standalone chromeless Switchboard Desktop App window (`--app=<ui_url>`).
///
/// Prefers Chromium-family browsers (Chrome, Chromium, Brave, Edge) with an
/// isolated `--user-data-dir=<state_dir>/window-profile` and
/// `--class=invram-switchboard` so OS docks/panels show Switchboard's own icon
/// and allow 1-click pinning. Falls back to `xdg-open` / `open` / `cmd /C start`.
pub fn open_standalone_app_window(ui_url: &str) -> Result<String, SwitchboardError> {
    let url = validate_app_ui_url(ui_url)?;
    if is_gui_app_suppressed() {
        return Ok("suppressed-test-mode".to_string());
    }

    let profile_dir = window_profile_dir();
    let _ = ensure_private_dir(&profile_dir);
    let _ = seed_chromium_app_preferences(&profile_dir);
    let profile_arg = format!("--user-data-dir={}", profile_dir.display());
    let app_arg = format!("--app={url}");

    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display {
            return Err(SwitchboardError::Upstream(
                "no GUI display detected (DISPLAY/WAYLAND_DISPLAY unset)".to_string(),
            ));
        }

        const LINUX_BROWSERS: &[&str] = &[
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "brave-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        ];

        for bin in LINUX_BROWSERS {
            if !binary_on_path(bin) {
                continue;
            }
            if spawn_chromium_app(
                Path::new(bin),
                &app_arg,
                &profile_arg,
            ) {
                return Ok((*bin).to_string());
            }
        }

        if binary_on_path("xdg-open") && spawn_fallback_browser("xdg-open", &[url.as_str()]) {
            return Ok("xdg-open".to_string());
        }

        Err(SwitchboardError::NotFound(
            "no supported browser (chrome/chromium/brave/edge/xdg-open) found on PATH".to_string(),
        ))
    }

    #[cfg(target_os = "macos")]
    {
        const MACOS_BROWSERS: &[(&str, &str)] = &[
            (
                "Google Chrome",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            ),
            (
                "Brave Browser",
                "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            ),
            (
                "Microsoft Edge",
                "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            ),
            (
                "Chromium",
                "/Applications/Chromium.app/Contents/MacOS/Chromium",
            ),
        ];

        for &(label, bin_path) in MACOS_BROWSERS {
            let p = Path::new(bin_path);
            if p.is_file() && spawn_chromium_app(p, &app_arg, &profile_arg) {
                return Ok(label.to_string());
            }
        }

        if spawn_fallback_browser("open", &[url.as_str()]) {
            return Ok("open".to_string());
        }

        Err(SwitchboardError::NotFound(
            "could not open standalone app window via browser or `open`".to_string(),
        ))
    }

    #[cfg(windows)]
    {
        let mut candidates: Vec<(String, PathBuf)> = Vec::new();
        for env_var in ["PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"] {
            if let Some(base) = std::env::var_os(env_var).filter(|v| !v.is_empty()) {
                let b = PathBuf::from(base);
                candidates.push((
                    "msedge.exe".to_string(),
                    b.join("Microsoft").join("Edge").join("Application").join("msedge.exe"),
                ));
                candidates.push((
                    "chrome.exe".to_string(),
                    b.join("Google").join("Chrome").join("Application").join("chrome.exe"),
                ));
                candidates.push((
                    "brave.exe".to_string(),
                    b.join("BraveSoftware")
                        .join("Brave-Browser")
                        .join("Application")
                        .join("brave.exe"),
                ));
            }
        }
        candidates.push(("msedge.exe".to_string(), PathBuf::from("msedge.exe")));
        candidates.push(("chrome.exe".to_string(), PathBuf::from("chrome.exe")));

        for (label, path) in candidates {
            if path.is_absolute() && !path.is_file() {
                continue;
            }
            if spawn_chromium_app(&path, &app_arg, &profile_arg) {
                return Ok(label);
            }
        }

        if spawn_fallback_browser("cmd.exe", &["/C", "start", "", url.as_str()]) {
            return Ok("cmd-start".to_string());
        }

        Err(SwitchboardError::NotFound(
            "could not launch Edge, Chrome, or default Windows browser".to_string(),
        ))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = (&app_arg, &profile_arg);
        Err(SwitchboardError::NotFound(
            "standalone browser app window launch is not supported on this OS".to_string(),
        ))
    }
}

#[allow(dead_code)]
fn spawn_chromium_app(bin: &Path, app_arg: &str, profile_arg: &str) -> bool {
    let mut cmd = Command::new(bin);
    cmd.args([
        app_arg,
        "--class=invram-switchboard",
        profile_arg,
        "--no-first-run",
        "--no-default-browser-check",
        "--password-store=basic",
        "--disable-features=AutofillServerCommunication,Translate",
        "--window-size=1380,900",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.spawn() {
        Ok(child) => {
            reap_child(child);
            true
        }
        Err(_) => false,
    }
}

#[allow(dead_code)]
fn spawn_fallback_browser(bin: &str, args: &[&str]) -> bool {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.spawn() {
        Ok(child) => {
            reap_child(child);
            true
        }
        Err(_) => false,
    }
}

#[cfg(target_os = "linux")]
fn binary_on_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

// ---------------------------------------------------------------------------
// Loopback-guarded `/api/app/*` Axum Handlers
// ---------------------------------------------------------------------------

fn verify_loopback_mutating_app_request(
    state: &GatewayState,
    headers: &HeaderMap,
) -> Result<(), Response> {
    if !is_loopback_host(&state.config.host) {
        return Err(json_error_response(
            StatusCode::FORBIDDEN,
            "loopback_only",
            format!(
                "desktop app control endpoints require a loopback-bound gateway (bound to `{}`)",
                state.config.host
            ),
        ));
    }
    if let Some(host_val) = headers.get(header::HOST) {
        let ok = host_val.to_str().is_ok_and(is_loopback_host);
        if !ok {
            return Err(json_error_response(
                StatusCode::FORBIDDEN,
                "loopback_only",
                "desktop app control endpoints require a loopback Host header",
            ));
        }
    }
    Ok(())
}

/// `GET /api/app/status` — return 3-OS Desktop App / Dock installation status.
pub async fn api_app_status() -> Response {
    (StatusCode::OK, Json(desktop_app_status(None))).into_response()
}

/// `POST /api/app/install` — install/refresh OS Dock/Panel/Start Menu desktop app.
pub async fn api_app_install(State(state): State<GatewayState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_loopback_mutating_app_request(&state, &headers) {
        return resp;
    }
    match install_desktop_app(None, None) {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `POST /api/app/open-window` — launch a standalone chromeless Switchboard window.
pub async fn api_app_open_window(
    State(state): State<GatewayState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = verify_loopback_mutating_app_request(&state, &headers) {
        return resp;
    }
    let url = format!("http://127.0.0.1:{}/ui", state.config.port);
    match open_standalone_app_window(&url) {
        Ok(launcher) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "launcher": launcher,
                "url": url,
            })),
        )
            .into_response(),
        Err(err) => gateway_error_response(err),
    }
}

/// `POST /api/app/quit` — cleanly unload all local managed GPU workers, clear
/// `switchboard.pid`, and trigger graceful server shutdown (`120 ms` delay so
/// the HTTP `200 OK` response flushes to the caller first).
pub async fn api_app_quit(State(state): State<GatewayState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_loopback_mutating_app_request(&state, &headers) {
        return resp;
    }

    let mut local_worker_ids: Vec<String> = state
        .live_worker_snapshots()
        .into_iter()
        .filter(|s| s.node_id == "local")
        .map(|s| s.worker.worker_id)
        .collect();

    if local_worker_ids.is_empty() {
        let _ = tokio::time::timeout(Duration::from_millis(400), state.sync_all_nodes()).await;
        local_worker_ids = state
            .live_worker_snapshots()
            .into_iter()
            .filter(|s| s.node_id == "local")
            .map(|s| s.worker.worker_id)
            .collect();
    }

    if !local_worker_ids.is_empty() {
        let _ = tokio::time::timeout(
            Duration::from_secs(5),
            unload_workers_parallel(&state, &local_worker_ids),
        )
        .await;
    }

    // Never clobber a real running daemon's PID file from an isolated unit test
    // unless SWITCHBOARD_STATE_DIR was explicitly set.
    if !is_gui_app_suppressed() || std::env::var_os("SWITCHBOARD_STATE_DIR").is_some() {
        remove_pid_file();
    }

    let shutdown_state = state.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        shutdown_state.trigger_shutdown();
    });

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "message": "InVRAM Switchboard server shutting down",
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Background Daemon Lifecycle Helpers (used by `src/cli.rs`)
// ---------------------------------------------------------------------------

/// Options passed from CLI (`switchboard`, `switchboard app`, `switchboard start`)
/// to ensure the detached background Switchboard daemon is running.
#[derive(Debug, Clone)]
pub struct BackgroundDaemonOptions {
    pub host: String,
    pub port: u16,
    pub agent_host: String,
    pub agent_port: u16,
    pub grace_timeout_secs: u64,
    pub token_file: Option<PathBuf>,
    pub model_dirs: Vec<PathBuf>,
    pub engram_dirs: Vec<PathBuf>,
    pub invram_bin: Option<PathBuf>,
}

/// Result of [`ensure_background_daemon`].
#[derive(Debug, Clone)]
pub struct BackgroundDaemonStartResult {
    pub already_running: bool,
    pub pid: Option<u32>,
    pub dashboard_url: String,
    pub api_url: String,
    pub log_path: String,
}

/// Result of [`stop_background_daemon`].
#[derive(Debug, Clone)]
pub struct StopDaemonResult {
    pub stopped: bool,
    pub message: String,
}

fn connect_host_for_bind(bind_host: &str) -> &str {
    match bind_host.trim() {
        "" | "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
        other => other,
    }
}

/// Probe `GET <base_url>/health` and verify a Switchboard `{"status":"ok"}` response.
pub async fn is_gateway_healthy(base_url: &str, timeout: Duration) -> bool {
    let client = match reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(timeout)
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    let health_url = format!("{}/health", base_url.trim_end_matches('/'));
    let Ok(resp) = client.get(health_url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    resp.json::<serde_json::Value>()
        .await
        .ok()
        .is_some_and(|v| v.get("status").and_then(|s| s.as_str()) == Some("ok"))
}

/// Ensure Switchboard is running on `opts.host:opts.port`.
///
/// If a healthy Switchboard daemon is already listening, reuses it cleanly;
/// otherwise spawns a detached background process (`<current_exe> up ...`)
/// logging to `state_dir()/switchboard.log`, writes `switchboard.pid`, and
/// polls `/health` every `40 ms` up to `5 s`.
pub async fn ensure_background_daemon(
    opts: &BackgroundDaemonOptions,
) -> Result<BackgroundDaemonStartResult, SwitchboardError> {
    let connect_host = connect_host_for_bind(&opts.host);
    let base_url = format!("http://{connect_host}:{}", opts.port);
    let dashboard_url = format!("{base_url}/ui");
    let api_url = format!("{base_url}/v1");
    let log_path = log_file_path();

    if is_gateway_healthy(&base_url, Duration::from_millis(300)).await {
        return Ok(BackgroundDaemonStartResult {
            already_running: true,
            pid: read_pid_file(),
            dashboard_url,
            api_url,
            log_path: log_path.display().to_string(),
        });
    }

    let dir = state_dir();
    ensure_private_dir(&dir)?;
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = log_file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    let log_file_err = log_file.try_clone()?;

    let current_exe = std::env::current_exe()?;
    let mut cmd = Command::new(&current_exe);
    cmd.arg("up")
        .args(["--host", &opts.host])
        .args(["--port", &opts.port.to_string()])
        .args(["--agent-host", &opts.agent_host])
        .args(["--agent-port", &opts.agent_port.to_string()])
        .args(["--grace-timeout-secs", &opts.grace_timeout_secs.to_string()]);
    if let Some(ref tf) = opts.token_file {
        cmd.arg("--token-file").arg(tf);
    }
    for dir_arg in &opts.model_dirs {
        cmd.arg("--model-dir").arg(dir_arg);
    }
    for dir_arg in &opts.engram_dirs {
        cmd.arg("--engram-dir").arg(dir_arg);
    }
    if let Some(ref bin) = opts.invram_bin {
        cmd.arg("--invram-bin").arg(bin);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err));

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }

    let mut child = cmd.spawn()?;
    let pid = child.id();
    let _ = write_pid_file(pid);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if is_gateway_healthy(&base_url, Duration::from_millis(250)).await {
            return Ok(BackgroundDaemonStartResult {
                already_running: false,
                pid: Some(pid),
                dashboard_url,
                api_url,
                log_path: log_path.display().to_string(),
            });
        }
        if let Ok(Some(status)) = child.try_wait() {
            remove_pid_file();
            let tail = read_last_log_lines(8).unwrap_or_default().join("\n");
            let detail = if tail.is_empty() {
                format!("background daemon exited early with {status}")
            } else {
                format!("background daemon exited early with {status}:\n{tail}")
            };
            return Err(SwitchboardError::Upstream(detail));
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    Err(SwitchboardError::Upstream(format!(
        "timed out waiting for Switchboard daemon at {base_url}/health (see {})",
        log_path.display()
    )))
}

/// Gracefully stop a running Switchboard daemon via `POST <url>/api/app/quit`,
/// with a safe PID-file process-name-verified fallback.
pub async fn stop_background_daemon(raw_url: &str) -> Result<StopDaemonResult, SwitchboardError> {
    let base_url = validate_app_ui_url(raw_url)?;
    let trimmed = base_url.trim_end_matches('/');
    let quit_url = format!("{trimmed}/api/app/quit");

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(4))
        .build()
        .map_err(|err| SwitchboardError::Upstream(format!("failed to build HTTP client: {err}")))?;

    if let Ok(resp) = client
        .post(&quit_url)
        .header(header::ORIGIN, trimmed)
        .send()
        .await
    {
        if resp.status().is_success() {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if !is_gateway_healthy(trimmed, Duration::from_millis(150)).await {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            remove_pid_file();
            return Ok(StopDaemonResult {
                stopped: true,
                message: format!("InVRAM Switchboard at {trimmed} stopped cleanly."),
            });
        }
    }

    // Safe PID-file fallback (verifies process name contains "switchboard" before signaling
    // and never self-signals our own PID).
    if let Some(pid) = read_pid_file() {
        if pid != std::process::id() && pid_matches_switchboard(pid) {
            send_graceful_terminate(pid);
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if !pid_matches_switchboard(pid) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            remove_pid_file();
            return Ok(StopDaemonResult {
                stopped: true,
                message: format!("Stopped Switchboard background daemon (PID {pid})."),
            });
        }
        remove_pid_file();
    }

    Ok(StopDaemonResult {
        stopped: false,
        message: format!("No running Switchboard daemon found at {trimmed}."),
    })
}

#[cfg(any(target_os = "linux", test))]
fn linux_proc_matches_switchboard(comm: Option<&str>, cmdline_bytes: Option<&[u8]>) -> bool {
    if let Some(comm_str) = comm {
        if comm_str.trim().to_ascii_lowercase().contains("switchboard") {
            return true;
        }
    }
    if let Some(bytes) = cmdline_bytes {
        let argv0_bytes = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
        if !argv0_bytes.is_empty() {
            let argv0 = String::from_utf8_lossy(argv0_bytes);
            let basename = Path::new(argv0.as_ref())
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(argv0.as_ref());
            if basename.to_ascii_lowercase().contains("switchboard") {
                return true;
            }
        }
    }
    false
}

/// Verify that `pid` refers to another running Switchboard process (never our own PID).
#[must_use]
pub fn pid_matches_switchboard(pid: u32) -> bool {
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let comm = fs::read_to_string(format!("/proc/{pid}/comm")).ok();
        let cmdline = fs::read(format!("/proc/{pid}/cmdline")).ok();
        linux_proc_matches_switchboard(comm.as_deref(), cmdline.as_deref())
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .is_some_and(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout)
                        .to_ascii_lowercase()
                        .contains("switchboard")
            })
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .ok()
            .is_some_and(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout)
                        .to_ascii_lowercase()
                        .contains("switchboard")
            })
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = pid;
        false
    }
}

fn send_graceful_terminate(pid: u32) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

/// Serialize a [`DesktopAppStatus`] to pretty JSON for CLI `--json` output.
#[must_use]
pub fn format_status_json(status: &DesktopAppStatus) -> String {
    serde_json::to_string_pretty(status).unwrap_or_else(|_| "{\"ok\":false}".to_string())
}

/// Options passed from `switchboard agent --daemon` (`ORD-028`).
#[derive(Debug, Clone)]
pub struct BackgroundAgentOptions {
    pub host: String,
    pub port: u16,
    pub bearer_token: Option<String>,
    pub token_file: Option<PathBuf>,
    pub model_dirs: Vec<PathBuf>,
    pub engram_dirs: Vec<PathBuf>,
    pub invram_bin: Option<PathBuf>,
}

/// Result of [`ensure_background_agent`] (`ORD-028`).
#[derive(Debug, Clone)]
pub struct BackgroundAgentStartResult {
    pub already_running: bool,
    pub pid: Option<u32>,
    pub listen_url: String,
    pub health_url: String,
    pub log_path: String,
}

/// Probe `GET <base_url>/health` for a Switchboard Node Agent [`AgentHealthResponse`].
pub async fn probe_agent_health(
    base_url: &str,
    timeout: Duration,
) -> Option<switchboard_core::agent_api::AgentHealthResponse> {
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(timeout)
        .build()
        .ok()?;
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let resp = client.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let parsed = resp
        .json::<switchboard_core::agent_api::AgentHealthResponse>()
        .await
        .ok()?;
    (parsed.status == "ok").then_some(parsed)
}

/// Ensure a detached background Switchboard Node Agent is running on `opts.host:opts.port` (`ORD-028`).
///
/// Reuses an already-healthy matching-version Node Agent on that port; if the running
/// agent binary version mismatches (or requires auth when a loopback-unauthenticated
/// SSH daemon was requested) and `agent.pid` matches a Switchboard process, stops it
/// cleanly and restarts.
pub async fn ensure_background_agent(
    opts: &BackgroundAgentOptions,
) -> Result<BackgroundAgentStartResult, SwitchboardError> {
    let connect_host = connect_host_for_bind(&opts.host);
    let base_url = format!("http://{connect_host}:{}", opts.port);
    let listen_url = format!("http://{}:{}", opts.host, opts.port);
    let health_url = format!("{base_url}/health");
    let log_path = agent_log_file_path();

    let clean_token = opts
        .bearer_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let expects_loopback_no_auth = switchboard_core::security::is_loopback_host(&opts.host)
        && clean_token.is_none()
        && opts.token_file.is_none();

    if let Some(health) = probe_agent_health(&base_url, Duration::from_millis(300)).await {
        let auth_compatible = !expects_loopback_no_auth || !health.auth_required;
        if health.version == SWITCHBOARD_VERSION && auth_compatible {
            return Ok(BackgroundAgentStartResult {
                already_running: true,
                pid: read_agent_pid_file(),
                listen_url,
                health_url,
                log_path: log_path.display().to_string(),
            });
        }
        if let Some(existing_pid) = read_agent_pid_file() {
            if pid_matches_switchboard(existing_pid) {
                let _ = stop_background_agent().await;
                let release_deadline = Instant::now() + Duration::from_millis(1500);
                while Instant::now() < release_deadline {
                    if probe_agent_health(&base_url, Duration::from_millis(120))
                        .await
                        .is_none()
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    } else if let Some(stale_pid) = read_agent_pid_file() {
        if !pid_matches_switchboard(stale_pid) {
            remove_agent_pid_file();
        }
    }

    let dir = state_dir();
    ensure_private_dir(&dir)?;
    let mut open_opts = OpenOptions::new();
    open_opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let log_file = open_opts.open(&log_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = log_file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    let log_file_err = log_file.try_clone()?;

    let current_exe = std::env::current_exe()?;
    let mut cmd = Command::new(&current_exe);
    cmd.arg("agent")
        .args(["--host", &opts.host])
        .args(["--port", &opts.port.to_string()]);
    if let Some(tok) = clean_token {
        // Pass Bearer secret strictly via environment variable so it never leaks in `ps` argv.
        cmd.env("SWITCHBOARD_AGENT_TOKEN", tok);
    }
    if let Some(ref tf) = opts.token_file {
        cmd.arg("--token-file").arg(tf);
    }
    for dir_arg in &opts.model_dirs {
        cmd.arg("--model-dir").arg(dir_arg);
    }
    for dir_arg in &opts.engram_dirs {
        cmd.arg("--engram-dir").arg(dir_arg);
    }
    if let Some(ref bin) = opts.invram_bin {
        cmd.arg("--invram-bin").arg(bin);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err));

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }

    let mut child = cmd.spawn()?;
    let pid = child.id();
    let _ = write_agent_pid_file(pid);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if probe_agent_health(&base_url, Duration::from_millis(250))
            .await
            .is_some()
        {
            reap_child(child);
            return Ok(BackgroundAgentStartResult {
                already_running: false,
                pid: Some(pid),
                listen_url,
                health_url,
                log_path: log_path.display().to_string(),
            });
        }
        if let Ok(Some(status)) = child.try_wait() {
            remove_agent_pid_file();
            let tail = read_last_agent_log_lines(8).unwrap_or_default().join("\n");
            let detail = if tail.is_empty() {
                format!("background node agent exited early with {status}")
            } else {
                format!("background node agent exited early with {status}:\n{tail}")
            };
            return Err(SwitchboardError::Upstream(detail));
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    reap_child(child);
    Err(SwitchboardError::Upstream(format!(
        "timed out waiting for Switchboard Node Agent at {health_url} (see {})",
        log_path.display()
    )))
}

/// Gracefully stop a detached background Switchboard Node Agent via `agent.pid`
/// verified with [`pid_matches_switchboard`] (`ORD-028`).
pub async fn stop_background_agent() -> Result<StopDaemonResult, SwitchboardError> {
    if let Some(pid) = read_agent_pid_file() {
        if pid != std::process::id() && pid_matches_switchboard(pid) {
            send_graceful_terminate(pid);
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if !pid_matches_switchboard(pid) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            remove_agent_pid_file();
            return Ok(StopDaemonResult {
                stopped: true,
                message: format!("Stopped Switchboard background Node Agent (PID {pid})."),
            });
        }
        remove_agent_pid_file();
    }

    Ok(StopDaemonResult {
        stopped: false,
        message: "No running Switchboard background Node Agent found.".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[test]
    fn png_256_has_valid_magic_ihdr_crc_adler32_and_iend() {
        // Verify CRC-32 IEEE against standard check value ("123456789" -> 0xCBF43926).
        assert_eq!(crc32_ieee_parts(b"123456789", &[]), 0xCBF4_3926);
        // Verify Adler-32 against standard check value ("Wikipedia" -> 0x11E60398).
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);

        let png = generate_icon_png_256();
        assert!(png.len() > 260_000, "256x256 stored RGBA PNG must hold full pixel data");
        assert_eq!(&png[0..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

        // Walk every chunk and verify CRC-32 + chunk structure.
        let mut cursor = 8usize;
        let mut saw_ihdr = false;
        let mut saw_idat = false;
        let mut saw_iend = false;
        let mut idat_bytes = Vec::new();

        while cursor < png.len() {
            let len = u32::from_be_bytes(png[cursor..cursor + 4].try_into().expect("len")) as usize;
            let chunk_type: [u8; 4] = png[cursor + 4..cursor + 8].try_into().expect("type");
            let data = &png[cursor + 8..cursor + 8 + len];
            let crc = u32::from_be_bytes(
                png[cursor + 8 + len..cursor + 12 + len]
                    .try_into()
                    .expect("crc"),
            );
            assert_eq!(
                crc,
                crc32_ieee_parts(&chunk_type, data),
                "CRC-32 mismatch for chunk {:?}",
                std::str::from_utf8(&chunk_type)
            );

            match &chunk_type {
                b"IHDR" => {
                    saw_ihdr = true;
                    assert_eq!(len, 13);
                    assert_eq!(u32::from_be_bytes(data[0..4].try_into().unwrap()), 256);
                    assert_eq!(u32::from_be_bytes(data[4..8].try_into().unwrap()), 256);
                    assert_eq!(data[8], 8); // 8-bit
                    assert_eq!(data[9], 6); // RGBA
                }
                b"IDAT" => {
                    saw_idat = true;
                    idat_bytes.extend_from_slice(data);
                }
                b"IEND" => {
                    saw_iend = true;
                    assert_eq!(len, 0);
                }
                _ => {}
            }
            cursor += 12 + len;
        }
        assert!(saw_ihdr && saw_idat && saw_iend);
        assert_eq!(cursor, png.len());

        // Verify zlib header & decode stored DEFLATE blocks + Adler-32.
        assert_eq!(&idat_bytes[0..2], &[0x78, 0x01]);
        let mut zpos = 2usize;
        let mut decoded = Vec::new();
        loop {
            let bfinal = idat_bytes[zpos];
            assert!(bfinal == 0x00 || bfinal == 0x01, "expected BTYPE=00 stored block");
            let blen = u16::from_le_bytes(idat_bytes[zpos + 1..zpos + 3].try_into().unwrap());
            let bnlen = u16::from_le_bytes(idat_bytes[zpos + 3..zpos + 5].try_into().unwrap());
            assert_eq!(blen, !bnlen);
            zpos += 5;
            decoded.extend_from_slice(&idat_bytes[zpos..zpos + usize::from(blen)]);
            zpos += usize::from(blen);
            if bfinal == 0x01 {
                break;
            }
        }
        let expected_adler = u32::from_be_bytes(idat_bytes[zpos..zpos + 4].try_into().unwrap());
        assert_eq!(zpos + 4, idat_bytes.len());
        assert_eq!(decoded.len(), 256 * (1 + 256 * 4));
        assert_eq!(adler32(&decoded), expected_adler);
    }

    #[test]
    fn ico_256_has_valid_22_byte_header_wrapping_png() {
        let png = generate_icon_png_256();
        let ico = generate_icon_ico_256();
        assert_eq!(ico.len(), 22 + png.len());
        // ICONDIR
        assert_eq!(&ico[0..6], &[0, 0, 1, 0, 1, 0]);
        // ICONDIRENTRY (256x256 encoded as 0,0; 1 plane; 32 bpp; size; offset 22)
        assert_eq!(&ico[6..14], &[0, 0, 0, 0, 1, 0, 32, 0]);
        assert_eq!(
            u32::from_le_bytes(ico[14..18].try_into().unwrap()) as usize,
            png.len()
        );
        assert_eq!(u32::from_le_bytes(ico[18..22].try_into().unwrap()), 22);
        assert_eq!(&ico[22..], png);
    }

    #[test]
    fn svg_and_web_manifest_are_well_formed() {
        assert!(ICON_SVG.contains("<svg "));
        assert!(ICON_SVG.contains("viewBox=\"0 0 256 256\""));
        assert!(!ICON_SVG.contains("height=\"auto\""));

        let parsed: serde_json::Value =
            serde_json::from_str(WEB_MANIFEST_JSON).expect("manifest JSON must parse");
        assert_eq!(parsed["name"], "InVRAM Switchboard");
        assert_eq!(parsed["display"], "standalone");
        assert_eq!(parsed["start_url"], "/ui");
        assert_eq!(parsed["icons"][0]["src"], "/icon-256.png");
        assert_eq!(parsed["icons"][1]["src"], "/icon.svg");
    }

    #[test]
    fn desktop_exec_escaping_and_3os_install_uninstall_in_tempdir() {
        let escaped = escape_desktop_exec_arg(r#"/opt/my "app"/$HOME/bin%1/switchboard"#)
            .expect("escape");
        assert_eq!(escaped, r#"/opt/my \"app\"/\$HOME/bin%%1/switchboard"#);
        assert!(escape_desktop_exec_arg("/tmp/bad\nexec").is_err());

        // Isolated temp directory (NEVER touches real $HOME!).
        let tmp_root = std::env::temp_dir().join(format!(
            "switchboard-desktop-app-test-{}",
            Uuid::new_v4()
        ));
        fs::create_dir_all(&tmp_root).expect("create tmp root");
        let fake_exe = tmp_root.join("source-switchboard-bin");
        fs::write(&fake_exe, b"#!/bin/sh\necho ok\n").expect("write fake exe");

        // Test Linux install/uninstall explicitly in tempdir.
        let linux_root = tmp_root.join("linux_home");
        install_linux_desktop_app_in_root(&linux_root, &fake_exe, false)
            .expect("install linux desktop app");
        let (l_bin, l_svg, l_png, l_desktop) = linux_paths(&linux_root);
        assert!(l_bin.is_file());
        assert!(l_svg.is_file());
        assert!(l_png.is_file());
        assert!(l_desktop.is_file());
        let desktop_txt = fs::read_to_string(&l_desktop).expect("read .desktop");
        assert!(desktop_txt.contains("StartupWMClass=invram-switchboard"));
        assert!(desktop_txt.contains("Terminal=false"));
        assert!(desktop_txt.contains("\" app\n"));

        // Verify public API with root_override + uninstall.
        let status = install_desktop_app(Some(&tmp_root.join("os_home")), Some(&fake_exe))
            .expect("install_desktop_app with root_override");
        assert!(status.ok);
        assert!(status.installed);
        assert!(status.binary_path.is_some());
        assert!(status.launcher_path.is_some());

        let after_uninstall = uninstall_desktop_app(Some(&tmp_root.join("os_home")))
            .expect("uninstall_desktop_app with root_override");
        assert!(after_uninstall.ok);
        assert!(!after_uninstall.installed);

        // Also test macOS & Windows layout helpers in tempdir.
        let mac_root = tmp_root.join("mac_home");
        install_macos_desktop_app_in_root(&mac_root, &fake_exe).expect("install macos bundle");
        let (_bundle, plist, m_bin, m_launcher, m_svg, m_png) = macos_paths(&mac_root);
        assert!(plist.is_file() && m_bin.is_file() && m_launcher.is_file() && m_svg.is_file() && m_png.is_file());
        let plist_txt = fs::read_to_string(&plist).expect("read Info.plist");
        assert!(plist_txt.contains("ai.invram.switchboard"));
        uninstall_macos_desktop_app_in_root(&mac_root);
        assert!(!plist.exists() && !m_bin.exists());

        let win_root = tmp_root.join("win_home");
        install_windows_desktop_app_in_root(Some(&win_root), &fake_exe, false)
            .expect("install windows files");
        let (w_bin, w_ico, _w_lnk) = windows_paths(Some(&win_root));
        assert!(w_bin.is_file() && w_ico.is_file());
        let ico_data = fs::read(&w_ico).expect("read ico");
        assert_eq!(&ico_data[0..6], &[0, 0, 1, 0, 1, 0]);
        uninstall_windows_desktop_app_in_root(Some(&win_root));
        assert!(!w_bin.exists() && !w_ico.exists());

        uninstall_linux_desktop_app_in_root(&linux_root);
        assert!(!l_desktop.exists() && !l_bin.exists());

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn url_validation_accepts_http_and_rejects_injection() {
        assert_eq!(
            validate_app_ui_url("http://127.0.0.1:8088/ui").expect("valid http"),
            "http://127.0.0.1:8088/ui"
        );
        assert_eq!(
            validate_app_ui_url("https://localhost:8443/ui").expect("valid https"),
            "https://localhost:8443/ui"
        );
        for bad in [
            "",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "http://127.0.0.1:8088/ui --gpu-sandbox",
            "http://127.0.0.1:8088/ui\nid",
            "http://127.0.0.1:8088/ui&calc.exe",
            "http://user:pass@127.0.0.1:8088/ui",
        ] {
            assert!(
                validate_app_ui_url(bad).is_err(),
                "expected URL rejection for `{bad}`"
            );
        }

        // Test-mode suppression guarantees zero real browser spawns.
        assert!(is_gui_app_suppressed());
        assert_eq!(
            open_standalone_app_window("http://127.0.0.1:8088/ui").expect("suppressed launch"),
            "suppressed-test-mode"
        );
    }

    #[tokio::test]
    async fn gateway_serves_icons_manifest_and_loopback_guarded_app_endpoints() {
        let app = crate::build_gateway_router(crate::GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            local_agent_url: "http://127.0.0.1:1".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });

        // Public icon & manifest assets.
        let svg_resp = app
            .clone()
            .oneshot(Request::builder().uri("/icon.svg").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(svg_resp.status(), StatusCode::OK);
        assert_eq!(
            svg_resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );

        let png_resp = app
            .clone()
            .oneshot(Request::builder().uri("/icon-256.png").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(png_resp.status(), StatusCode::OK);
        let png_bytes = png_resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&png_bytes[0..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

        let ico_resp = app
            .clone()
            .oneshot(Request::builder().uri("/favicon.ico").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ico_resp.status(), StatusCode::OK);

        let manifest_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/manifest.webmanifest")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(manifest_resp.status(), StatusCode::OK);

        // /api/app/status + /api/app/open-window + /api/app/install (suppressed safely).
        let status_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/app/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status_resp.status(), StatusCode::OK);
        let st: DesktopAppStatus = serde_json::from_slice(
            &status_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert!(st.ok);

        let open_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/app/open-window")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(open_resp.status(), StatusCode::OK);
        let open_json: serde_json::Value = serde_json::from_slice(
            &open_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(open_json["ok"], true);
        assert_eq!(open_json["launcher"], "suppressed-test-mode");

        // Non-loopback gateway MUST reject mutating /api/app/* with 403.
        let non_loopback_app = crate::build_gateway_router(crate::GatewayServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8088,
            local_agent_url: "http://127.0.0.1:1".to_string(),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });
        for path in ["/api/app/install", "/api/app/open-window", "/api/app/quit"] {
            let resp = non_loopback_app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "expected 403 on {path}");
        }
    }

    #[tokio::test]
    async fn api_app_quit_unloads_local_workers_and_triggers_shutdown_notify() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use axum::routing::post;
        use switchboard_core::agent_api::{UnloadRequest, WorkerInfo, WorkerState};
        use switchboard_core::invram_flags::EngramSelection;
        use switchboard_core::provider::{ProviderCapabilities, ProviderKind};
        use tokio::net::TcpListener;

        let unloaded_flag = Arc::new(AtomicBool::new(false));
        let flag_clone = Arc::clone(&unloaded_flag);
        let mock_agent = axum::Router::new().route(
            "/agent/unload",
            post(move |Json(req): Json<UnloadRequest>| {
                let flag = Arc::clone(&flag_clone);
                async move {
                    if req.worker_id == "w-local-quit-test" {
                        flag.store(true, Ordering::SeqCst);
                    }
                    Json(json!({ "worker_id": req.worker_id, "unloaded": true }))
                }
            }),
        );
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let agent_port = listener.local_addr().unwrap().port();
        let agent_task = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_agent).await;
        });

        let state = GatewayState::new(crate::GatewayServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8088,
            local_agent_url: format!("http://127.0.0.1:{agent_port}"),
            local_agent_token: None,
            grace_queue_timeout_secs: 5,
            ui_html: "",
        });
        state.register_worker(
            "local",
            &WorkerInfo {
                worker_id: "w-local-quit-test".to_string(),
                provider: ProviderKind::InvramNative,
                model_name: "demo".to_string(),
                model_path: "/models/demo.g8d".to_string(),
                slot: None,
                gpu_index: 0,
                gpu_indices: Vec::new(),
                host: "127.0.0.1".to_string(),
                port: 18100,
                pid: Some(42),
                state: WorkerState::Healthy,
                engram: EngramSelection::None,
                engram_gpu_vram_mib: 0,
                max_seq_len: 32768,
                mtp_enabled: false,
                thinking_enabled: true,
                capabilities: ProviderCapabilities::default(),
                vram_weights_mib: 1024.0,
                vram_kv_mib: 128.0,
                uva_host_mib: 0.0,
                queue_depth: 0,
                in_flight: 0,
                tok_per_sec: None,
                ttft_ms: None,
                started_at_ms: 1,
                last_error: None,
            },
            false,
        );

        let notify = state.shutdown_notify();
        let waiter = notify.notified();
        let app = crate::build_gateway_router_with_state(state);

        let resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/app/quit")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            unloaded_flag.load(Ordering::SeqCst),
            "POST /api/app/quit must unload local workers before shutting down"
        );
        tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("shutdown_notify must fire after 120ms delay");

        agent_task.abort();
    }

    #[test]
    fn seed_chromium_app_preferences_handles_fresh_and_existing_profiles() {
        let tmp_root = std::env::temp_dir().join(format!(
            "switchboard-chromium-prefs-test-{}",
            Uuid::new_v4()
        ));

        // 1. Fresh empty profile directory.
        let fresh_profile = tmp_root.join("fresh");
        seed_chromium_app_preferences(&fresh_profile).expect("seed fresh chromium prefs");
        let fresh_default = fresh_profile.join("Default");
        let fresh_prefs_path = fresh_default.join("Preferences");
        assert!(fresh_default.is_dir());
        assert!(fresh_prefs_path.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&fresh_default).unwrap().permissions().mode() & 0o777;
            let file_mode = fs::metadata(&fresh_prefs_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }

        let fresh_json: serde_json::Value =
            serde_json::from_slice(&fs::read(&fresh_prefs_path).unwrap()).unwrap();
        assert_eq!(fresh_json["credentials_enable_service"], json!(false));
        assert_eq!(fresh_json["credentials_enable_autosignin"], json!(false));
        assert_eq!(
            fresh_json["profile"]["password_manager_enabled"],
            json!(false)
        );
        assert_eq!(
            fresh_json["profile"]["password_manager_leak_detection"],
            json!(false)
        );
        assert_eq!(fresh_json["autofill"]["profile_enabled"], json!(false));
        assert_eq!(fresh_json["autofill"]["credit_card_enabled"], json!(false));
        assert_eq!(fresh_json["translate"]["enabled"], json!(false));

        // 2. Pre-existing Default/Preferences JSON file (preserve unrelated keys while overriding all 7 flags).
        let existing_profile = tmp_root.join("existing");
        let existing_default = existing_profile.join("Default");
        fs::create_dir_all(&existing_default).unwrap();
        let existing_prefs_path = existing_default.join("Preferences");
        let pre_existing = json!({
            "credentials_enable_service": true,
            "credentials_enable_autosignin": true,
            "custom_top_level": "keep-me",
            "browser": {
                "window_placement": { "width": 1380, "height": 900 }
            },
            "profile": {
                "name": "Switchboard",
                "password_manager_enabled": true,
                "password_manager_leak_detection": true
            },
            "autofill": {
                "last_version_deduped": 120,
                "profile_enabled": true,
                "credit_card_enabled": true
            },
            "translate": {
                "enabled": true,
                "recent_target": "en"
            }
        });
        fs::write(
            &existing_prefs_path,
            serde_json::to_vec_pretty(&pre_existing).unwrap(),
        )
        .unwrap();

        seed_chromium_app_preferences(&existing_profile).expect("merge existing chromium prefs");
        let merged: serde_json::Value =
            serde_json::from_slice(&fs::read(&existing_prefs_path).unwrap()).unwrap();
        assert_eq!(merged["credentials_enable_service"], json!(false));
        assert_eq!(merged["credentials_enable_autosignin"], json!(false));
        assert_eq!(merged["profile"]["password_manager_enabled"], json!(false));
        assert_eq!(
            merged["profile"]["password_manager_leak_detection"],
            json!(false)
        );
        assert_eq!(merged["autofill"]["profile_enabled"], json!(false));
        assert_eq!(merged["autofill"]["credit_card_enabled"], json!(false));
        assert_eq!(merged["translate"]["enabled"], json!(false));

        // Unrelated top-level and nested keys MUST be preserved.
        assert_eq!(merged["custom_top_level"], json!("keep-me"));
        assert_eq!(merged["browser"]["window_placement"]["width"], json!(1380));
        assert_eq!(merged["profile"]["name"], json!("Switchboard"));
        assert_eq!(merged["autofill"]["last_version_deduped"], json!(120));
        assert_eq!(merged["translate"]["recent_target"], json!("en"));

        // 3. Corrupt non-JSON Preferences file recovers cleanly without failing.
        let corrupt_profile = tmp_root.join("corrupt");
        let corrupt_default = corrupt_profile.join("Default");
        fs::create_dir_all(&corrupt_default).unwrap();
        fs::write(corrupt_default.join("Preferences"), b"{not valid json").unwrap();
        seed_chromium_app_preferences(&corrupt_profile).expect("recover corrupt prefs");
        let recovered: serde_json::Value =
            serde_json::from_slice(&fs::read(corrupt_default.join("Preferences")).unwrap())
                .unwrap();
        assert_eq!(recovered["credentials_enable_service"], json!(false));
        assert_eq!(recovered["translate"]["enabled"], json!(false));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn pid_matches_switchboard_skips_self_pid_and_checks_comm_or_argv0_basename() {
        // Must NEVER match our own PID or PID 0 (prevents stale PID self-signaling).
        assert!(!pid_matches_switchboard(std::process::id()));
        assert!(!pid_matches_switchboard(0));

        // Linux /proc/<pid>/comm and argv[0] basename verification.
        assert!(linux_proc_matches_switchboard(Some("switchboard\n"), None));
        assert!(linux_proc_matches_switchboard(
            Some("invram-switchbo\n"),
            Some(b"/home/user/.local/bin/invram-switchboard\0up\0--port\08088\0"),
        ));
        // Arbitrary later argument containing "switchboard" MUST NOT match.
        assert!(!linux_proc_matches_switchboard(
            Some("vim\n"),
            Some(b"/usr/bin/vim\0/tmp/invram-switchboard/README.md\0"),
        ));
        // Parent directory containing "switchboard" MUST NOT match an unrelated executable basename.
        assert!(!linux_proc_matches_switchboard(
            Some("cat\n"),
            Some(b"/opt/invram-switchboard/bin/cat\0/etc/hosts\0"),
        ));
        assert!(!linux_proc_matches_switchboard(None, Some(b"")));
        assert!(!linux_proc_matches_switchboard(None, None));
    }
}
