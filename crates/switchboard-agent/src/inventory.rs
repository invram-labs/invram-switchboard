//! Allow-listed model and Engram inventory scanner (`REQ-11`, `REQ-12`, `ORD-013`).
//!
//! Every returned model or Engram path is verified through [`AgentPathGuards`]
//! so symlinks or directory entries escaping the allow-listed roots are never
//! exposed.
//!
//! Container inspection for `.g8d` files reads ONLY the public 16-byte `G8D1`
//! framing (`magic`, `flags`, `hdr_len <= 16 MiB`) and JSON `tensors[*].nbytes`
//! to separate GPU-resident weights from CPU-mmap'd token embeddings.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use switchboard_core::agent_api::{AgentInventoryResponse, DiscoveredEngram, DiscoveredModel};
use switchboard_core::invram_flags::{EngramMode, EngramSelection};
use switchboard_core::provider::ProviderKind;

use crate::providers::looks_like_vision_model;
use crate::security::{resolve_invram_binary, AgentPathGuards};

const MAX_SCAN_DEPTH: usize = 4;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const MAX_G8D_HEADER_BYTES: u64 = 16 * 1024 * 1024;
/// Engram tables up to 4 GiB default to `ram` mode; larger tables default to `nvme`.
const RAM_RECOMMENDED_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Scan allow-listed `model_dirs` and `engram_dirs` and return discovered `.g8d`
/// packs, HuggingFace/Safetensors/MLX directories, Engram `.bin` cartridges, and
/// available local providers.
#[must_use]
pub fn scan_inventory(
    guards: &AgentPathGuards,
    invram_bin: Option<&Path>,
    max_layers_override: Option<u32>,
) -> AgentInventoryResponse {
    let mut models = Vec::new();
    let mut visited_model_dirs = HashSet::new();
    let mut seen_models = HashSet::new();

    for root in &guards.model_roots() {
        scan_model_dir(
            root,
            0,
            guards,
            max_layers_override,
            &mut visited_model_dirs,
            &mut seen_models,
            &mut models,
        );
    }

    let mut engrams = Vec::new();
    let mut visited_engram_dirs = HashSet::new();
    let mut seen_engrams = HashSet::new();

    for root in &guards.engram_roots() {
        scan_engram_dir(
            root,
            0,
            guards,
            &mut visited_engram_dirs,
            &mut seen_engrams,
            &mut engrams,
        );
    }

    models.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    engrams.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));

    let mut available_providers = Vec::new();
    if resolve_invram_binary(invram_bin).is_ok() {
        available_providers.push(ProviderKind::InvramNative);
    }

    AgentInventoryResponse {
        models,
        engrams,
        available_providers,
    }
}

/// Compute GPU-resident weight bytes for a `.g8d` file or `.g8d` pack directory.
///
/// For a regular file beginning with `b"G8D1"` (`[4B magic, u32 LE flags, u64 LE hdr_len]`
/// with `0 < hdr_len <= 16 MiB`), reads ONLY the `hdr_len` JSON header bytes and
/// sums `nbytes` across all entries in `tensors` EXCEPT CPU-mmap'd token embeddings
/// (`embed.weight`, `embed_tokens.weight`, `model.embed_tokens.weight`, or
/// `*.embed_tokens.weight`). Falls back to on-disk file length for non-`G8D1`
/// files or malformed headers. For pack directories, sums across direct `.g8d` files.
#[must_use]
pub fn compute_g8d_gpu_weight_bytes(path: &Path) -> u64 {
    if path.is_file() {
        if let Some(gpu_bytes) = parse_g8d_header_gpu_bytes(path) {
            return gpu_bytes;
        }
        return fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }

    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && has_extension_ci(&p, "g8d") {
            total = total.saturating_add(compute_g8d_gpu_weight_bytes(&p));
        }
    }
    total
}

fn parse_g8d_header_gpu_bytes(path: &Path) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut prefix = [0u8; 16];
    file.read_exact(&mut prefix).ok()?;
    if &prefix[0..4] != b"G8D1" {
        return None;
    }
    let _flags = u32::from_le_bytes(prefix[4..8].try_into().ok()?);
    let hdr_len = u64::from_le_bytes(prefix[8..16].try_into().ok()?);
    if hdr_len == 0 || hdr_len > MAX_G8D_HEADER_BYTES {
        return None;
    }
    let file_len = file.metadata().ok()?.len();
    if file_len < 16u64.saturating_add(hdr_len) {
        return None;
    }

    let mut hdr_buf = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_buf).ok()?;

    let parsed: serde_json::Value = serde_json::from_slice(&hdr_buf).ok()?;
    let tensors = parsed.get("tensors")?.as_object()?;

    let mut sum = 0u64;
    for (key, meta) in tensors {
        if is_cpu_mmap_embedding_tensor(key) {
            continue;
        }
        if let Some(nbytes) = meta.get("nbytes").and_then(serde_json::Value::as_u64) {
            sum = sum.saturating_add(nbytes);
        }
    }

    (sum > 0).then_some(sum)
}

fn is_cpu_mmap_embedding_tensor(key: &str) -> bool {
    key == "embed.weight"
        || key == "embed_tokens.weight"
        || key == "model.embed_tokens.weight"
        || key.ends_with(".embed_tokens.weight")
}

/// Sum on-disk bytes of all direct `*.safetensors` regular files in `canonical_dir`.
#[must_use]
pub fn compute_safetensors_dir_bytes(canonical_dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(canonical_dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && has_extension_ci(&p, "safetensors") {
            total = total.saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
        }
    }
    total
}

/// Returns `true` if `canonical_path` is a `.g8d` file or a directory containing
/// at least one direct `.g8d` file.
#[must_use]
pub fn is_g8d_model_path(canonical_path: &Path) -> bool {
    if canonical_path.is_file() {
        return has_extension_ci(canonical_path, "g8d");
    }
    if canonical_path.is_dir() {
        if let Ok(entries) = fs::read_dir(canonical_path) {
            return entries.flatten().any(|e| {
                let p = e.path();
                p.is_file() && has_extension_ci(&p, "g8d")
            });
        }
    }
    false
}

/// Estimate model GPU weight footprint in MiB from a canonical `.g8d` file or
/// model directory, using `G8D1` header GPU tensor accounting and applying
/// optional `SWITCHBOARD_INVRAM_MAX_LAYERS` scaling.
#[must_use]
pub fn estimate_model_weights_mib(canonical_path: &Path, max_layers_override: Option<u32>) -> u64 {
    let bytes = compute_g8d_gpu_weight_bytes(canonical_path);
    let file_mib = bytes.div_ceil(BYTES_PER_MIB).max(256);

    if let Some(layers) = max_layers_override.filter(|&n| n > 0) {
        file_mib
            .saturating_mul(u64::from(layers))
            .saturating_div(64)
            .max(1536)
    } else {
        file_mib
    }
}

/// Estimate `.g8d` tiered KV cache GPU footprint in MiB for `max_seq_len`,
/// scaled proportionally only when `SWITCHBOARD_INVRAM_MAX_LAYERS` is active.
#[must_use]
pub fn estimate_kv_cache_mib(max_seq_len: u32, max_layers_override: Option<u32>) -> u64 {
    let base_kv: u64 = match max_seq_len {
        0..=4096 => 32,
        4097..=16_384 => 64,
        16_385..=32_768 => 96,
        32_769..=65_536 => 128,
        65_537..=262_144 => 160,
        _ => 192,
    };
    if let Some(layers) = max_layers_override.filter(|&n| n > 0) {
        base_kv
            .saturating_mul(u64::from(layers))
            .saturating_div(64)
            .max(16)
    } else {
        base_kv
    }
}

/// Read optional operator override `SWITCHBOARD_INVRAM_MAX_LAYERS=<N>` (`N > 0`).
#[must_use]
pub fn read_max_layers_override() -> Option<u32> {
    std::env::var("SWITCHBOARD_INVRAM_MAX_LAYERS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
}

fn scan_model_dir(
    dir: &Path,
    depth: usize,
    guards: &AgentPathGuards,
    max_layers_override: Option<u32>,
    visited_dirs: &mut HashSet<PathBuf>,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<DiscoveredModel>,
) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    let Ok(canon_dir) = fs::canonicalize(dir) else {
        return;
    };
    if !visited_dirs.insert(canon_dir) {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    let mut has_tokenizer = false;
    let mut has_config_json = false;
    let mut has_gguf = false;
    let mut g8d_files = Vec::new();
    let mut safetensors_files = Vec::new();
    let mut subdirs = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }

        // Skip HuggingFace cache internals early without canonicalizing blobs.
        if matches!(name_str.as_ref(), "blobs" | "refs" | ".no_exist") && path.is_dir() {
            continue;
        }

        let Ok(canonical) = guards.resolve_model(&path) else {
            continue;
        };

        if canonical.is_dir() {
            subdirs.push(canonical);
        } else if canonical.is_file() {
            if name_str == "tokenizer.json" || name_str == "tekken.json" {
                has_tokenizer = true;
            }
            if name_str == "config.json" {
                has_config_json = true;
            }
            if has_extension_ci(&canonical, "g8d") {
                g8d_files.push(canonical);
            } else if has_extension_ci(&canonical, "safetensors") {
                safetensors_files.push(canonical);
            } else if has_extension_ci(&canonical, "gguf") {
                has_gguf = true;
            }
        }
    }

    // Deduplicated `.g8d` pack directory: when a dir qualifies as a single `.g8d` pack
    // (1 `.g8d` + tokenizer, or multi-shard `.g8d` files sharing a base prefix), register
    // ONLY the pack directory and do NOT emit its inner `.g8d` files as duplicates.
    let is_single_g8d_pack =
        (g8d_files.len() == 1 && has_tokenizer) || are_sharded_g8d_files(&g8d_files);
    if is_single_g8d_pack {
        if let Ok(canonical_dir) = guards.resolve_model(dir) {
            if seen.insert(canonical_dir.clone()) {
                let explicit_name = if depth == 0 && g8d_files.len() == 1 {
                    g8d_files[0]
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .map(ToOwned::to_owned)
                } else {
                    None
                };
                out.push(build_discovered_model(
                    &canonical_dir,
                    explicit_name,
                    max_layers_override,
                ));
            }
        }
    } else {
        // Standalone `.g8d` file(s) outside a single pack directory.
        for g8d in &g8d_files {
            if seen.insert(g8d.clone()) {
                out.push(build_discovered_model(g8d, None, max_layers_override));
            }
        }

        // Universal Safetensors / HuggingFace / MLX directory discovery
        // (`config.json` + at least one `*.safetensors`, skipping dirs with `.g8d`/`.gguf`).
        if g8d_files.is_empty() && has_config_json && !safetensors_files.is_empty() && !has_gguf {
            if let Ok(canonical_dir) = guards.resolve_model(dir) {
                if seen.insert(canonical_dir.clone()) {
                    out.push(build_discovered_safetensors_model(
                        &canonical_dir,
                        &safetensors_files,
                    ));
                }
            }
        }
    }

    for sub in subdirs {
        scan_model_dir(
            &sub,
            depth + 1,
            guards,
            max_layers_override,
            visited_dirs,
            seen,
            out,
        );
    }
}

fn scan_engram_dir(
    dir: &Path,
    depth: usize,
    guards: &AgentPathGuards,
    visited_dirs: &mut HashSet<PathBuf>,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<DiscoveredEngram>,
) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    let Ok(canon_dir) = fs::canonicalize(dir) else {
        return;
    };
    if !visited_dirs.insert(canon_dir) {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }

        if path.is_dir() {
            if matches!(name_str.as_ref(), "blobs" | "refs" | ".no_exist") {
                continue;
            }
            if let Ok(canon_dir) = fs::canonicalize(&path) {
                if guards
                    .engram_roots()
                    .iter()
                    .any(|r| canon_dir.starts_with(r))
                {
                    scan_engram_dir(&canon_dir, depth + 1, guards, visited_dirs, seen, out);
                }
            }
            continue;
        }

        if !has_extension_ci(&path, "bin") {
            continue;
        }

        if !looks_like_engram_file(&path, &name_str) {
            continue;
        }

        let sel = EngramSelection::File {
            path: path.clone(),
            mode: EngramMode::Ram,
        };
        let Ok(EngramSelection::File {
            path: canonical, ..
        }) = guards.resolve_engram(&sel)
        else {
            continue;
        };

        if !seen.insert(canonical.clone()) {
            continue;
        }

        let size_bytes = fs::metadata(&canonical).map(|m| m.len()).unwrap_or(0);
        let recommended_mode = if size_bytes <= RAM_RECOMMENDED_THRESHOLD_BYTES {
            EngramMode::Ram
        } else {
            EngramMode::Nvme
        };

        let stem = canonical
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("engram")
            .to_string();

        out.push(DiscoveredEngram {
            id: sanitize_id(&stem),
            name: stem,
            path: canonical.display().to_string(),
            size_bytes,
            recommended_mode,
        });
    }
}

fn build_discovered_model(
    canonical_path: &Path,
    explicit_name: Option<String>,
    max_layers_override: Option<u32>,
) -> DiscoveredModel {
    let base_name = explicit_name.unwrap_or_else(|| {
        canonical_path
            .file_stem()
            .or_else(|| canonical_path.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    });
    let id = sanitize_id(&base_name);
    let name = match max_layers_override.filter(|&n| n > 0) {
        Some(n) => format!("{base_name} [DEV {n}L cap]"),
        None => base_name.clone(),
    };
    let size_bytes = compute_model_bytes(canonical_path);
    let estimated_vram_mib = estimate_model_weights_mib(canonical_path, max_layers_override);
    let supports_vision = looks_like_vision_model(&base_name);

    DiscoveredModel {
        id,
        name,
        path: canonical_path.display().to_string(),
        provider: ProviderKind::InvramNative,
        size_bytes,
        estimated_vram_mib,
        supports_engram: true,
        supports_vision,
        supports_tools: true,
    }
}

fn build_discovered_safetensors_model(
    canonical_dir: &Path,
    safetensors_files: &[PathBuf],
) -> DiscoveredModel {
    let name = format_safetensors_display_name(canonical_dir);
    let mut size_bytes = 0u64;
    for file in safetensors_files {
        size_bytes = size_bytes.saturating_add(fs::metadata(file).map(|m| m.len()).unwrap_or(0));
    }
    let estimated_vram_mib = size_bytes.div_ceil(BYTES_PER_MIB).max(256);
    let provider = if cfg!(target_os = "macos") {
        ProviderKind::Mlx
    } else {
        ProviderKind::Vllm
    };

    DiscoveredModel {
        id: sanitize_id(&name),
        name: name.clone(),
        path: canonical_dir.display().to_string(),
        provider,
        size_bytes,
        estimated_vram_mib,
        supports_engram: false,
        supports_vision: looks_like_vision_model(&name),
        supports_tools: true,
    }
}

/// Format HuggingFace cache snapshot directories (`models--ORG--REPO/snapshots/<rev>`)
/// cleanly as `ORG/REPO`, falling back to the directory basename.
fn format_safetensors_display_name(canonical_dir: &Path) -> String {
    if let Some(parent) = canonical_dir.parent() {
        if parent
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == "snapshots")
        {
            if let Some(repo_dir) = parent
                .parent()
                .and_then(|gp| gp.file_name())
                .and_then(|s| s.to_str())
            {
                if let Some(rest) = repo_dir.strip_prefix("models--") {
                    if let Some((org, repo)) = rest.split_once("--") {
                        if !org.is_empty() && !repo.is_empty() {
                            return format!("{org}/{repo}");
                        }
                    }
                }
            }
        }
    }

    canonical_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("safetensors-model")
        .to_string()
}

fn compute_model_bytes(canonical_path: &Path) -> u64 {
    if canonical_path.is_file() {
        return fs::metadata(canonical_path).map(|m| m.len()).unwrap_or(0);
    }
    let Ok(entries) = fs::read_dir(canonical_path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && has_extension_ci(&p, "g8d") {
            total = total.saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
        }
    }
    total
}

fn looks_like_engram_file(path: &Path, file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.starts_with("engram") || lower.contains("engram") {
        return true;
    }
    // Accept `<stem>.bin` paired with `<stem>_meta.json` or `meta.json`.
    if let (Some(parent), Some(stem)) = (path.parent(), path.file_stem().and_then(|s| s.to_str())) {
        if parent.join(format!("{stem}_meta.json")).is_file()
            || parent.join("engram_meta.json").is_file()
        {
            return true;
        }
        // Also accept any `.bin` inside a directory named `*engram*`.
        if let Some(dir_name) = parent.file_name().and_then(|s| s.to_str()) {
            if dir_name.to_ascii_lowercase().contains("engram") {
                return true;
            }
        }
    }
    false
}

fn strip_trailing_ascii_digits(s: &str) -> Option<&str> {
    let trimmed = s.trim_end_matches(|c: char| c.is_ascii_digit());
    (trimmed.len() < s.len()).then_some(trimmed)
}

fn parse_g8d_shard_prefix(stem_lower: &str) -> Option<&str> {
    let before = strip_trailing_ascii_digits(stem_lower)?;

    let prefix = if let Some(before_of) = before.strip_suffix("-of-") {
        strip_trailing_ascii_digits(before_of)?.strip_suffix('-')?
    } else if let Some(before_of) = before.strip_suffix("_of_") {
        strip_trailing_ascii_digits(before_of)?.strip_suffix('_')?
    } else {
        [
            "-part-",
            "_part_",
            "-part",
            "_part",
            ".part",
            "-shard-",
            "_shard_",
            "-shard",
            "_shard",
            ".shard",
        ]
        .into_iter()
        .find_map(|sep| before.strip_suffix(sep))?
    };

    (!prefix.is_empty()).then_some(prefix)
}

fn are_sharded_g8d_files(files: &[PathBuf]) -> bool {
    if files.len() < 2 {
        return false;
    }
    let mut shared_prefix: Option<String> = None;
    let mut seen_stems = HashSet::with_capacity(files.len());
    for path in files {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            return false;
        };
        let stem_lower = stem.to_lowercase();
        let Some(prefix) = parse_g8d_shard_prefix(&stem_lower) else {
            return false;
        };
        match &shared_prefix {
            None => shared_prefix = Some(prefix.to_string()),
            Some(expected) if expected == prefix => {}
            Some(_) => return false,
        }
        if !seen_stems.insert(stem_lower) {
            return false;
        }
    }
    shared_prefix.is_some()
}

fn has_extension_ci(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(expected))
}

fn sanitize_id(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn write_mock_g8d(path: &Path, header_json: &str, trailing_bytes: usize) {
        let hdr = header_json.as_bytes();
        let mut f = File::create(path).expect("create mock g8d");
        f.write_all(b"G8D1").expect("magic");
        f.write_all(&0u32.to_le_bytes()).expect("flags");
        f.write_all(&(hdr.len() as u64).to_le_bytes())
            .expect("hdr_len");
        f.write_all(hdr).expect("hdr");
        f.write_all(&vec![0u8; trailing_bytes]).expect("payload");
    }

    #[test]
    fn g8d1_header_gpu_weight_bytes_excludes_cpu_mmap_embeddings() {
        let dir = TempDir::new().expect("dir");
        let file = dir.path().join("Qwen4-27B-Dense-12GB-1M.g8d");
        let header = r#"{
            "tensors": {
                "model.embed_tokens.weight": { "nbytes": 2500000000 },
                "embed_tokens.weight": { "nbytes": 100000000 },
                "embed.weight": { "nbytes": 50000000 },
                "layers.0.attn.weight": { "nbytes": 6000000000 },
                "layers.1.mlp.weight": { "nbytes": 6390000000 }
            }
        }"#;
        write_mock_g8d(&file, header, 128);

        let gpu_bytes = compute_g8d_gpu_weight_bytes(&file);
        assert_eq!(gpu_bytes, 12_390_000_000);
        let mib = estimate_model_weights_mib(&file, None);
        assert_eq!(mib, 12_390_000_000u64.div_ceil(BYTES_PER_MIB));
    }

    #[test]
    fn tiered_kv_cache_estimates_match_piecewise_schedule_and_dev_cap() {
        assert_eq!(estimate_kv_cache_mib(4096, None), 32);
        assert_eq!(estimate_kv_cache_mib(16384, None), 64);
        assert_eq!(estimate_kv_cache_mib(32768, None), 96);
        assert_eq!(estimate_kv_cache_mib(65536, None), 128);
        assert_eq!(estimate_kv_cache_mib(262144, None), 160);
        assert_eq!(estimate_kv_cache_mib(1_048_576, None), 192);

        // Scaled with dev layer override, minimum 16 MiB.
        assert_eq!(estimate_kv_cache_mib(4096, Some(4)), 16);
        assert_eq!(estimate_kv_cache_mib(1_048_576, Some(32)), 96);
    }

    #[test]
    fn pack_dir_deduplicates_inner_g8d_and_uses_stem_at_root_depth() {
        let root = TempDir::new().expect("root");
        fs::write(root.path().join("tokenizer.json"), b"{}").expect("tokenizer");
        write_mock_g8d(
            &root.path().join("Qwen4-27B-Dense-12GB-1M.g8d"),
            r#"{"tensors":{"layers.0.w":{"nbytes":536870912}}}"#,
            64,
        );

        let guards = AgentPathGuards::new(vec![root.path().to_path_buf()], Vec::new(), None);
        let inv = scan_inventory(&guards, None, None);

        // Exactly ONE entry (no duplicate for inner .g8d file), named after stem at depth 0.
        assert_eq!(inv.models.len(), 1);
        assert_eq!(inv.models[0].name, "Qwen4-27B-Dense-12GB-1M");
        assert_eq!(
            inv.models[0].path,
            fs::canonicalize(root.path()).expect("canon").display().to_string()
        );

        // With dev max_layers override, model name carries `[DEV <N>L cap]`.
        let inv_cap = scan_inventory(&guards, None, Some(4));
        assert_eq!(inv_cap.models.len(), 1);
        assert_eq!(inv_cap.models[0].name, "Qwen4-27B-Dense-12GB-1M [DEV 4L cap]");
    }

    #[test]
    fn inventory_discovers_hf_cache_safetensors_and_skips_blobs_dir() {
        let hub = TempDir::new().expect("hub");
        let snapshot = hub
            .path()
            .join("models--Qwen--Qwen2.5-7B-Instruct")
            .join("snapshots")
            .join("abcdef123456");
        fs::create_dir_all(&snapshot).expect("snapshot dir");
        fs::write(snapshot.join("config.json"), b"{}").expect("config");
        fs::write(snapshot.join("model-00001.safetensors"), vec![0u8; 4096]).expect("st1");
        fs::write(snapshot.join("model-00002.safetensors"), vec![0u8; 4096]).expect("st2");

        // Blobs directory should be skipped completely.
        let blobs = hub
            .path()
            .join("models--Qwen--Qwen2.5-7B-Instruct")
            .join("blobs");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::write(blobs.join("config.json"), b"{}").expect("blob config");
        fs::write(blobs.join("fake.safetensors"), vec![0u8; 1024]).expect("blob st");

        let guards = AgentPathGuards::new(vec![hub.path().to_path_buf()], Vec::new(), None);
        let inv = scan_inventory(&guards, None, None);

        assert_eq!(inv.models.len(), 1);
        assert_eq!(inv.models[0].name, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(inv.models[0].size_bytes, 8192);
        assert!(!inv.models[0].supports_engram);
        let expected_provider = if cfg!(target_os = "macos") {
            ProviderKind::Mlx
        } else {
            ProviderKind::Vllm
        };
        assert_eq!(inv.models[0].provider, expected_provider);
    }

    #[test]
    fn inventory_scans_models_and_engrams_and_excludes_escaped_symlinks() {
        let models_dir = TempDir::new().expect("models dir");
        let engrams_dir = TempDir::new().expect("engrams dir");
        let outside_dir = TempDir::new().expect("outside dir");

        let pack_dir = models_dir.path().join("demo-coder-pack");
        fs::create_dir_all(&pack_dir).expect("pack dir");
        fs::write(pack_dir.join("tokenizer.json"), b"{}").expect("tokenizer");
        fs::write(pack_dir.join("weights.g8d"), vec![0u8; 4096]).expect("weights");

        fs::write(engrams_dir.path().join("engram_coding.bin"), vec![1u8; 2048]).expect("engram");
        fs::write(outside_dir.path().join("secret.g8d"), vec![2u8; 1024]).expect("outside");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(
                outside_dir.path().join("secret.g8d"),
                models_dir.path().join("escaped.g8d"),
            )
            .expect("symlink");
        }

        let guards = AgentPathGuards::new(
            vec![models_dir.path().to_path_buf()],
            vec![engrams_dir.path().to_path_buf()],
            None,
        );
        let inv = scan_inventory(&guards, None, None);

        assert_eq!(inv.models.len(), 1);
        assert_eq!(inv.models[0].name, "demo-coder-pack");
        assert!(!inv.models.iter().any(|m| m.name.contains("secret")));
        assert!(!inv.models.iter().any(|m| m.name.contains("escaped")));
        assert_eq!(inv.engrams.len(), 1);
        assert_eq!(inv.engrams[0].name, "engram_coding");
        assert_eq!(inv.engrams[0].recommended_mode, EngramMode::Ram);
    }

    #[test]
    fn max_layers_override_scales_preflight_weight_estimate() {
        let dir = TempDir::new().expect("dir");
        let file = dir.path().join("big.g8d");
        fs::write(&file, vec![0u8; 1024]).expect("file");
        let scaled = estimate_model_weights_mib(&file, Some(8));
        assert_eq!(scaled, 1536);
    }

    #[test]
    fn g8d1_truncated_file_claiming_max_header_rejects_without_oom() {
        let dir = TempDir::new().expect("dir");
        let file = dir.path().join("truncated.g8d");
        let mut f = File::create(&file).expect("create");
        f.write_all(b"G8D1").expect("magic");
        f.write_all(&0u32.to_le_bytes()).expect("flags");
        f.write_all(&MAX_G8D_HEADER_BYTES.to_le_bytes())
            .expect("hdr_len");
        f.write_all(&[0u8; 4]).expect("short payload"); // 20 bytes total
        drop(f);

        assert_eq!(parse_g8d_header_gpu_bytes(&file), None);
        assert_eq!(compute_g8d_gpu_weight_bytes(&file), 20);
    }

    fn write_sized_g8d_header(path: &Path, weight_mib: u64) {
        let nbytes = weight_mib * BYTES_PER_MIB;
        let header = format!(r#"{{"tensors":{{"blk.0.weight":{{"nbytes":{nbytes}}}}}}}"#);
        write_mock_g8d(path, &header, 0);
    }

    #[test]
    fn independent_g8d_files_in_one_folder_stay_separately_selectable() {
        for (separate_folders, with_stray_tokenizer) in [(false, false), (false, true), (true, false)] {
            let root = TempDir::new().expect("root");
            if with_stray_tokenizer {
                fs::write(root.path().join("tokenizer.json"), b"{}").expect("stray tokenizer");
            }
            for (stem, mib) in [
                ("Compass-3B", 512),
                ("Compass-7B", 3200),
                ("Compass-32B", 14500),
            ] {
                let dir = if separate_folders {
                    root.path().join(stem)
                } else {
                    root.path().to_path_buf()
                };
                fs::create_dir_all(&dir).expect("dir");
                write_sized_g8d_header(&dir.join(format!("{stem}.g8d")), mib);
            }

            let guards = AgentPathGuards::new(vec![root.path().to_path_buf()], Vec::new(), None);
            let inv = scan_inventory(&guards, None, None);
            assert_eq!(inv.models.len(), 3);
            let mut sizes: Vec<u64> = inv.models.iter().map(|m| m.estimated_vram_mib).collect();
            sizes.sort_unstable();
            assert_eq!(sizes, vec![512, 3200, 14500]);
        }
    }

    #[test]
    fn single_pack_and_multi_shard_g8d_files_group_cleanly() {
        // 1. Single `.g8d` + `tokenizer.json` in a subdirectory -> 1 deduplicated pack entry.
        let root = TempDir::new().expect("root");
        let single_pack = root.path().join("Compass-7B-Pack");
        fs::create_dir_all(&single_pack).expect("single pack dir");
        fs::write(single_pack.join("tokenizer.json"), b"{}").expect("tokenizer");
        write_sized_g8d_header(&single_pack.join("Compass-7B.g8d"), 3200);

        // 2. Multi-shard `Model-00001-of-00002.g8d` + `Model-00002-of-00002.g8d` -> 1 grouped pack summing both shards.
        let sharded_pack = root.path().join("Compass-70B-Sharded");
        fs::create_dir_all(&sharded_pack).expect("sharded pack dir");
        write_sized_g8d_header(&sharded_pack.join("Model-00001-of-00002.g8d"), 1024);
        write_sized_g8d_header(&sharded_pack.join("Model-00002-of-00002.g8d"), 1536);

        let guards = AgentPathGuards::new(vec![root.path().to_path_buf()], Vec::new(), None);
        let inv = scan_inventory(&guards, None, None);
        assert_eq!(inv.models.len(), 2);

        let by_name: std::collections::HashMap<&str, &DiscoveredModel> =
            inv.models.iter().map(|m| (m.name.as_str(), m)).collect();
        assert_eq!(by_name["Compass-7B-Pack"].estimated_vram_mib, 3200);
        assert_eq!(by_name["Compass-70B-Sharded"].estimated_vram_mib, 2560);

        // 3. Verify pure `are_sharded_g8d_files` naming helper patterns.
        let paths = |names: &[&str]| -> Vec<PathBuf> { names.iter().map(PathBuf::from).collect() };
        assert!(are_sharded_g8d_files(&paths(&[
            "Model-00001-of-00003.g8d",
            "model-00002-of-00003.g8d",
            "MODEL-00003-of-00003.g8d",
        ])));
        assert!(are_sharded_g8d_files(&paths(&[
            "model_01_of_02.g8d",
            "model_02_of_02.g8d",
        ])));
        for (a, b) in [
            ("pack-part1.g8d", "pack-part2.g8d"),
            ("pack_part1.g8d", "pack_part2.g8d"),
            ("pack.part01.g8d", "pack.part02.g8d"),
            ("pack-part-1.g8d", "pack-part-2.g8d"),
            ("pack_part_1.g8d", "pack_part_2.g8d"),
            ("pack-shard1.g8d", "pack-shard2.g8d"),
            ("pack_shard1.g8d", "pack_shard2.g8d"),
            ("pack.shard01.g8d", "pack.shard02.g8d"),
            ("pack-shard-1.g8d", "pack-shard-2.g8d"),
            ("pack_shard_1.g8d", "pack_shard_2.g8d"),
        ] {
            assert!(are_sharded_g8d_files(&paths(&[a, b])), "{a} + {b}");
        }
        assert!(!are_sharded_g8d_files(&paths(&["Model-00001-of-00002.g8d"])));
        assert!(!are_sharded_g8d_files(&paths(&[
            "ModelA-00001-of-00002.g8d",
            "ModelB-00002-of-00002.g8d",
        ])));
        assert!(!are_sharded_g8d_files(&paths(&[
            "Compass-3B.g8d",
            "Compass-7B.g8d",
            "Compass-32B.g8d",
        ])));
        assert!(!are_sharded_g8d_files(&paths(&[
            "Compass-7B-v1.g8d",
            "Compass-7B-v2.g8d",
        ])));
    }
}
