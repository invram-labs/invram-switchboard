//! OS-isolated platform telemetry, zero-orphan worker supervision, and token file
//! permission hardening (`ORD-003`, `REQ-12`, `REQ-15`, `REQ-16`).
//!
//! All OS-specific calls are strictly gated behind `#[cfg(target_os = "linux")]`,
//! `#[cfg(windows)]`, and `#[cfg(target_os = "macos")]` with zero POSIX-only
//! shortcuts in shared code.

use std::path::Path;
use std::time::Duration;

use switchboard_core::agent_api::{GpuTelemetry, HostTelemetry};
use switchboard_core::SwitchboardError;

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(windows)]
pub mod windows;

/// Static summary of the active OS backend compiled into this binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformBackendInfo {
    /// Operating system identifier (`linux`, `windows`, `macos`, or fallback).
    pub os: &'static str,
    /// CPU target architecture (`x86_64`, `aarch64`, etc.).
    pub arch: &'static str,
    /// Dynamic GPU telemetry backend compiled for this OS.
    pub gpu_telemetry_backend: &'static str,
    /// Zero-orphan process supervision mechanism compiled for this OS.
    pub supervision_backend: &'static str,
}

/// Returns compile-time metadata describing the active OS backend.
#[must_use]
pub fn active_backend_info() -> PlatformBackendInfo {
    #[cfg(target_os = "linux")]
    {
        linux::backend_info()
    }
    #[cfg(windows)]
    {
        windows::backend_info()
    }
    #[cfg(target_os = "macos")]
    {
        macos::backend_info()
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        PlatformBackendInfo {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            gpu_telemetry_backend: "fallback",
            supervision_backend: "process-handle",
        }
    }
}

/// Collect live host OS, CPU, and RAM telemetry using the native OS backend.
#[must_use]
pub fn collect_host_telemetry() -> HostTelemetry {
    #[cfg(target_os = "linux")]
    {
        linux::collect_host_telemetry()
    }
    #[cfg(windows)]
    {
        windows::collect_host_telemetry()
    }
    #[cfg(target_os = "macos")]
    {
        macos::collect_host_telemetry()
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        HostTelemetry {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            hostname: "unknown-host".to_string(),
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1),
            ram_total_mib: 0,
            ram_free_mib: 0,
        }
    }
}

/// Collect live GPU or Apple Silicon unified-memory telemetry using the native OS backend.
#[must_use]
pub fn collect_gpu_telemetry() -> Vec<GpuTelemetry> {
    #[cfg(target_os = "linux")]
    {
        linux::collect_gpu_telemetry()
    }
    #[cfg(windows)]
    {
        windows::collect_gpu_telemetry()
    }
    #[cfg(target_os = "macos")]
    {
        macos::collect_gpu_telemetry()
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        Vec::new()
    }
}

/// Apply OS-native restrictive permissions to a persisted Bearer token file
/// (`0600` on Unix, current-user-only ACL on Windows).
pub fn set_restrictive_token_file_permissions(path: &Path) -> Result<(), SwitchboardError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(path, perms)?;
        Ok(())
    }
    #[cfg(windows)]
    {
        windows::set_restrictive_token_file_permissions(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Ok(())
    }
}

/// Zero-orphan supervised worker child process handle.
///
/// Guarantees child termination when unloaded or dropped, and binds child
/// lifetime to the Switchboard Node Agent process on Linux (`PR_SET_PDEATHSIG`)
/// and Windows (Win32 Job Objects with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).
pub struct SupervisedChild {
    #[cfg(target_os = "linux")]
    inner: linux::LinuxSupervisedChild,
    #[cfg(windows)]
    inner: windows::WindowsSupervisedChild,
    #[cfg(target_os = "macos")]
    inner: macos::MacosSupervisedChild,
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    inner: tokio::process::Child,
}

impl SupervisedChild {
    /// OS process ID of the spawned worker, if still known.
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.pid()
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            self.inner.id()
        }
    }

    /// Take the child's piped `stdout` handle for log capture.
    pub fn take_stdout(&mut self) -> Option<tokio::process::ChildStdout> {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.take_stdout()
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            self.inner.stdout.take()
        }
    }

    /// Take the child's piped `stderr` handle for boot-phase log streaming.
    pub fn take_stderr(&mut self) -> Option<tokio::process::ChildStderr> {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.take_stderr()
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            self.inner.stderr.take()
        }
    }

    /// Non-blocking check whether the supervised child has already exited.
    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.try_wait()
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            self.inner.try_wait()
        }
    }

    /// Immediately terminate the worker process tree without waiting.
    pub fn kill_immediate(&mut self) {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.kill_immediate();
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            let _ = self.inner.start_kill();
        }
    }

    /// Gracefully terminate the worker process tree, escalating to hard kill
    /// after `grace` elapses, and reap the process handle.
    pub async fn terminate_gracefully(&mut self, grace: Duration) {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            self.inner.terminate_gracefully(grace).await;
        }
        #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
        {
            let _ = grace;
            let _ = self.inner.kill().await;
            let _ = self.inner.wait().await;
        }
    }
}

/// Spawn a child executable under OS-native zero-orphan supervision.
pub fn spawn_supervised(
    program: &Path,
    args: &[String],
) -> Result<SupervisedChild, SwitchboardError> {
    spawn_supervised_with_env(program, args, &[])
}

/// Spawn a child executable under OS-native zero-orphan supervision with
/// explicit child environment variables (e.g. `CUDA_VISIBLE_DEVICES`).
pub fn spawn_supervised_with_env(
    program: &Path,
    args: &[String],
    envs: &[(String, String)],
) -> Result<SupervisedChild, SwitchboardError> {
    #[cfg(target_os = "linux")]
    {
        Ok(SupervisedChild {
            inner: linux::spawn_supervised_with_env(program, args, envs)?,
        })
    }
    #[cfg(windows)]
    {
        Ok(SupervisedChild {
            inner: windows::spawn_supervised_with_env(program, args, envs)?,
        })
    }
    #[cfg(target_os = "macos")]
    {
        Ok(SupervisedChild {
            inner: macos::spawn_supervised_with_env(program, args, envs)?,
        })
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let child = cmd.spawn()?;
        Ok(SupervisedChild { inner: child })
    }
}

/// Spawn a child executable under OS-native zero-orphan supervision with both
/// `stdout` and `stderr` piped for line-by-line log capture.
pub fn spawn_supervised_piped(
    program: &Path,
    args: &[String],
) -> Result<SupervisedChild, SwitchboardError> {
    #[cfg(target_os = "linux")]
    {
        Ok(SupervisedChild {
            inner: linux::spawn_supervised_piped(program, args)?,
        })
    }
    #[cfg(windows)]
    {
        Ok(SupervisedChild {
            inner: windows::spawn_supervised_piped(program, args)?,
        })
    }
    #[cfg(target_os = "macos")]
    {
        Ok(SupervisedChild {
            inner: macos::spawn_supervised_piped(program, args)?,
        })
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        let child = tokio::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        Ok(SupervisedChild { inner: child })
    }
}

/// Pure-Rust parser for `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader,nounits`.
///
/// Gracefully handles `[N/A]`, `N/A`, and `[Not Supported]` optional sensor fields.
#[must_use]
pub fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuTelemetry> {
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 8 {
            continue;
        }
        let Ok(index) = cols[0].parse::<u32>() else {
            continue;
        };
        let name = cols[1].to_string();
        let Ok(total_vram_mib) = parse_u64_rounded(cols[2]) else {
            continue;
        };
        let Ok(used_vram_mib) = parse_u64_rounded(cols[3]) else {
            continue;
        };
        let free_vram_mib = parse_u64_rounded(cols[4])
            .unwrap_or_else(|_| total_vram_mib.saturating_sub(used_vram_mib));
        let temperature_c = parse_opt_u32(cols[5]);
        let power_watts = parse_opt_f32(cols[6]);
        let util_pct = parse_opt_u32(cols[7]);

        gpus.push(GpuTelemetry {
            index,
            name,
            total_vram_mib,
            used_vram_mib,
            free_vram_mib,
            temperature_c,
            power_watts,
            util_pct,
            is_unified_memory: false,
        });
    }
    gpus
}

fn is_na_field(raw: &str) -> bool {
    let t = raw.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("n/a")
        || t.eq_ignore_ascii_case("[n/a]")
        || t.eq_ignore_ascii_case("[not supported]")
        || t.eq_ignore_ascii_case("not supported")
}

fn parse_u64_rounded(raw: &str) -> Result<u64, ()> {
    if is_na_field(raw) {
        return Err(());
    }
    if let Ok(v) = raw.parse::<u64>() {
        return Ok(v);
    }
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as u64)
        .ok_or(())
}

fn parse_opt_u32(raw: &str) -> Option<u32> {
    if is_na_field(raw) {
        return None;
    }
    raw.parse::<u32>().ok().or_else(|| {
        raw.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v.round() as u32)
    })
}

fn parse_opt_f32(raw: &str) -> Option<f32> {
    if is_na_field(raw) {
        return None;
    }
    raw.parse::<f32>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_csv_parser_handles_real_values_and_na_sensors() {
        let sample = "\
0, NVIDIA GeForce RTX 4060, 8188, 676, 7124, 50, [N/A], 28
1, NVIDIA RTX 3090, 24576, 12288, 12288, 62, 245.75, 91
invalid line ignored
2, NVIDIA L4, 23034, 1024, 22010, [Not Supported], 31.2, N/A
";
        let gpus = parse_nvidia_smi_csv(sample);
        assert_eq!(gpus.len(), 3);

        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4060");
        assert_eq!(gpus[0].total_vram_mib, 8188);
        assert_eq!(gpus[0].used_vram_mib, 676);
        assert_eq!(gpus[0].free_vram_mib, 7124);
        assert_eq!(gpus[0].temperature_c, Some(50));
        assert_eq!(gpus[0].power_watts, None);
        assert_eq!(gpus[0].util_pct, Some(28));
        assert!(!gpus[0].is_unified_memory);

        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].power_watts, Some(245.75));
        assert_eq!(gpus[1].util_pct, Some(91));

        assert_eq!(gpus[2].index, 2);
        assert_eq!(gpus[2].temperature_c, None);
        assert_eq!(gpus[2].util_pct, None);
        assert_eq!(gpus[2].power_watts, Some(31.2));
    }

    #[tokio::test]
    async fn supervised_child_spawns_and_terminates_cleanly() {
        #[cfg(unix)]
        let (program, args) = (Path::new("/bin/sleep"), vec!["30".to_string()]);
        #[cfg(windows)]
        let (program, args) = (
            Path::new("cmd.exe"),
            vec!["/C".to_string(), "ping -n 30 127.0.0.1 >nul".to_string()],
        );

        let mut child = spawn_supervised(program, &args).expect("spawn supervised child");
        assert!(child.pid().is_some());
        assert!(child.try_wait().expect("try_wait").is_none());

        child.terminate_gracefully(Duration::from_millis(500)).await;
        assert!(child.try_wait().expect("try_wait after kill").is_some());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn spawn_supervised_with_env_injects_child_environment() {
        use tokio::io::AsyncReadExt;

        let mut child = spawn_supervised_with_env(
            Path::new("/bin/sh"),
            &[
                "-c".to_string(),
                "printf '%s' \"$CUDA_VISIBLE_DEVICES\" >&2".to_string(),
            ],
            &[("CUDA_VISIBLE_DEVICES".to_string(), "0,2".to_string())],
        )
        .expect("spawn with env");

        let mut stderr = child.take_stderr().expect("stderr");
        let mut captured = String::new();
        stderr.read_to_string(&mut captured).await.expect("read");
        assert_eq!(captured, "0,2");
        child.terminate_gracefully(Duration::from_millis(200)).await;
    }
}
