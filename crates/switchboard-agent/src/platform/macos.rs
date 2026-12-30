//! macOS-specific unified memory telemetry (`sysctlbyname` + `vm_stat`) and
//! process-group zero-orphan worker supervision (`SIGTERM` -> `SIGKILL`)
//! (`REQ-15`, `REQ-16`).

use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;
use std::path::Path;
use std::process::Stdio;
use std::ptr::null_mut;
use std::time::{Duration, Instant};

use switchboard_core::agent_api::{GpuTelemetry, HostTelemetry};
use switchboard_core::SwitchboardError;
use tokio::process::{Child, ChildStderr, Command};

use super::PlatformBackendInfo;

const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Returns macOS platform backend metadata.
#[must_use]
pub const fn backend_info() -> PlatformBackendInfo {
    PlatformBackendInfo {
        os: "macos",
        arch: std::env::consts::ARCH,
        gpu_telemetry_backend: "sysctl-hw-memsize+unified-memory",
        supervision_backend: "process-group-sigterm-sigkill",
    }
}

/// Collect live macOS host CPU, hostname, and unified memory metrics via `sysctlbyname`.
#[must_use]
pub fn collect_host_telemetry() -> HostTelemetry {
    let total_bytes = sysctl_u64(b"hw.memsize\0").unwrap_or(0);
    let ram_total_mib = total_bytes / BYTES_PER_MIB;
    let ram_free_mib = query_vm_stat_free_mib().unwrap_or(0).min(ram_total_mib);
    let cpu_cores = sysctl_u32(b"hw.ncpu\0").unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
    });

    HostTelemetry {
        os: "macos".to_string(),
        arch: std::env::consts::ARCH.to_string(),
        hostname: read_hostname(),
        cpu_cores,
        ram_total_mib,
        ram_free_mib,
    }
}

/// Report Apple Silicon / macOS unified memory as a single `GpuTelemetry` device
/// with `is_unified_memory: true`.
#[must_use]
pub fn collect_gpu_telemetry() -> Vec<GpuTelemetry> {
    let total_bytes = sysctl_u64(b"hw.memsize\0").unwrap_or(0);
    let total_vram_mib = total_bytes / BYTES_PER_MIB;
    if total_vram_mib == 0 {
        return Vec::new();
    }

    let free_vram_mib = query_vm_stat_free_mib().unwrap_or(0).min(total_vram_mib);
    let used_vram_mib = total_vram_mib.saturating_sub(free_vram_mib);
    let brand = sysctl_string(b"machdep.cpu.brand_string\0")
        .unwrap_or_else(|| "Apple Silicon".to_string());

    vec![GpuTelemetry {
        index: 0,
        name: format!("{brand} (Unified Memory)"),
        total_vram_mib,
        used_vram_mib,
        free_vram_mib,
        temperature_c: None,
        power_watts: None,
        util_pct: None,
        is_unified_memory: true,
    }]
}

fn sysctl_u64(name_nul: &[u8]) -> Option<u64> {
    let mut val: u64 = 0;
    let mut len = size_of::<u64>();
    // SAFETY: `name_nul` is NUL-terminated and `val` has exact `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            name_nul.as_ptr().cast::<c_char>(),
            (&mut val as *mut u64).cast::<c_void>(),
            &mut len,
            null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u64>()).then_some(val)
}

fn sysctl_u32(name_nul: &[u8]) -> Option<u32> {
    let mut val: u32 = 0;
    let mut len = size_of::<u32>();
    // SAFETY: `name_nul` is NUL-terminated and `val` has exact `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            name_nul.as_ptr().cast::<c_char>(),
            (&mut val as *mut u32).cast::<c_void>(),
            &mut len,
            null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u32>()).then_some(val)
}

fn sysctl_string(name_nul: &[u8]) -> Option<String> {
    let mut buf = [0 as c_char; 256];
    let mut len = buf.len();
    // SAFETY: `name_nul` is NUL-terminated and `buf` has exact `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            name_nul.as_ptr().cast::<c_char>(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut len,
            null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    buf[255] = 0;
    // SAFETY: Buffer is guaranteed NUL-terminated above.
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string();
    (!s.is_empty()).then_some(s)
}

fn query_vm_stat_free_mib() -> Option<u64> {
    let output = std::process::Command::new("vm_stat")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_vm_stat_free_mib(&stdout)
}

fn parse_vm_stat_free_mib(stdout: &str) -> Option<u64> {
    let mut page_size: u64 = 16_384;
    let mut free_pages: u64 = 0;
    let mut inactive_pages: u64 = 0;
    let mut speculative_pages: u64 = 0;

    for line in stdout.lines() {
        if let Some(idx) = line.find("page size of ") {
            let rest = &line[idx + "page size of ".len()..];
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(parsed) = num.parse::<u64>() {
                    page_size = parsed;
                }
            }
        } else if let Some(rest) = line.strip_prefix("Pages free:") {
            free_pages = parse_vm_stat_pages(rest);
        } else if let Some(rest) = line.strip_prefix("Pages inactive:") {
            inactive_pages = parse_vm_stat_pages(rest);
        } else if let Some(rest) = line.strip_prefix("Pages speculative:") {
            speculative_pages = parse_vm_stat_pages(rest);
        }
    }

    let total_avail_pages = free_pages
        .saturating_add(inactive_pages)
        .saturating_add(speculative_pages);
    Some(total_avail_pages.saturating_mul(page_size) / BYTES_PER_MIB)
}

fn parse_vm_stat_pages(rest: &str) -> u64 {
    rest.trim()
        .trim_end_matches('.')
        .replace(',', "")
        .parse::<u64>()
        .unwrap_or(0)
}

fn read_hostname() -> String {
    let mut buf = [0 as c_char; 256];
    // SAFETY: `gethostname` writes a NUL-terminated string up to buffer length.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr(), buf.len()) };
    if rc == 0 {
        buf[255] = 0;
        // SAFETY: Buffer is guaranteed NUL-terminated above.
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "macos-host".to_string()
}

/// macOS supervised child handle isolated into its own process group (`setpgid`).
pub struct MacosSupervisedChild {
    child: Child,
    pgid: libc::pid_t,
}

impl MacosSupervisedChild {
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    pub fn take_stdout(&mut self) -> Option<tokio::process::ChildStdout> {
        self.child.stdout.take()
    }

    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    pub async fn terminate_gracefully(&mut self, grace: Duration) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }

        if self.pgid > 0 {
            // SAFETY: Sends SIGTERM to the isolated worker process group.
            unsafe {
                libc::kill(-self.pgid, libc::SIGTERM);
            }
        }

        let started = Instant::now();
        while started.elapsed() < grace {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        self.kill_immediate();
        let _ = self.child.wait().await;
    }

    pub fn kill_immediate(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        if self.pgid > 0 {
            // SAFETY: Escalates to SIGKILL across the isolated worker process group.
            unsafe {
                libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.start_kill();
    }
}

impl Drop for MacosSupervisedChild {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        if self.pgid > 0 {
            // SAFETY: Synchronous process-group cleanup on drop.
            unsafe {
                libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.start_kill();
    }
}

/// Spawn `program` in its own process group (`process_group(0)`).
pub fn spawn_supervised(
    program: &Path,
    args: &[String],
) -> Result<MacosSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, &[])
}

/// Spawn `program` in its own process group (`process_group(0)`) with explicit
/// environment variables.
pub fn spawn_supervised_with_env(
    program: &Path,
    args: &[String],
    envs: &[(String, String)],
) -> Result<MacosSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, envs)
}

/// Spawn `program` in its own process group (`process_group(0)`) with both
/// `stdout` and `stderr` piped.
pub fn spawn_supervised_piped(
    program: &Path,
    args: &[String],
) -> Result<MacosSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, true, &[])
}

fn spawn_supervised_inner(
    program: &Path,
    args: &[String],
    pipe_stdout: bool,
    envs: &[(String, String)],
) -> Result<MacosSupervisedChild, SwitchboardError> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(if pipe_stdout {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::piped())
        .process_group(0);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let child = cmd.spawn()?;
    let pgid = child.id().map(|id| id as libc::pid_t).unwrap_or(0);
    Ok(MacosSupervisedChild { child, pgid })
}
