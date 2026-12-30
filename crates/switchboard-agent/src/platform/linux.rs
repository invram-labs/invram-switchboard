//! Linux-specific GPU telemetry (`libnvidia-ml.so.1` dynamic FFI + `nvidia-smi`
//! CSV fallback), `/proc/meminfo` host telemetry, and zero-orphan worker
//! supervision (`PR_SET_PDEATHSIG(SIGKILL)` + process-group teardown)
//! (`REQ-15`, `REQ-16`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use libloading::Library;
use switchboard_core::agent_api::{GpuTelemetry, HostTelemetry};
use switchboard_core::SwitchboardError;
use tokio::process::{Child, ChildStderr, Command};

use super::{parse_nvidia_smi_csv, PlatformBackendInfo};

const NVML_SUCCESS: c_int = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;
const BYTES_PER_MIB: u64 = 1024 * 1024;

type NvmlDevice = *mut c_void;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlMemoryV2 {
    version: c_uint,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

const NVML_MEMORY_V2_VERSION: c_uint = (std::mem::size_of::<NvmlMemoryV2>() as c_uint) | (2 << 24);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<NvmlMemoryV2>() == 40);
    assert!(NVML_MEMORY_V2_VERSION == 0x0200_0028);
};

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type FnNvmlInitV2 = unsafe extern "C" fn() -> c_int;
type FnNvmlDeviceGetCountV2 = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnNvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
type FnNvmlDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int;
type FnNvmlDeviceGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;
type FnNvmlDeviceGetMemoryInfoV2 = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemoryV2) -> c_int;
type FnNvmlDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
type FnNvmlDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
type FnNvmlDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int;

struct NvmlSession {
    lib: Library,
}

static NVML_SESSION: OnceLock<Option<NvmlSession>> = OnceLock::new();

/// Returns Linux platform backend metadata.
#[must_use]
pub const fn backend_info() -> PlatformBackendInfo {
    PlatformBackendInfo {
        os: "linux",
        arch: std::env::consts::ARCH,
        gpu_telemetry_backend: "nvml-dlopen+nvidia-smi-fallback",
        supervision_backend: "prctl-pdeathsig+process-group",
    }
}

/// Collect live Linux host CPU, hostname, and `/proc/meminfo` memory metrics.
#[must_use]
pub fn collect_host_telemetry() -> HostTelemetry {
    let (ram_total_mib, ram_free_mib) = read_proc_meminfo_mib();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);

    HostTelemetry {
        os: "linux".to_string(),
        arch: std::env::consts::ARCH.to_string(),
        hostname: read_hostname(),
        cpu_cores,
        ram_total_mib,
        ram_free_mib,
    }
}

/// Collect live GPU telemetry via dynamic `libnvidia-ml.so.1` FFI, falling back
/// to `nvidia-smi` CSV output if NVML is unavailable.
#[must_use]
pub fn collect_gpu_telemetry() -> Vec<GpuTelemetry> {
    if let Some(gpus) = query_nvml_gpus() {
        return gpus;
    }
    query_nvidia_smi_fallback()
}

fn init_nvml_session() -> Option<NvmlSession> {
    // SAFETY: Dynamically loads the standard NVIDIA Management Library if present
    // on the host and invokes `nvmlInit_v2` using the documented C ABI.
    unsafe {
        let lib = Library::new("libnvidia-ml.so.1").ok()?;
        let init: libloading::Symbol<'_, FnNvmlInitV2> = lib.get(b"nvmlInit_v2\0").ok()?;
        if init() != NVML_SUCCESS {
            return None;
        }
        Some(NvmlSession { lib })
    }
}

fn query_nvml_gpus() -> Option<Vec<GpuTelemetry>> {
    let session = NVML_SESSION.get_or_init(init_nvml_session).as_ref()?;

    // SAFETY: All symbols are resolved from the initialized `libnvidia-ml.so.1`
    // library using documented NVML C signatures and stack-allocated buffers.
    unsafe {
        let get_count: libloading::Symbol<'_, FnNvmlDeviceGetCountV2> =
            session.lib.get(b"nvmlDeviceGetCount_v2\0").ok()?;
        let get_handle: libloading::Symbol<'_, FnNvmlDeviceGetHandleByIndexV2> =
            session.lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
        let get_name: libloading::Symbol<'_, FnNvmlDeviceGetName> =
            session.lib.get(b"nvmlDeviceGetName\0").ok()?;
        let get_mem_v2: Option<libloading::Symbol<'_, FnNvmlDeviceGetMemoryInfoV2>> =
            session.lib.get(b"nvmlDeviceGetMemoryInfo_v2\0").ok();
        let get_mem: Option<libloading::Symbol<'_, FnNvmlDeviceGetMemoryInfo>> =
            session.lib.get(b"nvmlDeviceGetMemoryInfo\0").ok();
        if get_mem_v2.is_none() && get_mem.is_none() {
            return None;
        }
        let get_temp: Option<libloading::Symbol<'_, FnNvmlDeviceGetTemperature>> =
            session.lib.get(b"nvmlDeviceGetTemperature\0").ok();
        let get_power: Option<libloading::Symbol<'_, FnNvmlDeviceGetPowerUsage>> =
            session.lib.get(b"nvmlDeviceGetPowerUsage\0").ok();
        let get_util: Option<libloading::Symbol<'_, FnNvmlDeviceGetUtilizationRates>> =
            session.lib.get(b"nvmlDeviceGetUtilizationRates\0").ok();

        let mut count: c_uint = 0;
        if get_count(&mut count) != NVML_SUCCESS {
            return None;
        }

        let mut out = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut handle: NvmlDevice = std::ptr::null_mut();
            if get_handle(index, &mut handle) != NVML_SUCCESS || handle.is_null() {
                continue;
            }

            let mut name_buf = [0 as c_char; 96];
            let name = if get_name(handle, name_buf.as_mut_ptr(), name_buf.len() as c_uint)
                == NVML_SUCCESS
            {
                name_buf[95] = 0;
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("NVIDIA GPU {index}")
            };

            let (total_vram_mib, used_vram_mib, free_vram_mib) = {
                let mut v2_mib = None;
                if let Some(ref f_v2) = get_mem_v2 {
                    let mut mem_v2 = NvmlMemoryV2 {
                        version: NVML_MEMORY_V2_VERSION,
                        ..Default::default()
                    };
                    if f_v2(handle, &mut mem_v2) == NVML_SUCCESS && mem_v2.total > 0 {
                        v2_mib = Some((
                            mem_v2.total / BYTES_PER_MIB,
                            mem_v2.used / BYTES_PER_MIB,
                            mem_v2.free / BYTES_PER_MIB,
                        ));
                    }
                }
                if let Some(triple) = v2_mib {
                    triple
                } else if let Some(ref f_v1) = get_mem {
                    let mut mem = NvmlMemory::default();
                    if f_v1(handle, &mut mem) != NVML_SUCCESS {
                        continue;
                    }
                    (
                        mem.total / BYTES_PER_MIB,
                        mem.used / BYTES_PER_MIB,
                        mem.free / BYTES_PER_MIB,
                    )
                } else {
                    continue;
                }
            };

            let temperature_c = get_temp.as_ref().and_then(|f| {
                let mut temp: c_uint = 0;
                (f(handle, NVML_TEMPERATURE_GPU, &mut temp) == NVML_SUCCESS).then_some(temp)
            });

            let power_watts = get_power.as_ref().and_then(|f| {
                let mut mw: c_uint = 0;
                (f(handle, &mut mw) == NVML_SUCCESS).then_some((mw as f32) / 1000.0)
            });

            let util_pct = get_util.as_ref().and_then(|f| {
                let mut util = NvmlUtilization::default();
                (f(handle, &mut util) == NVML_SUCCESS).then_some(util.gpu)
            });

            out.push(GpuTelemetry {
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

        Some(out)
    }
}

fn query_nvidia_smi_fallback() -> Vec<GpuTelemetry> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .output();

    match output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            parse_nvidia_smi_csv(&stdout)
        }
        _ => Vec::new(),
    }
}

fn read_proc_meminfo_mib() -> (u64, u64) {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    parse_proc_meminfo_mib(&content)
}

pub(crate) fn parse_proc_meminfo_mib(content: &str) -> (u64, u64) {
    let mut total_kib = 0u64;
    let mut avail_kib: Option<u64> = None;
    let mut free_kib = 0u64;

    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_meminfo_kib(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = Some(parse_meminfo_kib(rest));
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kib = parse_meminfo_kib(rest);
        }
    }

    (total_kib / 1024, avail_kib.unwrap_or(free_kib) / 1024)
}

fn parse_meminfo_kib(rest: &str) -> u64 {
    rest.split_whitespace()
        .next()
        .and_then(|v| v.parse::<u64>().ok())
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
    std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "linux-host".to_string())
}

/// Linux supervised child handle backed by its own process group (`setpgid`)
/// and kernel parent-death signal (`PR_SET_PDEATHSIG(SIGKILL)`).
pub struct LinuxSupervisedChild {
    child: Child,
    pgid: libc::pid_t,
}

impl LinuxSupervisedChild {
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

impl Drop for LinuxSupervisedChild {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        if self.pgid > 0 {
            // SAFETY: Synchronous zero-orphan cleanup of the worker process group.
            unsafe {
                libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.start_kill();
    }
}

/// Spawn `program` in a fresh process group (`process_group(0)`) with
/// `PR_SET_PDEATHSIG(SIGKILL)` and parent-reparent race guard.
pub fn spawn_supervised(
    program: &Path,
    args: &[String],
) -> Result<LinuxSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, &[])
}

/// Spawn `program` under zero-orphan supervision with explicit environment variables.
pub fn spawn_supervised_with_env(
    program: &Path,
    args: &[String],
    envs: &[(String, String)],
) -> Result<LinuxSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, envs)
}

/// Spawn `program` under zero-orphan supervision with both `stdout` and `stderr` piped.
pub fn spawn_supervised_piped(
    program: &Path,
    args: &[String],
) -> Result<LinuxSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, true, &[])
}

fn spawn_supervised_inner(
    program: &Path,
    args: &[String],
    pipe_stdout: bool,
    envs: &[(String, String)],
) -> Result<LinuxSupervisedChild, SwitchboardError> {
    // SAFETY: `getpid()` is always safe and async-signal-safe.
    let parent_pid = unsafe { libc::getpid() };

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

    // SAFETY: The `pre_exec` closure runs strictly async-signal-safe syscalls
    // (`prctl`, `getppid`, `_exit`) in the forked child before `exec`.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // Race check: if parent already died before `prctl` completed,
            // exit immediately so zero orphaned worker can start.
            let ppid = libc::getppid();
            if ppid == 1 || ppid != parent_pid {
                libc::_exit(1);
            }
            Ok(())
        });
    }

    let child = cmd.spawn()?;
    let pgid = child.id().map(|id| id as libc::pid_t).unwrap_or(0);
    Ok(LinuxSupervisedChild { child, pgid })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_meminfo_parser_extracts_total_and_available_mib() {
        let sample = "\
MemTotal:       32768000 kB
MemFree:         4096000 kB
MemAvailable:   20480000 kB
";
        let (total, free) = parse_proc_meminfo_mib(sample);
        assert_eq!(total, 32000);
        assert_eq!(free, 20000);
    }

    #[test]
    fn host_telemetry_reports_linux_and_nonzero_cores() {
        let host = collect_host_telemetry();
        assert_eq!(host.os, "linux");
        assert!(host.cpu_cores >= 1);
        assert!(host.ram_total_mib > 0);
        assert!(!host.hostname.is_empty());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn nvml_memory_v2_abi_size_and_version_match_64bit_linux_contract() {
        assert_eq!(std::mem::size_of::<NvmlMemoryV2>(), 40);
        assert_eq!(NVML_MEMORY_V2_VERSION, 0x0200_0028);
        let mem_v2 = NvmlMemoryV2 {
            version: NVML_MEMORY_V2_VERSION,
            ..Default::default()
        };
        assert_eq!(mem_v2.version, 0x0200_0028);
        assert_eq!(mem_v2.total, 0);
        assert_eq!(mem_v2.reserved, 0);
        assert_eq!(mem_v2.free, 0);
        assert_eq!(mem_v2.used, 0);
    }
}
