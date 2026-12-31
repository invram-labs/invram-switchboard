//! Windows-specific GPU telemetry (`nvml.dll` dynamic FFI + `nvidia-smi.exe`
//! fallback with `CREATE_NO_WINDOW`), `GlobalMemoryStatusEx` host telemetry,
//! current-user token file ACL hardening, and Win32 Job Object zero-orphan
//! worker supervision (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `CREATE_NO_WINDOW`)
//! (`REQ-12`, `REQ-15`, `REQ-16`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::mem::size_of;
use std::os::windows::process::CommandExt as StdCommandExt;
use std::path::Path;
use std::process::Stdio;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::time::Duration;

use libloading::Library;
use switchboard_core::agent_api::{GpuTelemetry, HostTelemetry};
use switchboard_core::SwitchboardError;
use tokio::process::{Child, ChildStderr, Command};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

use super::{parse_nvidia_smi_csv, PlatformBackendInfo};

/// Detach a daemon without keeping its launcher's redirected pipes open.
/// Windows can inherit the original stdio handles even when the child's own
/// stdout and stderr have been redirected to a log file.
pub fn configure_detached_process(cmd: &mut std::process::Command) -> std::io::Result<()> {
    use std::io::{stderr, stdin, stdout};
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{
        SetHandleInformation, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Threading::DETACHED_PROCESS;

    for handle in [
        stdin().as_raw_handle(),
        stdout().as_raw_handle(),
        stderr().as_raw_handle(),
    ] {
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            continue;
        }
        // SAFETY: These handles are borrowed from the launcher's standard
        // streams. Only the inherit bit changes. No handle is closed or stored.
        if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    // Command still duplicates the explicitly configured log file handles.
    cmd.creation_flags(DETACHED_PROCESS);
    Ok(())
}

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
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type FnNvmlInitV2 = unsafe extern "C" fn() -> c_int;
type FnNvmlDeviceGetCountV2 = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnNvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
type FnNvmlDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int;
type FnNvmlDeviceGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;
type FnNvmlDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
type FnNvmlDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
type FnNvmlDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int;

struct NvmlSession {
    lib: Library,
}

static NVML_SESSION: OnceLock<Option<NvmlSession>> = OnceLock::new();

/// Returns Windows platform backend metadata.
#[must_use]
pub const fn backend_info() -> PlatformBackendInfo {
    PlatformBackendInfo {
        os: "windows",
        arch: std::env::consts::ARCH,
        gpu_telemetry_backend: "nvml-dll+nvidia-smi-exe-fallback",
        supervision_backend: "win32-job-object+create-no-window",
    }
}

/// Collect live Windows host telemetry using `GlobalMemoryStatusEx`.
#[must_use]
pub fn collect_host_telemetry() -> HostTelemetry {
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;

    // SAFETY: `status.dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
    let (ram_total_mib, ram_free_mib) = if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        (
            status.ullTotalPhys / BYTES_PER_MIB,
            status.ullAvailPhys / BYTES_PER_MIB,
        )
    } else {
        (0, 0)
    };

    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);
    let hostname = std::env::var("COMPUTERNAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "windows-host".to_string());

    HostTelemetry {
        os: "windows".to_string(),
        arch: std::env::consts::ARCH.to_string(),
        hostname,
        cpu_cores,
        ram_total_mib,
        ram_free_mib,
    }
}

/// Collect live GPU telemetry via dynamic `nvml.dll` FFI, falling back to
/// `nvidia-smi.exe` (with `CREATE_NO_WINDOW`).
#[must_use]
pub fn collect_gpu_telemetry() -> Vec<GpuTelemetry> {
    if let Some(gpus) = query_nvml_gpus() {
        return gpus;
    }
    query_nvidia_smi_fallback()
}

fn init_nvml_session() -> Option<NvmlSession> {
    // SAFETY: Dynamically loads `nvml.dll` if installed by the NVIDIA driver
    // and initializes it via `nvmlInit_v2`.
    unsafe {
        let lib = Library::new("nvml.dll").ok()?;
        let init: libloading::Symbol<'_, FnNvmlInitV2> = lib.get(b"nvmlInit_v2\0").ok()?;
        if init() != NVML_SUCCESS {
            return None;
        }
        Some(NvmlSession { lib })
    }
}

fn query_nvml_gpus() -> Option<Vec<GpuTelemetry>> {
    let session = NVML_SESSION.get_or_init(init_nvml_session).as_ref()?;

    // SAFETY: All symbols are resolved from initialized `nvml.dll` using
    // documented NVML C signatures and stack-allocated buffers.
    unsafe {
        let get_count: libloading::Symbol<'_, FnNvmlDeviceGetCountV2> =
            session.lib.get(b"nvmlDeviceGetCount_v2\0").ok()?;
        let get_handle: libloading::Symbol<'_, FnNvmlDeviceGetHandleByIndexV2> =
            session.lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
        let get_name: libloading::Symbol<'_, FnNvmlDeviceGetName> =
            session.lib.get(b"nvmlDeviceGetName\0").ok()?;
        let get_mem: libloading::Symbol<'_, FnNvmlDeviceGetMemoryInfo> =
            session.lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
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
            let mut handle: NvmlDevice = null_mut();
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

            let mut mem = NvmlMemory::default();
            if get_mem(handle, &mut mem) != NVML_SUCCESS {
                continue;
            }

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
                total_vram_mib: mem.total / BYTES_PER_MIB,
                used_vram_mib: mem.used / BYTES_PER_MIB,
                free_vram_mib: mem.free / BYTES_PER_MIB,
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
    let mut cmd = std::process::Command::new("nvidia-smi.exe");
    cmd.args([
        "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    .stdin(Stdio::null())
    .creation_flags(CREATE_NO_WINDOW);

    match cmd.output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            parse_nvidia_smi_csv(&stdout)
        }
        _ => Vec::new(),
    }
}

/// Restrict Windows token file ACL to the current user via `icacls` (`CREATE_NO_WINDOW`).
pub fn set_restrictive_token_file_permissions(path: &Path) -> Result<(), SwitchboardError> {
    let principal = match std::env::var("USERNAME") {
        Ok(u) if !u.trim().is_empty() => u,
        // Fallback to the Windows OWNER RIGHTS well-known SID when USERNAME is unset.
        _ => "*S-1-3-4".to_string(),
    };

    let grant_arg = format!("{principal}:(R,W)");
    let mut cmd = std::process::Command::new("icacls");
    cmd.arg(path)
        .arg("/inheritance:r")
        .arg("/grant:r")
        .arg(grant_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);

    let status = cmd.status().map_err(|err| {
        SwitchboardError::Internal(format!(
            "failed to run icacls while tightening token ACL for `{}`: {err}",
            path.display()
        ))
    })?;
    if !status.success() {
        return Err(SwitchboardError::Internal(format!(
            "icacls returned status {:?} while tightening token ACL for `{}`",
            status.code(),
            path.display()
        )));
    }
    Ok(())
}

/// Owned Win32 Job Object handle configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
struct WinJobHandle(HANDLE);

// SAFETY: Win32 kernel Job Object handles are process-global opaque handles that
// may be safely moved across threads and closed from any thread.
unsafe impl Send for WinJobHandle {}
unsafe impl Sync for WinJobHandle {}

impl WinJobHandle {
    fn create_kill_on_close() -> Result<Self, SwitchboardError> {
        // SAFETY: Creates an unnamed Win32 Job Object and configures
        // `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so closing the handle or exiting
        // the Agent immediately terminates all assigned worker processes.
        unsafe {
            let job = CreateJobObjectW(null(), null());
            if job.is_null() {
                return Err(SwitchboardError::Io(std::io::Error::last_os_error()));
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                CloseHandle(job);
                return Err(SwitchboardError::Io(err));
            }

            Ok(Self(job))
        }
    }

    fn assign_process(&self, process_handle: HANDLE) -> Result<(), SwitchboardError> {
        // SAFETY: `self.0` is a valid Job Object handle and `process_handle` is
        // the live process handle owned by the spawned `Child`.
        let ok = unsafe { AssignProcessToJobObject(self.0, process_handle) };
        if ok == 0 {
            return Err(SwitchboardError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn terminate_and_close(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Terminates all processes in the job and releases the handle.
            unsafe {
                TerminateJobObject(self.0, 1);
                CloseHandle(self.0);
            }
            self.0 = null_mut();
        }
    }
}

impl Drop for WinJobHandle {
    fn drop(&mut self) {
        self.terminate_and_close();
    }
}

/// Windows supervised child handle bound to a Win32 Job Object with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and spawned with `CREATE_NO_WINDOW`.
pub struct WindowsSupervisedChild {
    child: Child,
    job: WinJobHandle,
}

impl WindowsSupervisedChild {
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

    pub async fn terminate_gracefully(&mut self, _grace: Duration) {
        self.kill_immediate();
        let _ = self.child.wait().await;
    }

    pub fn kill_immediate(&mut self) {
        self.job.terminate_and_close();
        let _ = self.child.start_kill();
    }
}

impl Drop for WindowsSupervisedChild {
    fn drop(&mut self) {
        self.job.terminate_and_close();
        let _ = self.child.start_kill();
    }
}

/// Spawn `program` hidden (`CREATE_NO_WINDOW`) and assign it to a dedicated
/// Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
pub fn spawn_supervised(
    program: &Path,
    args: &[String],
) -> Result<WindowsSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, &[])
}

/// Spawn `program` hidden (`CREATE_NO_WINDOW`) under a Win32 Job Object with
/// explicit environment variables.
pub fn spawn_supervised_with_env(
    program: &Path,
    args: &[String],
    envs: &[(String, String)],
) -> Result<WindowsSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, false, envs)
}

/// Spawn `program` hidden (`CREATE_NO_WINDOW`) under a Win32 Job Object with
/// both `stdout` and `stderr` piped.
pub fn spawn_supervised_piped(
    program: &Path,
    args: &[String],
) -> Result<WindowsSupervisedChild, SwitchboardError> {
    spawn_supervised_inner(program, args, true, &[])
}

fn spawn_supervised_inner(
    program: &Path,
    args: &[String],
    pipe_stdout: bool,
    envs: &[(String, String)],
) -> Result<WindowsSupervisedChild, SwitchboardError> {
    let job = WinJobHandle::create_kill_on_close()?;

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(if pipe_stdout {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);
    for (k, v) in envs {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn()?;
    if let Some(raw_handle) = child.raw_handle() {
        if let Err(err) = job.assign_process(raw_handle as HANDLE) {
            let _ = child.start_kill();
            return Err(err);
        }
    }

    Ok(WindowsSupervisedChild { child, job })
}
