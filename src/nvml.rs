use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr, CString};

use crate::controller::GpuClockTarget;

#[derive(Debug, Clone)]
pub struct GpuReading {
    pub power_w: f64,
    pub temp_c: f64,
    pub sm_clock_mhz: u32,
    pub max_clock_mhz: u32,
    pub event_reasons: u64,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub driver_version: String,
    pub max_sm_clock_mhz: u32,
    pub shutdown_temp_c: Option<u32>,
    pub slowdown_temp_c: Option<u32>,
    pub gpu_max_temp_c: Option<u32>,
}

pub trait GpuBackend {
    fn info(&self) -> Result<GpuInfo, String>;
    fn read(&self) -> Result<GpuReading, String>;
    fn apply_clock_target(&mut self, target: GpuClockTarget) -> Result<(), String>;
}

// --- POSIX dynamic loader FFI (zero external crates) ---

#[cfg(unix)]
const RTLD_LAZY: c_int = 0x0001;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;

const NVML_SUCCESS: NvmlReturn = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_CLOCK_SM: c_uint = 1;
const NVML_TEMP_THRESHOLD_SHUTDOWN: c_uint = 0;
const NVML_TEMP_THRESHOLD_SLOWDOWN: c_uint = 1;
const NVML_TEMP_THRESHOLD_GPU_MAX: c_uint = 3;

#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type FnInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnErrorString = unsafe extern "C" fn(NvmlReturn) -> *const c_char;
type FnSystemGetDriverVersion = unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn;
type FnDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
type FnDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
type FnDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTemperatureThreshold =
    unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetClockInfo = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetMaxClockInfo = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetCurrentClocksEventReasons =
    unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
type FnDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
type FnDeviceSetGpuLockedClocks = unsafe extern "C" fn(NvmlDevice, c_uint, c_uint) -> NvmlReturn;
type FnDeviceResetGpuLockedClocks = unsafe extern "C" fn(NvmlDevice) -> NvmlReturn;

pub struct NvmlGpu {
    handle: *mut c_void,
    device: NvmlDevice,
    max_sm_clock_mhz: u32,
    last_applied: Option<GpuClockTarget>,
    dry_run: bool,

    f_shutdown: FnShutdown,
    f_error_string: Option<FnErrorString>,
    f_driver_version: FnSystemGetDriverVersion,
    f_get_name: FnDeviceGetName,
    f_get_power: FnDeviceGetPowerUsage,
    f_get_temp: FnDeviceGetTemperature,
    f_get_temp_threshold: Option<FnDeviceGetTemperatureThreshold>,
    f_get_clock: FnDeviceGetClockInfo,
    f_get_max_clock: FnDeviceGetMaxClockInfo,
    f_get_event_reasons: FnDeviceGetCurrentClocksEventReasons,
    f_get_util: Option<FnDeviceGetUtilizationRates>,
    f_set_locked_clocks: FnDeviceSetGpuLockedClocks,
    f_reset_locked_clocks: FnDeviceResetGpuLockedClocks,
}

#[cfg(unix)]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let detail = if err.is_null() {
            "symbol not found".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("dlsym({name}) failed: {detail}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
}

#[cfg(unix)]
unsafe fn load_opt_sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    load_sym::<T>(handle, name).ok()
}

impl NvmlGpu {
    #[cfg(unix)]
    pub fn open(device_index: u32, dry_run: bool) -> Result<Self, String> {
        let candidates = [
            "libnvidia-ml.so.1",
            "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "libnvidia-ml.so",
        ];

        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut last_err = String::new();
        for lib in candidates {
            let clib = CString::new(lib).map_err(|e| e.to_string())?;
            handle = unsafe { dlopen(clib.as_ptr(), RTLD_LAZY) };
            if !handle.is_null() {
                break;
            }
            let e = unsafe { dlerror() };
            if !e.is_null() {
                last_err = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
            }
        }
        if handle.is_null() {
            return Err(format!(
                "failed to load libnvidia-ml.so.1 ({last_err}); are you running on an NVIDIA Linux host?"
            ));
        }

        let load_res: Result<Self, String> = (|| unsafe {
            let f_init: FnInitV2 = load_sym(handle, "nvmlInit_v2")?;
            let f_shutdown: FnShutdown = load_sym(handle, "nvmlShutdown")?;
            let f_error_string: Option<FnErrorString> = load_opt_sym(handle, "nvmlErrorString");
            let f_driver_version: FnSystemGetDriverVersion =
                load_sym(handle, "nvmlSystemGetDriverVersion")?;
            let f_get_handle: FnDeviceGetHandleByIndexV2 =
                load_sym(handle, "nvmlDeviceGetHandleByIndex_v2")?;
            let f_get_name: FnDeviceGetName = load_sym(handle, "nvmlDeviceGetName")?;
            let f_get_power: FnDeviceGetPowerUsage = load_sym(handle, "nvmlDeviceGetPowerUsage")?;
            let f_get_temp: FnDeviceGetTemperature = load_sym(handle, "nvmlDeviceGetTemperature")?;
            let f_get_temp_threshold: Option<FnDeviceGetTemperatureThreshold> =
                load_opt_sym(handle, "nvmlDeviceGetTemperatureThreshold");
            let f_get_clock: FnDeviceGetClockInfo = load_sym(handle, "nvmlDeviceGetClockInfo")?;
            let f_get_max_clock: FnDeviceGetMaxClockInfo =
                load_sym(handle, "nvmlDeviceGetMaxClockInfo")?;
            // Prefer modern nvmlDeviceGetCurrentClocksEventReasons; fall back to legacy name.
            let f_get_event_reasons: FnDeviceGetCurrentClocksEventReasons =
                load_sym(handle, "nvmlDeviceGetCurrentClocksEventReasons")
                    .or_else(|_| load_sym(handle, "nvmlDeviceGetCurrentClocksThrottleReasons"))?;
            let f_get_util: Option<FnDeviceGetUtilizationRates> =
                load_opt_sym(handle, "nvmlDeviceGetUtilizationRates");
            let f_set_locked_clocks: FnDeviceSetGpuLockedClocks =
                load_sym(handle, "nvmlDeviceSetGpuLockedClocks")?;
            let f_reset_locked_clocks: FnDeviceResetGpuLockedClocks =
                load_sym(handle, "nvmlDeviceResetGpuLockedClocks")?;

            let rc = f_init();
            if rc != NVML_SUCCESS {
                return Err(format!("nvmlInit_v2 failed (rc={rc})"));
            }

            let mut device: NvmlDevice = std::ptr::null_mut();
            let rc = f_get_handle(device_index, &mut device);
            if rc != NVML_SUCCESS {
                let _ = f_shutdown();
                return Err(format!(
                    "nvmlDeviceGetHandleByIndex_v2({device_index}) failed (rc={rc})"
                ));
            }

            let mut max_sm: c_uint = 3003;
            let _ = f_get_max_clock(device, NVML_CLOCK_SM, &mut max_sm);

            Ok(Self {
                handle,
                device,
                max_sm_clock_mhz: max_sm,
                last_applied: None,
                dry_run,
                f_shutdown,
                f_error_string,
                f_driver_version,
                f_get_name,
                f_get_power,
                f_get_temp,
                f_get_temp_threshold,
                f_get_clock,
                f_get_max_clock,
                f_get_event_reasons,
                f_get_util,
                f_set_locked_clocks,
                f_reset_locked_clocks,
            })
        })();

        if load_res.is_err() {
            unsafe {
                dlclose(handle);
            }
        }
        load_res
    }

    #[cfg(not(unix))]
    pub fn open(_device_index: u32, _dry_run: bool) -> Result<Self, String> {
        Err("NVML backend requires a Unix/Linux host".into())
    }

    fn err_str(&self, rc: NvmlReturn) -> String {
        if let Some(f) = self.f_error_string {
            let p = unsafe { f(rc) };
            if !p.is_null() {
                return unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            }
        }
        format!("NVML error {rc}")
    }

    pub fn force_apply_clock_target(&mut self, target: GpuClockTarget) -> Result<(), String> {
        self.last_applied = None;
        self.apply_clock_target(target)
    }

    pub fn last_applied(&self) -> Option<GpuClockTarget> {
        self.last_applied
    }
}

impl Drop for NvmlGpu {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.f_shutdown)();
            #[cfg(unix)]
            {
                dlclose(self.handle);
            }
        }
    }
}

impl GpuBackend for NvmlGpu {
    fn info(&self) -> Result<GpuInfo, String> {
        let mut name_buf = [0 as c_char; 128];
        let rc = unsafe { (self.f_get_name)(self.device, name_buf.as_mut_ptr(), 128) };
        let name = if rc == NVML_SUCCESS {
            unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            "Unknown NVIDIA GPU".to_string()
        };

        let mut drv_buf = [0 as c_char; 96];
        let rc = unsafe { (self.f_driver_version)(drv_buf.as_mut_ptr(), 96) };
        let driver_version = if rc == NVML_SUCCESS {
            unsafe { CStr::from_ptr(drv_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            "unknown".to_string()
        };

        let mut max_sm: c_uint = self.max_sm_clock_mhz;
        let _ = unsafe { (self.f_get_max_clock)(self.device, NVML_CLOCK_SM, &mut max_sm) };

        let read_th = |th: c_uint| -> Option<u32> {
            let f = self.f_get_temp_threshold?;
            let mut v: c_uint = 0;
            if unsafe { f(self.device, th, &mut v) } == NVML_SUCCESS {
                Some(v)
            } else {
                None
            }
        };

        Ok(GpuInfo {
            name,
            driver_version,
            max_sm_clock_mhz: max_sm,
            shutdown_temp_c: read_th(NVML_TEMP_THRESHOLD_SHUTDOWN),
            slowdown_temp_c: read_th(NVML_TEMP_THRESHOLD_SLOWDOWN),
            gpu_max_temp_c: read_th(NVML_TEMP_THRESHOLD_GPU_MAX),
        })
    }

    fn read(&self) -> Result<GpuReading, String> {
        let mut power_mw: c_uint = 0;
        let rc = unsafe { (self.f_get_power)(self.device, &mut power_mw) };
        if rc != NVML_SUCCESS {
            return Err(format!(
                "nvmlDeviceGetPowerUsage failed: {}",
                self.err_str(rc)
            ));
        }

        let mut temp: c_uint = 0;
        let rc = unsafe { (self.f_get_temp)(self.device, NVML_TEMPERATURE_GPU, &mut temp) };
        if rc != NVML_SUCCESS {
            return Err(format!(
                "nvmlDeviceGetTemperature failed: {}",
                self.err_str(rc)
            ));
        }

        let mut sm_mhz: c_uint = 0;
        let rc = unsafe { (self.f_get_clock)(self.device, NVML_CLOCK_SM, &mut sm_mhz) };
        if rc != NVML_SUCCESS {
            return Err(format!(
                "nvmlDeviceGetClockInfo(SM) failed: {}",
                self.err_str(rc)
            ));
        }

        let mut reasons: c_ulonglong = 0;
        let rc = unsafe { (self.f_get_event_reasons)(self.device, &mut reasons) };
        if rc != NVML_SUCCESS {
            return Err(format!(
                "nvmlDeviceGetCurrentClocksEventReasons failed: {}",
                self.err_str(rc)
            ));
        }

        let mut util = NvmlUtilization::default();
        if let Some(f) = self.f_get_util {
            let _ = unsafe { f(self.device, &mut util) };
        }

        Ok(GpuReading {
            power_w: (power_mw as f64) / 1000.0,
            temp_c: temp as f64,
            sm_clock_mhz: sm_mhz,
            max_clock_mhz: self.max_sm_clock_mhz,
            event_reasons: reasons,
            gpu_util_pct: util.gpu,
            mem_util_pct: util.memory,
        })
    }

    fn apply_clock_target(&mut self, target: GpuClockTarget) -> Result<(), String> {
        if self.last_applied == Some(target) {
            return Ok(());
        }
        if !self.dry_run {
            let rc = match target {
                GpuClockTarget::Unlocked => unsafe { (self.f_reset_locked_clocks)(self.device) },
                GpuClockTarget::Capped { min_mhz, max_mhz } => unsafe {
                    (self.f_set_locked_clocks)(self.device, min_mhz, max_mhz)
                },
            };
            if rc != NVML_SUCCESS {
                return Err(format!(
                    "failed to apply GPU clock target {:?}: {} (root / CAP_SYS_ADMIN required)",
                    target,
                    self.err_str(rc)
                ));
            }
        }
        self.last_applied = Some(target);
        Ok(())
    }
}

pub fn format_reasons(mask: u64) -> String {
    use crate::controller::*;
    if mask == 0 {
        return "none".into();
    }
    let mut parts = Vec::new();
    if mask & REASON_GPU_IDLE != 0 {
        parts.push("idle");
    }
    if mask & REASON_APPLICATIONS_CLOCKS != 0 {
        parts.push("app_clk");
    }
    if mask & REASON_SW_POWER_CAP != 0 {
        parts.push("sw_pwr");
    }
    if mask & REASON_HW_SLOWDOWN != 0 {
        parts.push("hw_slow");
    }
    if mask & REASON_SYNC_BOOST != 0 {
        parts.push("sync");
    }
    if mask & REASON_SW_THERMAL_SLOWDOWN != 0 {
        parts.push("sw_therm");
    }
    if mask & REASON_HW_THERMAL_SLOWDOWN != 0 {
        parts.push("hw_therm");
    }
    if mask & REASON_HW_POWER_BRAKE != 0 {
        parts.push("hw_brake");
    }
    if parts.is_empty() {
        format!("0x{mask:x}")
    } else {
        parts.join("|")
    }
}
