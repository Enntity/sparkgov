use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Balanced,
    Performance,
    Conservative,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "balanced" | "default" => Ok(Self::Balanced),
            "performance" | "perf" => Ok(Self::Performance),
            "conservative" | "safe" => Ok(Self::Conservative),
            _ => Err(format!(
                "unknown profile '{s}' (expected: balanced, performance, conservative)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Conservative => "conservative",
        }
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GovernorConfig {
    pub profile: Profile,
    /// Control loop poll interval in milliseconds (default 50 ms = 20 Hz).
    pub poll_interval_ms: u64,
    /// Minimum SM clock floor passed to `-lgc min,max` so idle downclocking still works.
    pub min_clock_mhz: u32,
    /// Hard floor below which the governor will not reduce max clock unless thermal emergency >= tz_emergency_c.
    pub floor_clock_mhz: u32,
    /// Known-safe clock ceiling used for panic clamps and fail-safe shutdown restore.
    pub safe_clamp_mhz: u32,
    /// Optional hard upper ceiling even when cool & clear. `None` = true `ResetGpuLockedClocks` (stock boost).
    pub peak_cap_mhz: Option<u32>,
    /// Quantization step in MHz (GB10 PLL steps are ~6.5-15 MHz; 15 MHz avoids NVML chatter).
    pub step_quant_mhz: u32,
    /// Fast step-down per active control step (MHz).
    pub step_down_mhz: u32,
    /// Minimum seconds between normal regulating step-downs (matched to NVML ~0.8-1.0 s power refresh).
    pub step_down_cadence_s: f64,
    /// Patient step-up per release interval (MHz).
    pub step_up_mhz: u32,
    /// Minimum seconds between step-up increments.
    pub ramp_up_interval_s: f64,
    /// Once ceiling ramps above this MHz (above GB10's ~2.55-2.60 GHz real boost knee), snap straight to Unlocked.
    pub snap_unlock_mhz: u32,
    /// Cooldown seconds after a panic clamp before any step-up is allowed.
    pub panic_cooldown_s: f64,
    /// Cooldown seconds after any normal throttle step-down before step-up starts.
    pub step_down_hold_s: f64,

    // --- Power envelope (Watts) ---
    /// Sustained steady-state GPU power target (W).
    pub power_target_w: f64,
    /// Hard power threshold triggering immediate step-down even if burst budget remains.
    pub power_hard_w: f64,
    /// Release hysteresis power threshold: must be below this to ramp ceiling back up.
    pub power_release_w: f64,
    /// Short-burst energy allowance (Joules above `power_target_w`) while thermally cool.
    pub burst_budget_j: f64,
    /// Maximum burst power allowed while consuming the burst energy bucket (W).
    pub burst_max_w: f64,
    /// Maximum `tz_max_c` below which burst energy may be consumed/refilled.
    pub burst_max_tz_c: f64,
    /// Maximum `gpu_temp_c` below which burst energy may be consumed.
    pub burst_max_gpu_c: f64,

    // --- Thermal envelope (Celsius) ---
    /// Hottest ACPI zone (`TSOC`/`TS0P`/`TS1P`) soft threshold to begin gentle ceiling trim.
    pub tz_soft_c: f64,
    /// Hottest ACPI zone target ceiling (actively walk clock down above this).
    pub tz_target_c: f64,
    /// Hottest ACPI zone panic threshold (instant clamp to `safe_clamp_mhz`).
    pub tz_panic_c: f64,
    /// Extreme emergency threshold (walk down below `safe_clamp_mhz` toward `floor_clock_mhz`).
    pub tz_emergency_c: f64,
    /// Release hysteresis threshold on `tz_max_c` before ramping back up.
    pub tz_release_c: f64,
    /// Predictive thermal horizon in seconds (`tz_pred = tz + clamp(dT/dt, 0..max) * horizon`).
    pub slew_horizon_s: f64,
    /// GPU die sensor (`nvidia-smi` temp) soft threshold.
    pub gpu_soft_c: f64,
    /// GPU die sensor panic threshold (note: GB10 TSOC is typically 11-17 C hotter than GPU temp).
    pub gpu_panic_c: f64,
    /// GPU die sensor release threshold.
    pub gpu_release_c: f64,

    // --- Coordinated CPU & EC fan management ---
    /// Switch CPU cpufreq governor to `schedutil` and cap P-cores under heavy GPU load.
    pub manage_cpu: bool,
    /// P-core (`X925`) max frequency (kHz) when GPU is drawing moderate-high load (`>60 W` or `tz>82 C`).
    pub cpu_pcore_warm_khz: u32,
    /// P-core (`X925`) max frequency (kHz) when `tz_max` is hot (`>88 C`).
    pub cpu_pcore_hot_khz: u32,
    /// Auto-detect and manage optional EC fan floor cooling device (e.g. `dgx_ec_fan_control` on EC 0x03000508).
    pub manage_fan: bool,

    // --- Safety ---
    /// Fail-safe GPU ceiling applied on clean exit (`None` = reset clocks, `Some(2200)` = safe lock).
    pub exit_restore_cap_mhz: Option<u32>,
}

impl GovernorConfig {
    pub fn for_profile(profile: Profile) -> Self {
        match profile {
            Profile::Balanced => Self {
                profile,
                poll_interval_ms: 50,
                min_clock_mhz: 300,
                floor_clock_mhz: 1800,
                safe_clamp_mhz: 2205,
                peak_cap_mhz: None,
                step_quant_mhz: 15,
                step_down_mhz: 45,
                step_down_cadence_s: 0.90,
                step_up_mhz: 45,
                ramp_up_interval_s: 0.45,
                snap_unlock_mhz: 2670,
                panic_cooldown_s: 10.0,
                step_down_hold_s: 1.5,

                power_target_w: 82.0,
                power_hard_w: 96.0,
                power_release_w: 78.5,
                burst_budget_j: 80.0,
                burst_max_w: 100.0,
                burst_max_tz_c: 84.0,
                burst_max_gpu_c: 78.0,

                tz_soft_c: 87.0,
                tz_target_c: 91.0,
                tz_panic_c: 94.5,
                tz_emergency_c: 97.0,
                tz_release_c: 84.5,
                slew_horizon_s: 1.2,
                gpu_soft_c: 81.0,
                gpu_panic_c: 85.0,
                gpu_release_c: 79.0,

                manage_cpu: true,
                cpu_pcore_warm_khz: 3_000_000,
                cpu_pcore_hot_khz: 2_600_000,
                manage_fan: true,

                exit_restore_cap_mhz: Some(2200),
            },
            Profile::Performance => Self {
                profile,
                poll_interval_ms: 50,
                min_clock_mhz: 300,
                floor_clock_mhz: 1860,
                safe_clamp_mhz: 2235,
                peak_cap_mhz: None,
                step_quant_mhz: 15,
                step_down_mhz: 45,
                step_down_cadence_s: 0.90,
                step_up_mhz: 45,
                ramp_up_interval_s: 0.40,
                snap_unlock_mhz: 2670,
                panic_cooldown_s: 8.0,
                step_down_hold_s: 1.2,

                power_target_w: 85.0,
                power_hard_w: 99.0,
                power_release_w: 81.5,
                burst_budget_j: 120.0,
                burst_max_w: 102.0,
                burst_max_tz_c: 87.0,
                burst_max_gpu_c: 80.0,

                tz_soft_c: 89.5,
                tz_target_c: 92.5,
                tz_panic_c: 95.5,
                tz_emergency_c: 97.5,
                tz_release_c: 87.0,
                slew_horizon_s: 1.0,
                gpu_soft_c: 83.0,
                gpu_panic_c: 86.0,
                gpu_release_c: 81.0,

                manage_cpu: true,
                cpu_pcore_warm_khz: 3_200_000,
                cpu_pcore_hot_khz: 2_800_000,
                manage_fan: true,

                exit_restore_cap_mhz: Some(2200),
            },
            Profile::Conservative => Self {
                profile,
                poll_interval_ms: 50,
                min_clock_mhz: 300,
                floor_clock_mhz: 1740,
                safe_clamp_mhz: 2130,
                peak_cap_mhz: Some(2550),
                step_quant_mhz: 15,
                step_down_mhz: 45,
                step_down_cadence_s: 0.90,
                step_up_mhz: 30,
                ramp_up_interval_s: 0.60,
                snap_unlock_mhz: 2550,
                panic_cooldown_s: 12.0,
                step_down_hold_s: 2.0,

                power_target_w: 78.0,
                power_hard_w: 88.0,
                power_release_w: 74.0,
                burst_budget_j: 35.0,
                burst_max_w: 92.0,
                burst_max_tz_c: 80.0,
                burst_max_gpu_c: 75.0,

                tz_soft_c: 83.0,
                tz_target_c: 87.0,
                tz_panic_c: 91.5,
                tz_emergency_c: 95.0,
                tz_release_c: 80.5,
                slew_horizon_s: 1.5,
                gpu_soft_c: 77.0,
                gpu_panic_c: 81.0,
                gpu_release_c: 75.0,

                manage_cpu: true,
                cpu_pcore_warm_khz: 2_800_000,
                cpu_pcore_hot_khz: 2_400_000,
                manage_fan: true,

                exit_restore_cap_mhz: Some(2200),
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.poll_interval_ms < 10 || self.poll_interval_ms > 2000 {
            return Err(format!(
                "poll_interval_ms={} out of range [10, 2000]",
                self.poll_interval_ms
            ));
        }
        if self.min_clock_mhz < 100 || self.min_clock_mhz >= self.floor_clock_mhz {
            return Err("min_clock_mhz must be >= 100 and < floor_clock_mhz".into());
        }
        if self.floor_clock_mhz > self.safe_clamp_mhz {
            return Err("floor_clock_mhz must be <= safe_clamp_mhz".into());
        }
        if let Some(peak) = self.peak_cap_mhz {
            if peak < self.safe_clamp_mhz {
                return Err("peak_cap_mhz must be >= safe_clamp_mhz".into());
            }
        }
        if self.step_quant_mhz == 0 || self.step_down_mhz == 0 || self.step_up_mhz == 0 {
            return Err("clock step parameters must be > 0".into());
        }
        if !(self.power_release_w <= self.power_target_w
            && self.power_target_w <= self.power_hard_w)
        {
            return Err("require power_release_w <= power_target_w <= power_hard_w".into());
        }
        if !(self.tz_release_c <= self.tz_soft_c
            && self.tz_soft_c <= self.tz_target_c
            && self.tz_target_c <= self.tz_panic_c
            && self.tz_panic_c <= self.tz_emergency_c)
        {
            return Err(
                "require tz_release_c <= tz_soft_c <= tz_target_c <= tz_panic_c <= tz_emergency_c"
                    .into(),
            );
        }
        if !(self.gpu_release_c <= self.gpu_soft_c && self.gpu_soft_c <= self.gpu_panic_c) {
            return Err("require gpu_release_c <= gpu_soft_c <= gpu_panic_c".into());
        }
        Ok(())
    }
}
