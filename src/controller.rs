use crate::config::GovernorConfig;

// NVML clock event / throttle reason bitmasks (from CUDA 13.0 nvml.h).
pub const REASON_GPU_IDLE: u64 = 0x0000_0000_0000_0001;
pub const REASON_APPLICATIONS_CLOCKS: u64 = 0x0000_0000_0000_0002;
pub const REASON_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
pub const REASON_HW_SLOWDOWN: u64 = 0x0000_0000_0000_0008;
pub const REASON_SYNC_BOOST: u64 = 0x0000_0000_0000_0010;
pub const REASON_SW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0020;
pub const REASON_HW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0040;
pub const REASON_HW_POWER_BRAKE: u64 = 0x0000_0000_0000_0080;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelemetrySample {
    /// Instantaneous/averaged GPU power draw in Watts.
    pub power_w: f64,
    /// GPU die temperature reported by NVML (Celsius).
    pub gpu_temp_c: f64,
    /// Current live GPU SM clock (MHz).
    pub sm_clock_mhz: u32,
    /// Hardware max boost clock reported by NVML (MHz, e.g. 3003 on GB10).
    pub max_clock_mhz: u32,
    /// NVML active clocks event reasons bitmask.
    pub event_reasons: u64,
    /// GPU compute utilization percentage (0..100).
    pub gpu_util_pct: u32,
    /// Hottest Linux ACPI thermal zone temperature in Celsius (e.g. TSOC/TS0P/TS1P).
    pub tz_max_c: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuClockTarget {
    /// No user clock cap active (`nvmlDeviceResetGpuLockedClocks`).
    Unlocked,
    /// Active lock range (`nvmlDeviceSetGpuLockedClocks(min_mhz, max_mhz)`).
    Capped { min_mhz: u32, max_mhz: u32 },
}

impl GpuClockTarget {
    pub fn max_mhz(self) -> Option<u32> {
        match self {
            Self::Unlocked => None,
            Self::Capped { max_mhz, .. } => Some(max_mhz),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuPcoreMode {
    /// Full stock P-core boost (3.9 GHz on GB10).
    FullBoost,
    /// Moderate P-core cap to keep shared SoC/TSOC cool under GPU load.
    WarmCap(u32),
    /// Aggressive P-core cap when TSOC is hot.
    HotCap(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuGovernorMode {
    /// Keep CPUs responsive during active GPU work (eliminates 338 MHz wakeup stalls between steps).
    Performance,
    /// Dynamic idle/thermal power-saving governor when GPU is idle or TSOC is hot.
    Schedutil,
}

impl CpuGovernorMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Schedutil => "schedutil",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlState {
    /// Completely clear of thermal and power envelopes; full stock boost (or peak_cap_mhz).
    Boost,
    /// Drawing above steady-state power target while thermally cool, burning burst energy bucket.
    Burst,
    /// Actively holding/walking ceiling down to enforce power or thermal envelope.
    Regulating,
    /// Immediate hard safety clamp triggered by HW throttle event or panic temperature.
    PanicClamp,
    /// Extreme thermal emergency (>= tz_emergency_c), stepping below safe_clamp_mhz.
    Emergency,
}

impl ControlState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boost => "boost",
            Self::Burst => "burst",
            Self::Regulating => "regulating",
            Self::PanicClamp => "panic_clamp",
            Self::Emergency => "emergency",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlAction {
    pub gpu_target: GpuClockTarget,
    pub cpu_mode: CpuPcoreMode,
    pub cpu_gov: CpuGovernorMode,
    /// Suggested EC fan cooling-device floor state (0..=12 for `dgx_ec_fan_control`).
    pub fan_floor_state: u32,
    pub state: ControlState,
    pub reason: &'static str,
    pub power_ema_w: f64,
    pub tz_pred_c: f64,
    pub burst_joules: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GovernorStats {
    pub ticks: u64,
    pub time_unlocked_s: f64,
    pub time_capped_s: f64,
    pub clamp_events: u64,
    pub hw_trip_events: u64,
    pub panic_events: u64,
    pub peak_power_w: f64,
    pub peak_sm_mhz: u32,
    pub peak_gpu_temp_c: f64,
    pub peak_tz_max_c: f64,
    pub min_applied_cap_mhz: Option<u32>,
}

pub struct Governor {
    cfg: GovernorConfig,
    /// Effective upper ceiling when clear (`peak_cap_mhz` or device `max_clock_mhz`).
    full_ceiling_mhz: u32,
    /// Current target ceiling MHz (`>= full_ceiling_mhz` means `Unlocked` if `peak_cap_mhz.is_none()`).
    ceiling_mhz: u32,
    /// Filtered GPU power (short EMA, tau ~ 0.35s) to smooth 50ms telemetry noise without lagging spikes.
    power_ema_w: f64,
    /// Filtered ACPI thermal max (tau ~ 0.6s) + previous value for slew rate dT/dt.
    tz_ema_c: f64,
    tz_slew_c_per_s: f64,
    initialized: bool,
    /// Remaining burst energy allowance in Joules.
    burst_joules: f64,
    /// Cooldown timer (s) during which ramp-up is suppressed.
    hold_remaining_s: f64,
    /// Accumulator (s) between ramp-up steps.
    ramp_up_accum_s: f64,
    /// Accumulator (s) between active regulating step-downs (prevents dropping 900 MHz in 1s at 20Hz).
    step_down_accum_s: f64,
    /// Consecutive ticks seeing ambiguous `REASON_HW_SLOWDOWN` under load.
    hw_slowdown_streak: u32,
    /// Current CPU P-core cap mode (with hysteresis).
    cpu_mode: CpuPcoreMode,
    /// Current CPU cpufreq governor mode (performance under active GPU load, schedutil when idle/hot).
    cpu_gov: CpuGovernorMode,
    /// Continuous GPU idle timer (s) before relaxing CPU governor back to schedutil.
    cpu_idle_s: f64,
    /// Current EC fan floor state (with hysteresis).
    fan_floor_state: u32,
    /// Previous GPU target to detect fresh clamp events.
    was_capped: bool,
    pub stats: GovernorStats,
}

impl Governor {
    pub fn new(cfg: GovernorConfig, hw_max_clock_mhz: u32) -> Self {
        let hw_max = if hw_max_clock_mhz >= 1500 {
            hw_max_clock_mhz
        } else {
            3003
        };
        let full_ceiling = cfg.peak_cap_mhz.map_or(hw_max, |p| p.min(hw_max));
        Self {
            cfg,
            full_ceiling_mhz: full_ceiling,
            ceiling_mhz: full_ceiling,
            power_ema_w: 0.0,
            tz_ema_c: 0.0,
            tz_slew_c_per_s: 0.0,
            initialized: false,
            burst_joules: cfg.burst_budget_j,
            hold_remaining_s: 0.0,
            ramp_up_accum_s: 0.0,
            step_down_accum_s: 0.0,
            hw_slowdown_streak: 0,
            cpu_mode: CpuPcoreMode::FullBoost,
            cpu_gov: CpuGovernorMode::Schedutil,
            cpu_idle_s: 0.0,
            fan_floor_state: 0,
            was_capped: false,
            stats: GovernorStats::default(),
        }
    }

    pub fn config(&self) -> &GovernorConfig {
        &self.cfg
    }

    pub fn current_ceiling_mhz(&self) -> u32 {
        self.ceiling_mhz
    }

    pub fn burst_joules(&self) -> f64 {
        self.burst_joules
    }

    fn quantize_down(&self, mhz: u32) -> u32 {
        let q = self.cfg.step_quant_mhz.max(1);
        (mhz / q) * q
    }

    fn quantize_up(&self, mhz: u32) -> u32 {
        let q = self.cfg.step_quant_mhz.max(1);
        mhz.div_ceil(q) * q
    }

    fn target_from_ceiling(&self) -> GpuClockTarget {
        if self.cfg.peak_cap_mhz.is_none() && self.ceiling_mhz >= self.full_ceiling_mhz {
            GpuClockTarget::Unlocked
        } else {
            GpuClockTarget::Capped {
                min_mhz: self.cfg.min_clock_mhz,
                max_mhz: self
                    .ceiling_mhz
                    .clamp(self.cfg.floor_clock_mhz, self.full_ceiling_mhz),
            }
        }
    }

    /// Perform bumpless transfer when first clamping down from a high/unlocked ceiling so the
    /// governor immediately engages the actual live SM clock without overshooting GB10's ~60-80 MHz
    /// `-lgc` ceiling-to-SM offset.
    ///
    /// Ignores low-power / idle P-state clock dips between requests and never seeds below
    /// `safe_clamp_mhz` so a transient lane gap cannot trap a node below the static-cap floor.
    fn bumpless_seed(&mut self, live_sm_mhz: u32, gpu_util_pct: u32, power_w: f64) {
        if gpu_util_pct < 50 || power_w < 45.0 {
            return;
        }
        let min_seed = self.cfg.safe_clamp_mhz;
        if live_sm_mhz >= min_seed && live_sm_mhz + 120 < self.ceiling_mhz {
            let seeded = self.quantize_down(live_sm_mhz.saturating_add(60));
            self.ceiling_mhz = seeded.clamp(min_seed, self.full_ceiling_mhz);
        }
    }

    pub fn step(&mut self, sample: TelemetrySample, dt_s: f64) -> ControlAction {
        let dt = dt_s.clamp(0.005, 5.0);

        // Update device max clock ceiling if reported dynamically.
        if sample.max_clock_mhz >= 1500 {
            let new_full = self
                .cfg
                .peak_cap_mhz
                .map_or(sample.max_clock_mhz, |p| p.min(sample.max_clock_mhz));
            if self.ceiling_mhz >= self.full_ceiling_mhz {
                self.ceiling_mhz = new_full;
            }
            self.full_ceiling_mhz = new_full;
        }

        // Update filters.
        if !self.initialized {
            self.power_ema_w = sample.power_w;
            self.tz_ema_c = sample.tz_max_c;
            self.tz_slew_c_per_s = 0.0;
            self.initialized = true;
        } else {
            let alpha_p = (dt / (0.35 + dt)).clamp(0.05, 1.0);
            self.power_ema_w += alpha_p * (sample.power_w - self.power_ema_w);

            let prev_tz = self.tz_ema_c;
            let alpha_t = (dt / (0.60 + dt)).clamp(0.05, 1.0);
            self.tz_ema_c += alpha_t * (sample.tz_max_c - self.tz_ema_c);

            let inst_slew = (self.tz_ema_c - prev_tz) / dt;
            let alpha_s = (dt / (1.0 + dt)).clamp(0.05, 1.0);
            self.tz_slew_c_per_s += alpha_s * (inst_slew - self.tz_slew_c_per_s);
        }

        // Predictive thermal reading (anticipates steep +5..10 C/s ramps, capped at +4 C).
        let slew_boost = (self.tz_slew_c_per_s.max(0.0) * self.cfg.slew_horizon_s).min(4.0);
        let tz_pred = sample.tz_max_c + slew_boost;

        // Tick down hold timer.
        self.hold_remaining_s = (self.hold_remaining_s - dt).max(0.0);

        // Update stats peaks.
        self.stats.ticks += 1;
        if sample.power_w > self.stats.peak_power_w {
            self.stats.peak_power_w = sample.power_w;
        }
        if sample.sm_clock_mhz > self.stats.peak_sm_mhz {
            self.stats.peak_sm_mhz = sample.sm_clock_mhz;
        }
        if sample.gpu_temp_c > self.stats.peak_gpu_temp_c {
            self.stats.peak_gpu_temp_c = sample.gpu_temp_c;
        }
        if sample.tz_max_c > self.stats.peak_tz_max_c {
            self.stats.peak_tz_max_c = sample.tz_max_c;
        }

        // Evaluate HW throttle reasons.
        let hard_hw_trip =
            (sample.event_reasons & (REASON_HW_THERMAL_SLOWDOWN | REASON_HW_POWER_BRAKE)) != 0;
        let loaded_hw_slowdown = (sample.event_reasons & REASON_HW_SLOWDOWN) != 0
            && sample.gpu_util_pct >= 50
            && sample.power_w >= 55.0;
        if loaded_hw_slowdown {
            self.hw_slowdown_streak = self.hw_slowdown_streak.saturating_add(1);
        } else {
            self.hw_slowdown_streak = 0;
        }
        let hw_trip = hard_hw_trip || self.hw_slowdown_streak >= 2;
        if hw_trip {
            self.stats.hw_trip_events += 1;
        }
        let sw_thermal = (sample.event_reasons & REASON_SW_THERMAL_SLOWDOWN) != 0;

        // Update leaky burst energy bucket (Joules above steady-state power_target_w).
        let thermally_cool_for_burst = sample.tz_max_c < self.cfg.burst_max_tz_c
            && sample.gpu_temp_c < self.cfg.burst_max_gpu_c
            && !sw_thermal
            && !hw_trip;
        let power_for_bucket = sample.power_w.max(self.power_ema_w);
        if power_for_bucket > self.cfg.power_target_w {
            let excess_w = power_for_bucket - self.cfg.power_target_w;
            self.burst_joules = (self.burst_joules - excess_w * dt).max(0.0);
        } else if thermally_cool_for_burst && self.power_ema_w < self.cfg.power_release_w {
            // Refill smoothly at up to 8 W equivalent when cool and below release power.
            let margin_w = (self.cfg.power_release_w - self.power_ema_w).min(8.0);
            self.burst_joules = (self.burst_joules + margin_w * dt).min(self.cfg.burst_budget_j);
        }
        if !thermally_cool_for_burst {
            // Drain burst allowance rapidly once we enter warm territory so we don't burst into a hot chassis.
            self.burst_joules = (self.burst_joules - 15.0 * dt).max(0.0);
        }

        // Control decision hierarchy (strict safety priority):
        // 1. Extreme thermal emergency (>= tz_emergency_c)
        // 2. HW throttle tripwire or panic temp (tz_panic_c / gpu_panic_c)
        // 3. Active thermal or power regulation
        // 4. Short cool burst (burning burst_joules within burst_max_w)
        // 5. Patient ramp-up back to Boost when strictly within hysteresis band
        let state: ControlState;
        let reason: &'static str;

        if sample.tz_max_c >= self.cfg.tz_emergency_c {
            self.bumpless_seed(sample.sm_clock_mhz, sample.gpu_util_pct, sample.power_w);
            self.step_down_accum_s += dt;
            let clamp_target = self.ceiling_mhz.min(self.cfg.safe_clamp_mhz);
            if self.ceiling_mhz > clamp_target {
                self.ceiling_mhz = clamp_target;
                self.step_down_accum_s = 0.0;
            } else if self.step_down_accum_s >= 0.50 {
                let next = self.ceiling_mhz.saturating_sub(self.cfg.step_down_mhz);
                self.ceiling_mhz = self.quantize_down(next).max(self.cfg.floor_clock_mhz);
                self.step_down_accum_s = 0.0;
            }
            self.hold_remaining_s = self.cfg.panic_cooldown_s;
            self.ramp_up_accum_s = 0.0;
            self.stats.panic_events += 1;
            state = ControlState::Emergency;
            reason = "tz_emergency";
        } else if hw_trip
            || sample.tz_max_c >= self.cfg.tz_panic_c
            || sample.gpu_temp_c >= self.cfg.gpu_panic_c
        {
            self.stats.panic_events += 1;
            // Snap immediately to safe_clamp_mhz on first trip (50 ms tripwire), then pace any
            // further reduction below safe_clamp_mhz on step_down_cadence_s so a 1 s NVML sensor
            // hold cannot hammer the ceiling to floor_clock_mhz in 300 ms.
            if self.ceiling_mhz > self.cfg.safe_clamp_mhz {
                self.ceiling_mhz = self.cfg.safe_clamp_mhz;
                self.step_down_accum_s = 0.0;
            } else if hard_hw_trip || sample.tz_max_c >= self.cfg.tz_panic_c {
                self.step_down_accum_s += dt;
                if self.step_down_accum_s >= self.cfg.step_down_cadence_s {
                    let next = self.ceiling_mhz.saturating_sub(self.cfg.step_down_mhz);
                    self.ceiling_mhz = self
                        .quantize_down(next)
                        .clamp(self.cfg.floor_clock_mhz, self.cfg.safe_clamp_mhz);
                    self.step_down_accum_s = 0.0;
                }
            }
            self.hold_remaining_s = self.cfg.panic_cooldown_s;
            self.ramp_up_accum_s = 0.0;
            state = ControlState::PanicClamp;
            reason = if hw_trip {
                "hw_throttle_trip"
            } else if sample.tz_max_c >= self.cfg.tz_panic_c {
                "tz_panic"
            } else {
                "gpu_temp_panic"
            };
        } else {
            let over_power_hard = sample.power_w >= self.cfg.power_hard_w
                || self.power_ema_w >= self.cfg.power_hard_w;
            let over_burst_cap = sample.power_w > self.cfg.burst_max_w;
            let over_power_steady =
                self.power_ema_w > self.cfg.power_target_w && self.burst_joules <= 0.0;
            let over_tz_target = (sample.tz_max_c >= self.cfg.tz_target_c
                || tz_pred >= self.cfg.tz_target_c + 1.0)
                && (self.power_ema_w >= 55.0 || sample.power_w >= 60.0);
            let over_tz_soft =
                sample.tz_max_c >= self.cfg.tz_soft_c || tz_pred >= self.cfg.tz_soft_c + 1.5;
            let over_gpu_soft = sample.gpu_temp_c >= self.cfg.gpu_soft_c;

            let need_step_down = over_power_hard
                || over_burst_cap
                || over_power_steady
                || over_tz_target
                || (over_tz_soft && self.power_ema_w > self.cfg.power_release_w)
                || (over_gpu_soft && self.power_ema_w > self.cfg.power_release_w);

            if need_step_down {
                self.bumpless_seed(sample.sm_clock_mhz, sample.gpu_util_pct, sample.power_w);
                self.step_down_accum_s += dt;
                // Cadence matched to GB10 NVML ~0.8-1.0s power refresh window to avoid blind multi-step overshoot.
                let cadence_s = if over_tz_target {
                    (self.cfg.step_down_cadence_s * 0.65).max(0.50)
                } else {
                    self.cfg.step_down_cadence_s
                };
                // Normal regulation never lowers clocks below safe_clamp_mhz (static 2,200 MHz
                // equivalent); only Emergency or persistent PanicClamp walks below safe_clamp_mhz.
                let reg_floor = self.cfg.safe_clamp_mhz.min(self.ceiling_mhz);
                // Immediately step on first entry from unlocked, then pace at cadence_s.
                if !self.was_capped || self.step_down_accum_s >= cadence_s {
                    let mult = if over_power_hard && (sample.power_w - self.cfg.power_hard_w) > 4.0
                    {
                        2
                    } else {
                        1
                    };
                    let drop = self.cfg.step_down_mhz * mult;
                    let next = self.ceiling_mhz.saturating_sub(drop);
                    self.ceiling_mhz = self
                        .quantize_down(next)
                        .clamp(reg_floor, self.full_ceiling_mhz);
                    self.step_down_accum_s = 0.0;
                }
                self.hold_remaining_s = self.hold_remaining_s.max(self.cfg.step_down_hold_s);
                self.ramp_up_accum_s = 0.0;
                state = ControlState::Regulating;
                reason = if over_power_hard || over_burst_cap {
                    "power_hard"
                } else if over_tz_target {
                    "tz_target"
                } else if over_power_steady {
                    "power_steady"
                } else if over_gpu_soft {
                    "gpu_soft"
                } else {
                    "tz_soft"
                };
            } else if power_for_bucket > self.cfg.power_target_w
                && self.burst_joules > 0.0
                && thermally_cool_for_burst
            {
                // Cool short burst: hold current ceiling (typically Unlocked) while burning burst_joules.
                self.step_down_accum_s = 0.0;
                self.ramp_up_accum_s = 0.0;
                state = ControlState::Burst;
                reason = "cool_burst";
            } else {
                // Within safe envelope; decide whether to hold or patiently ramp back up.
                self.step_down_accum_s = 0.0;
                let steady_clear = self.power_ema_w <= self.cfg.power_release_w
                    && sample.power_w <= self.cfg.power_target_w
                    && sample.tz_max_c <= self.cfg.tz_release_c
                    && tz_pred <= self.cfg.tz_soft_c
                    && sample.gpu_temp_c <= self.cfg.gpu_release_c;
                // Low-power workloads (e.g. 30-55 W decode / C4 / C8) carry no EC power-off risk
                // while safely below thermal target/panic; release hysteresis so decode never stays
                // trapped below stock boost after a prefill burst.
                let low_power_safe = self.power_ema_w <= 62.0
                    && sample.power_w <= 68.0
                    && sample.tz_max_c <= self.cfg.tz_target_c - 1.5
                    && sample.gpu_temp_c <= self.cfg.gpu_soft_c;
                let recover_to_safe = self.ceiling_mhz < self.cfg.safe_clamp_mhz
                    && sample.tz_max_c <= self.cfg.tz_panic_c - 2.0
                    && sample.gpu_temp_c <= self.cfg.gpu_soft_c;
                let clear_to_ramp = self.hold_remaining_s <= 0.0
                    && !sw_thermal
                    && (steady_clear || low_power_safe || recover_to_safe);

                if self.ceiling_mhz < self.full_ceiling_mhz {
                    if clear_to_ramp {
                        let ramp_cap = if !steady_clear && !low_power_safe && recover_to_safe {
                            self.cfg.safe_clamp_mhz
                        } else {
                            self.full_ceiling_mhz
                        };
                        let cool_idle = self.power_ema_w < 40.0 && sample.tz_max_c < 78.0;
                        let interval = if cool_idle {
                            (self.cfg.ramp_up_interval_s * 0.75).max(0.25)
                        } else {
                            self.cfg.ramp_up_interval_s
                        };
                        self.ramp_up_accum_s += dt;
                        if self.ramp_up_accum_s >= interval {
                            let step_up = if cool_idle {
                                self.cfg.step_up_mhz.max(60)
                            } else {
                                self.cfg.step_up_mhz
                            };
                            let mut next = self
                                .quantize_up(self.ceiling_mhz.saturating_add(step_up))
                                .min(ramp_cap);
                            // Snap straight to Unlocked once past GB10's natural boost knee (avoids
                            // crawling slowly through 2670..3003 MHz dead air).
                            if self.cfg.peak_cap_mhz.is_none()
                                && ramp_cap >= self.full_ceiling_mhz
                                && next >= self.cfg.snap_unlock_mhz
                            {
                                next = self.full_ceiling_mhz;
                            }
                            self.ceiling_mhz = next;
                            self.ramp_up_accum_s = 0.0;
                        }
                        state = if self.ceiling_mhz >= self.full_ceiling_mhz {
                            ControlState::Boost
                        } else {
                            ControlState::Regulating
                        };
                        reason = if state == ControlState::Boost {
                            "clear_boost"
                        } else {
                            "ramping_up"
                        };
                    } else {
                        self.ramp_up_accum_s = 0.0;
                        state = ControlState::Regulating;
                        reason = if sw_thermal {
                            "hold_sw_thermal"
                        } else if self.hold_remaining_s > 0.0 {
                            "hold_cooldown"
                        } else {
                            "hold_hysteresis"
                        };
                    }
                } else {
                    self.ramp_up_accum_s = 0.0;
                    state = ControlState::Boost;
                    reason = "clear_boost";
                }
            }
        }

        // Coordinated CPU P-core cap + active/idle cpufreq governor (with hysteresis).
        // Under active GPU inference, keep CPUs in `performance` so inter-step host wakeups
        // and multi-node NCCL/RoCE collectives never stall at 338 MHz under `schedutil`;
        // cap P-cores only under genuine heavy SoC power/heat, and drop back to `schedutil`
        // after 3 s of GPU idle (or during PanicClamp / Emergency).
        if self.cfg.manage_cpu {
            let hot_enter_c = self.cfg.tz_panic_c - 1.0;
            let hot_exit_c = self.cfg.tz_target_c - 1.5;
            let warm_enter = (self.power_ema_w > 76.0 && sample.tz_max_c > 84.0)
                || sample.tz_max_c >= self.cfg.tz_target_c;
            let warm_exit = self.power_ema_w < 68.0 && sample.tz_max_c < self.cfg.tz_soft_c - 0.5;
            self.cpu_mode = match self.cpu_mode {
                CpuPcoreMode::HotCap(_) => {
                    if sample.tz_max_c < hot_exit_c
                        && !matches!(state, ControlState::PanicClamp | ControlState::Emergency)
                    {
                        if warm_enter {
                            CpuPcoreMode::WarmCap(self.cfg.cpu_pcore_warm_khz)
                        } else {
                            CpuPcoreMode::FullBoost
                        }
                    } else {
                        CpuPcoreMode::HotCap(self.cfg.cpu_pcore_hot_khz)
                    }
                }
                CpuPcoreMode::WarmCap(_) => {
                    if sample.tz_max_c >= hot_enter_c
                        || matches!(state, ControlState::PanicClamp | ControlState::Emergency)
                    {
                        CpuPcoreMode::HotCap(self.cfg.cpu_pcore_hot_khz)
                    } else if warm_exit {
                        CpuPcoreMode::FullBoost
                    } else {
                        CpuPcoreMode::WarmCap(self.cfg.cpu_pcore_warm_khz)
                    }
                }
                CpuPcoreMode::FullBoost => {
                    if sample.tz_max_c >= hot_enter_c
                        || matches!(state, ControlState::PanicClamp | ControlState::Emergency)
                    {
                        CpuPcoreMode::HotCap(self.cfg.cpu_pcore_hot_khz)
                    } else if warm_enter {
                        CpuPcoreMode::WarmCap(self.cfg.cpu_pcore_warm_khz)
                    } else {
                        CpuPcoreMode::FullBoost
                    }
                }
            };
            let gpu_active =
                sample.gpu_util_pct > 5 || sample.power_w > 22.0 || self.power_ema_w > 22.0;
            let emergency_throttle =
                matches!(state, ControlState::PanicClamp | ControlState::Emergency);
            if emergency_throttle {
                self.cpu_idle_s = 0.0;
                self.cpu_gov = CpuGovernorMode::Schedutil;
            } else if gpu_active {
                self.cpu_idle_s = 0.0;
                self.cpu_gov = CpuGovernorMode::Performance;
            } else {
                self.cpu_idle_s += dt;
                if self.cpu_idle_s >= 3.0 {
                    self.cpu_gov = CpuGovernorMode::Schedutil;
                }
            }
        } else {
            self.cpu_mode = CpuPcoreMode::FullBoost;
            self.cpu_gov = CpuGovernorMode::Performance;
        }

        // Coordinated optional EC fan floor pre-cooling (states 0..=12 for dgx_ec_fan_control).
        if self.cfg.manage_fan {
            let desired_fan = if sample.tz_max_c >= 90.0 || state == ControlState::PanicClamp {
                12
            } else if sample.tz_max_c >= 84.0 || self.power_ema_w >= 78.0 {
                10
            } else if sample.tz_max_c >= 76.0 || self.power_ema_w >= 60.0 {
                7
            } else if sample.tz_max_c >= 68.0 || self.power_ema_w >= 40.0 {
                4
            } else {
                0
            };
            // Ramp up immediately, step down slowly with hysteresis.
            if desired_fan >= self.fan_floor_state {
                self.fan_floor_state = desired_fan;
            } else if sample.tz_max_c < 64.0 && self.power_ema_w < 30.0 {
                self.fan_floor_state = 0;
            } else if desired_fan + 3 <= self.fan_floor_state {
                self.fan_floor_state = desired_fan;
            }
        } else {
            self.fan_floor_state = 0;
        }

        let gpu_target = self.target_from_ceiling();
        let is_capped = gpu_target.max_mhz().is_some();
        if is_capped {
            self.stats.time_capped_s += dt;
            if !self.was_capped {
                self.stats.clamp_events += 1;
            }
            if let Some(m) = gpu_target.max_mhz() {
                self.stats.min_applied_cap_mhz =
                    Some(self.stats.min_applied_cap_mhz.map_or(m, |prev| prev.min(m)));
            }
        } else {
            self.stats.time_unlocked_s += dt;
        }
        self.was_capped = is_capped;

        ControlAction {
            gpu_target,
            cpu_mode: self.cpu_mode,
            cpu_gov: self.cpu_gov,
            fan_floor_state: self.fan_floor_state,
            state,
            reason,
            power_ema_w: self.power_ema_w,
            tz_pred_c: tz_pred,
            burst_joules: self.burst_joules,
        }
    }
}
