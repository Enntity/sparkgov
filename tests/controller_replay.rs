use sparkgov::config::{GovernorConfig, Profile};
use sparkgov::controller::{
    ControlState, CpuGovernorMode, CpuPcoreMode, Governor, GpuClockTarget, TelemetrySample,
    REASON_HW_POWER_BRAKE, REASON_HW_SLOWDOWN, REASON_HW_THERMAL_SLOWDOWN,
    REASON_SW_THERMAL_SLOWDOWN,
};
use sparkgov::replay::{parse_sampler_log, replay_rows};

fn sample(power_w: f64, gpu_temp_c: f64, sm_clock_mhz: u32, tz_max_c: f64) -> TelemetrySample {
    TelemetrySample {
        power_w,
        gpu_temp_c,
        sm_clock_mhz,
        max_clock_mhz: 3003,
        event_reasons: 0,
        gpu_util_pct: if power_w > 25.0 { 98 } else { 5 },
        tz_max_c,
    }
}

#[test]
fn all_profiles_validate() {
    for p in [
        Profile::Balanced,
        Profile::Performance,
        Profile::Conservative,
    ] {
        GovernorConfig::for_profile(p)
            .validate()
            .expect("built-in profile must validate");
    }
}

#[test]
fn decode_and_concurrency_stay_100pct_unlocked() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // 120 seconds of LLM decode / C4 / C8 concurrency: 50-74W, 65-79C TSOC, 2520 MHz.
    for tick in 0..2400 {
        let p = 52.0 + ((tick % 40) as f64) * 0.55; // 52..74 W
        let tz = 68.0 + ((tick % 200) as f64) * 0.05; // 68..78 C
        let act = gov.step(sample(p, 64.0, 2520, tz), 0.05);
        assert_eq!(
            act.gpu_target,
            GpuClockTarget::Unlocked,
            "decode/concurrency must never be capped (tick={tick})"
        );
        assert_eq!(act.state, ControlState::Boost);
    }
    assert_eq!(gov.stats.clamp_events, 0);
    assert_eq!(gov.stats.time_capped_s, 0.0);
    assert!(gov.stats.time_unlocked_s > 119.0);
}

#[test]
fn short_cool_prefill_burst_stays_unlocked_via_energy_bucket() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // Warmup idle at 15W, 55C
    for _ in 0..20 {
        gov.step(sample(15.0, 48.0, 300, 55.0), 0.05);
    }

    // 5.0-second cool prefill burst at 95W (real GB10 stock burst draw!) while TSOC climbs 60 -> 79C.
    // Excess = 13W * 5.0s = 65 J < 80 J burst budget -> stays 100% unlocked!
    for i in 0..100 {
        let tz = 60.0 + (i as f64) * 0.19;
        let act = gov.step(sample(95.0, 68.0, 2535, tz), 0.05);
        assert_eq!(
            act.gpu_target,
            GpuClockTarget::Unlocked,
            "short 32K prefill burst should remain unlocked (i={i}, tz={tz:.1}, burst={:.1}J)",
            act.burst_joules
        );
    }
    assert_eq!(gov.stats.clamp_events, 0);
}

#[test]
fn sustained_heavy_load_bumpless_clamps_and_recovers() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // Simulate a closed-loop GB10 thermal/power plant for 600 seconds of bf16 matmul torture.
    // Calibrated to match 2026-10-13 spark-b:
    //   2420 MHz -> ~93.5 W, 2180 MHz -> ~81 W, 2080 MHz -> ~76 W.
    //   TSOC steady-state = 42 C ambient-base + 0.65 * P_gpu (with 25 s thermal time constant),
    //   GPU die temp = TSOC - 14 C.
    let mut tz_c = 58.0f64;
    let mut max_tz = 0.0f64;
    let mut avg_mhz_acc = 0.0f64;
    let mut last_target = GpuClockTarget::Unlocked;

    for tick in 0..12_000 {
        let dt = 0.05;
        let natural_sm = 2424u32;
        let actual_sm = match last_target {
            GpuClockTarget::Unlocked => natural_sm,
            GpuClockTarget::Capped { max_mhz, .. } => natural_sm.min(max_mhz),
        };
        // Superlinear V^2*f power curve: 93.5W @ 2424 MHz, ~79W @ 2160 MHz.
        let power_w = 93.5 * ((actual_sm as f64) / 2424.0).powf(1.55);
        let tz_eq = 39.0 + 0.65 * power_w;
        tz_c += (tz_eq - tz_c) * (dt / 22.0);
        let gpu_c = tz_c - 14.0;

        let act = gov.step(sample(power_w, gpu_c, actual_sm, tz_c), dt);
        last_target = act.gpu_target;
        if tz_c > max_tz {
            max_tz = tz_c;
        }
        if tick >= 2000 {
            avg_mhz_acc += actual_sm as f64;
        }
    }

    let steady_mhz = avg_mhz_acc / 10_000.0;
    assert!(
        max_tz < 95.0,
        "closed-loop governor must hold TSOC safely below 95C (got {max_tz:.1}C)"
    );
    assert!(
        (2100.0..=2320.0).contains(&steady_mhz),
        "steady-state torture clock should cruise near 2150-2260 MHz (got {steady_mhz:.0} MHz)"
    );
    assert_eq!(gov.stats.hw_trip_events, 0);

    // Now drop to idle (15 W, 62 C) for 30 seconds -> must cleanly ramp all the way back to Unlocked.
    for _ in 0..600 {
        let act = gov.step(sample(15.0, 52.0, 300, 62.0), 0.05);
        last_target = act.gpu_target;
    }
    assert_eq!(
        last_target,
        GpuClockTarget::Unlocked,
        "governor must return to Unlocked after load cools down"
    );
}

#[test]
fn hw_thermal_tripwire_clamps_immediately_while_idle_pstate_glitch_is_ignored() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // Idle single-tick HwSlowdown (0x08) glitch during P-state transition must NOT clamp.
    let mut idle_glitch = sample(12.0, 48.0, 305, 52.0);
    idle_glitch.event_reasons = REASON_HW_SLOWDOWN;
    let act = gov.step(idle_glitch, 0.05);
    assert_eq!(act.gpu_target, GpuClockTarget::Unlocked);
    assert_eq!(gov.stats.hw_trip_events, 0);

    // Real HwThermalSlowdown (0x40) under load must panic-clamp on tick 1!
    let mut real_trip = sample(86.0, 80.0, 2310, 91.0);
    real_trip.event_reasons = REASON_HW_THERMAL_SLOWDOWN | REASON_HW_SLOWDOWN;
    let act = gov.step(real_trip, 0.05);
    assert_eq!(act.state, ControlState::PanicClamp);
    assert_eq!(act.reason, "hw_throttle_trip");
    assert!(act.gpu_target.max_mhz().unwrap() <= cfg.safe_clamp_mhz);
    assert_eq!(gov.stats.hw_trip_events, 1);

    // HwPowerBrake (0x80) also panic-clamps immediately.
    let mut pb = sample(84.0, 74.0, 2250, 82.0);
    pb.event_reasons = REASON_HW_POWER_BRAKE;
    let act2 = gov.step(pb, 0.05);
    assert_eq!(act2.state, ControlState::PanicClamp);
    assert_eq!(gov.stats.hw_trip_events, 2);
}

#[test]
fn sw_thermal_slowdown_freezes_ramp_up_without_panic() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // First enter capped state via sustained power.
    for _ in 0..200 {
        gov.step(sample(89.0, 76.0, 2320, 88.0), 0.05);
    }
    let capped_mhz = gov.current_ceiling_mhz();
    assert!(capped_mhz < 2300);

    // Cool down power/temp but keep SW_THERMAL_SLOWDOWN active -> must hold ceiling, not ramp up.
    for _ in 0..100 {
        let mut s = sample(72.0, 72.0, capped_mhz, 81.0);
        s.event_reasons = REASON_SW_THERMAL_SLOWDOWN;
        let act = gov.step(s, 0.05);
        assert_ne!(act.state, ControlState::PanicClamp);
        assert_eq!(gov.current_ceiling_mhz(), capped_mhz);
    }
}

#[test]
fn cpu_pcore_and_fan_hysteresis_track_thermal_load() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    let act_idle = gov.step(sample(12.0, 48.0, 305, 55.0), 0.05);
    assert_eq!(act_idle.cpu_mode, CpuPcoreMode::FullBoost);
    assert_eq!(act_idle.cpu_gov, CpuGovernorMode::Schedutil);
    assert_eq!(act_idle.fan_floor_state, 0);

    // Moderate GPU inference load (60 W, 72 C) -> stays FullBoost + Performance governor (no 338 MHz wakeup stalls).
    let mut act = act_idle;
    for _ in 0..30 {
        act = gov.step(sample(60.0, 64.0, 2500, 72.0), 0.05);
    }
    assert_eq!(act.cpu_mode, CpuPcoreMode::FullBoost);
    assert_eq!(act.cpu_gov, CpuGovernorMode::Performance);

    // Brief 1.0 s pause between inference requests stays Performance (3 s idle hysteresis).
    for _ in 0..20 {
        act = gov.step(sample(14.0, 54.0, 305, 62.0), 0.05);
    }
    assert_eq!(act.cpu_gov, CpuGovernorMode::Performance);

    // Heavy GPU load (>76 W, TSOC > 84 C) -> WarmCap + Performance + fan pre-cooling.
    for _ in 0..40 {
        act = gov.step(sample(82.0, 72.0, 2400, 86.0), 0.05);
    }
    assert_eq!(act.cpu_mode, CpuPcoreMode::WarmCap(cfg.cpu_pcore_warm_khz));
    assert_eq!(act.cpu_gov, CpuGovernorMode::Performance);
    assert!(act.fan_floor_state >= 10);

    // Near-panic TSOC (>= 93.5 C) -> HotCap; during normal Regulating active inference stays
    // Performance, while PanicClamp drops to Schedutil + high fan floor.
    for _ in 0..30 {
        act = gov.step(sample(82.0, 80.0, 2205, 95.0), 0.05);
    }
    assert_eq!(act.cpu_mode, CpuPcoreMode::HotCap(cfg.cpu_pcore_hot_khz));
    assert_eq!(act.cpu_gov, CpuGovernorMode::Schedutil);
    assert_eq!(act.fan_floor_state, 12);

    // Cool completely for >3 s idle -> restores FullBoost, Schedutil, and fan floor 0.
    for _ in 0..80 {
        act = gov.step(sample(15.0, 50.0, 305, 60.0), 0.05);
    }
    assert_eq!(act.cpu_mode, CpuPcoreMode::FullBoost);
    assert_eq!(act.cpu_gov, CpuGovernorMode::Schedutil);
    assert_eq!(act.fan_floor_state, 0);
}

#[test]
fn replay_actual_2026_10_13_spark_b_power_off_intervenes_immediately() {
    // Excerpt from real 2026-10-13 sampler-spark-b-1s.log (L80..L156 right before hard power-off).
    let log = "\
2026-10-13T18:24:23.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=61,56.30,2424,0x0000000000000000 tzmax=62
2026-10-13T18:24:24.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=65,93.70,2424,0x0000000000000000 tzmax=75
2026-10-13T18:24:25.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=66,93.40,2314,0x0000000000000000 tzmax=80
2026-10-13T18:24:26.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=67,93.20,2314,0x0000000000000000 tzmax=82
2026-10-13T18:24:27.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=68,91.90,2275,0x0000000000000000 tzmax=83
2026-10-13T18:24:28.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=69,92.80,2307,0x0000000000000000 tzmax=84
2026-10-13T18:24:29.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=70,92.60,2281,0x0000000000000000 tzmax=86
2026-10-13T18:24:30.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=70,92.60,2307,0x0000000000000000 tzmax=86
2026-10-13T18:24:31.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=71,92.50,2288,0x0000000000000000 tzmax=87
2026-10-13T18:24:32.00 121776196 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=71,90.50,2281,0x0000000000000000 tzmax=88
2026-10-13T18:25:23.59 121785256 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=80,88.34,2203,0x0000000000000048 tzmax=96
2026-10-13T18:25:36.09 121739320 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=79,88.39,2216,0x0000000000000068 tzmax=98
2026-10-13T18:25:42.37 121733000 some avg10=0.00 avg60=0.00 avg300=0.00 total=16 gpu=81,85.29,2177,0x0000000000000020 tzmax=97
";
    let rows = parse_sampler_log(log);
    assert_eq!(rows.len(), 13);

    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let rep = replay_rows(cfg, &rows, 1.0);
    // Must intervene within the first ~7 seconds of the 93W sustained torture (70s before power-off)!
    assert!(
        rep.first_clamp_line.unwrap_or(999) <= 9,
        "expected early clamp well before thermal runaway, got {:?}",
        rep.first_clamp_line
    );
    assert!(rep.min_ceiling_mhz <= cfg.safe_clamp_mhz);
    assert!(rep.hw_trip_events >= 2);
}

#[test]
fn idle_clock_dip_between_lanes_never_seeds_below_safe_clamp() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // Warm up with active prefill near 88 C TSOC.
    for _ in 0..40 {
        gov.step(sample(84.0, 76.0, 2418, 87.5), 0.05);
    }
    // Brief inter-request idle clock dip (1740 MHz, 18 W, util 10%) while TSOC is still 88.6 C.
    let dip = TelemetrySample {
        power_w: 18.0,
        gpu_temp_c: 76.0,
        sm_clock_mhz: 1740,
        max_clock_mhz: 3003,
        event_reasons: 0,
        gpu_util_pct: 10,
        tz_max_c: 88.6,
    };
    let act = gov.step(dip, 0.05);
    if let Some(cap) = act.gpu_target.max_mhz() {
        assert!(
            cap >= cfg.safe_clamp_mhz,
            "idle dip must never seed ceiling below safe_clamp_mhz (got {cap})"
        );
    }
}

#[test]
fn panic_clamp_paces_below_safe_clamp_and_releases_for_decode() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // 1.0 s of sustained gpu_temp_panic (20 ticks of stale NVML 86 C at 48 W):
    // must snap to safe_clamp_mhz (2205) and NEVER hammer to 1800 MHz!
    for _ in 0..20 {
        let act = gov.step(sample(48.0, 86.0, 2392, 88.0), 0.05);
        assert_eq!(act.state, ControlState::PanicClamp);
        assert_eq!(act.gpu_target.max_mhz(), Some(cfg.safe_clamp_mhz));
    }

    // Drop back to warm 42 W decode at TSOC 86.5 C / GPU 75 C for 12 seconds ->
    // must clear panic cooldown and ramp all the way back to Unlocked (never trapped in hold_hysteresis)!
    let mut last = GpuClockTarget::Capped {
        min_mhz: 300,
        max_mhz: cfg.safe_clamp_mhz,
    };
    for _ in 0..240 {
        let act = gov.step(sample(42.0, 75.0, 2420, 86.5), 0.05);
        last = act.gpu_target;
    }
    assert_eq!(
        last,
        GpuClockTarget::Unlocked,
        "warm 42 W decode must unlock after cooldown instead of trapping in hold_hysteresis"
    );
}

#[test]
fn normal_regulation_never_drops_below_safe_clamp_and_keeps_decode_cpus_performance() {
    let cfg = GovernorConfig::for_profile(Profile::Balanced);
    let mut gov = Governor::new(cfg, 3003);

    // 60 s of heavy 90 W prefill at 92 C TSOC -> normal Regulating must floor at safe_clamp_mhz.
    for _ in 0..1200 {
        let act = gov.step(sample(90.0, 81.0, 2350, 92.0), 0.05);
        if let Some(cap) = act.gpu_target.max_mhz() {
            assert!(
                cap >= cfg.safe_clamp_mhz,
                "normal regulation must not drop below safe_clamp_mhz (got {cap})"
            );
        }
    }

    // 60 s of warm 40 W decode at 87.5 C TSOC -> stays Unlocked (after release) and keeps Performance CPU.
    let mut last_act = gov.step(sample(40.0, 74.0, 2450, 87.5), 0.05);
    for _ in 0..1200 {
        last_act = gov.step(sample(40.0, 74.0, 2450, 87.5), 0.05);
    }
    assert_eq!(last_act.gpu_target, GpuClockTarget::Unlocked);
    assert_eq!(last_act.cpu_mode, CpuPcoreMode::FullBoost);
    assert_eq!(last_act.cpu_gov, CpuGovernorMode::Performance);
}

#[test]
fn firmware_recommended_profile_defaults_to_balanced_for_all_bios() {
    use sparkgov::sysfs::FirmwareInfo;
    for bios in ["5.36_0ACUM018", "5.36_0ACUM027", "unknown"] {
        let fw = FirmwareInfo {
            product_name: "NVIDIA_DGX_Spark".into(),
            bios_version: bios.into(),
            bios_date: "08/06/2025".into(),
            warnings: vec![],
        };
        assert_eq!(fw.recommended_profile(), Profile::Balanced);
    }
}
