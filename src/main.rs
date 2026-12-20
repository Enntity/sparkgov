use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sparkgov::config::{GovernorConfig, Profile};
use sparkgov::controller::{
    ControlAction, CpuPcoreMode, Governor, GpuClockTarget, TelemetrySample,
};
use sparkgov::nvml::{format_reasons, GpuBackend, NvmlGpu};
use sparkgov::replay::{parse_sampler_log, replay_rows};
use sparkgov::signals;
use sparkgov::sysfs::{read_firmware_info, read_thermal_zones, CpuManager, EcFanManager};

const DEFAULT_STATUS_FILE: &str = "/run/sparkgov/status.json";
const DEFAULT_PID_FILE: &str = "/run/sparkgov/sparkgov.pid";

fn usage() {
    eprintln!(
        "\
sparkgov {} — Dynamic closed-loop GPU boost, power, and thermal governor for NVIDIA DGX Spark (GB10)

USAGE:
  sparkgov run [OPTIONS]           Run the closed-loop governor daemon (20 Hz default)
  sparkgov stop [--pid-file PATH]  Gracefully stop a running sparkgov daemon via SIGTERM
  sparkgov status [--json]         Print live GPU, ACPI thermal zones, CPU, firmware, and daemon state
  sparkgov watch [--interval-ms N] Live 0.5 s telemetry monitor
  sparkgov replay <LOG> [OPTIONS]  Replay historical 1 Hz sampler telemetry through the governor
  sparkgov print-service [OPTIONS] Print hardened systemd unit with 2200 MHz fail-safe ExecStopPost

RUN OPTIONS:
  --profile <auto|balanced|performance|conservative>  Control profile (default: auto)
  --device <N>                                   NVML GPU index (default: 0)
  --poll-ms <N>                                  Loop period in ms (default: 50)
  --duration-s <SEC>                             Exit cleanly after SEC seconds (optional)
  --power-target <W>                             Sustained GPU power target in Watts
  --power-hard <W>                               Hard GPU power threshold in Watts
  --burst-j <J>                                  Cool burst energy allowance in Joules
  --tz-soft <C>                                  ACPI thermal zone soft trim threshold (C)
  --tz-target <C>                                ACPI thermal zone active target ceiling (C)
  --tz-panic <C>                                 ACPI thermal zone immediate panic clamp (C)
  --safe-clamp <MHZ>                             Safe panic/fallback clock ceiling (MHz)
  --peak-cap <MHZ>                               Optional hard max clock cap even when cool (0 = unlocked)
  --no-cpu                                       Do not switch CPU governor or cap P-cores
  --no-fan                                       Do not manage optional EC fan floor device
  --exit-reset                                   Reset GPU clocks on clean exit instead of 2200 MHz safe lock
  --dry-run                                      Compute control decisions without mutating hardware
  --status-file <PATH>                           Atomic JSON status path (default: {DEFAULT_STATUS_FILE})
  --pid-file <PATH>                              Singleton PID file path (default: {DEFAULT_PID_FILE}; 'none' disables)
  --log-jsonl <PATH>                             Append 1 Hz + transition telemetry as JSONL
  --verbose                                      Log state transitions and periodic telemetry to stderr
  -h, --help                                     Show this help
",
        env!("CARGO_PKG_VERSION")
    );
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_profile_selector(s: &str) -> Result<Option<Profile>, String> {
    if s.eq_ignore_ascii_case("auto") {
        Ok(None)
    } else {
        Profile::parse(s).map(Some)
    }
}

fn parse_run_args(args: &[String]) -> Result<RunOpts, String> {
    let mut profile_opt: Option<Profile> = None;
    let mut device = 0u32;
    let mut dry_run = false;
    let mut verbose = false;
    let mut duration_s: Option<f64> = None;
    let mut status_file = Some(PathBuf::from(DEFAULT_STATUS_FILE));
    let mut pid_file = Some(PathBuf::from(DEFAULT_PID_FILE));
    let mut log_jsonl: Option<PathBuf> = None;

    // First scan for --profile so explicit overrides apply on top of the selected profile.
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--profile" {
            let v = next_arg(args, &mut i, "--profile")?;
            profile_opt = parse_profile_selector(&v)?;
        }
        i += 1;
    }

    let profile = profile_opt.unwrap_or_else(|| read_firmware_info().recommended_profile());
    let mut cfg = GovernorConfig::for_profile(profile);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => {
                let _ = next_arg(args, &mut i, "--profile")?;
            }
            "--device" => {
                device = next_arg(args, &mut i, "--device")?
                    .parse()
                    .map_err(|_| "invalid --device".to_string())?;
            }
            "--poll-ms" => {
                cfg.poll_interval_ms = next_arg(args, &mut i, "--poll-ms")?
                    .parse()
                    .map_err(|_| "invalid --poll-ms".to_string())?;
            }
            "--duration-s" => {
                let v: f64 = next_arg(args, &mut i, "--duration-s")?
                    .parse()
                    .map_err(|_| "invalid --duration-s".to_string())?;
                if v <= 0.0 {
                    return Err("--duration-s must be > 0".into());
                }
                duration_s = Some(v);
            }
            "--power-target" => {
                cfg.power_target_w = next_arg(args, &mut i, "--power-target")?
                    .parse()
                    .map_err(|_| "invalid --power-target".to_string())?;
                cfg.power_release_w = (cfg.power_target_w - 3.5).max(30.0);
            }
            "--power-hard" => {
                cfg.power_hard_w = next_arg(args, &mut i, "--power-hard")?
                    .parse()
                    .map_err(|_| "invalid --power-hard".to_string())?;
            }
            "--burst-j" => {
                cfg.burst_budget_j = next_arg(args, &mut i, "--burst-j")?
                    .parse()
                    .map_err(|_| "invalid --burst-j".to_string())?;
            }
            "--tz-soft" => {
                cfg.tz_soft_c = next_arg(args, &mut i, "--tz-soft")?
                    .parse()
                    .map_err(|_| "invalid --tz-soft".to_string())?;
            }
            "--tz-target" => {
                cfg.tz_target_c = next_arg(args, &mut i, "--tz-target")?
                    .parse()
                    .map_err(|_| "invalid --tz-target".to_string())?;
            }
            "--tz-panic" => {
                cfg.tz_panic_c = next_arg(args, &mut i, "--tz-panic")?
                    .parse()
                    .map_err(|_| "invalid --tz-panic".to_string())?;
            }
            "--safe-clamp" => {
                cfg.safe_clamp_mhz = next_arg(args, &mut i, "--safe-clamp")?
                    .parse()
                    .map_err(|_| "invalid --safe-clamp".to_string())?;
            }
            "--peak-cap" => {
                let v: u32 = next_arg(args, &mut i, "--peak-cap")?
                    .parse()
                    .map_err(|_| "invalid --peak-cap".to_string())?;
                cfg.peak_cap_mhz = if v == 0 { None } else { Some(v) };
            }
            "--no-cpu" => cfg.manage_cpu = false,
            "--no-fan" => cfg.manage_fan = false,
            "--exit-reset" => cfg.exit_restore_cap_mhz = None,
            "--dry-run" => dry_run = true,
            "--verbose" | "-v" => verbose = true,
            "--status-file" => {
                let v = next_arg(args, &mut i, "--status-file")?;
                status_file = if v == "none" || v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--pid-file" => {
                let v = next_arg(args, &mut i, "--pid-file")?;
                pid_file = if v == "none" || v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--log-jsonl" => {
                log_jsonl = Some(PathBuf::from(next_arg(args, &mut i, "--log-jsonl")?));
            }
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    cfg.validate()?;
    Ok(RunOpts {
        cfg,
        device,
        dry_run,
        verbose,
        duration_s,
        status_file,
        pid_file,
        log_jsonl,
    })
}

struct RunOpts {
    cfg: GovernorConfig,
    device: u32,
    dry_run: bool,
    verbose: bool,
    duration_s: Option<f64>,
    status_file: Option<PathBuf>,
    pid_file: Option<PathBuf>,
    log_jsonl: Option<PathBuf>,
}

fn format_telemetry_json(
    ts_ms: u64,
    profile: Profile,
    dry_run: bool,
    sample: &TelemetrySample,
    max_zone_label: &str,
    action: &ControlAction,
    gov: &Governor,
) -> String {
    let cap_json = match action.gpu_target.max_mhz() {
        Some(m) => m.to_string(),
        None => "null".to_string(),
    };
    let min_cap_json = match gov.stats.min_applied_cap_mhz {
        Some(m) => m.to_string(),
        None => "null".to_string(),
    };
    let cpu_str = match action.cpu_mode {
        CpuPcoreMode::FullBoost => "full".to_string(),
        CpuPcoreMode::WarmCap(k) => format!("warm_{}mhz", k / 1000),
        CpuPcoreMode::HotCap(k) => format!("hot_{}mhz", k / 1000),
    };
    format!(
        "{{\"ts_ms\":{},\"profile\":\"{}\",\"dry_run\":{},\"state\":\"{}\",\"reason\":\"{}\",\"unlocked\":{},\"ceiling_mhz\":{},\"sm_mhz\":{},\"power_w\":{:.2},\"power_ema_w\":{:.2},\"gpu_temp_c\":{:.1},\"tz_max_c\":{:.1},\"tz_max_label\":\"{}\",\"tz_pred_c\":{:.1},\"gpu_util_pct\":{},\"event_reasons\":\"0x{:08x}\",\"event_reasons_text\":\"{}\",\"burst_joules\":{:.1},\"cpu_mode\":\"{}\",\"cpu_gov\":\"{}\",\"fan_floor\":{},\"ticks\":{},\"time_unlocked_s\":{:.2},\"time_capped_s\":{:.2},\"clamp_events\":{},\"panic_events\":{},\"hw_trip_events\":{},\"peak_power_w\":{:.2},\"peak_sm_mhz\":{},\"peak_gpu_temp_c\":{:.1},\"peak_tz_max_c\":{:.1},\"min_applied_cap_mhz\":{}}}",
        ts_ms,
        profile.as_str(),
        dry_run,
        action.state.as_str(),
        action.reason,
        action.gpu_target == GpuClockTarget::Unlocked,
        cap_json,
        sample.sm_clock_mhz,
        sample.power_w,
        action.power_ema_w,
        sample.gpu_temp_c,
        sample.tz_max_c,
        json_escape(max_zone_label),
        action.tz_pred_c,
        sample.gpu_util_pct,
        sample.event_reasons,
        json_escape(&format_reasons(sample.event_reasons)),
        action.burst_joules,
        cpu_str,
        action.cpu_gov.as_str(),
        action.fan_floor_state,
        gov.stats.ticks,
        gov.stats.time_unlocked_s,
        gov.stats.time_capped_s,
        gov.stats.clamp_events,
        gov.stats.panic_events,
        gov.stats.hw_trip_events,
        gov.stats.peak_power_w,
        gov.stats.peak_sm_mhz,
        gov.stats.peak_gpu_temp_c,
        gov.stats.peak_tz_max_c,
        min_cap_json
    )
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, content).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let opts = parse_run_args(args)?;
    signals::install_handlers();

    // Enforce singleton daemon when mutating hardware so two governors cannot fight over NVML.
    let active_pid_file = if opts.dry_run {
        None
    } else {
        opts.pid_file.clone()
    };
    if let Some(ref pf) = active_pid_file {
        if let Ok(raw) = fs::read_to_string(pf) {
            if let Ok(existing_pid) = raw.trim().parse::<u32>() {
                if existing_pid != std::process::id() && signals::pid_is_alive(existing_pid) {
                    return Err(format!(
                        "another sparkgov instance is already running (pid {existing_pid}, {}); stop it first with `sparkgov stop` or `systemctl stop sparkgov.service`",
                        pf.display()
                    ));
                }
            }
        }
        if let Some(parent) = pf.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(pf, format!("{}\n", std::process::id()));
    }

    let mut gpu = NvmlGpu::open(opts.device, opts.dry_run)?;
    let info = gpu.info()?;
    let fw = read_firmware_info();
    let mut cpu = CpuManager::discover(opts.dry_run);
    let mut fan = EcFanManager::discover(opts.dry_run);

    eprintln!(
        "sparkgov {} starting: profile={} dry_run={} poll={}ms gpu='{}' driver={} max_sm={}MHz",
        env!("CARGO_PKG_VERSION"),
        opts.cfg.profile,
        opts.dry_run,
        opts.cfg.poll_interval_ms,
        info.name,
        info.driver_version,
        info.max_sm_clock_mhz
    );
    eprintln!(
        "  envelope: power_target={:.1}W power_hard={:.1}W burst={:.0}J@{:.1}W | tz_soft={:.1}C tz_target={:.1}C tz_panic={:.1}C | gpu_soft={:.1}C gpu_panic={:.1}C | safe_clamp={}MHz peak_cap={:?}",
        opts.cfg.power_target_w,
        opts.cfg.power_hard_w,
        opts.cfg.burst_budget_j,
        opts.cfg.burst_max_w,
        opts.cfg.tz_soft_c,
        opts.cfg.tz_target_c,
        opts.cfg.tz_panic_c,
        opts.cfg.gpu_soft_c,
        opts.cfg.gpu_panic_c,
        opts.cfg.safe_clamp_mhz,
        opts.cfg.peak_cap_mhz,
    );
    eprintln!(
        "  platform: {} BIOS={} ({}) | CPUs={}P/{}E gov={} | EC fan device={}",
        fw.product_name,
        fw.bios_version,
        fw.bios_date,
        cpu.pcore_count(),
        cpu.ecore_count(),
        cpu.current_governor_summary(),
        fan.device_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into())
    );
    for w in &fw.warnings {
        eprintln!("  WARNING: {w}");
    }

    if opts.cfg.manage_cpu {
        eprintln!(
            "  cpu: dynamic governor enabled (performance under active GPU load, schedutil at idle/hot; dry_run={})",
            opts.dry_run
        );
    }

    let mut jsonl_file = match opts.log_jsonl {
        Some(ref p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            Some(
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .map_err(|e| format!("open {}: {e}", p.display()))?,
            )
        }
        None => None,
    };

    let mut gov = Governor::new(opts.cfg, info.max_sm_clock_mhz);
    // Start in clean initial target (Unlocked unless peak_cap_mhz is set).
    let init_target = match opts.cfg.peak_cap_mhz {
        Some(p) => GpuClockTarget::Capped {
            min_mhz: opts.cfg.min_clock_mhz,
            max_mhz: p.min(info.max_sm_clock_mhz),
        },
        None => GpuClockTarget::Unlocked,
    };
    gpu.force_apply_clock_target(init_target)?;

    let poll_dur = Duration::from_millis(opts.cfg.poll_interval_ms);
    let started_at = Instant::now();
    let mut last_tick = started_at;
    let mut last_status_write = Instant::now() - Duration::from_secs(10);
    let mut last_verbose_log = Instant::now() - Duration::from_secs(10);
    let mut last_reassert = Instant::now();
    let mut prev_state = None;
    let mut prev_target = Some(init_target);

    while !signals::stop_requested() {
        let now = Instant::now();
        if let Some(limit_s) = opts.duration_s {
            if now.duration_since(started_at).as_secs_f64() >= limit_s {
                break;
            }
        }
        let dt_s = now.duration_since(last_tick).as_secs_f64().max(0.005);
        last_tick = now;

        let g = match gpu.read() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("ERROR reading NVML telemetry: {e}");
                thread::sleep(Duration::from_millis(250));
                continue;
            }
        };
        let tz = read_thermal_zones();
        let sample = TelemetrySample {
            power_w: g.power_w,
            gpu_temp_c: g.temp_c,
            sm_clock_mhz: g.sm_clock_mhz,
            max_clock_mhz: g.max_clock_mhz,
            event_reasons: g.event_reasons,
            gpu_util_pct: g.gpu_util_pct,
            tz_max_c: if tz.max_temp_c > 0.0 {
                tz.max_temp_c
            } else {
                g.temp_c
            },
        };

        let action = gov.step(sample, dt_s);

        // Periodically re-assert the target (every 15 s) to self-heal if an external
        // tool (e.g. nvidia-smi -lgc) modified GPU clock locks out-of-band.
        let apply_res = if now.duration_since(last_reassert) >= Duration::from_secs(15) {
            last_reassert = now;
            gpu.force_apply_clock_target(action.gpu_target)
        } else {
            gpu.apply_clock_target(action.gpu_target)
        };
        if let Err(e) = apply_res {
            eprintln!("ERROR applying GPU clock target: {e}");
        }
        if opts.cfg.manage_cpu {
            if let Err(e) = cpu.apply_governor(action.cpu_gov) {
                eprintln!(
                    "WARNING applying CPU governor {}: {e}",
                    action.cpu_gov.as_str()
                );
            }
            if let Err(e) = cpu.apply_pcore_mode(action.cpu_mode) {
                eprintln!("WARNING applying CPU P-core cap: {e}");
            }
        }
        if opts.cfg.manage_fan && fan.is_available() {
            if let Err(e) = fan.apply_floor(action.fan_floor_state) {
                eprintln!("WARNING applying EC fan floor: {e}");
            }
        }

        let transition = prev_state != Some(action.state) || prev_target != Some(action.gpu_target);
        let due_1hz = now.duration_since(last_status_write) >= Duration::from_secs(1);

        if transition || due_1hz {
            let line = format_telemetry_json(
                unix_ms(),
                opts.cfg.profile,
                opts.dry_run,
                &sample,
                &tz.max_label,
                &action,
                &gov,
            );
            if due_1hz {
                if let Some(ref sf) = opts.status_file {
                    let _ = write_atomic(sf, &format!("{line}\n"));
                }
                last_status_write = now;
            }
            if let Some(ref mut f) = jsonl_file {
                let _ = writeln!(f, "{line}");
                if transition {
                    let _ = f.flush();
                }
            }
        }

        if transition
            || (opts.verbose && now.duration_since(last_verbose_log) >= Duration::from_secs(5))
        {
            let cap_s = match action.gpu_target {
                GpuClockTarget::Unlocked => "UNLOCKED".to_string(),
                GpuClockTarget::Capped { max_mhz, .. } => format!("{max_mhz}MHz"),
            };
            eprintln!(
                "[{}] state={}({}) cap={} sm={}MHz pwr={:.1}W(ema {:.1}W) gpu={:.0}C tz={:.1}C({}) pred={:.1}C burst={:.0}J reasons={}",
                unix_ms() / 1000,
                action.state.as_str(),
                action.reason,
                cap_s,
                sample.sm_clock_mhz,
                sample.power_w,
                action.power_ema_w,
                sample.gpu_temp_c,
                sample.tz_max_c,
                tz.max_label,
                action.tz_pred_c,
                action.burst_joules,
                format_reasons(sample.event_reasons)
            );
            last_verbose_log = now;
        }

        prev_state = Some(action.state);
        prev_target = Some(action.gpu_target);

        let elapsed = now.elapsed();
        if elapsed < poll_dur {
            thread::sleep(poll_dur - elapsed);
        }
    }

    // Fail-safe graceful shutdown restore.
    eprintln!(
        "sparkgov shutting down: ticks={} unlocked={:.1}s capped={:.1}s clamps={} panics={} hw_trips={} peak_pwr={:.1}W peak_sm={}MHz peak_gpu={:.0}C peak_tz={:.1}C",
        gov.stats.ticks,
        gov.stats.time_unlocked_s,
        gov.stats.time_capped_s,
        gov.stats.clamp_events,
        gov.stats.panic_events,
        gov.stats.hw_trip_events,
        gov.stats.peak_power_w,
        gov.stats.peak_sm_mhz,
        gov.stats.peak_gpu_temp_c,
        gov.stats.peak_tz_max_c,
    );

    let restore_target = match opts.cfg.exit_restore_cap_mhz {
        Some(m) => GpuClockTarget::Capped {
            min_mhz: opts.cfg.min_clock_mhz,
            max_mhz: m,
        },
        None => GpuClockTarget::Unlocked,
    };
    if let Err(e) = gpu.force_apply_clock_target(restore_target) {
        eprintln!(
            "WARNING failed to apply exit GPU clock target {:?}: {e}",
            restore_target
        );
    } else {
        eprintln!("sparkgov exit fail-safe applied: {:?}", restore_target);
    }
    cpu.restore();
    fan.restore();
    if let Some(ref pf) = active_pid_file {
        let _ = fs::remove_file(pf);
    }
    Ok(())
}

fn cmd_stop(args: &[String]) -> Result<(), String> {
    let mut pid_file = PathBuf::from(DEFAULT_PID_FILE);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pid-file" => pid_file = PathBuf::from(next_arg(args, &mut i, "--pid-file")?),
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }
    let raw = fs::read_to_string(&pid_file).map_err(|e| {
        format!(
            "no active sparkgov pid file at {} ({e})",
            pid_file.display()
        )
    })?;
    let pid: u32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid pid in {}", pid_file.display()))?;
    if !signals::pid_is_alive(pid) {
        let _ = fs::remove_file(&pid_file);
        println!("sparkgov pid {pid} is not running (cleaned stale pid file)");
        return Ok(());
    }
    signals::send_sigterm(pid)?;
    for _ in 0..50 {
        if !signals::pid_is_alive(pid) {
            println!("sparkgov pid {pid} stopped cleanly");
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
    Err(format!("timed out waiting for sparkgov pid {pid} to exit"))
}

fn cmd_status(args: &[String]) -> Result<(), String> {
    let mut as_json = false;
    let mut status_file = PathBuf::from(DEFAULT_STATUS_FILE);
    let mut device = 0u32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--status-file" => {
                status_file = PathBuf::from(next_arg(args, &mut i, "--status-file")?)
            }
            "--device" => {
                device = next_arg(args, &mut i, "--device")?
                    .parse()
                    .map_err(|_| "invalid --device".to_string())?;
            }
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    let gpu = NvmlGpu::open(device, true)?;
    let info = gpu.info()?;
    let reading = gpu.read()?;
    let tz = read_thermal_zones();
    let fw = read_firmware_info();
    let cpu = CpuManager::discover(true);
    let fan = EcFanManager::discover(true);
    let daemon_status = fs::read_to_string(&status_file).ok();

    if as_json {
        let zones_json: Vec<String> = tz
            .zones
            .iter()
            .map(|z| {
                format!(
                    "{{\"zone\":\"{}\",\"label\":\"{}\",\"temp_c\":{:.1}}}",
                    json_escape(&z.zone),
                    json_escape(&z.label),
                    z.temp_c
                )
            })
            .collect();
        let daemon_json = daemon_status
            .as_deref()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("null");
        println!(
            "{{\"gpu\":{{\"name\":\"{}\",\"driver\":\"{}\",\"sm_mhz\":{},\"max_sm_mhz\":{},\"power_w\":{:.2},\"temp_c\":{:.1},\"util_pct\":{},\"event_reasons\":\"0x{:08x}\",\"event_reasons_text\":\"{}\"}},\"thermal\":{{\"max_c\":{:.1},\"max_label\":\"{}\",\"zones\":[{}]}},\"cpu\":{{\"pcores\":{},\"ecores\":{},\"governor\":\"{}\",\"pcore_max_khz\":{}}},\"firmware\":{{\"product\":\"{}\",\"bios\":\"{}\",\"bios_date\":\"{}\",\"warnings\":{}}},\"ec_fan_available\":{},\"daemon\":{}}}",
            json_escape(&info.name),
            json_escape(&info.driver_version),
            reading.sm_clock_mhz,
            reading.max_clock_mhz,
            reading.power_w,
            reading.temp_c,
            reading.gpu_util_pct,
            reading.event_reasons,
            json_escape(&format_reasons(reading.event_reasons)),
            tz.max_temp_c,
            json_escape(&tz.max_label),
            zones_json.join(","),
            cpu.pcore_count(),
            cpu.ecore_count(),
            json_escape(&cpu.current_governor_summary()),
            cpu.current_pcore_max_khz()
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".into()),
            json_escape(&fw.product_name),
            json_escape(&fw.bios_version),
            json_escape(&fw.bios_date),
            fw.warnings.len(),
            fan.is_available(),
            daemon_json
        );
        return Ok(());
    }

    println!(
        "sparkgov {} · {} (driver {})",
        env!("CARGO_PKG_VERSION"),
        info.name,
        info.driver_version
    );
    let fmt_opt = |v: Option<u32>| v.map(|x| format!("{x}C")).unwrap_or_else(|| "n/a".into());
    println!(
        "  GPU:      {:4} / {:4} MHz | {:5.1} W | {:4.1} C (slowdown {}, shutdown {}) | util {}% | reasons: {}",
        reading.sm_clock_mhz,
        reading.max_clock_mhz,
        reading.power_w,
        reading.temp_c,
        fmt_opt(info.slowdown_temp_c),
        fmt_opt(info.shutdown_temp_c),
        reading.gpu_util_pct,
        format_reasons(reading.event_reasons)
    );
    let zone_str: Vec<String> = tz
        .zones
        .iter()
        .map(|z| format!("{}={:.1}C", z.label, z.temp_c))
        .collect();
    println!(
        "  Thermals: max {:.1} C ({}) | {}",
        tz.max_temp_c,
        tz.max_label,
        zone_str.join("  ")
    );
    println!(
        "  CPU:      {}P/{}E | gov={} | P-core max={} MHz",
        cpu.pcore_count(),
        cpu.ecore_count(),
        cpu.current_governor_summary(),
        cpu.current_pcore_max_khz()
            .map(|k| (k / 1000).to_string())
            .unwrap_or_else(|| "?".into())
    );
    println!(
        "  Platform: {} | BIOS {} ({}) | EC fan override: {}",
        fw.product_name,
        fw.bios_version,
        fw.bios_date,
        fan.device_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not detected".into())
    );
    for w in &fw.warnings {
        println!("  WARNING:  {w}");
    }
    if let Some(ds) = daemon_status {
        println!("  Daemon:   {}", ds.trim());
    } else {
        println!("  Daemon:   not running (no {})", status_file.display());
    }
    Ok(())
}

fn cmd_watch(args: &[String]) -> Result<(), String> {
    let mut interval_ms = 500u64;
    let mut device = 0u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--interval-ms" => {
                interval_ms = next_arg(args, &mut i, "--interval-ms")?
                    .parse()
                    .map_err(|_| "invalid --interval-ms".to_string())?;
            }
            "--device" => {
                device = next_arg(args, &mut i, "--device")?
                    .parse()
                    .map_err(|_| "invalid --device".to_string())?;
            }
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    signals::install_handlers();
    let gpu = NvmlGpu::open(device, true)?;
    let cpu = CpuManager::discover(true);
    println!(
        "{:<10} {:>7} {:>7} {:>6} {:>12} {:>7} {:>10} REASONS",
        "TIME", "SM_MHZ", "POWER", "GPU_C", "TZ_MAX", "P_MHZ", "UTIL"
    );
    while !signals::stop_requested() {
        let g = gpu.read()?;
        let tz = read_thermal_zones();
        let p_mhz = cpu.current_pcore_max_khz().map(|k| k / 1000).unwrap_or(0);
        println!(
            "{:<10} {:>7} {:>6.1}W {:>5.1}C {:>5.1}C({:<4}) {:>7} {:>9}% {}",
            unix_ms() / 1000 % 100_000,
            g.sm_clock_mhz,
            g.power_w,
            g.temp_c,
            tz.max_temp_c,
            tz.max_label,
            p_mhz,
            g.gpu_util_pct,
            format_reasons(g.event_reasons)
        );
        thread::sleep(Duration::from_millis(interval_ms.max(50)));
    }
    Ok(())
}

fn cmd_replay(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: sparkgov replay <LOG_PATH> [--profile balanced|performance|conservative] [--dt 1.0] [--limit N]".into());
    }
    let mut log_path: Option<PathBuf> = None;
    let mut profile = Profile::Balanced;
    let mut dt_s = 1.0f64;
    let mut limit: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => profile = Profile::parse(&next_arg(args, &mut i, "--profile")?)?,
            "--dt" => {
                dt_s = next_arg(args, &mut i, "--dt")?
                    .parse()
                    .map_err(|_| "invalid --dt".to_string())?;
            }
            "--limit" => {
                limit = Some(
                    next_arg(args, &mut i, "--limit")?
                        .parse()
                        .map_err(|_| "invalid --limit".to_string())?,
                );
            }
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other if !other.starts_with('-') && log_path.is_none() => {
                log_path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let path = log_path.ok_or_else(|| "missing <LOG_PATH>".to_string())?;
    let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut rows = parse_sampler_log(&text);
    if let Some(n) = limit {
        rows.truncate(n);
    }
    if rows.is_empty() {
        return Err(format!("no sampler rows parsed from {}", path.display()));
    }

    let cfg = GovernorConfig::for_profile(profile);
    let rep = replay_rows(cfg, &rows, dt_s);
    println!(
        "Replay {} ({} rows, dt={:.2}s, profile={}):",
        path.display(),
        rep.total_rows,
        dt_s,
        profile
    );
    println!(
        "  unlocked={:.1}s  capped={:.1}s  clamp_events={}  panic_events={}  hw_trips={}  min_cap={} MHz",
        rep.time_unlocked_s,
        rep.time_capped_s,
        rep.clamp_events,
        rep.panic_events,
        rep.hw_trip_events,
        rep.min_ceiling_mhz
    );
    if let Some(l) = rep.first_clamp_line {
        println!(
            "  first clamp: line {} ({}) -> {} MHz [{}]",
            l,
            rep.first_clamp_ts.as_deref().unwrap_or("?"),
            rep.first_clamp_mhz.unwrap_or(0),
            rep.first_clamp_reason.unwrap_or("?")
        );
    }
    if let Some(l) = rep.first_panic_line {
        println!(
            "  first panic: line {} ({}) [{}]",
            l,
            rep.first_panic_ts.as_deref().unwrap_or("?"),
            rep.first_panic_reason.unwrap_or("?")
        );
    }

    // Print state transitions.
    let mut prev = None;
    for (row, act) in &rep.actions {
        let key = (act.state, act.gpu_target);
        if prev != Some(key) {
            let cap_s = match act.gpu_target {
                GpuClockTarget::Unlocked => "UNLOCKED".to_string(),
                GpuClockTarget::Capped { max_mhz, .. } => format!("{max_mhz}MHz"),
            };
            println!(
                "  L{:04} {} | {:<11} ({:<16}) -> {:<8} | sm={:4} pwr={:5.1}W gpu={:2.0}C tz={:4.1}C burst={:4.1}J",
                row.line_no,
                row.timestamp,
                act.state.as_str(),
                act.reason,
                cap_s,
                row.sample.sm_clock_mhz,
                row.sample.power_w,
                row.sample.gpu_temp_c,
                row.sample.tz_max_c,
                act.burst_joules
            );
            prev = Some(key);
        }
    }
    Ok(())
}

fn cmd_print_service(args: &[String]) -> Result<(), String> {
    let mut profile_arg = "auto".to_string();
    let mut bin_path = "/usr/local/bin/sparkgov".to_string();
    let mut extra = String::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => {
                let v = next_arg(args, &mut i, "--profile")?;
                profile_arg = match parse_profile_selector(&v)? {
                    Some(p) => p.as_str().to_string(),
                    None => "auto".to_string(),
                };
            }
            "--bin" => bin_path = next_arg(args, &mut i, "--bin")?,
            "--extra-args" => extra = next_arg(args, &mut i, "--extra-args")?,
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }
    let extra_sp = if extra.is_empty() {
        String::new()
    } else {
        format!(" {extra}")
    };
    println!(
        "\
[Unit]
Description=sparkgov dynamic GB10 GPU boost, power, and thermal governor ({profile_arg})
After=nvidia-persistenced.service
Conflicts=gpu-clock-cap.service

[Service]
Type=simple
RuntimeDirectory=sparkgov
ExecStart={bin_path} run --profile {profile_arg} --status-file /run/sparkgov/status.json{extra_sp}
# Hard fail-safe: even on SIGKILL or unexpected crash, never leave a Spark unguarded.
ExecStopPost=/usr/bin/nvidia-smi -lgc 300,2200
Restart=always
RestartSec=1
Nice=-5

[Install]
WantedBy=multi-user.target"
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "stop" => cmd_stop(&args[1..]),
        "status" => cmd_status(&args[1..]),
        "watch" => cmd_watch(&args[1..]),
        "replay" => cmd_replay(&args[1..]),
        "print-service" => cmd_print_service(&args[1..]),
        "-V" | "--version" => {
            println!("sparkgov {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command '{other}' (run `sparkgov --help`)")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sparkgov error: {e}");
            ExitCode::FAILURE
        }
    }
}
