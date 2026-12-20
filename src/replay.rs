use crate::config::GovernorConfig;
use crate::controller::{ControlAction, ControlState, Governor, TelemetrySample};

#[derive(Debug, Clone)]
pub struct ReplayRow {
    pub line_no: usize,
    pub timestamp: String,
    pub sample: TelemetrySample,
}

#[derive(Debug, Clone)]
pub struct ReplayReport {
    pub total_rows: usize,
    pub first_clamp_line: Option<usize>,
    pub first_clamp_ts: Option<String>,
    pub first_clamp_reason: Option<&'static str>,
    pub first_clamp_mhz: Option<u32>,
    pub first_panic_line: Option<usize>,
    pub first_panic_ts: Option<String>,
    pub first_panic_reason: Option<&'static str>,
    pub min_ceiling_mhz: u32,
    pub time_unlocked_s: f64,
    pub time_capped_s: f64,
    pub clamp_events: u64,
    pub panic_events: u64,
    pub hw_trip_events: u64,
    pub actions: Vec<(ReplayRow, ControlAction)>,
}

/// Parse lines from the 2026-10-13 GB10 1 Hz sampler format:
/// `2026-10-13T18:24:24.12 121776196 ... gpu=65,93.70,2424,0x0000000000000000 tzmax=75`
pub fn parse_sampler_log(text: &str) -> Vec<ReplayRow> {
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let mut gpu_field = None;
        let mut tz_field = None;
        let mut parts = line.split_whitespace();
        let Some(ts) = parts.next() else {
            continue;
        };
        for tok in parts {
            if let Some(rest) = tok.strip_prefix("gpu=") {
                gpu_field = Some(rest);
            } else if let Some(rest) = tok.strip_prefix("tzmax=") {
                tz_field = Some(rest);
            }
        }
        let (Some(gpu_s), Some(tz_s)) = (gpu_field, tz_field) else {
            continue;
        };
        let gp: Vec<&str> = gpu_s.split(',').collect();
        if gp.len() < 4 {
            continue;
        }
        let Ok(gpu_temp_c) = gp[0].parse::<f64>() else {
            continue;
        };
        let Ok(power_w) = gp[1].parse::<f64>() else {
            continue;
        };
        let Ok(sm_clock_mhz) = gp[2].parse::<u32>() else {
            continue;
        };
        let hex = gp[3].trim_start_matches("0x").trim_start_matches("0X");
        let Ok(event_reasons) = u64::from_str_radix(hex, 16) else {
            continue;
        };
        let Ok(tz_max_c) = tz_s.parse::<f64>() else {
            continue;
        };

        rows.push(ReplayRow {
            line_no: idx + 1,
            timestamp: ts.to_string(),
            sample: TelemetrySample {
                power_w,
                gpu_temp_c,
                sm_clock_mhz,
                max_clock_mhz: 3003,
                event_reasons,
                gpu_util_pct: if power_w > 25.0 { 100 } else { 0 },
                tz_max_c,
            },
        });
    }
    rows
}

/// Replay a sequence of timestamped samples through `Governor` using fixed `dt_s` (e.g. 1.0 s).
/// Note: in open-loop replay, the recorded hardware did not receive our clock clamps, so this
/// measures *when* and *how aggressively* `sparkgov` would have intervened before a failure.
pub fn replay_rows(cfg: GovernorConfig, rows: &[ReplayRow], dt_s: f64) -> ReplayReport {
    let mut gov = Governor::new(cfg, 3003);
    let mut first_clamp_line = None;
    let mut first_clamp_ts = None;
    let mut first_clamp_reason = None;
    let mut first_clamp_mhz = None;
    let mut first_panic_line = None;
    let mut first_panic_ts = None;
    let mut first_panic_reason = None;
    let mut min_ceiling_mhz = 3003u32;
    let mut actions = Vec::with_capacity(rows.len());

    for row in rows {
        let act = gov.step(row.sample, dt_s);
        if let Some(m) = act.gpu_target.max_mhz() {
            if first_clamp_line.is_none() {
                first_clamp_line = Some(row.line_no);
                first_clamp_ts = Some(row.timestamp.clone());
                first_clamp_reason = Some(act.reason);
                first_clamp_mhz = Some(m);
            }
            if m < min_ceiling_mhz {
                min_ceiling_mhz = m;
            }
        }
        if matches!(
            act.state,
            ControlState::PanicClamp | ControlState::Emergency
        ) && first_panic_line.is_none()
        {
            first_panic_line = Some(row.line_no);
            first_panic_ts = Some(row.timestamp.clone());
            first_panic_reason = Some(act.reason);
        }
        actions.push((row.clone(), act));
    }

    ReplayReport {
        total_rows: rows.len(),
        first_clamp_line,
        first_clamp_ts,
        first_clamp_reason,
        first_clamp_mhz,
        first_panic_line,
        first_panic_ts,
        first_panic_reason,
        min_ceiling_mhz,
        time_unlocked_s: gov.stats.time_unlocked_s,
        time_capped_s: gov.stats.time_capped_s,
        clamp_events: gov.stats.clamp_events,
        panic_events: gov.stats.panic_events,
        hw_trip_events: gov.stats.hw_trip_events,
        actions,
    }
}
