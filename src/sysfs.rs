use std::fs;
use std::path::{Path, PathBuf};

use crate::config::Profile;

use crate::controller::{CpuGovernorMode, CpuPcoreMode};

#[derive(Debug, Clone)]
pub struct ThermalZoneReading {
    pub zone: String,
    pub label: String,
    pub temp_c: f64,
}

#[derive(Debug, Clone)]
pub struct ThermalSnapshot {
    pub zones: Vec<ThermalZoneReading>,
    pub max_temp_c: f64,
    pub max_label: String,
}

#[derive(Debug, Clone)]
pub struct CpuClusterInfo {
    pub cpu_id: u32,
    pub is_pcore: bool,
    pub cpuinfo_max_khz: u32,
    pub cpuinfo_min_khz: u32,
    pub orig_governor: String,
    pub orig_max_khz: u32,
}

#[derive(Debug, Clone)]
pub struct FirmwareInfo {
    pub product_name: String,
    pub bios_version: String,
    pub bios_date: String,
    pub warnings: Vec<String>,
}

pub struct CpuManager {
    cpus: Vec<CpuClusterInfo>,
    active_mode: Option<CpuPcoreMode>,
    active_gov: Option<CpuGovernorMode>,
    dry_run: bool,
}

impl CpuManager {
    pub fn discover(dry_run: bool) -> Self {
        let mut cpus = Vec::new();
        let root = Path::new("/sys/devices/system/cpu");
        if let Ok(entries) = fs::read_dir(root) {
            let mut ids: Vec<u32> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    let rest = name.strip_prefix("cpu")?;
                    rest.parse::<u32>().ok()
                })
                .collect();
            ids.sort_unstable();

            let mut max_freqs = Vec::new();
            for &id in &ids {
                let cpufreq = root.join(format!("cpu{id}/cpufreq"));
                let Ok(max_s) = fs::read_to_string(cpufreq.join("cpuinfo_max_freq")) else {
                    continue;
                };
                let Ok(cpuinfo_max_khz) = max_s.trim().parse::<u32>() else {
                    continue;
                };
                max_freqs.push((id, cpuinfo_max_khz));
            }

            // Detect hybrid P-core / E-core split dynamically (GB10: A725=2.808GHz, X925=3.900GHz).
            let highest = max_freqs.iter().map(|(_, f)| *f).max().unwrap_or(0);
            let lowest = max_freqs.iter().map(|(_, f)| *f).min().unwrap_or(0);
            let is_hybrid = highest > lowest + 300_000;

            for (id, cpuinfo_max_khz) in max_freqs {
                let cpufreq = root.join(format!("cpu{id}/cpufreq"));
                let cpuinfo_min_khz = fs::read_to_string(cpufreq.join("cpuinfo_min_freq"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(400_000);
                let orig_governor = fs::read_to_string(cpufreq.join("scaling_governor"))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let orig_max_khz = fs::read_to_string(cpufreq.join("scaling_max_freq"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(cpuinfo_max_khz);
                let is_pcore = if is_hybrid {
                    cpuinfo_max_khz >= highest.saturating_sub(200_000)
                } else {
                    true
                };
                cpus.push(CpuClusterInfo {
                    cpu_id: id,
                    is_pcore,
                    cpuinfo_max_khz,
                    cpuinfo_min_khz,
                    orig_governor,
                    orig_max_khz,
                });
            }
        }
        Self {
            cpus,
            active_mode: None,
            active_gov: None,
            dry_run,
        }
    }

    pub fn pcore_count(&self) -> usize {
        self.cpus.iter().filter(|c| c.is_pcore).count()
    }

    pub fn ecore_count(&self) -> usize {
        self.cpus.iter().filter(|c| !c.is_pcore).count()
    }

    pub fn current_governor_summary(&self) -> String {
        let mut govs: Vec<String> = self
            .cpus
            .iter()
            .filter_map(|c| {
                let p = format!(
                    "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_governor",
                    c.cpu_id
                );
                fs::read_to_string(p).ok().map(|s| s.trim().to_string())
            })
            .collect();
        govs.sort();
        govs.dedup();
        if govs.is_empty() {
            "unknown".into()
        } else {
            govs.join(",")
        }
    }

    pub fn current_pcore_max_khz(&self) -> Option<u32> {
        self.cpus
            .iter()
            .filter(|c| c.is_pcore)
            .filter_map(|c| {
                let p = format!(
                    "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_max_freq",
                    c.cpu_id
                );
                fs::read_to_string(p).ok()?.trim().parse::<u32>().ok()
            })
            .max()
    }

    pub fn apply_governor(&mut self, mode: CpuGovernorMode) -> Result<usize, String> {
        if self.active_gov == Some(mode) || self.cpus.is_empty() {
            return Ok(0);
        }
        let mut changed = 0usize;
        for c in &self.cpus {
            let avail_path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_available_governors",
                c.cpu_id
            );
            let avail = fs::read_to_string(&avail_path).unwrap_or_default();
            let target = match mode {
                CpuGovernorMode::Performance => {
                    if avail.split_whitespace().any(|g| g == "performance") {
                        "performance"
                    } else {
                        continue;
                    }
                }
                CpuGovernorMode::Schedutil => {
                    if avail.split_whitespace().any(|g| g == "schedutil") {
                        "schedutil"
                    } else if avail.split_whitespace().any(|g| g == "ondemand") {
                        "ondemand"
                    } else {
                        continue;
                    }
                }
            };
            let gov_path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_governor",
                c.cpu_id
            );
            if !self.dry_run {
                fs::write(&gov_path, target).map_err(|e| format!("write {gov_path}: {e}"))?;
            }
            changed += 1;
        }
        self.active_gov = Some(mode);
        Ok(changed)
    }

    pub fn apply_pcore_mode(&mut self, mode: CpuPcoreMode) -> Result<(), String> {
        if self.active_mode == Some(mode) || self.cpus.is_empty() {
            return Ok(());
        }
        for c in &self.cpus {
            if !c.is_pcore {
                continue;
            }
            let target_khz = match mode {
                CpuPcoreMode::FullBoost => c.cpuinfo_max_khz,
                CpuPcoreMode::WarmCap(cap) | CpuPcoreMode::HotCap(cap) => {
                    cap.clamp(c.cpuinfo_min_khz, c.cpuinfo_max_khz)
                }
            };
            let path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_max_freq",
                c.cpu_id
            );
            if !self.dry_run {
                fs::write(&path, target_khz.to_string())
                    .map_err(|e| format!("write {path}: {e}"))?;
            }
        }
        self.active_mode = Some(mode);
        Ok(())
    }

    pub fn restore(&mut self) {
        if self.dry_run {
            return;
        }
        for c in &self.cpus {
            if self.active_mode.is_some() && c.is_pcore {
                let path = format!(
                    "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_max_freq",
                    c.cpu_id
                );
                let _ = fs::write(&path, c.orig_max_khz.to_string());
            }
            if self.active_gov.is_some() && !c.orig_governor.is_empty() {
                let path = format!(
                    "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_governor",
                    c.cpu_id
                );
                let _ = fs::write(&path, &c.orig_governor);
            }
        }
        self.active_mode = None;
        self.active_gov = None;
    }
}

pub struct EcFanManager {
    cooling_path: Option<PathBuf>,
    max_state: u32,
    last_state: Option<u32>,
    dry_run: bool,
}

impl EcFanManager {
    /// Auto-detect an EC fan floor cooling device (e.g. `dgx_ec_fan_control` on EC `0x03000508`).
    pub fn discover(dry_run: bool) -> Self {
        let mut found = None;
        let mut max_state = 0u32;
        if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if !name.starts_with("cooling_device") {
                    continue;
                }
                let p = e.path();
                let kind = fs::read_to_string(p.join("type"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if kind.contains("dgx") || kind.contains("fan") || kind.contains("ec_fan") {
                    let ms = fs::read_to_string(p.join("max_state"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    if ms > 0 {
                        found = Some(p);
                        max_state = ms;
                        break;
                    }
                }
            }
        }
        Self {
            cooling_path: found,
            max_state,
            last_state: None,
            dry_run,
        }
    }

    pub fn is_available(&self) -> bool {
        self.cooling_path.is_some()
    }

    pub fn device_path(&self) -> Option<&Path> {
        self.cooling_path.as_deref()
    }

    pub fn apply_floor(&mut self, state: u32) -> Result<(), String> {
        let Some(ref p) = self.cooling_path else {
            return Ok(());
        };
        let clamped = state.min(self.max_state);
        if self.last_state == Some(clamped) {
            return Ok(());
        }
        if !self.dry_run {
            let cur = p.join("cur_state");
            fs::write(&cur, clamped.to_string())
                .map_err(|e| format!("write {}: {e}", cur.display()))?;
        }
        self.last_state = Some(clamped);
        Ok(())
    }

    pub fn restore(&mut self) {
        if let Some(ref p) = self.cooling_path {
            if !self.dry_run && self.last_state.is_some() {
                let _ = fs::write(p.join("cur_state"), "0");
            }
        }
        self.last_state = None;
    }
}

pub fn read_thermal_zones() -> ThermalSnapshot {
    let mut zones = Vec::new();
    let root = Path::new("/sys/class/thermal");
    if let Ok(entries) = fs::read_dir(root) {
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("thermal_zone"))
            .collect();
        names.sort_by_key(|n| {
            n.strip_prefix("thermal_zone")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(u32::MAX)
        });

        for z in names {
            let zp = root.join(&z);
            let Ok(raw) = fs::read_to_string(zp.join("temp")) else {
                continue;
            };
            let Ok(milli) = raw.trim().parse::<i64>() else {
                continue;
            };
            if milli <= 0 || milli > 200_000 {
                continue;
            }
            let acpi_path = fs::read_to_string(zp.join("device/path"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let ztype = fs::read_to_string(zp.join("type"))
                .ok()
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| z.clone());
            let label = match acpi_path {
                Some(p) => p.rsplit('.').next().unwrap_or(&p).to_string(),
                None => ztype,
            };
            zones.push(ThermalZoneReading {
                zone: z,
                label,
                temp_c: (milli as f64) / 1000.0,
            });
        }
    }

    let mut max_temp_c = 0.0f64;
    let mut max_label = "none".to_string();
    for z in &zones {
        if z.temp_c > max_temp_c {
            max_temp_c = z.temp_c;
            max_label = z.label.clone();
        }
    }

    ThermalSnapshot {
        zones,
        max_temp_c,
        max_label,
    }
}

impl FirmwareInfo {
    /// Select the default runtime profile for this host's detected firmware.
    ///
    /// Older factory `0ACUM018` units default to `conservative` as a precaution;
    /// explicit `--profile` overrides always take precedence.
    pub fn recommended_profile(&self) -> Profile {
        if self.bios_version.contains("0ACUM018") {
            Profile::Conservative
        } else {
            Profile::Balanced
        }
    }
}

pub fn read_firmware_info() -> FirmwareInfo {
    let read = |p: &str| {
        fs::read_to_string(p)
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into())
    };
    let product_name = read("/sys/class/dmi/id/product_name");
    let bios_version = read("/sys/class/dmi/id/bios_version");
    let bios_date = read("/sys/class/dmi/id/bios_date");

    let mut warnings = Vec::new();
    if bios_version.contains("0ACUM018") {
        warnings.push(
            "Older factory BIOS (0ACUM018 / 2025-08-06) detected; auto profile selects conservative as a precaution (pass --profile balanced to override)."
                .into(),
        );
    }

    // Check ESRT firmware entries for EC version 0x03000d07 (known stricter fan lockout) vs 0x03000508.
    let esrt_root = Path::new("/sys/firmware/efi/esrt/entries");
    if let Ok(entries) = fs::read_dir(esrt_root) {
        for e in entries.flatten() {
            let p = e.path();
            let fw_class = fs::read_to_string(p.join("fw_class"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let fw_ver = fs::read_to_string(p.join("fw_version"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok());
            // DGX Spark EC GUID: 3d13c989-e6a8-4ead-95ee-921f09868f65
            if fw_class == "3d13c989-e6a8-4ead-95ee-921f09868f65" {
                if let Some(v) = fw_ver {
                    if v >= 0x0300_0d07 {
                        warnings.push(format!(
                            "EC firmware 0x{v:08x} detected: community reports indicate conservative stock fan curves and read-only EC fan override lockout."
                        ));
                    }
                }
            }
        }
    }

    FirmwareInfo {
        product_name,
        bios_version,
        bios_date,
        warnings,
    }
}
