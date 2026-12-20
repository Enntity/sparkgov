<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center">
  <img src="docs/assets/banner.png" alt="SparkGov. GB10 Dynamic Boost & Thermal Governor for NVIDIA DGX Spark. 20 Hz NVML, ACPI TSOC, 2205 MHz floor, fail-safe. +5.2% Prefill, +8.8% C8, +2.4% Decode, 0 Trips." width="100%">
</p>

# SparkGov

[![CI](https://github.com/Enntity/sparkgov/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Enntity/sparkgov/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Dynamic closed-loop GPU boost, power, and thermal governor for NVIDIA DGX Spark (GB10).**

Uncapped DGX Spark units can power themselves off without a kernel log after ~75–100 s of continuous `90 W` GPU load. The standard workaround (`nvidia-smi -lgc 300,2200`) stops the power-offs, because cutting `10–12 W` off sustained peak load keeps the Embedded Controller below its hardware trip point. The downside is that a static `2,200 MHz` lock also caps decode (`44–51 W`), concurrent batches, and 5–12 s cold prefills that never get near the thermal cliff.

`sparkgov` replaces the static lock with a 20 Hz closed-loop daemon in zero-dependency Rust. It loads `libnvidia-ml.so.1` directly (no `nvidia-smi` subprocesses, ~4 s offline compile on GB10), watches NVML power, die temperature, hardware throttle reasons, and all seven Linux ACPI thermal zones (`TSOC`, `TS0P`, `TS1P`, `TS0E`, `TS1E`, `TGPU`, `TUNC`), and keeps clocks unlocked until the unit approaches a sustained power or thermal ceiling.

## Install

On a DGX Spark (Ubuntu 24.04 / GB10, `aarch64`):

```bash
git clone https://github.com/Enntity/sparkgov.git
cd sparkgov
sudo bash scripts/install.sh
```

`install.sh` defaults to `--profile auto` (which selects `balanced`; pass `balanced`, `performance`, or `conservative` to override). It builds the release binary automatically (installing a minimal Rust toolchain via `rustup` if `cargo` is not already present; zero external crate dependencies, ~4 s build on GB10), copies `/usr/local/bin/sparkgov`, disables the legacy static `gpu-clock-cap.service` if present, installs `/etc/systemd/system/sparkgov.service`, and starts the daemon. Stopping or killing the service runs `ExecStopPost=/usr/bin/nvidia-smi -lgc 300,2200`, so a Spark is never left unguarded if `sparkgov` exits or crashes.

Check live state at any time without root:

```bash
sparkgov status
sparkgov status --json
sparkgov watch
```

## How it works

1. **Unlocked on low- and medium-power work.** When GPU power and ACPI temperatures sit below the envelope, `sparkgov` calls `nvmlDeviceResetGpuLockedClocks`. LLM decode (`44–51 W`), C4/C8 concurrency, and short bursts run at stock GB10 boost (`2,500–2,580 MHz`).
2. **Cool burst energy bucket.** Short high-power spikes (for example, 32K or 65K cold prefills lasting 5–12 s while `TSOC < 86 °C`) draw from a leaky Joule allowance (`90 J` in `balanced`) before clock trimming begins.
3. **Sensor-paced steady-state cruise with static-cap floor.** On GB10, `nvmlDeviceGetPowerUsage()` refreshes roughly every `0.7–1.0 s`. Normal step-downs pace at `0.90 s` after a load-guarded bumpless transfer from the live SM clock and floor at `safe_clamp_mhz` (`2,205 MHz`, so normal regulation never runs slower than a static `2,200 MHz` lock). Low-power workloads (`<= 62 W` decode/concurrency) release hysteresis automatically once safely below thermal target.
4. **50 ms hardware tripwire.** If NVML sets `HwThermalSlowdown (0x40)` or `HwPowerBrake (0x80)`, or `TSOC` hits `tz_panic_c` (`94.5 °C` in `balanced`), `sparkgov` snaps to `safe_clamp_mhz` (`2,205 MHz`) on the same 50 ms tick with a 5 s hold, pacing any further step-down below `2,205 MHz` at `0.90 s` rather than hammering on stale 1 Hz NVML samples. Single-tick idle P-state `HwSlowdown (0x08)` transitions are ignored.
5. **Active-latency + idle-cool CPU management.** Stock DGX Spark images pin all 10 Cortex-X925 P-cores at `3.9 GHz` under `performance`, driving idle `TSOC` up to `57 °C`; conversely, static `schedutil` lets P-cores drop to `338 MHz` during 20–30 ms GPU decode waits, adding inter-step wakeup stalls. `sparkgov` switches CPUs to `performance` immediately when the GPU is active (`gpu_util > 5%` or `> 22 W`), keeps `performance` through normal inference (capping P-cores only under genuine heavy load: `3.2 GHz` warm above `76 W`/`84 °C` or `TSOC >= 91.5 °C`, `2.8 GHz` hot near `93.5 °C`), and drops back to `schedutil` after 3 s of GPU idle (or during `PanicClamp`/`Emergency`).
6. **Optional EC fan floor.** If [`dgx_ec_fan_control`](https://github.com/christopherowen/dgx-spark-fan-control) is loaded (on EC `0x03000508`), `sparkgov` auto-detects its cooling device and pre-ramps the fan floor before the chassis heat-soaks. If absent, fan management is skipped cleanly.
7. **Self-healing singleton.** A PID lockfile (`/run/sparkgov/sparkgov.pid`) prevents two instances from fighting over NVML, and the daemon re-asserts its active clock target every 15 s in case an external command modifies `-lgc`.

## Profiles

| Profile | Sustained GPU Power | Cool Burst Bucket | `TSOC` Soft / Target / Panic | GPU Die Soft / Panic | Safe Clamp | Peak Cap | Intended Use |
|---|---:|---:|---:|---:|---:|---:|---|
| **`balanced`** *(default)* | `82.0 W` | `90 J` (`<= 100 W`, `TSOC < 86 °C`) | `88.5 / 91.5 / 94.5 °C` | `83 / 86 °C` | `2,205 MHz` | Unlocked | 24×7 serving, benchmarks, daily use |
| **`performance`** | `85.0 W` | `120 J` (`<= 102 W`, `TSOC < 88 °C`) | `90.0 / 93.0 / 95.5 °C` | `84 / 87 °C` | `2,235 MHz` | Unlocked | Cool, well-ventilated units |
| **`conservative`** | `78.0 W` | `45 J` (`<= 92 W`, `TSOC < 83 °C`) | `86.0 / 89.5 / 93.0 °C` | `80 / 84 °C` | `2,205 MHz` | `2,550 MHz` | Warm rooms or restricted airflow |

Every threshold is also overridable per invocation (`--power-target`, `--power-hard`, `--burst-j`, `--tz-soft`, `--tz-target`, `--tz-panic`, `--safe-clamp`, `--peak-cap`, `--no-cpu`, `--no-fan`, `--duration-s`, `--exit-reset`, `--dry-run`, `--log-jsonl`).

## Hardware measurements

### 1× DGX Spark (`v0.1.1`, `balanced`)

Measured on one NVIDIA DGX Spark (`GB10`, BIOS `5.36_0ACUM027`, EC `0x03000508`, driver `580.178.04`, `n=1` per workload):

| Workload | Clocks (SM) | GPU Power | Peak `TSOC` | Clamps | Time Unlocked / Capped | Outcome |
|---|---|---:|---:|---:|---|---|
| **90 s burst** (`5 s` BF16 `8192³` / `10 s` BW trough) | `2,580 MHz` peak | `96.0 W` peak | `79.4 °C` | `0` | `96.9 s / 0.0 s` | 100% unlocked, 0 trips |
| **SparkChonk 0.3.0 · `C=1` decode** (`512` tok) | `2,554–2,574 MHz` | `44.7 W` | `72.7 °C` | `0` | `100% unlocked` | Full stock boost |
| **SparkChonk 0.3.0 · `C=4` / `C=8` concurrency** | `2,548–2,554 MHz` | `47.6–51.8 W` | `75.6 °C` | `0` | `100% unlocked` | Full stock boost |
| **SparkChonk 0.3.0 · `32K` / `65K` cold prefill** | `2,502–2,509 MHz` | `84.0–88.3 W` | `82.1 °C` | `0` | `100% unlocked` | Full stock boost (burst bucket) |
| **SparkChonk 0.3.0 · `131K` cold prefill** | `2,489 MHz` | `81.0 W` steady (`89.7 W` pk) | `84.4 °C` | `1` | `15.0 s` regulated | Smoothly held `81 W` |
| **600 s continuous BF16 `8192³` torture** | `2,418` pk / `2,119` avg | `95.2 W` pk / `77.0 W` steady | `89.8 °C` pk (`85.7 °C` steady) | `1` | Auto-unlocked `< 3 s` | `94.25 TFLOPS` (`98.4` burst), 0 trips |

Idle `TSOC` on the same unit dropped from `57.2 °C` to `50.7–51.8 °C` after switching the CPU governor from `performance` to `schedutil`.

### 3× DGX Spark TP=3 Controlled A/B (`v0.1.3`, `balanced` vs static `2,200 MHz` cap)

Measured on the identical [SparkSeek `v0.6.5`](https://github.com/Enntity/sparkseek/releases/tag/v0.6.5) container (`63c6ffc1fd2e`) serving `DeepSeek-V4.1-Flash-1214` native lossless on 3× DGX Spark over ConnectX-7 RoCE v2 ([full report & 3-node 1 Hz telemetry](docs/tp3-sparkseek-ab.md)). `sparkgov v0.1.3` beat the static `2,200 MHz` cap on **13/13** measured metrics (`87.5%–92.9%` unlocked, `min_cap = 2,205–2,355 MHz`, `0` crashes/Xids/power-offs):

| Workload | Static `2,200 MHz` | `sparkgov v0.1.3` | Clean 1-Variable Delta |
|---|---:|---:|---:|
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | `8.24K / 11.17K / 11.48K / 11.50K / 11.33K` | **`8.65K / 11.76K / 12.02K / 11.96K / 11.75K`** | **`+3.6%` to `+5.2%`** |
| **Decode · Code / Prose / Structured** (15/15 gates) | `90.97 / 59.52 / 123.59 tok/s` | **`92.95 / 60.97 / 126.08 tok/s`** | **`+2.0%` to `+2.4%`** |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | `66.17 / 98.87 / 141.84 / 188.65` | **`67.27 / 100.67 / 144.61 / 205.19`** | **`+1.7%` to `+8.8%`** (`C=8`) |
| **Staggered C4** (wall / max gap) | `21.65 s` (`0.73–0.74 s`) | **`21.54 s` (`0.70–0.72 s`)** | **`-0.5%` wall, `-0.34 s` S4 TTFT** |
| **Full 7-Lane SparkModelBench** | — | **`83.9 / 100` SparkIndex** (`#2` TP=3) | `24/24` needles in `79.3 s`, `10/12` Quality |

## Firmware notes

`sparkgov status` inspects SMBIOS and ESRT entries and reports the detected BIOS and EC firmware state:

- **EC `0x03000d07`:** [`dgx-spark-fan-control`](https://github.com/christopherowen/dgx-spark-fan-control) documentation and community reports note more conservative fan ramping and read-only lockout of host ARM FF-A fan-floor commands compared to `0x03000508`. `sparkgov` still regulates GPU clocks and CPUs normally on `0x03000d07`, but cannot override the internal blower floor.
- **BIOS strings (`0ACUM018` vs `0ACUM027`):** `--profile auto` selects `balanced` uniformly across BIOS builds; multi-node testing showed chassis airflow and thermal headroom vary independently of BIOS string, and the closed-loop NVML/ACPI controller regulates hotter units dynamically from live sensor readings.

## Replay, dry-run, and validation

Run unit tests and the closed-loop 600 s GB10 plant simulation:

```bash
cargo test
```

Replay historical 1 Hz sampler logs (such as the October 2026 `spark-b` power-off capture) without NVIDIA hardware:

```bash
sparkgov replay /path/to/sampler-spark-b-1s.log --limit 156 --profile balanced
```

Observe decisions on a live Spark without touching clocks, CPUs, or fans:

```bash
sparkgov run --profile balanced --dry-run --verbose
```

Build and run the zero-dependency CUDA/cuBLAS BF16 `8192³` stress/burst validator (includes an independent `98 °C` ACPI thermal kill-guard):

```bash
nvcc -O3 -arch=sm_121a scripts/gb10_stress.cu -lcublas -o target/gb10_stress
./target/gb10_stress --mode burst  --duration 90  --guard-tz 98
./target/gb10_stress --mode matmul --duration 600 --guard-tz 98
```

## Status JSON & benchmark receipts

While active, `sparkgov` atomically writes `/run/sparkgov/status.json` every second (`unlocked`, `ceiling_mhz`, `state`, `reason`, `time_unlocked_s`, `time_capped_s`, `clamp_events`, `panic_events`, `hw_trip_events`, `peak_power_w`, `peak_sm_mhz`, `peak_gpu_temp_c`, `peak_tz_max_c`, `min_applied_cap_mhz`). Pass `--log-jsonl /path/to/sparkgov.jsonl` to capture full 1 Hz + state-transition telemetry alongside a benchmark run.

## Limits

- Requires root (`CAP_SYS_ADMIN`) to set NVML locked clocks and write `/sys/devices/system/cpu/*/cpufreq/*`.
- Cannot change the GB10's internal EC fan curve on EC `0x03000d07` or fix defective thermal interface contact; a unit that still trips on `conservative` needs airflow or RMA.
- For public [SparkModelBench](https://github.com/Enntity/sparkmodelbench) submissions, report `sparkgov` activity transparently in run notes (`clamp_events`, `time_capped_s`, `min_applied_cap_mhz`) whenever clocks are dynamically regulated.

## Credits

- Optional EC fan-floor integration targets the cooling device exposed by [`christopherowen/dgx-spark-fan-control`](https://github.com/christopherowen/dgx-spark-fan-control) (`dgx_ec_fan_control`). `sparkgov` does not bundle or redistribute that driver.

## License

Apache-2.0. See [LICENSE](LICENSE).
