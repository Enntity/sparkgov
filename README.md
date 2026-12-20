# sparkgov

Dynamic closed-loop GPU boost, power, and thermal governor for **NVIDIA DGX Spark (GB10 / SM121)** and GB10 desktop systems.

Zero external Rust crate dependencies. Compiles offline in ~4 seconds. Direct `libnvidia-ml.so.1` FFI (~0.3 ms per tick at 20 Hz).

## Why sparkgov exists

Under sustained full-power GPU loads (long cold prefills, dense GEMM sweeps, multi-node serving), uncapped DGX Spark units can draw `89–94 W` GPU power while shared package hotspots (`\_TZ_.TSOC` / `TS0P` / `TS1P`) climb to `97–98 °C` — 11–17 °C hotter than `nvidia-smi` reports for the GPU die — triggering an EC hard power-off with zero OS logs.

The standard workaround (`nvidia-smi -lgc 300,2200`) stops the shutdowns by shaving ~10–12 W off sustained peak load, **but penalizes every low-wattage decode, concurrent batch, and short prefill burst** that draws only `40–75 W` and could safely boost to `2,450–2,600+ MHz`.

`sparkgov` replaces the static `2,200 MHz` brick wall with a 20 Hz closed-loop envelope controller:

1. **Full stock boost when clear:** Keeps GPU clocks unlocked (`nvmlDeviceResetGpuLockedClocks`) across idle, decode, concurrency, and cool short bursts (backed by a leaky burst energy bucket in Joules).
2. **Bumpless power + thermal cruise:** On sustained heavy loads (131K–262K prefills, continuous GEMM torture), smoothly walks `nvmlDeviceSetGpuLockedClocks(300, cap)` down from the live SM clock to hold steady-state power (`<= 82 W` balanced) and hottest ACPI zone (`TSOC <= 90–93 °C`) strictly inside the safe envelope.
3. **Zero-tolerance hardware tripwire:** Immediately clamps to `safe_clamp_mhz` (`2,175 MHz`) in a single 50 ms tick if `HwThermalSlowdown (0x40)` or `HwPowerBrake (0x80)` appears — reacting >100× faster than thermal runaway while ignoring harmless single-tick idle P-state transitions.
4. **Coordinated CPU thermal relief:** Switches GB10's default `performance` CPU governor (which locks all 10 Cortex-X925 P-cores at `3.9 GHz` and cooks `TSOC`) to `schedutil`, and dynamically trims X925 max frequency while the GPU is under heavy load so CPU bursts don't steal shared package thermal headroom.
5. **Optional EC fan floor pre-cooling:** Automatically detects `dgx_ec_fan_control` (if installed on EC `0x03000508`) to pre-cool the heatsink before heat soak begins.
6. **Hard fail-safe on stop or crash:** Graceful exit restores a safe `2,200 MHz` ceiling, and the hardened `systemd` unit sets `ExecStopPost=/usr/bin/nvidia-smi -lgc 300,2200` so even `SIGKILL` never leaves a Spark unguarded.

## Profiles

| Profile | Sustained GPU Power | Cool Burst Allowance | `TSOC` Soft / Target / Panic | Safe Clamp | Peak Cap | Best For |
|---|---:|---:|---:|---:|---:|---|
| **`balanced`** *(default)* | `82.0 W` | `50 J` (`<= 90 W`, `TSOC < 84 °C`) | `86 / 90 / 94 °C` | `2,175 MHz` | Unlocked | 24×7 serving, inference + benchmarks |
| **`performance`** | `84.5 W` | `80 J` (`<= 93 W`, `TSOC < 87 °C`) | `89 / 92 / 95 °C` | `2,200 MHz` | Unlocked | Cool, well-ventilated units (`0ACUM027`) |
| **`conservative`** | `78.0 W` | `25 J` (`<= 85 W`, `TSOC < 80 °C`) | `82 / 86 / 91 °C` | `2,100 MHz` | `2,550 MHz` | Hotter units (`0ACUM018`) or warm rooms |

## Quick start (on a DGX Spark)

```bash
git clone https://github.com/Enntity/sparkgov.git
cd sparkgov
cargo build --release
sudo bash scripts/install.sh balanced
```

Check live GPU, ACPI thermal zones, CPU governor, firmware warnings, and active daemon telemetry:

```bash
sparkgov status
sparkgov status --json
sparkgov watch
```

## Dry-run & historical replay

Test control decisions without modifying clocks, CPU, or fans:

```bash
sparkgov run --profile balanced --dry-run --verbose
```

Replay historical 1 Hz telemetry logs (including the October 2026 GB10 power-off logs) through the exact controller:

```bash
sparkgov replay /path/to/sampler-spark-b-1s.log --limit 156 --profile balanced
```

## Firmware note (EC `0x03000508` vs `0x03000d07`)

`sparkgov status` automatically checks SMBIOS/ESRT metadata and warns on:
- **Older factory BIOS `0ACUM018` (2025-08-06):** historically runs hotter on `TSOC`/`TS1P` under sustained load (`conservative` profile recommended if unventilated).
- **EC firmware `0x03000d07`:** community reports indicate conservative stock fan curves and read-only EC fan override lockout compared to `0x03000508`.

## Live status & benchmark receipts

While running, `sparkgov` atomically updates `/run/sparkgov/status.json` every second with:
- `unlocked`, `ceiling_mhz`, `state`, `reason`
- `time_unlocked_s`, `time_capped_s`, `clamp_events`, `panic_events`, `hw_trip_events`
- `peak_power_w`, `peak_sm_mhz`, `peak_gpu_temp_c`, `peak_tz_max_c`, `min_applied_cap_mhz`

Use `--log-jsonl /path/to/sparkgov.jsonl` to record 1 Hz + state-transition telemetry for benchmark runs.

## Validation

Run unit tests and the closed-loop 600 s GB10 thermal/power plant simulation:

```bash
cargo test
```

Run the zero-dependency CUDA/cuBLAS BF16 `8192³` torture and burst validator (includes an independent `98 °C` ACPI thermal kill-guard):

```bash
nvcc -O3 -arch=sm_121a scripts/gb10_stress.cu -lcublas -o target/gb10_stress
./target/gb10_stress --mode burst  --duration 90  --guard-tz 98
./target/gb10_stress --mode matmul --duration 600 --guard-tz 98
```

*(A Python/PyTorch equivalent is also provided in `scripts/stress_validate.py`.)*

## License

AGPL-3.0-only. See [LICENSE](LICENSE).
