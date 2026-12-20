#!/usr/bin/env python3
"""Reproducible GB10 torture and burst-load validator for sparkgov.

Runs either:
  - `matmul`: back-to-back BF16 8192^3 GEMMs (the exact sustained full-power workload
    that powered off an uncapped DGX Spark after ~77s in 2026-10-13 testing).
  - `burst`: alternating 5 s heavy prefill-style GEMM bursts and 10 s light decode-style
    bandwidth loads to verify sparkgov stays unlocked on short bursts.

Includes an independent host-side ACPI thermal kill-guard (default 98 C) so the
validator itself aborts before any hardware trip even if run without sparkgov.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time


def read_tz_max():
    best_c = 0.0
    best_lbl = "none"
    for zp in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            milli = int(open(os.path.join(zp, "temp")).read().strip())
        except Exception:
            continue
        if milli <= 0 or milli > 200000:
            continue
        c = milli / 1000.0
        if c > best_c:
            best_c = c
            p_path = os.path.join(zp, "device", "path")
            try:
                lbl = open(p_path).read().strip().split(".")[-1]
            except Exception:
                lbl = os.path.basename(zp)
            best_lbl = lbl
    return best_c, best_lbl


def read_gpu_smi():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [x.strip() for x in out.split(",")]
    return {
        "gpu_c": float(parts[0]),
        "power_w": float(parts[1]),
        "sm_mhz": int(parts[2]),
        "reasons": parts[3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["matmul", "burst"], default="matmul")
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--guard-tz-c", type=float, default=98.0)
    ap.add_argument("--guard-gpu-c", type=float, default=89.0)
    ap.add_argument("--dim", type=int, default=8192)
    ap.add_argument("--out-jsonl", type=str, default=None)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA unavailable")

    n = args.dim
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
    # Bandwidth buffer for burst-mode decode-like troughs (~512 MiB)
    vec_a = torch.randn(134_217_728, device="cuda", dtype=torch.bfloat16)
    vec_b = torch.empty_like(vec_a)

    # Warmup
    torch.matmul(a, b, out=c)
    torch.cuda.synchronize()

    log_f = open(args.out_jsonl, "w") if args.out_jsonl else None

    start = time.monotonic()
    last_log = start
    iters = 0
    total_iters = 0
    peak_w = 0.0
    peak_mhz = 0
    peak_gpu_c = 0.0
    peak_tz_c = 0.0
    hw_slow_samples = 0
    samples = 0
    sum_w = 0.0
    sum_mhz = 0.0
    aborted = None

    print(
        f"stress_validate: mode={args.mode} duration={args.duration:.0f}s dim={n} guard_tz={args.guard_tz_c:.1f}C",
        flush=True,
    )

    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= args.duration:
                break

            if args.mode == "matmul":
                for _ in range(10):
                    torch.matmul(a, b, out=c)
                torch.cuda.synchronize()
                iters += 10
                total_iters += 10
            else:
                # 15 s cycle: 5 s heavy GEMM burst, 10 s light bandwidth trough
                phase = elapsed % 15.0
                if phase < 5.0:
                    for _ in range(6):
                        torch.matmul(a, b, out=c)
                    torch.cuda.synchronize()
                    iters += 6
                    total_iters += 6
                else:
                    vec_b.copy_(vec_a)
                    torch.cuda.synchronize()
                    time.sleep(0.012)

            now = time.monotonic()
            if now - last_log >= 1.0:
                dt = now - last_log
                tflops = iters * 2.0 * (n ** 3) / dt / 1e12
                g = read_gpu_smi()
                tz_c, tz_lbl = read_tz_max()
                rmask = int(g["reasons"], 16)
                if rmask & 0xC8:
                    hw_slow_samples += 1
                peak_w = max(peak_w, g["power_w"])
                peak_mhz = max(peak_mhz, g["sm_mhz"])
                peak_gpu_c = max(peak_gpu_c, g["gpu_c"])
                peak_tz_c = max(peak_tz_c, tz_c)
                sum_w += g["power_w"]
                sum_mhz += g["sm_mhz"]
                samples += 1

                rec = {
                    "t_s": round(now - start, 2),
                    "tflops": round(tflops, 2),
                    "gpu_c": g["gpu_c"],
                    "power_w": g["power_w"],
                    "sm_mhz": g["sm_mhz"],
                    "reasons": g["reasons"],
                    "tz_max_c": round(tz_c, 1),
                    "tz_label": tz_lbl,
                }
                if log_f:
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                if samples % 10 == 0 or samples <= 5 or (rmask & 0xC8):
                    print(
                        f"  t={rec['t_s']:6.1f}s | {tflops:6.1f} TFLOPS | sm={g['sm_mhz']:4d}MHz | pwr={g['power_w']:5.1f}W | gpu={g['gpu_c']:4.1f}C | tz={tz_c:4.1f}C({tz_lbl}) | mask={g['reasons']}",
                        flush=True,
                    )
                iters = 0
                last_log = now

                if tz_c >= args.guard_tz_c:
                    aborted = f"GUARD_ABORT: tz_max={tz_c:.1f}C >= {args.guard_tz_c:.1f}C"
                    print(aborted, flush=True)
                    break
                if g["gpu_c"] >= args.guard_gpu_c:
                    aborted = f"GUARD_ABORT: gpu={g['gpu_c']:.1f}C >= {args.guard_gpu_c:.1f}C"
                    print(aborted, flush=True)
                    break
    finally:
        if log_f:
            log_f.close()

    total_s = max(time.monotonic() - start, 1e-6)
    avg_tflops = total_iters * 2.0 * (n ** 3) / total_s / 1e12
    summary = {
        "mode": args.mode,
        "duration_s": round(total_s, 2),
        "aborted": aborted,
        "avg_tflops": round(avg_tflops, 2),
        "avg_power_w": round(sum_w / max(samples, 1), 2),
        "peak_power_w": round(peak_w, 2),
        "avg_sm_mhz": round(sum_mhz / max(samples, 1), 1),
        "peak_sm_mhz": peak_mhz,
        "peak_gpu_c": round(peak_gpu_c, 1),
        "peak_tz_c": round(peak_tz_c, 1),
        "hw_slow_samples": hw_slow_samples,
    }
    print("SUMMARY:", json.dumps(summary), flush=True)
    if aborted:
        sys.exit(2)


if __name__ == "__main__":
    main()
