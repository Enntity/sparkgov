<!-- SPDX-License-Identifier: Apache-2.0 -->
# Controlled TP=3 A/B: `sparkgov v0.1.3` vs Static `2,200 MHz` Cap

**Date:** 2026-12-20  
**Hardware:** 3× NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X each, 384 GB total) over a switchless 3-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 chain (`2,042 MiB` `DISPLAY_FRM` carveout reclaimed per node).  
**Workload:** [SparkSeek `v0.6.5`](https://github.com/Enntity/sparkseek/releases/tag/v0.6.5) (`ghcr.io/enntity/atlas-sparkseek:63c6ffc1fd2e`, `Enntity/atlas@57d1103db`) serving unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214` lossless (`--effort low`, temperature `0.0`, 1M context, 16 slots, DSpark `--drafts 7`).  
**Benchmark suite:** [SparkModelBench](https://github.com/Enntity/sparkmodelbench) (`suite 3df93d6f120d`, `rigmark@946394fa`, `rigmark-quality@452be9d2`).

## Methodology

Both arms ran sequentially on the **exact same 3 Sparks**, the **exact same container image (`63c6ffc1fd2e`)**, the **exact same checkpoint**, with fresh container boots before `prefill` (cold prefix cache verified: zero cached tokens reported on every cold prompt) and zero competing traffic. Only the GPU clock governor changed:

- **Control (`static 2,200 MHz`):** `gpu-clock-cap.service` (`nvidia-smi -lgc 300,2200`) active on all 3 nodes; `sparkgov.service` inactive; stock `performance` CPU governor.
- **Treatment (`sparkgov v0.1.3`):** `sparkgov.service` active on all 3 nodes (`balanced` profile, dynamic boost, `90 J` burst bucket, `2,205 MHz` safe clamp floor, active-inference `performance` CPU governor / idle `schedutil`); `gpu-clock-cap.service` inactive.

## 1-Variable Throughput & Latency Results (13/13 Wins)

Every single measured lane and concurrency level improved under `sparkgov v0.1.3` with identical output token counts (`5,284` code / `1,951` prose / `685` structured, `15/15` decode gates) and zero errors:

| Workload | Metric | Static `2,200 MHz` | `sparkgov v0.1.3` | Delta |
|---|---|---:|---:|---:|
| **Cold Prefill · 8K** | median tok/s (TTFT) | `8,244` (`0.99 s`) | **`8,651`** (`0.95 s`) | **`+4.94%`** |
| **Cold Prefill · 32K** | median tok/s (TTFT) | `11,173` (`2.93 s`) | **`11,757`** (`2.79 s`) | **`+5.22%`** |
| **Cold Prefill · 64K** | median tok/s (TTFT) | `11,476` (`5.71 s`) | **`12,025`** (`5.45 s`) | **`+4.78%`** |
| **Cold Prefill · 131K** | median tok/s (TTFT) | `11,503` (`11.39 s`) | **`11,959`** (`10.96 s`) | **`+3.96%`** |
| **Cold Prefill · 262K** | median tok/s (TTFT) | `11,334` (`23.13 s`) | **`11,747`** (`22.32 s`) | **`+3.64%`** |
| **Decode · Code** (5/5 gates) | median tok/s (last s) | `90.97` (`55.24 s`) | **`92.95`** (`54.11 s`) | **`+2.18%`** |
| **Decode · Prose** (5/5 gates) | median tok/s (last s) | `59.52` (`30.93 s`) | **`60.97`** (`30.28 s`) | **`+2.44%`** |
| **Decode · Structured** (5/5 gates) | median tok/s (last s) | `123.59` (`5.74 s`) | **`126.08`** (`5.65 s`) | **`+2.01%`** |
| **Concurrency · C=1** | agg / per-stream tok/s | `66.17` / `71.06` | **`67.27`** / **`72.14`** | **`+1.66%`** |
| **Concurrency · C=2** | agg / per-stream tok/s | `98.87` / `55.22` | **`100.67`** / **`56.46`** | **`+1.82%`** |
| **Concurrency · C=4** | agg / per-stream tok/s | `141.84` / `39.69` | **`144.61`** / **`40.54`** | **`+1.95%`** |
| **Concurrency · C=8** | agg / per-stream tok/s | `188.65` / `26.47` | **`205.19`** / **`28.21`** | **`+8.77%`** |
| **Staggered C4** (4× 15.5K) | median wall (max gap) | `21.65 s` (`0.73–0.74 s`) | **`21.54 s`** (`0.70–0.72 s`) | **`-0.51%`** (`-0.34 s` S4 TTFT) |

On the full 7-lane run (`prefill`, `decode`, `c4`, `concurrency`, `needles`, `fidelity`, `quality`), `SparkSeek v0.6.5` under `sparkgov v0.1.3` scored **`83.9 / 100` SparkIndex** (`#2` overall in TP=3 384 GB class, published as `deepseek-v41-flash-1214-sparkseek-v065-tp3`), with `24/24` 2-hop needles in `79.27 s`, `10/12` RigMark Quality tasks (all 4 coding suites), and `0` non-finite prompt logprobs.

## Why the Gains Scale With Arithmetic Intensity

- **Single-stream MoE decode (`+2.0%` to `+2.4%`):** On GB10 (`273 GB/s` unified LPDDR5X), single-sequence sparse MoE decode is ~95% memory-bandwidth bound; `+253` to `+332 MHz` SM clock boost trims compute, attention, and RoCE staging overhead without changing memory bandwidth.
- **Cold prefill (`+3.6%` to `+5.2%`):** Prefill shifts onto SM121 tensor cores; the `90 J` cool burst bucket holds stock boost across 8K–64K chunks (`+4.8%` to `+5.2%`), while 131K–262K smoothly regulate down to `2,205–2,355 MHz` (`+3.6%` to `+4.0%` net over a static `2,200 MHz` cap).
- **High-batch concurrency (`C=8`, `+8.77%`):** At `C=8` (`r_total` up to 48 speculative verify rows per step), grouped expert GEMMs and batched sparse attention turn compute-heavy while staying at `~40–55 W` — `sparkgov` stays `100%` unlocked throughout concurrency, turning the extra `+250–330 MHz` directly into `+16.5 tok/s` aggregate throughput.

## Synchronized 1 Hz 3-Node Telemetry

Zero crashes, zero Xids, and zero power-offs occurred on either arm across 1,470 s (`sparkgov` 7-lane) and 743 s (`2,200 MHz` 4-lane):

| Node | Mode | Active SM med (max) | Time Unlocked | Peak Power | Peak GPU | Peak `TSOC` | Clamps / Panics | Min Applied Cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rank 0** | Static `2,200 MHz` | `2,184` (`2,184`) MHz | `0.0%` | `63.4 W` | `81.0 °C` | `91.6 °C` | — | `2,200 MHz` |
| **Rank 0** | `sparkgov v0.1.3` | **`2,437` (`2,457`) MHz** | **`90.1%`** | `85.8 W` | `83.0 °C` | `92.5 °C` | `5 / 0` | `2,235 MHz` |
| **Rank 1** | Static `2,200 MHz` | `2,190` (`2,190`) MHz | `0.0%` | `58.2 W` | `79.0 °C` | `89.9 °C` | — | `2,200 MHz` |
| **Rank 1** | `sparkgov v0.1.3` | **`2,522` (`2,541`) MHz** | **`87.5%`** | `84.3 W` | `82.0 °C` | `93.7 °C` | `10 / 10` | `2,205 MHz` |
| **Rank 2** | Static `2,200 MHz` | `2,184` (`2,184`) MHz | `0.0%` | `59.0 W` | `74.0 °C` | `82.1 °C` | — | `2,200 MHz` |
| **Rank 2** | `sparkgov v0.1.3` | **`2,470` (`2,483`) MHz** | **`92.9%`** | `86.2 W` | `83.0 °C` | `89.5 °C` | `6 / 0` | `2,355 MHz` |

Key safety invariants verified on real multi-node load:
- **Never slower than the static cap:** `min_applied_cap_mhz` stayed at `2,205–2,355 MHz` across all three units (`>= 2,200 MHz` everywhere).
- **Uniform `balanced` profile across BIOS revisions:** Rank 1 ran an older BIOS string (`5.36_0ACUM018`) alongside `5.36_0ACUM027` peers on the same `balanced` profile, running `87.5%` unlocked at `2,522 MHz` median SM (`82.0 °C` peak GPU, cooler than Rank 0's `83.0 °C`) while its 50 ms tripwire cleanly caught 10 long-prefill events at `2,205 MHz` with zero instability.
