# HMAB findings - M1 baseline and predictions for the RTX 3090

Status: 2026-12-03. Measured: Apple M1 (8-core GPU, 16 GB) only. Not measured yet: the PC with the RTX 3090.

This file is written to be confronted with cuda-lab results. Each hypothesis (H1-H8) has the M1 raw numbers with the CSV file and row they come from, a falsifiable prediction for the 3090, and the command that produces the matching 3090 rows. Whoever brings the 3090 data fills in the `3090 result` and `verdict` lines and does not edit the M1 numbers.

Claim labels: [MEASURED] = read from a CSV listed below, [INFERRED] = follows from measured numbers, [ASSUMPTION] / [UNVERIFIED] = not checked.

## Verdict so far

**UMA's advantage is not bandwidth, it is not having to know what changed.** When a program knows which bytes the CPU touches, a PC moves only those bytes and its faster GPU wins. When it cannot know - an emulator or recompiler running code written for a unified-memory console - the PC has to mirror the state or track writes, and UMA pays for neither. So the comparison has two regimes:

- **native** - the PC copies only what is touched (`dual --upload spans --download readback`),
- **emulated** - the PC mirrors the whole state (`dual --upload full --download full`) or tracks writes (`--upload pages --track mprotect`).

Prediction in one line: **the 3090 wins the native regime while the CPU touches (writes + reads) less than about the whole state per round; the M1 wins the emulated regime everywhere, by ~1.3-1.9x** (H3).

## How to compare

**Raw data.** Every M1 number below comes from `metal-lab/results/` (CSV schema in [hmab-protocol.md](hmab-protocol.md#csv); the sweep adds a leading `label` column):

| File | Preset | Rows | What it covers |
|---|---|---:|---|
| `ab-20261203-210824.csv` | `ab` | 6 | 64 MB, 8 rounds, every variant and copy policy |
| `rounds-20261203-210943.csv` | `rounds` | 24 | 32 MB, rounds 1-32, A / B full / B spans / E |
| `recomp-20261203-210930.csv` | `recomp` | 6 | numbers from the recomp report, 8000 dispatches |
| `dispatches-20261203-211312.csv` | `dispatches` | 10 | 32 MB, 4 rounds, 1-16000 dispatches per round |
| `crossover-20261203-220157.csv` | `crossover` | 48 | 32 MB, 8 rounds, 64 KB spans, dirty x readback grid |
| `latency-20261203-220001.csv` | `latency` | 6 | 1 and 4 MB, 32 rounds, little data per round |

**3090 side.** Run the same presets in cuda-lab (`make sweep PRESET=<name> LAB=cuda-lab`, results in `cuda-lab/results/`, same schema). The presets are defined in `metal-lab/scripts/hmab.py`; cuda-lab must use identical argument lists, with variant labels mapped as below.

**Join key** - rows describe the same workload when these columns match: `state_mb, rounds, work, dirty, span, readback, page, dispatches` (+ `upload, download, track` for copy variants).

| M1 row (`variant`) | compare with 3090 row (`variant`) | meaning |
|---|---|---|
| A `uma` | C `dual` (same policy as in the question) and D `zerocopy` | UMA vs two memories |
| B `dual` | C `dual` (same `upload/download/track`) | the same copy discipline on both machines |
| E `gpu` | E `gpu` | each machine's own baseline |

**Derived metrics** used below:

- `retained = frame_ms_med(E) / frame_ms_med(variant)` for the same join key,
- `sync per round = (wait_ms - gpu_ms) / rounds`,
- `copy rate GB/s = (up_mb + down_mb) / 1024 / (gpu_ms(variant) - gpu_ms(A or E without copies)) * 1000`,
- `per-dispatch cost us = (gpu_ms - gpu_ms at dispatches=1) * 1000 / (dispatches * rounds)`.

**Noise.** Repeated M1 runs of comparable configurations differ by 5-10% [INFERRED from non-monotonic rows in `crossover`]. Treat differences under ~10% as a tie; rerun before calling a verdict on them.

**Checksums.** Within a lab every variant must give the same checksum (`make check`). M1 values for the `make check` cases (base args `--state-mb 6 --rounds 3 --frames 4 --warmup 1`), for a cross-lab comparison; equality across labs is not required (fast-math vs CUDA fma contraction), [UNVERIFIED] whether it holds:

| case args | M1 checksum |
|---|---|
| `--dirty 0.2 --span 256 --readback 1.0` | `3673ae0f9eafea8c` |
| `--dirty 0.05 --span 4096 --readback 0.3 --dispatches 7` | `fe2bd3f87296591b` |
| `--dirty 0.0 --span 32 --readback 0.0` | `5fb57e1f60d1a212` |
| `--dirty 1.0 --span 65536 --readback 0.5 --rounds 1` | `2ba443758a8e146d` |

## Assumptions behind the predictions

| ID | Assumption | Check on the PC |
|---|---|---|
| S1 | Host<->device copies run at ~25 GB/s (PCIe 4.0 x16, pinned memory) - about the M1 blit rate | `copy rate` of C full rows in `ab`; PCIe 3.0 would halve it |
| S2 | The PC CPU does the CPU phase about as fast as the M1 | `cpu_ms` of C/D rows vs M1 A rows, same join key |
| S3 | CUDA launch + sync costs ~0.05 ms per round | `sync per round` in `latency` |
| S4 | The 3090 sweeps the state ~14x faster than the M1 GPU (936 vs 68 GB/s) | `gpu_ms` of E rows vs M1 E rows |

If S1 or S2 is off, recompute the H3 predictions with the measured values before judging them (formula in H3).

---

## H1. Keeping two copies costs 1.6-1.7x frame time even on UMA

[MEASURED] `ab`, 64 MB, 8 rounds: A 63.80 ms, B full 103.47 ms (1.62x). `rounds`, 32 MB, rounds 1/2/4/8/16/32: B full / A = 1.70, 1.75, 1.74, 1.72, 1.74, 1.72. Blit copy rate on M1: ~26 GB/s.

[INFERRED] B on the M1 pays roughly the transfer cost a discrete card pays for the same bytes (S1), without its compute advantage.

**Prediction for the 3090.** C full keeps much less of its own baseline than B full does on the M1, because its E baseline is far faster: `retained(C full) < 0.1` at 8 rounds in `rounds` (M1 B full: 0.28). The copy rate of C full is 20-26 GB/s (S1).

- 3090 result:
- verdict:

## H2. On UMA the CPU phase, not the GPU, dominates

[MEASURED] `rounds`, A rows: `cpu_ms / frame_ms_med` = 0.55, 0.54, 0.55, 0.54, 0.59, 0.57 for rounds 1-32. GPU integration of 32 MB takes 1.40 ms per round (~45 GB/s effective sweep).

[INFERRED] The CPU work is common to both machines; GPU TFLOPS do not decide the comparison, CPU speed and transfers do.

**Prediction for the 3090.** In C and D rows `cpu_ms` stays within 0.5-1.5x of the M1 A value for the same join key (e.g. 18.57 ms at 8 rounds in `rounds`), and becomes the largest component of the frame once transfers are excluded.

- 3090 result:
- verdict:

## H3. The crossover sits where the CPU touches about the whole state per round

[INFERRED] Per round the M1 (A) pays a GPU sweep of the whole state (`2 * state / ~45 GB/s`); the 3090 (C, native) pays transfers of what the CPU touches (`(dirty + readback) * state / ~25 GB/s`). They are equal at `dirty + readback ~ 1.1`. In the emulated regime the 3090 always pays `2 * state / 25 GB/s` and loses the memory axis by ~1.8x.

The same crossover falls out of the measured `crossover` rows. Since the M1 blit rate is about the PCIe rate (S1), a 3090 C row is predicted from the M1 B row with the same policy, minus the M1's slow GPU and M1 sync, plus the PC sync:

```
pred_C = frame_ms_med(M1 B, same policy) - gpu_ms(M1 A) * (1 - 1/14) - (wait_ms - gpu_ms)(M1 B) + rounds * 0.05
```

Adjust for S2 by adding `cpu_ms(PC) - cpu_ms(M1)`, and for S1 by scaling the copy part.

**Predictions for the 3090** (`crossover`, 32 MB, 8 rounds, 64 KB spans; M1 A [MEASURED], C [INFERRED]):

| dirty | readback | touched | M1 A ms | pred C spans (native) | pred C full (emulated) | predicted winner native | predicted winner emulated |
|---:|---:|---:|---:|---:|---:|---|---|
| 0.05 | 0.00 | 0.05 | 13.13 | 6.33 | 25.20 | 3090 2.07x | M1 1.92x |
| 0.20 | 0.00 | 0.20 | 22.79 | 16.75 | 36.92 | 3090 1.36x | M1 1.62x |
| 0.50 | 0.00 | 0.50 | 30.85 | 21.40 | 42.71 | 3090 1.44x | M1 1.38x |
| 0.05 | 0.25 | 0.30 | 19.09 | 10.18 | 27.28 | 3090 1.87x | M1 1.43x |
| 0.20 | 0.25 | 0.45 | 27.35 | 18.91 | 35.57 | 3090 1.45x | M1 1.30x |
| 0.50 | 0.25 | 0.75 | 31.35 | 25.52 | 42.88 | 3090 1.23x | M1 1.37x |
| 0.05 | 0.50 | 0.55 | 19.80 | 16.66 | 29.47 | 3090 1.19x | M1 1.49x |
| 0.20 | 0.50 | 0.70 | 26.32 | 25.07 | 35.92 | tie (1.05x) | M1 1.36x |
| 0.50 | 0.50 | 1.00 | 31.95 | 31.06 | 43.78 | tie (1.03x) | M1 1.37x |
| 0.05 | 1.00 | 1.05 | 23.86 | 25.13 | 34.51 | tie (1.05x) | M1 1.45x |
| 0.20 | 1.00 | 1.20 | 27.10 | 33.69 | 40.14 | M1 1.24x | M1 1.48x |
| 0.50 | 1.00 | 1.50 | 32.42 | 37.39 | 44.42 | M1 1.15x | M1 1.37x |

Falsified if: the 3090 C full beats the M1 A in any row (emulated regime), or the native winner flips at a `touched` value far from ~1.0 after correcting for S1/S2.

- 3090 result:
- verdict:

## H4. Exact copies lose to full copies when writes are scattered

[MEASURED] `ab`: B spans copies 92.8 MB up per frame vs 512 MB for B full, yet takes 344.46 vs 103.47 ms. It issues 311277 blit commands per frame: ~0.7 us of CPU encoding each (`encode_ms` 216.45) and ~0.1 us of GPU time each. `recomp` (581 ranges per frame): spans 31.40 ms vs full 31.67 ms - at the break-even.

[INFERRED] On M1, precise copies pay off below ~1000 ranges per 32 MB. Same mechanism as "one thread translates 14k calls" in the recomp report.

**Prediction for the 3090.** C spans is also slower than C full in `ab` (one `cudaMemcpyAsync` per range costs microseconds, [ASSUMPTION]), so the break-even range count on the PC is of the same order or lower than on the M1.

- 3090 result:
- verdict:

## H5. Write tracking with mprotect costs ~5 us per fault

[MEASURED] `ab`: B pages mprotect vs B pages soft: `cpu_ms` 205.53 vs 41.82 with 32768 faults per frame = 5.0 us per fault. `recomp`: 640 faults per frame, `cpu_ms` +5.26 ms, `track_ms` (re-arming protection) 0.91 ms.

[INFERRED] The recomp author's 7-11 ms of protection changes for ~700 blocks is the same order. With scattered writes every 16 KB page gets dirty, so tracking saves no copying. The PC uses 4 KB pages: more faults for the same writes, but fewer clean bytes copied per dirty page.

**Prediction for the 3090 PC.** 2-20 us per fault (OS dependent: Linux `mprotect` vs Windows `VirtualProtect`), measured the same way: `(cpu_ms(pages mprotect) - cpu_ms(pages soft)) / faults`.

- 3090 result:
- verdict:

## H6. Each CPU<->GPU round trip has a fixed floor on M1: 0.25-0.65 ms

[MEASURED] `sync per round` in A and B rows: 0.49-0.66 ms in `rounds` (32 MB), 0.25-0.32 ms in `latency` (1-4 MB). In E (one sync per frame) 0.01-0.26 ms per round. `latency`, 1 MB, 32 rounds: A takes 13.27 ms = 0.41 ms per round, of which the GPU works 0.055 ms.

[INFERRED] This caps M1 ping-pong at roughly 2000-4000 round trips per second regardless of data size. Fine-grained ping-pong with little data is not a UMA win; the naive model in the source conversation ignored this latency. Part of it may be the wake-up latency of `waitUntilCompleted`, not the GPU.

**Prediction for the 3090.** `sync per round` < 0.1 ms (S3), so in `latency` the 3090 C and D rows beat the M1 A row (13.27 ms at 1 MB) by more than 2x.

- 3090 result:
- verdict:

## H7. Dispatch count is its own cost axis; short GPU bursts pay more on M1

[MEASURED] `per-dispatch cost` when the GPU runs long: 2.3-2.5 us (E at 1000-16000 per round, A at 16000). With short bursts between CPU phases A pays 6.1 us at 1000 per round and 11.3 us at 100 per round. `recomp`: 8000 dispatches take ~20 ms of GPU time, more than everything else together. In `dispatches`, A's `cpu_ms` grows 9.28 -> 25.50 ms as dispatches grow, with the same CPU work.

[INFERRED] [UNVERIFIED] Both effects fit dynamic clock scaling: in ping-pong the CPU and GPU take turns idling and each gets clocked down while it waits. If so, part of what the benchmark measures on Apple Silicon is power management.

**Prediction for the 3090.** Per-dispatch cost of the same order (1-5 us) when the GPU runs long; the short-burst penalty is smaller than on M1 (C/D at 100 per round below 2x the long-burst cost), and PC `cpu_ms` does not grow with dispatch count.

- 3090 result:
- verdict:

## H8. Correction of the source conversation's model

The source conversation was a ChatGPT export in Polish; it was removed from the repository on 2026-12-05, and its model is quoted below in full. The Reddit posts it discussed are in [reddit-thread.md](reddit-thread.md).

- "UMA fixes the memory problem" - **partial**. UMA removes copies and write tracking (H1, H5). It does not remove the CPU cost of touching data (H2), the round-trip latency (H6) or the command overhead (H4, H7).
- The interactive model in the conversation (40 GB/s on M1, full transfers on PC, no CPU, no latency) - **incorrect in structure**: the term it left out (CPU phase) is the largest one measured, and the latency it left out sets a floor on exchange frequency.
- Particles over fractals: confirmed - pure GPU arithmetic is the smallest cost here.

**Prediction for the 3090.** The conversation's model `nvidia = (2*mb/pcie + 2*mb/750 + compute/13.7) * iterations` gives ~22 ms for C full at 8 rounds in `rounds` (compute = M1 A `gpu_ms` per round, 1.40 ms); the measured frame time is ~1.8x that (~40 ms predicted in H3 terms), because the model has no CPU term. Falsified if the measured C full is within 1.3x of 22 ms.

- 3090 result:
- verdict:

---

## Next steps, by payoff

| # | Step | Cost | Why |
|---|---|---|---|
| 1 | cuda-lab: variants C, D, E; presets `ab`, `rounds`, `recomp`, `dispatches`, `crossover`, `latency`; fill in H1-H8 | days | the bottleneck: nothing about who wins is settled without it |
| 2 | M1: sync by spinning on a GPU-written flag or `MTLSharedEvent` instead of `waitUntilCompleted` | hours | may lower the H6 floor; a UMA-only trick |
| 3 | M1: clock-scaling check (GPU keep-alive kernel, `powermetrics`) | hours | decides whether H7 is memory or power management |
| 4 | Scatter-kernel upload: one dispatch copies all spans from an index list | hours | can exact copies beat full ones (H4), on both machines |
| 5 | `state` preset; multi-threaded CPU phase and parallel encoding | hours | the remaining axes from the recomp report |
