# Results in plain words

What two machines - an Apple M1 (8-core GPU, unified memory) and a PC with an RTX 3090 (separate RAM and VRAM over PCIe 4.0) - tell us about CPU and GPU sharing one state. Every number here comes from the raw results in `metal-lab/results/`, `cuda-lab/results/` and `vulkan-lab/results/`; unless a passage names Vulkan, the PC numbers are cuda-lab's; the figures are drawn from them by `make figures`, and [figures/data.md](figures/data.md) lists every plotted value with its source file. The run-by-run reasoning, including the dead ends, is in [work/](work/) (newest report first).

How to read the numbers: we call a tie when the slower median is within 10% of the faster one (machines drift a few percent between sessions); "frame" is one simulated frame of the benchmark, made of one or more CPU-GPU exchanges.

## 1. How the transfer strategy changes frame time

<p align="center"><img src="figures/crossover.svg" width="900"></p>

In each `crossover` exchange the CPU writes selected ranges of a 32 MB state and reads a configurable prefix. The GPU then updates the whole state. The chart compares M1 shared memory against two PC strategies that both keep a full buffer in VRAM.

- **Copy everything both ways.** The M1 is faster in 9 of 12 cases and ties in three with a blocking wait (PC/M1 frame time 1.08-1.51x). It is faster in all 12 with a spinning wait (1.54-2.05x).
- **Upload the changed ranges and download the requested prefix.** At 5% writes and zero readback with a blocking wait, the PC takes 3.91 ms per frame against 17.12 ms on the M1. At 50% writes and full readback it takes 39.42 ms against 32.80 ms. Counting writes plus readback as a share of the state, the PC/M1 ratio passes 1.0 at about 120% with a blocking wait and between 55% and 70% with a spinning wait. Those shares count the CPU's writes with repeats (`--dirty`) plus the readback prefix. The bytes that actually change are fewer: about 1 - e^-dirty of the state, 39% at dirty 0.5. [All 12 workloads and both wait modes](figures/data.md)

A third strategy lets the GPU update host memory over PCIe (zero-copy, CUDA's mapped pinned memory). Both zero-copy and full copying work without a list of CPU writes. Through Vulkan on the same driver zero-copy does not pay, and a copy wins ([section 3](#3-read-data-in-place-or-copy-it-first)).

The table uses the same 43 comparisons for each row, with the M1 using shared memory throughout. It covers `crossover` (24), `rounds` (12), `ab` (1), `recomp` (1) and `dispatches` (5). Each comparison matches the workload and wait mode, with 10 warmup frames, 60 measured frames and matching checksums. Every frame time is the median of three interleaved runs on each machine. One machine's runs of a row differ by 1-9% in the median and by up to 1.37x on the M1 with a blocking wait. `make tally` recomputes the table.

| PC strategy | M1 faster | Tie | PC faster |
|---|---:|---:|---:|
| Full copy both ways | 35 | 7 | 1 |
| Faster of full copy and zero-copy for each configuration | 15 | 23 | 5 |
| Fastest measured PC variant that keeps the CPU work on the CPU, including selective copies | 6 | 21 | 16 |

The 42 of 43 wins or ties apply to full copying. The other rows select the fastest eligible result after measurement. The counts describe this test grid, with 24 points from one preset. Game workload frequencies and the cost of choosing a strategy at runtime would need separate measurements. With single runs the table read 37 / 5 / 1, 16 / 25 / 2 and 5 / 24 / 14. [Counting method](work/findings_0412_0958.md), [repeated runs: M1](work/findings_0412_1800.md), [PC](work/findings_0412_1855.md)

### Cases where the PC was faster

The dispatch result below uses full copying. The latency and scattered-write results use zero-copy.

- **Many GPU dispatches per exchange.** At 1,000 dispatches per exchange (32 MB, four exchanges), the PC with full copies took 33.2 ms per frame against 49.2 ms on the M1. The M1 recorded 28.7 ms of GPU time, and its short bursts cost more per dispatch than long runs. Clock scaling between bursts is one possible explanation and remains untested. [Dispatch measurements and hypothesis H7](findings.md#h7-dispatch-count-is-its-own-cost-axis-short-gpu-bursts-pay-more-on-m1)
- **A tiny state exchanged many times.** At 1 MB and 32 exchanges per frame (`latency`, blocking wait), the PC using zero-copy took 4.6 ms against 12.4 ms on the M1. At 4 MB the two tied. [Latency results](work/findings_0412_0810.md)
- **Scattered small CPU writes.** With 256-byte writes totalling 90% of the state (about 59% of the bytes change), the PC using zero-copy took 23.5 ms against 38.1 ms on the M1. A separate CPU diagnostic also found faster scattered writes on the PC performance core. [Frame measurements](work/findings_0412_0810.md) and [CPU diagnostic](work/findings_0312_2350.md)

## 2. How the CPU waits changes the answer

A CPU thread that sleeps until the GPU finishes wakes up slower: on the M1 the next CPU phase starts with a penalty of ~0.4-0.5 ms per exchange, and spinning instead of sleeping shortens M1 frames by 16-46% in `crossover`. The PC's copy paths hardly notice the difference (1-7%; medians of three runs). So with spinning on both machines the M1 wins more cases, with sleeping the PC does. Which one is right depends on what is modelled: a game's render thread spins on its fence, the emulator DirectDough works on waits by sleeping. Details: [work/findings_0312_2340.md](work/findings_0312_2340.md), [work/findings_0412_0005.md](work/findings_0412_0005.md).

### Rounds in flight: the CPU stops waiting for every exchange

DirectDough's emulator keeps about 20 submissions in flight, so it waits only when it needs GPU results. `--inflight N` models that.
- The CPU writes each round into a staging copy, and one gather kernel moves the writes into the state.
- The CPU decides on GPU results N rounds old.
- metal-lab and cuda-lab end bit for bit in the same state: 162 of 162 rows, under both wait modes. vulkan-lab matches cuda-lab in all 70 in-flight workloads per wait mode ([findings_0412_2310](work/findings_0412_2310.md)).

- **The M1's fixed cost per exchange mostly disappears.** `latency` (1 MB, 32 exchanges per frame), blocking wait:
  - M1 shared memory: 14.2 ms at N = 0, 2.0 ms at N = 16 (7.2x);
  - PC, exact ranges by gather: 2.19 to 1.14 ms (1.9x).

  The gap between the machines shrinks from 6.5x to 1.7x, and from 5.0x to 2.7x with a spinning wait.
- **With a large state, both machines stop at their slower unit from N = 2 on.** 32 MB, 8 exchanges:
  - The M1 settles at its GPU time, 11-18 ms per frame. Staging adds GPU work there: the gather and the readback copy.
  - The PC settles at its GPU time with 5% writes and at its CPU time with 20% writes, 2.5-8.8 ms in all.
  - In these rows the PC copying exact ranges was already 1.9-3.9x faster than the M1 at N = 0, and stays 1.9-4.3x faster at N = 4.
- **Overlapping rounds take away unified memory's "no copy".** The CPU cannot write state the GPU is still working on, so the M1 has to stage its writes too. Its shared-memory and private-copy variants then run within 5% of each other in 81 of 90 rows, against 1.0-1.6x apart without rounds in flight. What unified memory still saves is the trip over PCIe.
- **Zero-copy gets worse:** gathering the staging copy into host memory crosses PCIe twice, 21-33 ms per frame at N = 4 against 2.5-8.8 ms for the copy to VRAM.
- **N = 1 brings little;** the gain starts at N = 2. Beyond N = 4 frames change by under 10%, except in `latency`, where N = 16 still helps.

**Where the M1 led, rounds in flight move the lead to the PC.** This second grid (`inflight-wide`) uses the high-touch `crossover` rows: 20-50% of the state written and 50-100% read back per exchange, 32 MB, 8 exchanges per frame.
- **The M1 does not gain.** Its shared memory goes 0.86-1.29x with a blocking wait and 0.77-1.01x with a spinning wait. Staging and the readback copy are now as large as the state, and its CPU time rises with them, up to ~1.85x, with no extra CPU work. A plausible cause is CPU and GPU sharing one memory system [INFERRED].
- **The PC copying exact ranges gains 1.44-1.59x.** Its GPU work and copies hide behind the CPU phase; its CPU time rises only 9-34%.
- **Best of N against best of N, the PC is faster in all four rows:** 1.29-1.64x with a blocking wait, 1.13-1.56x with a spinning wait. Without rounds in flight the M1 had led in two of the four rows (blocking) and three (spinning). With a spinning wait the PC needs N = 4; at N = 2 one row still loses (0.88x).

Limits:
- In both grids the CPU knows exactly what it wrote. Tracking unknown writes, as an emulator must, is not part of this mode yet.
- The M1's synchronous lead against a PC that copies the whole state (35 of 43 comparisons, seven ties) is untouched. That PC cannot use rounds in flight without knowing what changed.

[M1 side](work/findings_0412_1540.md), [PC side](work/findings_0412_1640.md), [high-touch rows: M1](work/findings_0412_1730.md), [PC](work/findings_0412_1735.md), [design](work/PLAN_inflight.md)

## 3. Read data in place or copy it first?

<p align="center"><img src="figures/gpureads.svg" width="900"></p>

Data the CPU rewrites every frame, read by the GPU N times per frame:

- **On the PC with CUDA, copy it to VRAM** whenever the GPU reads it more than once or it is larger than ~1-4 MB. Reading it over PCIe ("zero-copy") costs a full bus pass per read, 23-25 GB/s against 630-770 GB/s from VRAM, and loses from the first read at 4 MB and up (1.19-1.27x). It only ties at 1 MB read once.
- **On the M1 the gap is small but real**: the GPU reads CPU-written shared memory 1.1-1.9x slower than a private copy, so copying pays off after about 4-8 reads per frame. Unified memory removes the copy, not the cost of reading memory the CPU just wrote. That cost belongs to lines the CPU still holds in its caches, not to shared memory: data the CPU just wrote (1.1-1.5x) or just read (up to ~2x) costs the GPU more per read, up to ~8-16 MB; data the GPU produced, or the CPU touched long ago, reads at private speed. Neither page mappings, the allocation API nor flushing the CPU's caches with `DC CIVAC` change it ([findings_0712_1930](work/findings_0712_1930.md), [findings_0812_1315](work/findings_0812_1315.md)).

- **In Vulkan on the PC, copy it in every case measured.** On driver 621.47 Vulkan has no host memory that is fast for both sides: shader stores into CPU-cached host memory ran ~40x slower, and on the uncached type the GPU took 2.5-3.0x CUDA's time. A copy won all 18 `blockfill` workloads in Vulkan, where CUDA's zero-copy won 14 ([findings_0412_2105](work/findings_0412_2105.md), [findings_0412_2135](work/findings_0412_2135.md)).

Details: [work/findings_0412_0845.md](work/findings_0412_0845.md) (M1), [work/findings_0412_0850.md](work/findings_0412_0850.md) (PC).

### When zero-copy does pay - and how easily it breaks

- **One GPU pass per exchange gives different outcomes across workloads.** In `rounds` (32 MB, 256-byte writes, full readback), PC zero-copy was within 7% of the M1 at all six exchange counts under both wait modes. In `crossover` the GPU also makes one pass per exchange. With a blocking wait, zero-copy tied the M1 in six cases, lost three and won three. With a spinning wait it lost all twelve (medians of three runs). The separate `gpureads` sweep varies the number of GPU reads within an exchange. [Zero-copy comparisons](work/findings_0412_0810.md)
- **The way the GPU writes host memory matters more than the bus.** Our first zero-copy kernel wrote each 32-byte particle as two 16-byte halves; over PCIe that ran at ~1 GB/s and made zero-copy look 10-20x worse than it is. Writing whole 512-byte runs per warp instruction brings it to ~28 GB/s, the bus rate. The compiler can bring the bad pattern back silently: a plain `a ? b : c` before the store became two half-warp stores, and only the machine code showed it. Details: [work/findings_0412_0810.md](work/findings_0412_0810.md).

## 4. Copy coarsely

<p align="center"><img src="figures/blockfill.svg" width="760"></p>

When only parts of a 64 KiB block changed, copying exactly the changed bytes means one copy command per range, and commands cost far more than bytes (about 1.3 us per range on the M1, 2.4 us in CUDA on the PC). With writes of a few hundred bytes, copying the whole block wins at any fill - up to 4x on the M1 and 12x on the PC. With 4 KiB writes the break-even is at 5-10% of the block. Here "fill" is the CPU's writes per exchange as a share of the state, repeats included: at 0.9, about 59% of the bytes change. Copying everything in one command is often faster than copying 5x fewer bytes in thousands of commands.

This holds for one copy call per range: `cudaMemcpyAsync` on the PC (~1.8-2.5 us per range) or a blit on the M1 (~0.77 us of CPU encoding plus ~0.14 us of GPU time). Moved by one gather kernel per round, the same ranges cost 0.02-0.06 us each on the PC. In Vulkan one copy command takes every range as a region, at ~0.03-0.04 us each in the frame, so per-range copies stay within 1.27x of gather there ([findings_0412_2130](work/findings_0412_2130.md)). In the frame benchmark the gather kernel made exact ranges 2.3-9.5x faster than one copy per range with 256-byte writes on the PC, and 1.55-3.83x on the M1. The next cost was building the range list: sorting the written slots took up to 26.5 ms per frame on the PC and 13.2 ms on the M1. A bitmap of written slots with an edge scan builds the same ranges in at most 1.9 ms (PC) and 1.1 ms (M1). With both changes, exact ranges by gather beat whole 64 KiB blocks at every fill of the `blockfill` grid on the PC, by 1.11-1.76x, narrowest at fill 0.9 where both copy almost the same bytes. On the M1 they won or tied at every fill. Whether D3D12 copies cost like Vulkan's is not measured. [Gather on the PC](work/findings_0412_1205.md), [gather on the M1 and the blit cost](work/findings_0412_1455.md), [range builder: M1](work/findings_0412_1520.md), [PC](work/findings_0412_1620.md), [Vulkan copy costs](work/findings_0412_1100.md#q3-cost-per-copy-range-plan-path-d)

Details: [work/findings_0412_0005.md](work/findings_0412_0005.md), [work/findings_0412_0130.md](work/findings_0412_0130.md).

### Skipping the copy: the CPU writes straight into VRAM

With Resizable BAR on, the PC's CPU can address all of the 3090's VRAM. One CPU thread writes into it at ~10.7 GB/s, but more threads do not make it faster (~10.5 GB/s on 2-8), while writes into RAM scale to 30 GB/s on four threads. CPU reads from VRAM run at 0.03-0.09 GB/s, so this only suits data the CPU writes and does not read back; readback stays a copy.

On the `blockfill` grid (32 MB, scattered 256-byte or 4 KiB writes, one round of CPU writes plus the upload, no GPU work), writing straight into VRAM beat the fastest copy path tried - CUDA copies, a CUDA gather kernel or Vulkan copies, per range or per block - in 30 of 36 cases (up to 3.8x), and in every case with one writer thread (1.38-3.81x). It tied in two cases and lost in four (0.72-0.85x): four threads writing 4 KiB spans over a third of the state or more, where writing RAM at 30 GB/s and copying is faster than writing VRAM at 10.5 GB/s. Without the gather paths, in the same run and in the run before it, the count was 31 / 3 / 2.

CUDA cannot use this memory on Windows 10, so it was measured with Vulkan, first outside the frame benchmark. **Inside the frame** (vulkan-lab variant F, preset `rebar`, one writer thread) it beat the best copy path in all 21 workloads without readback, by 1.11-1.62x. It tied at a quarter or half of the state read back, and lost to gather by 1.10-1.22x with the whole state read back and writes over 20% or more of it: the CPU cannot read the BAR, so F writes the readback prefix twice and copies it down ([findings_0412_2120](work/findings_0412_2120.md)). With rounds in flight the readback stops mattering: staging the CPU's writes in the BAR instead of host memory beat C gather in flight in all 26 workloads, by 1.06-1.23x, full readback included ([findings_0412_2310](work/findings_0412_2310.md)). With several writer threads the diagnostic's limit holds in the frame. F still wins or ties with 256-byte spans. With 4 KiB spans gather is the choice from 2 threads: at 4-8 threads it is faster in 22 of 24 workloads, by up to 1.7x. Synchronous with readback and 2 or more threads, F lost 17 of 24 workloads and tied 7 (gather up to 1.37x faster); with rounds in flight it won or tied 18 of 24 ([findings_0412_2325](work/findings_0412_2325.md), [three runs](work/findings_0512_0135.md)). Driver 610.88 did not export the memory type. Driver 621.47 exports it, and the import into CUDA succeeds with the bytes checking out both ways, but the allocation lands in system RAM: it takes no VRAM, and a kernel reads it at 25.5 GB/s, the zero-copy rate, against 821 GB/s for an imported VRAM allocation. The ReBAR numbers above did not change with the driver. [Driver 621.47](work/findings_0412_1600.md) [ReBAR measurements](work/findings_0412_1120.md), [with the gather paths](work/findings_0412_1130.md), [first run and Vulkan details](work/findings_0412_1100.md)

## 5. Finding what changed is the expensive part

<p align="center"><img src="figures/tracking.svg" width="900"></p>

To copy only changed blocks, a program has to find them. The classic way - protect the memory and catch the CPU's write faults - costs 5-8 us per fault on the M1 and 2-9 us on the PC, and it does not parallelize: with more writer threads the cost falls only until 2-4 threads and rises again at 8, on both machines. Windows' `GetWriteWatch` takes no faults, keeps scaling with threads and is the cheapest in every case (9.1 ms per frame on one thread down to 2.3 ms on eight, against 8-31 ms for write faults). Details: [work/findings_0412_0730.md](work/findings_0412_0730.md) (M1), [work/findings_0412_0830.md](work/findings_0412_0830.md) (PC).

## 6. Interpreting the hardware comparison

- **GPU-only baseline.** Variant E moves the CPU work to GPU kernels and synchronizes once per frame. Its timings describe a different execution schedule from the CPU-GPU exchange tests. [Variant definitions](hmab-protocol.md#variants)
- **Transfer volume.** A full copy both ways moves 64 MB per exchange for a 32 MB state. At 25 GB/s that is roughly 2.6 ms per exchange, or 21 ms for eight exchanges. This is a bandwidth estimate. The tests used one PCIe configuration.
- **CPU implementation.** On the PC, compiling the same CPU phase with clang instead of MSVC reduced its time by a factor of 4.3 in the diagnostic. With clang on both sides neither CPU was faster across the board: the M1 was 1.2x faster on the hash-bound contiguous writes and 1.7x faster on the strided 64 MB read, and the PC performance core was 2.3x faster on scattered 256-byte writes. System-to-system frame times include CPU execution as well as transfers, GPU work and synchronization. [Compiler comparison](work/findings_0312_2350.md)

## Caveats

- One machine of each kind. An M1 is the smallest Apple Silicon chip; newer chips have more memory bandwidth and GPU cores, and newer PCs have PCIe 5.0.
- The workload is synthetic: a particle simulation whose CPU and GPU steps are tuned to expose the cost of sharing state, not to mimic one game. The contract is in [hmab-protocol.md](hmab-protocol.md).
- Results come from many single runs; repeated runs of the same configuration differ by a few percent, more for dispatch-bound presets.
- The predictions written down before the PC measurements, and how they fared, are in [findings.md](findings.md) and the reports in [work/](work/).
