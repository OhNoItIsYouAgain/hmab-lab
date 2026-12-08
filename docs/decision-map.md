# Decision map: where the state lives and how it moves

The other documents report one preset at a time. This one brings all of them into a single rule: for a CPU and a discrete GPU sharing one state, given what the workload does, which strategy to pick. `make decide` ([tools/decide.py](../tools/decide.py)) checks the rule against every PC result. Each preset was measured with only some of the strategies, so the script joins the presets on the workload: two presets that ran the same workload are one workload, with every strategy measured for it in either one. The checksums must match across presets.

Scope and status:
- The rule is for the PC (RTX 3090, PCIe 4.0). Notes for unified memory (M1) follow it.
- It is fitted to the same results it is checked against. The hit rates below summarize the data and do not predict new workloads. Workloads where the rule's choice was never measured are listed as holes.
- The workload is synthetic ([hmab-protocol.md](hmab-protocol.md)), with one machine of each kind.
- Ties use the 10% rule of `make tally`.

Strategy names follow the protocol's variants:
- **C**: pinned RAM plus VRAM, with copies.
- **gather**: exact ranges, moved by one kernel per exchange.
- **D**: zero-copy, the GPU reads and writes host memory over PCIe.
- **F**: the state in VRAM that the CPU can address through resizable BAR (vulkan-lab only); the CPU writes it in place.

## The rule

Answer the questions in order.

**1. Does the GPU pass over the data more than once per exchange?** This covers several read passes, or thousands of dispatches.
- If yes, keep it in VRAM and copy it there. Reading host memory over PCIe costs a full bus pass per read.
  - `gpureads`: from the second read on, zero-copy was 1.10-8.44x slower than the copy. At 4-64 MB it was already 1.19-1.27x slower with one read. It won only at 1 MB read once (1.08x).
  - `dispatches`: from 4,000 dispatches per exchange, a full copy beat zero-copy by 1.19-1.28x.
  - The dispatch cost is that of CUDA kernels launched one by one, as cuda-lab does (no CUDA Graphs, which record launches the way Vulkan does; not measured). Vulkan records a dispatch into one command buffer at ~0.5-0.6 us, against ~3.1 us per CUDA launch. At 16,000 dispatches per exchange Vulkan's full copy takes 0.27x CUDA's frame, and E 0.18x ([findings_0412_2240](work/findings_0412_2240.md)).
- If no, zero-copy stays a candidate in step 2c only.

**2. Does the CPU know which ranges it wrote?**
- **a. It knows.** Use C gather:
  - exact ranges;
  - one gather kernel per exchange;
  - the range list built from a bitmap of written slots;
  - download only the prefix the CPU reads.

  In every workload where gather was measured it was the fastest strategy or within 10% of it: 37 of 37 with a blocking wait, 13 of 13 with a spinning wait.
  - The largest gap is 1.08x behind zero-copy. That was with 90% scattered 256-byte writes, where the gather run also downloaded the whole state and zero-copy downloads nothing.
  - On the `crossover` grid (8 exchanges, 64 KiB spans) gather beat zero-copy 1.12-6.76x and tied it at 50% writes with full readback.
  - **The API decides how much gather matters.** In CUDA each range is its own ~1.5 us call, so per-range copies cost up to 13.6x of gather's frame. In Vulkan one `vkCmdCopyBuffer` takes all ranges as regions at ~0.03-0.04 us each: per-range copies stay within 1.27x of gather, and within 10% from 4 KiB ranges up ([findings_0412_2130](work/findings_0412_2130.md)). D3D12's `CopyBufferRegion`, one range per call, is not measured.
- **b. It does not know, but can track.** Use `GetWriteWatch`, then 2a.
  - In the `tracking` grid it was faster than catching write faults in 16 of 16 workloads (1.05-1.35x).
  - Against a known list it cost 1.04-1.98x of the frame. Write faults cost 1.19-2.27x and stop scaling at 2-4 writer threads ([summary, section 5](summary.md#5-finding-what-changed-is-the-expensive-part)).
  - macOS has no equivalent.
- **c. It does not know and does not track.** Two choices:
  - one GPU pass per exchange and fewer than 4,000 dispatches: zero-copy;
  - otherwise a full copy both ways.

  Zero-copy here means CUDA's mapped pinned memory. Through Vulkan on the same driver it does not pay:
  - shader stores into CPU-cached host memory ran ~40x slower ([findings_0412_2105](work/findings_0412_2105.md), finding 3);
  - on the uncached type the GPU took 2.5-3.0x CUDA's time on the `blockfill` grid, even with nothing read back. There, copying won all 18 workloads in Vulkan, while zero-copy won 14 of 18 in CUDA ([findings_0412_2135](work/findings_0412_2135.md)).

  So on Vulkan, 2c is a copy.

  Within these two options the rule matched 24 of 24 workloads with a blocking wait and 18 of 18 with a spinning wait. The threshold of 4,000 dispatches comes from the same grid. This is the class where unified memory wins most: against the M1, the faster of the two gives 15 / 23 / 5 (M1 / tie / PC; [summary, section 1](summary.md#1-how-the-transfer-strategy-changes-frame-time)).

**3. Must the CPU see the result of the exchange it has just submitted?**
- If not, keep rounds in flight with N = 4. N = 2 is enough with a blocking wait, except for the tiny state below.
  - C gather then gains 1.5-2.0x over its synchronous frame with a blocking wait, and 1.45-2.4x with a spinning wait.
  - It ends 1.6-7.4x faster than the best zero-copy run with a blocking wait (1.5-7.0x with a spinning wait), because zero-copy in flight crosses PCIe twice.
  - N = 4 was within 10% of the best N in 13 of 13 workloads with a blocking wait and 12 of 13 with a spinning wait.
  - The miss is the tiny state, 1 MB exchanged 32 times per frame with a spinning wait, which wants N = 16 (1.29x).
  - Vulkan gains as much: C gather 1.44-2.23x over its synchronous frame. N = 4 was within 10% of the best N in 13 of 13 workloads in both wait modes. Vulkan's tiny state stops gaining at N = 2, at 1.23 ms against CUDA's 0.72 ms spinning ([findings_0412_2310](work/findings_0412_2310.md)).
- Tracked writes (2b) with rounds in flight are not measured.

**4. Does the CPU read back little or nothing of the state?** Then put the state in BAR VRAM and let the CPU write it in place (F).
- Measured in the frame, vulkan-lab preset `rebar`: 30 workloads, both wait modes, one CPU writer thread ([findings_0412_2120](work/findings_0412_2120.md)).
- **No readback:** F beat the best copy path (C spans or C gather) in 21 of 21 workloads, by 1.11-1.62x. The largest gains came with scattered 256-byte writes (1.22-1.62x). The CPU's writes through the BAR cost about what writes into RAM cost: the CPU time is at most 9% above C gather's.
- **A quarter or half of the state read back:** a tie by the 10% rule, F 0.94-1.09x of the best copy path.
- **The whole state read back, with writes over 20% of it or more:** gather wins by 1.10-1.22x. The CPU must not read BAR memory (below 0.1 GB/s). So F writes every span that falls in the readback prefix twice, into VRAM and into a host copy, and copies the prefix down after every exchange.
- **With rounds in flight (3), the readback no longer matters:** stage the CPU's writes in BAR VRAM instead of host memory and gather from there ([findings_0412_2310](work/findings_0412_2310.md)).
  - It was the fastest strategy in 26 of 26 workloads (`inflight` and `inflight-wide`, both wait modes, one writer thread), 1.06-1.23x faster than C gather in flight. That includes full readback with 20-50% of the state written.
  - The GPU's gather reads VRAM instead of PCIe (GPU time 1.15-2.75x lower). The CPU's writes into the BAR took a median 10% less time than writes into host memory.
- **Several CPU writer threads** (preset `rebar-threads`, [findings_0412_2325](work/findings_0412_2325.md)): the BAR takes writes at ~10 GB/s however many threads write, while writes into RAM scale to ~40 GB/s on 8 threads.
  - Without readback, the median of three runs ([findings_0512_0135](work/findings_0512_0135.md)). One thread: F won all 24 workloads, by 1.25-1.65x.
  - 256 B spans: F wins or ties up to 8 threads; gather's many small ranges keep the copy path slow. One loss in 48 rows: 8 threads, spinning wait (0.89).
  - 4 KiB spans with 2 or more threads: use C gather. At 2 threads F ties or loses (4 of 12 rows lose, down to 0.85). At 4-8 threads it loses 22 of 24 rows, where gather is up to 1.7x faster.
  - Synchronous with readback and 2 or more threads, F lost 17 of 24 rows and tied 7 (0.73-0.94). That is with its second write of the prefix spans into the host copy on the same threads; C gather is up to 1.37x faster. The BAR's ~10 GB/s sets F's floor ([findings_0512_0135](work/findings_0512_0135.md)).
  - With rounds in flight several threads hurt F less: with 4 KiB spans and 2-8 threads F tied or won 18 of 24 rows (both wait modes). The 6 losses came at half the state written with a quarter read back (C gather 1.15-1.32x faster).
- Limits:
  - CUDA cannot use this memory on Windows 10. D3D12's `GPU_UPLOAD` heaps are the D3D12 form; they are not measured.
  - Not checked by `make decide`, which reads cuda-lab results.

**5. How the CPU waits barely changes the PC's choice.** The copy paths move 1-7% between a blocking and a spinning wait. It matters on the M1 (below).

## Across APIs on the PC (vulkan-lab against cuda-lab)

Same machine and the same CPU code, so a row differs only in the GPU API. `make compare` prints the joins; all 11 shared presets were measured, and every shared workload ends in one checksum in both labs ([findings_0412_2240](work/findings_0412_2240.md)).

- **Where the choice changes:**
  - Zero-copy (2c) is CUDA's choice; on Vulkan a copy wins. Reason, on driver 621.47: Vulkan offers no host memory that is fast for both sides. Shader stores into CPU-cached host memory ran ~40x slower, and CPU reads of uncached memory are slow ([findings_0412_2105](work/findings_0412_2105.md)). A property of this driver's memory types, not of Vulkan as such.
  - Per-range copies are cheap in Vulkan (2a): one command with many regions. In CUDA the gather kernel closes the gap; one `cudaMemcpyAsync` per range does not.
  - Thousands of dispatches cost far less in Vulkan (1), against CUDA without graphs.
  - Vulkan adds F (4); with rounds in flight it beats C gather in every workload.
- **Each API with its own best strategy** (F and gather left out), Vulkan's frame against CUDA's:
  - 0.25x on `recomp` (8,000 dispatches);
  - 0.41-0.83x on `latency`;
  - 0.78-1.05x on `crossover`;
  - 0.71-1.17x on `blockfill`;
  - 1.06-1.17x on `rounds` and `ab`, where CUDA's zero-copy wins.
- **Rounds in flight** (`inflight`, `inflight-wide`): one checksum in all 70 workloads per wait mode, and C gather the fastest of the variants both labs have (70 of 70 blocking, 69 of 70 spinning; F, Vulkan only, beats it everywhere). Vulkan / CUDA for C gather: median 0.95-0.99, range 0.64-1.72.
  - The low end is N = 1 with a spinning wait, where Vulkan already gains and CUDA hardly does.
  - The high end is the tiny state (1 MB, 32 exchanges), where Vulkan stops at N = 2 ([findings_0412_2310](work/findings_0412_2310.md)).

## On unified memory (M1)

- **Keep one shared buffer**, unless the GPU reads CPU-written data about 4-8 times or more per frame. Then a private copy pays off ([summary, section 3](summary.md#3-read-data-in-place-or-copy-it-first)). That holds for data the CPU touched just before the GPU reads it, written or only read, up to ~8-16 MB: the GPU then pays for lines still held in the CPU's caches, by 1.1-1.5x after writes and up to ~2x after reads. Data the GPU produced, or the CPU touched only long ago, reads from a shared buffer as fast as from a private one. A heap or no-copy buffer gains nothing, and cache maintenance from the CPU (`DC CIVAC`) does not remove the cost ([findings_0712_1930](work/findings_0712_1930.md), [findings_0812_1315](work/findings_0812_1315.md)).
- **With rounds in flight the M1 has to stage its writes too.** Shared and private copies then run within 5% of each other in 81 of 90 rows. What unified memory still saves is the trip over PCIe.
- **The M1's thread wakes about 0.4-0.5 ms late after a blocking wait.** Spinning helps it far more than it helps the PC.

## How well the rule fits

`make decide`, PC, every preset joined on the workload, repeated runs merged by median:

| Scenario | Wait | Choice measured | Within 10% of fastest | Slower | Choice not measured |
|---|---|---:|---:|---:|---:|
| known writes, synchronous (2a) | block | 37 | 37 | 0 | 53 |
| known writes, synchronous (2a) | spin | 13 | 13 | 0 | 13 |
| known writes, rounds in flight (3) | block | 13 | 13 | 0 | 0 |
| known writes, rounds in flight (3) | spin | 13 | 12 | 1 | 0 |
| unknown writes, no tracking (2c) | block | 24 | 24 | 0 | 0 |
| unknown writes, no tracking (2c) | spin | 18 | 18 | 0 | 0 |

**Where the rule was never checked.** Gather came after most presets, so it was never run on:
- `rounds`, `ab`, `dispatches`, `recomp`, `gpureads`;
- the 4 MB `latency` row;
- the synchronous `crossover` rows with a spinning wait. Six of the 12 are covered through the `inflight` presets.

That is 53 workloads with a blocking wait and 13 with a spinning wait. In most of them the fastest strategy measured is zero-copy, so this is where the rule could be wrong.
- **Estimate.** On the `blockfill` grid, gather and zero-copy were both measured. With 256-byte writes over 35% of the state or more, zero-copy was 1.03-1.08x faster (a tie by the 10% rule), while gather was 1.10-1.41x faster up to 20%. The gather runs there also downloaded the whole state each exchange. `rounds` and `ab` have that shape: 256-byte writes over 20% of the state and full readback. A tie is the likely outcome there, but it is not measured.
- **Closing the hole takes one grid on both machines:** gather on the workloads above, plus gather downloading only the readback prefix on the `blockfill` grid. This is the step `decide` in the current status table ([work/](work/), newest report).

## What this map does not cover

- **Tracked writes with rounds in flight.** An emulator has to find its writes and would still like to keep rounds in flight. This is not measured.
- **D3D12:** the cost of one `CopyBufferRegion`, and `GPU_UPLOAD` heaps (question 4 in D3D12). Both need a D3D12 lab. Vulkan's answer to question 4 is above.
- **Data the GPU writes and the CPU reads only in part.** The benchmark downloads a readback prefix. It does not find which of the GPU's writes the CPU will read, and it does not fetch them on demand.
- **Other hardware:** newer GPUs, PCIe 5.0, larger Apple chips.
