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

## The rule

Answer the questions in order.

**1. Does the GPU pass over the data more than once per exchange?** This covers several read passes, or thousands of dispatches.
- If yes, keep it in VRAM and copy it there. Reading host memory over PCIe costs a full bus pass per read.
  - `gpureads`: from the second read on, zero-copy was 1.10-8.44x slower than the copy. At 4-64 MB it was already 1.19-1.27x slower with one read. It won only at 1 MB read once (1.08x).
  - `dispatches`: from 4,000 dispatches per exchange, a full copy beat zero-copy by 1.19-1.28x.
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
- **b. It does not know, but can track.** Use `GetWriteWatch`, then 2a.
  - In the `tracking` grid it was faster than catching write faults in 16 of 16 workloads (1.05-1.35x).
  - Against a known list it cost 1.04-1.98x of the frame. Write faults cost 1.19-2.27x and stop scaling at 2-4 writer threads ([summary, section 5](summary.md#5-finding-what-changed-is-the-expensive-part)).
  - macOS has no equivalent.
- **c. It does not know and does not track.** Two choices:
  - one GPU pass per exchange and fewer than 4,000 dispatches: zero-copy;
  - otherwise a full copy both ways.

  Within these two options the rule matched 24 of 24 workloads with a blocking wait and 18 of 18 with a spinning wait. The threshold of 4,000 dispatches comes from the same grid. This is the class where unified memory wins most: against the M1, the faster of the two gives 15 / 23 / 5 (M1 / tie / PC; [summary, section 1](summary.md#1-how-the-transfer-strategy-changes-frame-time)).

**3. Must the CPU see the result of the exchange it has just submitted?**
- If not, keep rounds in flight with N = 4. N = 2 is enough with a blocking wait, except for the tiny state below.
  - C gather then gains 1.5-2.0x over its synchronous frame with a blocking wait, and 1.45-2.4x with a spinning wait.
  - It ends 1.6-7.4x faster than the best zero-copy run with a blocking wait (1.5-7.0x with a spinning wait), because zero-copy in flight crosses PCIe twice.
  - N = 4 was within 10% of the best N in 13 of 13 workloads with a blocking wait and 12 of 13 with a spinning wait.
  - The miss is the tiny state, 1 MB exchanged 32 times per frame with a spinning wait, which wants N = 16 (1.29x).
- Tracked writes (2b) with rounds in flight are not measured.

**4. Data the CPU writes and never reads back:** the CPU can write it straight into VRAM through resizable BAR.
- In the Vulkan diagnostic this beat every copy path in 30 of 36 `blockfill` cases.
- It loses with four threads writing 4 KiB spans over a third of the state or more.
- It is not measured inside the frame benchmark, and CUDA cannot use it on Windows 10 ([summary](summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)).

**5. How the CPU waits barely changes the PC's choice.** The copy paths move 1-7% between a blocking and a spinning wait. It matters on the M1 (below).

## On unified memory (M1)

- **Keep one shared buffer**, unless the GPU reads CPU-written data about 4-8 times or more per frame. Then a private copy pays off ([summary, section 3](summary.md#3-read-data-in-place-or-copy-it-first)).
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
- **Writing straight into VRAM inside a frame,** and the cost of one D3D12 `CopyBufferRegion`. Both need a Vulkan or D3D12 lab.
- **Data the GPU writes and the CPU reads only in part.** The benchmark downloads a readback prefix. It does not find which of the GPU's writes the CPU will read, and it does not fetch them on demand.
- **Other hardware:** newer GPUs, PCIe 5.0, larger Apple chips.
