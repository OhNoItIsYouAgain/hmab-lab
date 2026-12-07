# hmab-lab

<p align="center"><img src="docs/cuda-metal.png" width="450"></p>

An emulator that runs a unified-memory console's code on a PC has to keep one state in sync between system RAM and VRAM every frame. This benchmark isolates that job in a synthetic workload and times every way of doing it. Three labs run the same workload: Metal on an Apple M1, CUDA and Vulkan on an RTX 3090. Every run ends in a bit-identical state across all three.

## What the results say

**No single strategy wins everywhere, but the choice comes down to a few questions** ([decision map](docs/decision-map.md)):

| Question | Answer on the PC |
|---|---|
| Does the GPU pass over the data more than once per exchange? | Then copy it into VRAM. Reading host memory over PCIe (zero-copy) was 1.10-8.44x slower from the second read on. |
| Does the CPU know which ranges it wrote, or can it track them cheaply (`GetWriteWatch`)? | Then copy exactly those ranges, all in one GPU command per exchange (**gather**). If not, copy everything, or use zero-copy in CUDA when the GPU reads the data once. |
| Must the CPU see the result of the exchange it has just submitted? | If not, keep 2-4 exchanges in flight: 1.44-2.4x faster than waiting for each one, in CUDA and Vulkan. |
| Can the CPU write VRAM directly (Resizable BAR, Vulkan or D3D12)? | Then write the changes there (**F**), unless the CPU reads much of the state back synchronously, or 2+ threads write 4 KiB ranges. |

**Most of these answers are fixed by how the emulator is built, not by the game.** The API, whether writes are tracked, whether exchanges overlap and how many threads write are design choices made once. A game or a scene then changes how much state is written and read back, and how often the CPU must wait for the GPU. Those change frame times, but rarely the choice:
- **Safe default: gather with exchanges in flight.** In every cuda-lab workload where gather was measured it was the fastest strategy or within 10% of it: 50 of 50 waiting for each exchange, 25 of 26 with exchanges in flight. It never lost to zero-copy by more than 1.08x.
- **Faster where Resizable BAR is available: F.** With exchanges in flight and one writer thread it beat gather in all 26 workloads, by 1.06-1.23x. Waiting for each exchange with nothing read back, by up to 1.65x.
- **The scene matters for F only in two places:**
  - waiting for each exchange with the whole state read back, where gather wins by up to 1.22x;
  - several writer threads with 4 KiB ranges, where gather wins by up to 1.7x.

  An emulator could pick between the two at run time, but switching means moving where the state lives.

The workload is synthetic, with one machine of each kind. Tracked writes with exchanges in flight, the emulator's own case, are not measured yet ([still open](#still-open)).

## Cost per operation, not per byte

**For scattered small updates the cost is set by the number of operations, not the bytes moved.** How large that cost is depends on the API:
- one `cudaMemcpyAsync` costs ~1.5-2.5 us to issue;
- one Metal blit ~0.8 us of CPU encoding;
- one region of a Vulkan `vkCmdCopyBuffer` ~0.03-0.04 us;
- one D3D12 `CopyBufferRegion` ~0.19 us of CPU recording, one range per call (measured outside the frame: [findings_0712_1515](docs/work/findings_0712_1515.md)).

On the most scattered workload in this benchmark, CUDA and Metal fell several-fold once two operations were removed.

32 MB of state. Each exchange the CPU issues 256-byte writes totalling 90% of the state; writes can land on the same slot, so about 59% of the bytes change. That makes about 126,000 ranges per frame. Four exchanges per frame, and the whole state goes back to the CPU. Frame time:

| Step | What it removed | PC, RTX 3090, CUDA | M1, private copy |
|---|---|---:|---:|
| One copy call per changed range | - | 287 ms | 160 ms |
| One gather kernel per exchange copies every range | ~2 us per `cudaMemcpyAsync`; ~0.8 us of CPU encoding per Metal blit | 51 ms | 59 ms |
| Range list from a bitmap of written slots instead of a sort | the sort: 26.5 ms per frame on the PC, 13 ms on the M1 | **26 ms** | **46 ms** |

- **Each step showed only after the one before it.** With one copy call per range, the bitmap alone moves the PC from 287 ms to 259 ms: the calls still dominate. What is left after both steps is the CPU's own writes and the waiting.
- **In Vulkan the first step barely matters**, because one copy command takes every range as a region. Per-range copies stay within 1.27x of gather, and within 10% from 4 KiB ranges up ([findings_0412_2130](docs/work/findings_0412_2130.md)). The sort is CPU work and costs the same in every API.
- **With 4 KiB writes** the same steps go 38 -> 23 -> 21 ms in CUDA and 37 -> 31 -> 30 ms on the M1.
- **The same workload by other routes:**
  - whole 64 KiB blocks: 29 ms in CUDA, 50 ms on the M1;
  - the M1's shared memory with no copy at all: 38 ms;
  - CUDA's GPU reading host memory directly (zero-copy): 24 ms. That ties the last step, because the GPU passes over the data once per exchange ([paths already walked](#paths-already-walked)).

[Gather](docs/work/findings_0412_1205.md), [bitmap](docs/work/findings_0412_1620.md), [M1 side](docs/work/findings_0412_1520.md)

Before these steps, two fixes went into the benchmark itself, not into the problem: compiling the PC's CPU phase with clang instead of MSVC (4.3x, [details](docs/work/findings_0312_2350.md)), and storing whole lines in the zero-copy kernel (10-20x, [details](docs/work/findings_0412_0810.md)).

## Unified memory against a discrete GPU

<p align="center"><img src="docs/figures/crossover.svg" width="900"></p>

Each panel shows the same 12 combinations of CPU writes and readback, with eight exchanges per frame. Every dot is the median of three runs on each machine; the PC side is cuda-lab.
- **Black dots:** the M1 against a PC that uploads and downloads all 32 MB each time. That PC loses or ties in every case: across 43 matched comparisons the M1 was faster in 35, tied in seven and lost one.
- **Hollow dots:** a PC that uploads only the changed ranges and downloads the requested prefix. It wins nine, ties two and loses one with a blocking wait, and wins five, ties two and loses five with a spinning wait.

The boundary: a PC that copies only what changed, cheaply, wins wherever the CPU touches less than about the whole state per exchange with a blocking wait, or about half to two thirds of it with a spinning wait. How the CPU waits matters on the M1: a sleeping thread wakes up ~0.4-0.5 ms later after every exchange. [Results by strategy](docs/summary.md#1-how-the-transfer-strategy-changes-frame-time)

**When the CPU stops waiting for every exchange.** With several rounds in flight, as in the emulator this project started from, the M1's fixed cost per exchange mostly disappears.
- With 1 MB exchanged 32 times per frame, the PC's lead shrinks from 6.5x to 1.7x.
- Overlapping rounds also take away unified memory's "no copy": the CPU cannot write state the GPU is still working on, so the M1 stages its writes too.
- On small writes the PC leads 1.9-4.3x.
- On the high-touch rows where the M1 led synchronously, the M1 does not gain, because its copies are now as large as the state, while the PC gains 1.4-1.6x. There the PC ends 1.3-1.6x ahead with a blocking wait and 1.1-1.6x ahead with a spinning wait.

This holds while the CPU knows what it wrote. Vulkan's gather in flight costs about what CUDA's does (median 0.95-0.99 of CUDA's frame), so the comparison holds for both APIs. [Rounds in flight](docs/summary.md#rounds-in-flight-the-cpu-stops-waiting-for-every-exchange)

## Writing straight into VRAM (Resizable BAR, Vulkan)

With Resizable BAR the PC's CPU can address all of the GPU's VRAM and skip the copy: it writes the state, or a staging copy of its changes, straight into VRAM. In vulkan-lab this is variant F. It is the fastest strategy measured on the PC within these limits ([decision map, question 4](docs/decision-map.md)):

- **The CPU must not read that memory.** Its reads run below 0.1 GB/s, so anything read back goes through a host copy.
- **Without rounds in flight, F wins while little is read back.** One writer thread:
  - No readback: F beat the best copy path in 21 of 21 workloads, by 1.11-1.62x.
  - A quarter or half of the state read back: a tie.
  - The whole state read back, with 20% or more of it written: the gather copy wins by 1.10-1.22x.
- **With rounds in flight the readback stops mattering:** the CPU stages its writes in VRAM, and the GPU gathers them from there instead of over PCIe. With one writer thread that was the fastest strategy in 26 of 26 workloads, by 1.06-1.23x over the gather copy in flight, full readback included.
- **More writer threads do not speed it up.** The BAR takes CPU writes at ~10-11 GB/s however many threads write, while writes into RAM scale to ~40 GB/s on 8 threads. So:
  - with 256-byte writes F wins or ties up to 8 threads;
  - with 4 KiB writes and 2 or more threads, the gather copy wins, by up to 1.7x at 4-8 threads;
  - with rounds in flight F holds up better: with 4 KiB writes and 2-8 threads it won or tied 18 of 24 workloads.
- **Reach on Windows 10:** Vulkan, and D3D12 through NVIDIA's NVAPI (D3D12's own GPU upload heaps need Windows 11 and were not measured). Not CUDA (below).
- **Measurement:** one machine, one driver (621.47). Single runs per configuration, except the writer-thread grid without readback, which is the median of three runs.

[Without rounds in flight](docs/work/findings_0412_2120.md), [in flight](docs/work/findings_0412_2310.md), [writer threads](docs/work/findings_0412_2325.md) ([three runs](docs/work/findings_0512_0135.md)), [first diagnostic](docs/summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)

## Paths already walked

Each of these was measured on both machines where it applies; the link has the numbers. They are here so they need not be explored again.

- **Copying the whole state both ways.** It loses to the M1 in 35 of 43 comparisons and ties in seven. This is where PCIe bandwidth shows most: a 64 MB round trip costs ~2.6 ms per exchange. [Summary](docs/summary.md#1-how-the-transfer-strategy-changes-frame-time)
- **Letting the GPU read host memory over PCIe (zero-copy).**
  - In CUDA it ties only when the GPU passes over the data once per exchange. At 4 MB and up it loses to a copy into VRAM from the first extra read (chart below).
  - With rounds in flight it crosses PCIe twice and is the slowest PC variant.
  - In Vulkan on this driver it does not pay at all: a copy won all 18 `blockfill` workloads, where CUDA's zero-copy won 14.

  [Summary](docs/summary.md#3-read-data-in-place-or-copy-it-first)

  <p align="center"><img src="docs/figures/gpureads.svg" width="900"></p>

- **Copying whole 64 KiB blocks instead of exact ranges.** It wins only while each range is its own copy call. With one gather kernel and a bitmap-built list, exact ranges win at every fill on the PC (1.11-1.76x) and win or tie on the M1. [Summary](docs/summary.md#4-copy-coarsely)
- **Catching write faults to find what changed.** It costs microseconds per page and stops scaling at 2-4 writer threads on both machines. Windows' `GetWriteWatch` takes no faults, scales, and was the cheapest tracker in every case (chart below). [Summary](docs/summary.md#5-finding-what-changed-is-the-expensive-part)

  <p align="center"><img src="docs/figures/tracking.svg" width="900"></p>

- **Resizable BAR through CUDA.** On Windows 10 CUDA cannot use CPU-visible VRAM.
  - Driver 610.88 did not export it to CUDA.
  - Driver 621.47 exports it, but places the allocation in system RAM, so CUDA gets zero-copy, not VRAM.

  Vulkan and D3D12 (through NVIDIA's NVAPI) do reach it ([section above](#writing-straight-into-vram-resizable-bar-vulkan)). [Driver 621.47](docs/work/findings_0412_1600.md)
- **Sharing CPU-visible VRAM from D3D12 into CUDA** (NVAPI heaps, or GPU upload heaps on Windows 11). D3D12 does not share CPU-accessible heaps at all, so there is no route. [Details](docs/work/findings_0412_1335.md)

## Still open

- **Rounds in flight with writes that have to be tracked rather than known**, as in an emulator.
- **A preset modelled on the emulator's own numbers:**
  - 64 KiB blocks with 4 KiB sub-bits;
  - ~6,000 checks and ~400 copies per frame;
  - blocks coming back only when the CPU touches them.
- **The D3D12 copy-granularity answer, inside the workload.** One `CopyBufferRegion` costs ~0.19 us to record, between Vulkan's ~0.03 us per region and CUDA's ~1.5-2.5 us per call. In an isolated test, one call per 256-byte range lost to whole 64 KiB blocks somewhere between ~6,000 and ~11,000 ranges, and a gather dispatch beat both ([findings_0712_1515](docs/work/findings_0712_1515.md)). Inside the workload ([findings_0712_1900](docs/work/findings_0712_1900.md)): C spans run 1.7-2.2x vulkan-lab's frame wherever ranges are many, gather, whole pages and F tie Vulkan, and thousands of small dispatches run faster than on Vulkan. `CopyBufferRegions` (Agility SDK 1.620+) is native on driver 621.47 but saves only 6-8 % per range. Open: whether the dispatch gap is the API or the driver's handling of a repeated pipeline bind.
- **Gather on the workloads it was never run on**, mostly where zero-copy is the fastest measured strategy ([decision map, "How well the rule fits"](docs/decision-map.md#how-well-the-rule-fits)).
- **Real workloads.** Every pattern here is synthetic. A plan to measure games and an emulator, and to replay what is measured as a trace, is in [PLAN_gamemetrics.md](docs/work/PLAN_gamemetrics.md).
- **Two Vulkan details:**
  - why a tiny state (1 MB, 32 exchanges per frame) stops gaining at two rounds in flight;
  - why the CPU's writes for gather scale poorly with threads when rounds are in flight.

  The newest report in [docs/work/](docs/work/) has the current plan.

**More:**
- [results in plain words](docs/summary.md);
- [which strategy to pick, as one rule](docs/decision-map.md) (`make decide` checks it against every cuda-lab result);
- the same workloads in Vulkan and CUDA on the PC ([decision map, "Across APIs"](docs/decision-map.md#across-apis-on-the-pc-vulkan-lab-against-cuda-lab); `make compare` joins them);
- the numbers behind every chart ([figures/data.md](docs/figures/data.md));
- the benchmark contract ([hmab-protocol.md](docs/hmab-protocol.md));
- predictions made before the PC was measured ([findings.md](docs/findings.md));
- the run-by-run reports ([docs/work/](docs/work/));
- side notes: [DOD_IDEA.md](docs/DOD_IDEA.md), [TWEAK_REFERENCE.md](docs/TWEAK_REFERENCE.md).

## Where this comes from

A developer recompiling Xbox games for PC reported memory synchronization as the bottleneck, not GPU power. The Xbox shares one memory pool between the CPU and GPU. On a discrete GPU, the emulator has to decide where the state lives and how to keep it coherent. The benchmark isolates those decisions in a synthetic workload.

The developer later asked three questions about GPU reads, copy granularity and write tracking, plus Resizable BAR. [Results, sections 3-5](docs/summary.md) answer them; his posts are in [docs/reddit-thread.md](docs/reddit-thread.md).

## Run it

Three labs implement one workload contract ([common/hmab_spec.h](common/hmab_spec.h)). Every run ends in a bit-identical state, across all variants and across all three labs:

| Lab | Machine | Build |
|---|---|---|
| [metal-lab/](metal-lab/) | Apple Silicon, Metal | macOS, Xcode with the Metal toolchain, Python 3 |
| [cuda-lab/](cuda-lab/) | NVIDIA GPU, CUDA | Windows (CUDA, Visual Studio Build Tools, CMake, clang-cl) or Linux, Python 3 |
| [vulkan-lab/](vulkan-lab/) | any Vulkan 1.1 GPU, Vulkan compute | Windows (LunarG Vulkan SDK, Visual Studio Build Tools, CMake, clang-cl), Linux or macOS (MoltenVK, not run yet), Python 3 |
| [d3d12-lab/](d3d12-lab/) | any D3D12 GPU with shader model 6.0, D3D12 compute; variant F needs NVIDIA (NVAPI) | Windows (Visual Studio Build Tools with the Windows SDK, CMake, clang-cl), Python 3 |

d3d12-lab (added 2026-12-07) is vulkan-lab ported to D3D12: `make check` passes, its states equal vulkan-lab's, and every preset has been run against vulkan-lab and cuda-lab ([findings_0712_1900](docs/work/findings_0712_1900.md)).

```sh
make check                            # every variant ends in the same state
make sweep PRESET=crossover           # one measurement grid -> <lab>/results/*.csv + .json
make sweep PRESET=crossover WAIT=spin # the same with a spinning CPU wait
make usecase USECASE=scattered        # one shared buffer on the M1; one copy per dirty range on the 3090
make figures                          # redraw docs/figures from the newest results
make profile ARGS="..."               # one run under Instruments / Nsight -> <lab>/profiles/ (git-ignored)
make help                             # all program flags
```

Targets go to `metal-lab` by default; `LAB=cuda-lab` or `LAB=vulkan-lab` selects another lab (on Windows also `<lab>/build.ps1 -Action <target>`). Presets and flags: [docs/hmab-protocol.md](docs/hmab-protocol.md).

## License

- Code (`common/`, `metal-lab/`, `cuda-lab/`, `vulkan-lab/`, `tools/`, scripts and Makefiles): [MIT](LICENSE).
- Documentation and measurement data (`docs/`, `*/results/`, the README files): [CC BY 4.0](LICENSE-CC-BY-4.0). Reuse with attribution, e.g. "data from hmab-lab (link), CC BY 4.0".
- Quoted third-party text stays with its authors and is not covered by either license: DirectDough's posts in [docs/reddit-thread.md](docs/reddit-thread.md) and quoted in `docs/work/`.
