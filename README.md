# hmab-lab

<p align="center"><img src="docs/cuda-metal.png" width="450"></p>

**For scattered small updates, keeping one state in sync between a CPU and a GPU costs per operation more than per byte.** On a PC with an RTX 3090, the most scattered workload in this benchmark fell from 287 ms to 26 ms per frame once two operations were removed. The first was one copy call per changed range; the second was the sort that builds the list of those ranges. The same two steps took an Apple M1 from 160 ms to 46 ms. Its unified memory needs 38 ms on that workload without copying at all.

Unified memory still wins where the PC copies the whole state every exchange and both wait for each exchange: across 43 matched comparisons the M1 was faster in 35, tied in seven and lost one (medians of three runs on each machine). Once the CPU knows what it wrote and keeps several exchanges in flight, the PC led in every case measured, including the rows where the M1 had led. A PC that copies only what changed, cheaply, wins wherever the CPU touches less than about the whole state per exchange (with a blocking wait; about half to two thirds of it with a spinning wait).

## The story in one workload

32 MB of state. Each exchange the CPU issues 256-byte writes totalling 90% of the state; writes can land on the same slot, so about 59% of the bytes change. That makes about 126,000 ranges per frame. Four exchanges per frame, and the whole state goes back to the CPU. Frame time:

| Step | What it removed | PC, RTX 3090 | M1, private copy |
|---|---|---:|---:|
| One copy call per changed range | - | 287 ms | 160 ms |
| One gather kernel per exchange copies every range | ~2 us per `cudaMemcpyAsync`; ~0.8 us of CPU encoding per Metal blit | 51 ms | 59 ms |
| Range list from a bitmap of written slots instead of a sort | the sort: 26.5 ms per frame on the PC, 13 ms on the M1 | **26 ms** | **46 ms** |

Each step showed only after the one before it. With one copy call per range, the bitmap alone moves the PC from 287 ms to 259 ms: the calls still dominate. What is left after both steps is the CPU's own writes and the waiting. Rounds in flight address the waiting (below).

The same workload by other routes:
- whole 64 KiB blocks: 29 ms on the PC, 50 ms on the M1;
- the M1's shared memory with no copy at all: 38 ms;
- the PC's GPU reading host memory directly (zero-copy): 24 ms. That is a tie with the last step here, because the GPU passes over the data once per exchange; zero-copy loses as soon as it passes more often ([paths already walked](#paths-already-walked)).

This is the most scattered row of the grid, so it shows the largest gains. With 4 KiB writes the same steps go 38 -> 23 -> 21 ms on the PC and 37 -> 31 -> 30 ms on the M1. [Gather](docs/work/findings_0412_1205.md), [bitmap](docs/work/findings_0412_1620.md), [M1 side](docs/work/findings_0412_1520.md)

Before these steps, two fixes went into the benchmark itself, not into the problem: compiling the PC's CPU phase with clang instead of MSVC (4.3x, [details](docs/work/findings_0312_2350.md)), and storing whole lines in the zero-copy kernel (10-20x, [details](docs/work/findings_0412_0810.md)).

## Unified memory against a discrete GPU

<p align="center"><img src="docs/figures/crossover.svg" width="900"></p>

Each panel shows the same 12 combinations of CPU writes and readback, with eight exchanges per frame. Every dot is the median of three runs on each machine.
- **Black dots:** the M1 against a PC that uploads and downloads all 32 MB each time. That PC loses or ties in every case.
- **Hollow dots:** a PC that uploads only the changed ranges and downloads the requested prefix. It wins nine, ties two and loses one with a blocking wait, and wins five, ties two and loses five with a spinning wait.

How the CPU waits matters on the M1: a sleeping thread wakes up ~0.4-0.5 ms later after every exchange. [Results by strategy](docs/summary.md#1-how-the-transfer-strategy-changes-frame-time)

**When the CPU stops waiting for every exchange.** With several rounds in flight, as in the emulator this project started from, the M1's fixed cost per exchange mostly disappears. With 1 MB exchanged 32 times per frame, the PC's lead shrinks from 6.5x to 1.7x. But overlapping rounds also take away unified memory's "no copy": the CPU cannot write state the GPU is still working on, so the M1 stages its writes too. On small writes the PC leads 1.9-4.3x. On the high-touch rows where the M1 led synchronously, the M1 does not gain, because its copies are now as large as the state, while the PC gains 1.4-1.6x. There the PC ends 1.3-1.6x ahead with a blocking wait and 1.1-1.6x ahead with a spinning wait. This holds while the CPU knows what it wrote; tracked writes are not measured in this mode yet. [Rounds in flight](docs/summary.md#rounds-in-flight-the-cpu-stops-waiting-for-every-exchange)

## Writing straight into VRAM (Resizable BAR, Vulkan)

With Resizable BAR the PC's CPU can address all of the GPU's VRAM and skip the copy: it writes the state, or a staging copy of its changes, straight into VRAM. In vulkan-lab this is variant F. It is the fastest strategy measured on the PC within these limits ([decision map, question 4](docs/decision-map.md)):

- **The CPU must not read that memory.** Its reads run below 0.1 GB/s, so anything read back goes through a host copy.
- **Without rounds in flight, F wins while little is read back.**
  - No readback: F beat the best copy path in 21 of 21 workloads, by 1.11-1.62x.
  - A quarter or half of the state read back: a tie.
  - The whole state read back, with 20% or more of it written: the gather copy wins by 1.10-1.22x.
- **With rounds in flight the readback stops mattering:** the CPU stages its writes in VRAM, and the GPU gathers them from there instead of over PCIe. That was the fastest strategy in 26 of 26 workloads, by 1.06-1.23x over the gather copy in flight, full readback included.
- **More writer threads do not speed it up.** The BAR takes CPU writes at ~10-11 GB/s however many threads write, while writes into RAM scale to ~40 GB/s on 8 threads. So:
  - with one writer thread, F won every workload without readback and every one with rounds in flight;
  - with 256-byte writes it wins or ties up to 8 threads;
  - with 4 KiB writes and 2 or more threads, the gather copy wins, by up to 1.7x at 4-8 threads.
- **Reach on Windows 10:** Vulkan, and D3D12 through NVIDIA's NVAPI (D3D12's own GPU upload heaps need Windows 11 and were not measured). Not CUDA (below).
- **Measurement:** one machine, one driver (621.47), single runs per configuration.

[Without rounds in flight](docs/work/findings_0412_2120.md), [in flight](docs/work/findings_0412_2310.md), [writer threads](docs/work/findings_0412_2325.md) ([three runs](docs/work/findings_0512_0135.md)), [first diagnostic](docs/summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)

## Paths already walked

Each of these was measured on both machines where it applies; the link has the numbers. They are here so they need not be explored again.

- **Copying the whole state both ways.** It loses to the M1 in 35 of 43 comparisons and ties in seven. This is where PCIe bandwidth shows most: a 64 MB round trip costs ~2.6 ms per exchange. [Summary](docs/summary.md#1-how-the-transfer-strategy-changes-frame-time)
- **Letting the GPU read host memory over PCIe (zero-copy).** It ties only when the GPU passes over the data once per exchange. At 4 MB and up it loses to a copy into VRAM from the first extra read (chart below). With rounds in flight it crosses PCIe twice and is the slowest PC variant. [Summary](docs/summary.md#3-read-data-in-place-or-copy-it-first)

  <p align="center"><img src="docs/figures/gpureads.svg" width="900"></p>

- **Copying whole 64 KiB blocks instead of exact ranges.** It wins only while each range is its own copy call. With one gather kernel and a bitmap-built list, exact ranges win at every fill on the PC (1.11-1.76x) and win or tie on the M1. [Summary](docs/summary.md#4-copy-coarsely)
- **Catching write faults to find what changed.** It costs microseconds per page and stops scaling at 2-4 writer threads on both machines. Windows' `GetWriteWatch` takes no faults, scales, and was the cheapest tracker in every case (chart below). [Summary](docs/summary.md#5-finding-what-changed-is-the-expensive-part)

  <p align="center"><img src="docs/figures/tracking.svg" width="900"></p>

- **Resizable BAR through CUDA.** On Windows 10 CUDA cannot use CPU-visible VRAM. Driver 610.88 did not export it to CUDA. Driver 621.47 exports it, but places the allocation in system RAM, so CUDA gets zero-copy, not VRAM. Vulkan and D3D12 (through NVIDIA's NVAPI) do reach it ([section above](#writing-straight-into-vram-resizable-bar-vulkan)). [Driver 621.47](docs/work/findings_0412_1600.md)
- **Sharing CPU-visible VRAM from D3D12 into CUDA** (NVAPI heaps, or GPU upload heaps on Windows 11). D3D12 does not share CPU-accessible heaps at all, so there is no route. [Details](docs/work/findings_0412_1335.md)

## Still open

- The cost of one D3D12 `CopyBufferRegion`. It decides whether the copy-granularity answer holds for a D3D12 emulator: a Vulkan copy range costs ~0.06 us, a CUDA copy call ~2 us.
- Rounds in flight with writes that have to be tracked rather than known, as in an emulator.
- A preset modelled on the emulator's own numbers: 64 KiB blocks with 4 KiB sub-bits, ~6,000 checks and ~400 copies per frame, blocks coming back only when the CPU touches them.

**More:**
- [results in plain words](docs/summary.md);
- [which strategy to pick, as one rule](docs/decision-map.md) (`make decide` checks it against every PC result);
- the same workloads in Vulkan and CUDA on the PC ([decision map, "Across APIs"](docs/decision-map.md#across-apis-on-the-pc-vulkan-lab-against-cuda-lab); `make compare` joins them);
- the numbers behind every chart ([figures/data.md](docs/figures/data.md));
- the benchmark contract ([hmab-protocol.md](docs/hmab-protocol.md));
- predictions made before the PC was measured ([findings.md](docs/findings.md));
- the run-by-run reports ([docs/work/](docs/work/));
- side notes: [DOD_IDEA.md](docs/DOD_IDEA.md), [TWEAK_REFERENCE.md](docs/TWEAK_REFERENCE.md).

## Where this comes from

A developer recompiling console games for PC reported memory synchronization as a bottleneck. A console can share one memory pool between the CPU and GPU. On a discrete GPU, the emulator has to decide where the state lives and how to keep it coherent. The benchmark isolates those decisions in a synthetic workload. The developer later asked three questions about GPU reads, copy granularity and write tracking. [Results, sections 3-5](docs/summary.md) and [background conversation (Polish)](docs/wydajnosc-rekompilacji-gier.md).

## Run it

Two labs implement one workload contract ([common/hmab_spec.h](common/hmab_spec.h)) and end every run in a bit-identical state - across all variants on one machine and across both machines:

| Lab | Machine | Build |
|---|---|---|
| [metal-lab/](metal-lab/) | Apple Silicon, Metal | macOS, Xcode with the Metal toolchain, Python 3 |
| [cuda-lab/](cuda-lab/) | NVIDIA GPU, CUDA | Windows (CUDA, Visual Studio Build Tools, CMake, clang-cl) or Linux, Python 3 |
| [vulkan-lab/](vulkan-lab/) | any Vulkan 1.1 GPU, Vulkan compute | Windows (LunarG Vulkan SDK, Visual Studio Build Tools, CMake, clang-cl), Linux or macOS (MoltenVK, not run yet), Python 3 |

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
- Quoted third-party text stays with its authors and is not covered by either license: DirectDough's posts in `docs/` and the exported ChatGPT conversation in `docs/wydajnosc-rekompilacji-gier.md`.
