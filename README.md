# hmab-lab

<p align="center"><img src="docs/cuda-metal.png" width="450"></p>

**The same 32 MB workload took 16.7 ms per frame on an Apple M1 using shared memory. On a PC with an RTX 3090 it took 26.9 ms with a full copy in each direction per exchange, or 3.9 ms when the PC uploaded only the changed ranges.** In this test the CPU issued writes totalling 5% of the state per exchange, read nothing back and used a blocking wait. Both PC variants kept the entire state in VRAM.

Across 43 matched comparisons from five presets, the PC with a full copy both ways was slower than the M1 in 37, tied in five and faster in one (1,000 GPU dispatches per exchange). Copying only the changed ranges put the PC ahead while the CPU wrote and read back less than about the whole state per exchange with a blocking wait, and less than about 55-70% of it with a spinning wait.

If the application cannot identify the changes, the GPU can also work directly in host memory over PCIe. In the `rounds` test, with scattered writes and full CPU readback, this brought the PC within 6% of the M1 at all six exchange counts under both wait modes. In `crossover` it tied the M1 in eight of 12 workloads and lost four with a blocking wait, and lost all 12 with a spinning wait. [Results by strategy](docs/summary.md#1-how-the-transfer-strategy-changes-frame-time)

## 1. What does a full copy cost?

<p align="center"><img src="docs/figures/crossover.svg" width="900"></p>

Each panel shows the same 12 combinations of CPU writes and readback, with eight exchanges per frame. The black dots compare the M1 with a PC that uploads and downloads all 32 MB each time. The hollow dots compare it with a PC that uploads changed ranges and downloads the requested prefix. With a blocking wait, that second strategy gives the PC eight wins, three ties and one loss. With a spinning wait it gives four of each.

## 2. When is a copy worth its cost?

<p align="center"><img src="docs/figures/gpureads.svg" width="900"></p>

In `gpureads` the CPU writes once per frame with no readback. At 4 MB and above, copying changes to VRAM already beats PC zero-copy at one GPU read. More reads reuse that copy. On the M1 a private copy starts paying off at roughly 4-8 reads. Transfer size matters too: in `blockfill`, a single copy of a 64 KiB block can beat thousands of bytes spread across many small CUDA or Metal copy calls. Moved by one gather kernel per round, or as regions of one Vulkan copy, a range costs under 0.1 us, and exact ranges win or tie up to large fills. With Resizable BAR the PC's CPU can also skip the copy and write straight into VRAM: in the same grid that beat every copy path in 31 of 36 cases, but VRAM writes do not get faster with more threads and CPU reads from VRAM are unusable ([details](docs/summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)). [GPU reads and copy granularity](docs/summary.md#3-read-data-in-place-or-copy-it-first)

## 3. How much does write tracking cost?

<p align="center"><img src="docs/figures/tracking.svg" width="900"></p>

In the tracking test, catching write faults costs microseconds per page. Frame time falls until 2-4 writer threads and rises again at eight on both machines. On Windows, the fastest tested tracking method was `GetWriteWatch`, from 9.1 ms per frame with one writer to 2.3 ms with eight.

**More:** [results in plain words](docs/summary.md) - the numbers behind every chart ([figures/data.md](docs/figures/data.md)) - the benchmark contract ([hmab-protocol.md](docs/hmab-protocol.md)) - predictions made before the PC was measured ([findings.md](docs/findings.md)) - the run-by-run reports ([docs/work/](docs/work/)).

## Where this comes from

A developer recompiling console games for PC reported memory synchronization as a bottleneck. A console can share one memory pool between the CPU and GPU. On a discrete GPU, the emulator has to decide where the state lives and how to keep it coherent. The benchmark isolates those decisions in a synthetic workload. The developer later asked three questions about GPU reads, copy granularity and write tracking. [Results, sections 3-5](docs/summary.md) and [background conversation (Polish)](docs/wydajnosc-rekompilacji-gier.md).

## Run it

Two labs implement one workload contract ([common/hmab_spec.h](common/hmab_spec.h)) and end every run in a bit-identical state - across all variants on one machine and across both machines:

| Lab | Machine | Build |
|---|---|---|
| [metal-lab/](metal-lab/) | Apple Silicon, Metal | macOS, Xcode with the Metal toolchain, Python 3 |
| [cuda-lab/](cuda-lab/) | NVIDIA GPU, CUDA | Windows (CUDA, Visual Studio Build Tools, CMake, clang-cl) or Linux, Python 3 |

```sh
make check                            # every variant ends in the same state
make sweep PRESET=crossover           # one measurement grid -> <lab>/results/*.csv + .json
make sweep PRESET=crossover WAIT=spin # the same with a spinning CPU wait
make figures                          # redraw docs/figures from the newest results
make help                             # all program flags
```

Targets go to `metal-lab` by default; `LAB=cuda-lab` selects the other lab (on Windows also `cuda-lab/build.ps1 -Action <target>`). Presets and flags: [docs/hmab-protocol.md](docs/hmab-protocol.md).

## License

- Code (`common/`, `metal-lab/`, `cuda-lab/`, `tools/`, scripts and Makefiles): [MIT](LICENSE).
- Documentation and measurement data (`docs/`, `*/results/`, the README files): [CC BY 4.0](LICENSE-CC-BY-4.0). Reuse with attribution, e.g. "data from hmab-lab (link), CC BY 4.0".
- Quoted third-party text stays with its authors and is not covered by either license: DirectDough's posts in `docs/` and the exported ChatGPT conversation in `docs/wydajnosc-rekompilacji-gier.md`.
