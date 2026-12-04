# hmab-lab

<p align="center"><img src="docs/cuda-metal.png" width="450"></p>

**When the CPU keeps rewriting a state that the GPU works on, an Apple M1 keeps up with or beats an RTX 3090 whenever the PC holds a full copy of that state in VRAM - 42 of 43 comparisons, by up to 2.1x - although the 3090 runs the same work on the GPU alone 11x faster.** The M1's edge is that it never has to know what changed. A PC that knows, and copies only that, wins while the CPU touches less than about the whole state per exchange. A PC that lets the GPU work in system memory instead avoids both the copy and the bookkeeping, but pays a trip over PCIe on every GPU pass: level with the M1 where the GPU passes over the data once per exchange, behind it where it passes more often. Where the PC wins regardless, the cause is not memory: thousands of GPU dispatches per exchange, a tiny state exchanged many times, or scattered CPU writes, which the PC's CPU does faster ([details](docs/summary.md#where-the-pc-wins-for-other-reasons)).

Three things carry this result.

## 1. Mirroring memory costs the PC more than its GPU saves

<p align="center"><img src="docs/figures/crossover.svg" width="900"></p>

Every dot is one workload: the CPU rewrites and reads back part of a shared 32 MB state, then the GPU steps a particle simulation over all of it, eight times per frame. Black dots are the PC mirroring the whole state - all of them sit on the M1's side, one only just (1.08x, a tie by our 10% rule). Hollow dots are the PC copying only what changed - they cross over to the PC's side as soon as the CPU touches less of the state. How the CPU waits for the GPU moves the line: a sleeping thread wakes up slower on the M1, a spinning one does not.

## 2. Moving data: copy it, and copy it coarsely

<p align="center"><img src="docs/figures/gpureads.svg" width="900"></p>

Data the CPU rewrites every frame should be copied to VRAM, not read across PCIe: reading in place costs a full bus pass per read and loses from the first read at 4 MB and up. Even on the M1's unified memory a private copy wins after 4-8 reads - unified memory removes the copy, not the cost of reading memory the CPU just wrote. Zero-copy pays only where the GPU passes over the data once and the CPU reads it all back: there it is level with the M1 - provided the GPU writes host memory in contiguous runs, which is easy to get wrong ([details](docs/summary.md#when-zero-copy-does-pay---and-how-easily-it-breaks)). And when only parts of a block changed, copying the whole 64 KiB block usually beats copying the exact ranges: copy commands cost far more than bytes ([details](docs/summary.md#4-copy-coarsely)).

## 3. Finding what changed is the expensive part

<p align="center"><img src="docs/figures/tracking.svg" width="900"></p>

Catching the CPU's write faults costs microseconds per page and stops scaling at 2-4 writer threads on both machines. Windows' `GetWriteWatch` takes no faults, keeps scaling and is the cheapest in every case. GPU compute was never the limit. PCIe bandwidth matters through volume - a full mirror moves the state twice per exchange - but small copies, write faults and waits cost more than the bytes they move.

**More:** [results in plain words](docs/summary.md) - the numbers behind every chart ([figures/data.md](docs/figures/data.md)) - the benchmark contract ([hmab-protocol.md](docs/hmab-protocol.md)) - predictions made before the PC was measured ([findings.md](docs/findings.md)) - the run-by-run reports ([docs/work/](docs/work/)).

## Where this comes from

Console games recompiled for the PC lose speed not in shaders but in memory synchronization: the console has one memory pool for CPU and GPU, the PC has two, so every frame the emulator tracks what the game wrote, copies it, and waits for the GPU's results to come back. A developer working on such an emulator described the bottleneck, later answered our questions and asked three of his own; [the summary](docs/summary.md) answers them (sections 3-5). The background conversation is in [docs/wydajnosc-rekompilacji-gier.md](docs/wydajnosc-rekompilacji-gier.md) (Polish).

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
