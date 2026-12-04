# hmab-lab

<p align="center"><img src="docs/cuda-metal.png" width="450"></p>

**HMAB - Heterogeneous Memory Architecture Benchmark.** An experiment that looks for workloads where the unified memory of Apple Silicon (UMA) does better than a PC with an NVIDIA card and split RAM/VRAM - despite the card's more than tenfold compute advantage.

It does not measure the GPU as an accelerator. It measures CPU and GPU as one cooperating system: both sides keep modifying a shared state and need each other's results.

## Where the topic comes from

Console game recompilations on PC (e.g. Xbox -> PC) lose performance not in shaders but in memory synchronization. The console has one memory pool for CPU and GPU, the PC has two, so every frame the emulator keeps two copies of the state in sync: it tracks game writes with page protection, copies 32 MB when only 6 MB changed, translates ~14k calls on a single thread and waits for GPU results to come back. The full conversation this project grew out of (in Polish): [docs/wydajnosc-rekompilacji-gier.md](docs/wydajnosc-rekompilacji-gier.md).

Research question: where is the crossover - at what CPU<->GPU exchange frequency, state size and scatter of changes does the memory architecture advantage outweigh the compute advantage.

## Layout

| Path | Contents |
|---|---|
| [docs/hmab-protocol.md](docs/hmab-protocol.md) | contract shared by the labs: workload, variants, flags, CSV, invariant |
| [docs/findings.md](docs/findings.md) | conclusions so far, crossover rule, next steps |
| [common/hmab_spec.h](common/hmab_spec.h) | single source of truth for workload values (C++, Metal, CUDA) |
| [metal-lab/](metal-lab/) | Apple Silicon implementation (Metal) - done |
| [cuda-lab/](cuda-lab/) | PC implementation for the RTX 3090 (CUDA) - done |

## Quick start

macOS on Apple Silicon, Xcode with the Metal toolchain, Python 3:

```sh
make                 # build metal-lab
make check           # invariant: every variant ends in an identical state
make sweep PRESET=ab # measurement -> metal-lab/results/*.csv (ab | rounds | state | recomp | dispatches | crossover | latency)
make sweep-all       # all presets
make run ARGS="--variant dual --upload pages --track mprotect"
make help            # program flags
```

Targets go to the lab selected by `LAB` (default `metal-lab`), e.g. `make check LAB=cuda-lab`.

## Variants

| Variant | Where | Mechanism |
|---|---|---|
| A `uma` | M1 | one shared buffer, CPU and GPU read and write it directly |
| B `dual` | M1 | discrete-GPU discipline played out on UMA: two copies + copies every round |
| C `dual` | RTX 3090 | pinned RAM + VRAM, copies over PCIe |
| D `zerocopy` | RTX 3090 | GPU reads and writes host memory directly over PCIe |
| E `gpu` | both | everything on the GPU, one sync per frame - the baseline |

A vs B on the same M1 isolates the pure cost of keeping two copies. M1 and RTX 3090 are compared on `retained` = variant E time / variant time: the share of its own performance each architecture keeps when CPU and GPU cooperate.

## Status (2026-12-03)

Hardware: Apple M1 (8-core GPU, 16 GB) and a PC with an RTX 3090.

- **metal-lab** - working, `make check` green (4 workloads x 6 variants, identical checksums). First measurements in [metal-lab/README.md](metal-lab/README.md) and `metal-lab/results/`:
  - two copies cost ~1.6-1.7x frame time even on UMA,
  - copying only the changed ranges with scattered writes is 3.3x slower than copying everything (hundreds of thousands of copy commands, ~0.7 us of encoding each),
  - write tracking with mprotect costs ~5 us per page,
  - with the numbers from the recomp report, 8000 GPU dispatches dominate (~2.5 us each on M1).
- **cuda-lab** - working: variants C, D, E, seven matching presets, checksum/reference validation and first RTX 3090 measurements. See [cuda-lab/README.md](cuda-lab/README.md) and `cuda-lab/results/`.

## License

- Code (`common/`, `metal-lab/`, `cuda-lab/`, `tools/`, scripts and Makefiles): [MIT](LICENSE).
- Documentation and measurement data (`docs/`, `*/results/`, the README files): [CC BY 4.0](LICENSE-CC-BY-4.0). Reuse with attribution, e.g. "data from hmab-lab (link), CC BY 4.0".
- Quoted third-party text stays with its authors and is not covered by either license: DirectDough's posts in `docs/` and the exported ChatGPT conversation in `docs/wydajnosc-rekompilacji-gier.md`.
