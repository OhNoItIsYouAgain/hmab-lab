# cuda-lab

HMAB on a discrete NVIDIA GPU, using CUDA. Workload values come from
[`../common/hmab_spec.h`](../common/hmab_spec.h); flags, CSV columns, copy policies,
and the checksum contract follow [`../docs/hmab-protocol.md`](../docs/hmab-protocol.md).

| Variant | Memory and synchronization |
|---|---|
| C `dual` | Pinned host RAM + VRAM; asynchronous copies and a stream fence every round |
| D `zerocopy` | `cudaHostAllocMapped` + `cudaHostGetDevicePointer`; kernels access host RAM over PCIe; a fence every round |
| E `gpu` | State, mutation and integer reduction in VRAM; one fence per frame |

`dual` implements `--upload full|spans|pages|gather`, `--download full|readback`, and
`--track soft|mprotect|writewatch` (`writewatch` on Windows only). Full and page uploads require a full download to avoid
overwriting current GPU state with stale host bytes. Span uploads merge duplicate
and contiguous spans and allow downloading only the readback prefix. `gather` copies
the same ranges as `spans` with one kernel (a warp per item of at most 4 KiB reads pinned
RAM over PCIe) instead of one `cudaMemcpyAsync` per range; preset `gather` compares the two.

## Requirements and Windows quick start

- An NVIDIA CUDA GPU; default build target is Ampere SM 8.6 (RTX 3090).
- CUDA Toolkit, including `nvcc` (tested: 12.6.85).
- Visual Studio 2022 C++ tools and Windows SDK (tested: MSVC 19.42, SDK 10.0.22621.0).
- The Visual Studio component "C++ Clang tools for Windows" (clang-cl, tested: 18.1.8).
- CMake 3.24+ and Python 3.9+ (standard library only).

The CPU half of the contract (`src/cpu_phase.cpp`) is a separate translation unit with its
own host compiler. `build/hmab.exe` compiles it with clang-cl `-msse4.2` (128-bit vectors
with a 32-bit integer multiply, the counterpart of the M1's NEON); everything else is built
by nvcc with MSVC as host compiler, which is the only host compiler nvcc accepts on Windows.
`build/hmab-msvc.exe` is the reference build with the CPU phase compiled by MSVC; it is
bit-identical and up to 4.3x slower on the CPU phase (MSVC does not vectorize it;
`docs/work/findings_0312_2350.md`). `make <target> LAB=cuda-lab CPU_BUILD=msvc` (or
`build.ps1 -CpuBuild msvc`) runs `run`, `check`, `sweep` and `help` with the reference build;
its sweeps are written as `<preset>[-wait-spin]-cpu-msvc-<stamp>.csv`. Every sweep JSON
records `cpu_phase_build`. The CPU-phase compiler flags are in `cpu-flags.txt`, shared by
CMake and `make diag`.

From PowerShell in this directory:

```powershell
.\build.ps1
.\build.ps1 -Action check
.\build.ps1 -Action help
.\build.ps1 -Action sweep -Preset ab
.\build.ps1 -Action sweep -Preset recomp
.\build.ps1 -Action sweep -Preset crossover
.\build.ps1 -Action sweep -Preset latency
.\build.ps1 -Action sweep-all
.\build.ps1 -Action usecase -Usecase scattered   # one cudaMemcpyAsync per dirty range; metal-lab runs the shared buffer

# Short exploratory sweep (defaults are 60 measured + 10 warmup frames).
.\build.ps1 -Action sweep -Preset rounds -Frames 10 -Warmup 3

# Invoke the built program directly for custom parameters.
.\build\hmab.exe --variant zerocopy --state-mb 64 --rounds 8
.\build\hmab.exe --variant dual --upload pages --track mprotect --page 16384
```

The script loads the x64 MSVC environment automatically using `vswhere` or
`C:\BuildTools`, configures an NMake Release build, and checks tool exit codes.
No additional Python packages are needed. Other Visual Studio layouts can use
an x64 Native Tools terminal, or CMake directly:

```powershell
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
cmake --build build --target check
```

## Linux build

```sh
make
make check
make sweep PRESET=ab
make sweep PRESET=recomp
# Or from the repository root:
make check LAB=cuda-lab
```

Linux requires CUDA and a CUDA-supported host C++ compiler. `ARCH` defaults to 86;
override it for other GPUs. The POSIX tracking path uses `mmap`, `cudaHostRegister`,
`mprotect` and a SIGSEGV handler. Linux support is included but has not been run on
the Windows test machine.

## Validation

`make check` prints one line per check and fails on the first broken invariant. As of 2026-12-04 it runs 23 checks ([findings_0412_1640.md](../docs/work/findings_0412_1640.md)):
- **Checksum invariant:** every variant and copy policy, including `C dual gather`, on the four protocol workloads. The workloads must give different states.
- **Knobs that must not change the state:** `--wait spin`, `--threads 2` and `4` (with equal write-fault counts), `--gpu-reads 3`.
- **Windows:** `--track writewatch` finds the same pages as `--track mprotect`.
- **CPU reference and counters:** three small boundary workloads compared byte for byte with a serial CPU reference (`std::fma`), plus exact transfer, command and fault counts against an independent integer model. They cover partial downloads, zero dirty/readback/work, duplicate spans, uneven dispatch partitions, spans crossing page boundaries and a partial final tracking page.
- **Rounds in flight:** `--inflight 1/2/4` on two workloads, one state per N across C gather, D and E; different states for different N; `--inflight 3` against the CPU reference with lagged decisions.
- **Invalid arguments:** 23 invocations must exit with code 2.

`--verify` enables the CPU reference for any small custom run, outside the measured section.

Bit equality with Metal is not required by the protocol, but it has held in every preset compared so far: all rows of `gather`, `inflight` and `inflight-wide`, block and spin, carry the M1's checksums ([findings_0412_1640.md](../docs/work/findings_0412_1640.md), [findings_0412_1735.md](../docs/work/findings_0412_1735.md)).

## Page tracking on Windows

The CLI retains the name `--track mprotect` for cross-lab compatibility. On Windows,
the actual implementation owns a `VirtualAlloc` reservation, pins it with
`cudaHostRegister`, protects it with `VirtualProtect(PAGE_READONLY)`, and catches
CPU write access violations with a vectored exception handler. A fault marks one
logical `--page`, makes it writable, and resumes the instruction. After CUDA
finishes, only dirty page ranges are protected again. CUDA DMA writes physical
pinned pages without generating CPU write faults. Tests validate that the reported
fault count equals the number of unique logical pages touched by CPU mutation.
The handler and protection are removed before unregistering/freeing the allocation.

Windows OS pages are 4 KB here; the logical tracking default remains 16 KB to match
Metal presets. `--page` must be a multiple of the OS page size. The last allocation
page is padded, while copies and checksums stop at the actual particle state size.

## Resizable BAR diagnostic (step 3d)

`make diag STEP=rebar` (after `make diag STEP=build`) measures how fast the CPU writes and
reads CPU-visible VRAM, the Resizable BAR window, against pinned and pageable RAM, and runs
the `blockfill` grid with three ways of writing into VRAM against RAM + per-range or
per-64 KiB-block copies, issued through CUDA (one `cudaMemcpyAsync` per range, or one gather
kernel that reads all ranges from pinned RAM) and through Vulkan (one command per range or
all ranges as regions of one command). `build/diag/rebar.exe info` prints the Vulkan memory types and
whether the driver lets that memory be exported (stored in the result JSON). The step first runs
`rebar.exe import` (`diag-rebar-import-*`): the whole Vulkan -> CUDA chain for that memory type
and a plain VRAM control, with the bytes checked both ways and where the memory really is
(VRAM taken, kernel and CPU read rates). `rebar.exe` links
the CPU phase built like `hmab.exe`'s (clang-cl, `cpu-flags.txt`); `rebar-msvc.exe` links the
cl build of `hmab-msvc.exe` and repeats the `blockfill` grid (`diag-rebar-blockfill-msvc-*`).
The JSON's `cpu_phase_build` names the compiler of the binary that was measured. The
VRAM is allocated through Vulkan: the headers are vendored in `third_party/vulkan-headers`
and the loader (`vulkan-1.dll`) comes with the NVIDIA driver, so no Vulkan SDK is needed.
With the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home) installed,
`HMAB_VK_VALIDATION=1` turns on the Khronos validation layer. A full variant F
(`--variant rebar`, the state in CPU-visible VRAM shared with CUDA) is on branch
`wip/rebar-variant`, deliberately not merged. Driver 610.88 did not let CUDA import that memory (report
`docs/work/findings_0412_1100.md`). 621.47 does, but places the exported allocation in system RAM:
the import works, yet the GPU reads it at PCIe speed, like zero-copy (`docs/work/findings_0412_1600.md`). On `main` the variant would carry the name of ReBAR while measuring zero-copy, so it stays on its branch until a driver places that memory in VRAM. Variant F itself, without CUDA, is measured in vulkan-lab ([decision map, question 4](../docs/decision-map.md)).

`make diag STEP=nvapi` (step 3d-F probe) tries the D3D12 route: CPU-visible VRAM from
NVIDIA's NVAPI extension (headers and import library vendored in `third_party/nvapi`, MIT),
shared with CUDA. It writes one CSV row per call. On driver 610.88 the memory lands in VRAM,
but D3D12 does not share CPU-accessible heaps, so CUDA cannot import it (report
`docs/work/findings_0412_1145.md`); unchanged on 621.47 (`docs/work/findings_0412_1600.md`). Rerun it, with `rebar.exe info`, after driver updates.

## Measurements and interpretation

Preset names and grids match Metal row for row; the list is in
[`../docs/hmab-protocol.md`](../docs/hmab-protocol.md#presets-make-sweep-preset). The original seven are described here:
`ab` covers all NVIDIA policies; `rounds`/`state` cover full copies, spans, zero-copy,
and GPU-only. `dispatches` includes full copies, zero-copy and GPU-only. `crossover`
uses Metal's identical dirty/readback grid with full copies, spans, zero-copy and
GPU-only; `latency` uses the identical 1/4 MiB workloads with spans, zero-copy and
GPU-only. Sweeps write
`results/<preset>-<stamp>.csv` and a neighboring JSON file containing the platform,
GPU/driver, PCIe link observed before the sweep, toolkit, frame count and warmup.
Metadata also records SHA-256 hashes of the executable, CUDA source and shared spec.
Rows are saved as each run completes, so interrupted sweeps retain completed runs.

- Use `frame_ms_med`, `frame_ms_p95`, and `retained = E / variant` for comparisons.
  Retained values are printed against an E run of the same workload.
- CSV column names and units match Metal; sizes labeled MB are MiB, as in Metal.
- `cpu_ms` includes CPU mutation/count and write-fault handling. `track_ms` includes
  range construction and rearming dirty pages. Explicit copies only contribute to
  `up_mb`, `down_mb`, `copy_cmds`; zero-copy PCIe traffic is implicit and these
  columns remain zero. Per-round CPU decisions are kernel arguments, not state copies.
- CUDA executes work during asynchronous submission. `encode_ms` measures CUDA
  API submission and `wait_ms` the remaining host wait. `gpu_ms` is the elapsed CUDA
  event interval for copies/kernels, which can include gaps waiting for CPU submission
  and WDDM scheduling. It overlaps `encode_ms`; do not add them or equate it with
  the Metal command-buffer GPU time / active GPU engine time.
  In particular, `(wait_ms - gpu_ms) / rounds` from the Metal findings is not a
  valid CUDA synchronization-latency estimate and can be negative here.
- GPU spawn uses atomic stores for identical writes from duplicate selected spans,
  avoiding a data race. This implementation detail can affect the GPU-only baseline;
  retained measures the complete implementation on each machine, not a pure PCIe ratio.
- Particle alignment is 16 bytes, matching Metal `float4`. Integration explicitly
  loads and stores two `float4` vectors per particle; generated PTX was checked for
  vector memory operations. This matters particularly for PCIe mapped memory.
- No CUDA graphs or concurrent encoding are used. Under `--upload spans` each merged copy
  range is one `cudaMemcpyAsync`; `--upload gather` moves all ranges with one kernel per
  round instead (added 2026-12-04). `--inflight N` keeps N rounds queued (added 2026-12-04).
  Windows WDDM scheduling and background load can affect small dispatches.
- Cross-machine frame times include different CPUs, drivers and OS behavior.
  Compare the Metal A/B experiment separately from the M1/RTX system comparison.

Use the same frames, warmup and workload on both machines when comparing checksums
or timings. Exploratory short runs are insufficient to establish a crossover;
repeat longer runs with stable power/temperature and record the actual PCIe link
under load.


## First measurements (2026-12-03)

> **Historical.** These are the lab's first runs. Two later fixes to the benchmark itself make their PC numbers obsolete:
> - The CPU phase was then compiled by MSVC, 4.3x slower than the clang-cl build used since 2026-12-04 (`docs/work/findings_0312_2350.md`).
> - The zero-copy kernel stored half lines over PCIe, 10-20x too slow. D's 715 ms here is about 68 ms after the fix (`docs/work/findings_0412_0810.md`).
>
> The interpretation below is from that day. In particular, the "small-copy overhead" turned out to be the cost of one `cudaMemcpyAsync` call per range (~2 us), not of the bytes. One gather kernel per round removes it (`docs/work/findings_0412_1130.md`). For current results see [`../docs/summary.md`](../docs/summary.md) and the [README](../README.md).

Historical CSV/JSON files are preserved byte for byte. Their source and executable
hashes describe the measurement builds from before the lab was renamed.


PC: Intel Core i5-14500, RTX 3090 24 GiB, Windows 10 / WDDM, driver 610.88,
CUDA 12.6. PCIe 4.0 x16 was observed during load. These are individual runs on the
available desktop, not measurements under controlled background load.

Raw data:

- [ab-20261203-220614.csv](results/ab-20261203-220614.csv): 60 measured + 10 warmup frames, full run.
- [latency-20261203-220921.csv](results/latency-20261203-220921.csv): 60 measured + 10 warmup frames, full run.
- [recomp-20261203-220945.csv](results/recomp-20261203-220945.csv): 60 measured + 10 warmup frames, full run.
- [crossover-20261203-221000.csv](results/crossover-20261203-221000.csv): 5 measured + 2 warmup frames, exploratory smoke run; not a final crossover measurement.

`ab`, 64 MiB, 8 rounds, work=16, dirty=0.2, span=256, readback=1:

| System / variant | Median frame, ms | Retained vs own E |
|---|---:|---:|
| M1 A uma | 63.80 | 45.56% |
| M1 B dual full | 103.47 | 28.10% |
| M1 E gpu | 29.07 | 100.00% |
| RTX 3090 C dual full | 113.30 | 2.31% |
| RTX 3090 C dual spans | 690.99 | 0.38% |
| RTX 3090 C dual pages | 116.78 | 2.24% |
| RTX 3090 C dual mprotect | 252.43 | 1.04% |
| RTX 3090 D zerocopy | 715.42 | 0.37% |
| RTX 3090 E gpu | 2.62 | 100.00% |

All six NVIDIA rows match the M1 checksum `4c2b365f347ae101`. The PC GPU-only
baseline is much faster, while the coupled implementation loses that advantage.
This compares complete systems: CPU time for C full is 66.21 ms vs 40.84 ms for
M1 A, so the frame-time difference cannot be attributed entirely to memory topology.
The span policy copies 92.8 MiB up instead of 512 MiB, yet issues about 311k copies
per frame and takes 691 ms. The same small-copy overhead seen on M1 is present here.

`latency`: at 1 MiB / 32 rounds, D zero-copy takes 4.98 ms vs M1 A 13.27 ms;
C spans takes 21.30 ms. At 4 MiB, D rises to 263.25 ms and C spans to 60.85 ms,
vs M1 A 14.59 ms. The large zero-copy size discontinuity is measured but unexplained;
cache/translation effects are hypotheses, not a diagnosis. Both sizes match the
M1 final-state checksums. H6's blanket prediction that C and D both win does not
hold for these measurements, although D wins at 1 MiB.

`recomp`: C full 31.88 ms, C spans 32.80 ms, C tracked pages 35.23 ms, D 37.68 ms,
E 24.86 ms; M1 A is 28.78 ms. All NVIDIA variants match M1's `e9a7a65f4fcc2c9c`.
Large dispatch counts again dominate; a faster compute GPU alone does not remove
the overhead. Do not equate event intervals across APIs (see timing notes above).

`crossover` was run with 5 measured + 2 warmup frames to validate all 48 rows and
the new parameter grid. Each group of four NVIDIA variants agrees bit for bit.
Its checksums are not compared to the M1's 60+10-frame run. Run the full preset
before drawing H3's crossover boundary; the current PC CPU costs also violate
the assumption that CPU phases are equal on both systems.

The four original `check` checksums also exactly match the values published in
`docs/findings.md`. Compute Sanitizer memcheck reported no errors in small GPU-only
and mapped-memory validation runs. `results/archive/` preserves the first scalar
memory-access experiment; it was superseded by vector `float4` I/O and is excluded
from this table.
