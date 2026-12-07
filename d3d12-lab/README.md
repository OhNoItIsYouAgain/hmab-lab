# d3d12-lab

HMAB on D3D12 compute, Windows only. The workload contract, variants and CSV format are defined in [../docs/hmab-protocol.md](../docs/hmab-protocol.md); the design is in [../docs/work/PLAN_d3d12.md](../docs/work/PLAN_d3d12.md).
- It is vulkan-lab ported to D3D12: the same variants, kernels, presets and checks.
- It runs on the same PC with the same CPU phase, so rows differ from vulkan-lab's and cuda-lab's only in the GPU API.
- D3D12 is the API of a Windows port of an Xbox title. It copies one range per `CopyBufferRegion`, which costs ~0.19 us of CPU to record ([findings_0712_1515](../docs/work/findings_0712_1515.md)).
- Results: [findings_0712_1900](../docs/work/findings_0712_1900.md) (phase 2, against vulkan-lab and cuda-lab).

## Variants

| Variant | Where the state lives |
|---|---|
| C `dual` | system memory (`CUSTOM` heap, CPU-cached) plus VRAM (`DEFAULT` heap). `--upload spans` and `pages` issue one `CopyBufferRegion` per range; `gather` moves the ranges with one dispatch |
| D `zerocopy` | system memory only (`CUSTOM` heap, write-combined); the GPU reads and writes it over PCIe |
| E `gpu` | VRAM only; the CPU logic runs as GPU kernels, one sync per frame (baseline) |
| F `rebar` | CPU-visible VRAM: a write-combined `CUSTOM` heap that NVIDIA's NVAPI places in VRAM (`NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM`). The CPU writes the state in place and never reads it; the count reads a host copy of the readback prefix. With `--inflight N` the CPU writes into N + 1 staging copies in that VRAM, and a gather dispatch moves them into plain VRAM. NVIDIA GPUs only |

Differences from vulkan-lab:
- **No `--track mprotect`.** The host copy for tracking is the lab's own `VirtualAlloc` memory, imported with `OpenExistingHeapFromAddress`. `VirtualProtect` fails on that memory, so write faults cannot be caught. The flag exits with code 2. `--track writewatch` works.
- **Bindings:** root UAVs, SRVs and constants, with no descriptor heaps.
- **Barriers:** every buffer decays to `COMMON` at the end of each `ExecuteCommandLists`, so every command list records its transitions from `COMMON`.

## Build and run

Windows only:
- Visual Studio Build Tools with clang-cl, CMake, the Windows SDK, and Python 3.
- `build.ps1` loads the MSVC environment and builds with clang-cl, using the CPU-phase flags of `cuda-lab/cpu-flags.txt`. The CPU phase is cuda-lab's `src/cpu_phase.cpp`.
- Shaders: `shaders/hmab.hlsl`, compiled by the Windows SDK's `dxc` to DXIL and built into the binary.
- NVAPI's headers and import library are vendored in `third_party/nvapi`.

```sh
make check LAB=d3d12-lab                          # every variant ends in the same state, in-flight checks included
make sweep LAB=d3d12-lab PRESET=gather [WAIT=spin] # one grid -> d3d12-lab/results/*.csv + .json
make help LAB=d3d12-lab                           # all program flags
make diag LAB=d3d12-lab [STEP=info]               # the CopyBufferRegion cost test, outside the frame
```

Without `make`, use `d3d12-lab/build.ps1 -Action check|sweep|sweep-all|run|diag|help|clean`.

`HMAB_D3D12_DEBUG=1` turns on the D3D12 debug layer (Windows optional feature "Graphics Tools"). Any error or corruption message fails the run with exit code 3. `make check` runs its main cases with it.

## Presets

vulkan-lab's presets, without the `mprotect` rows (`ab`, `recomp`, `tracking`), including `rebar` and `rebar-threads`. There are no `profile` or `usecase` targets.

## Diagnostic: the cost of one CopyBufferRegion

`make diag` runs `diag/d3d12copy.cpp`, the test behind [findings_0712_1515](../docs/work/findings_0712_1515.md). It copies the ranges of cuda-lab's rebar blockfill grid (the "spans" paths of [findings_0412_1100, Q3](../docs/work/findings_0412_1100.md#q3-cost-per-copy-range-plan-path-d)) from an `UPLOAD` heap buffer into a `DEFAULT` heap buffer:

| Path | What |
|---|---|
| `copyq-spans` | one `CopyBufferRegion` per merged range, on a COPY queue |
| `direct-spans` | the same on a DIRECT queue |
| `copyq-blocks` | one `CopyBufferRegion` per run of dirty 64 KiB blocks |
| `gather-spans` | one compute dispatch that copies every range |
| `copyq-regions` | every range in one `ID3D12GraphicsCommandList12::CopyBufferRegions` call, on a COPY queue (Agility SDK build only) |
| `direct-regions` | the same on a DIRECT queue |

It writes `results/diag-d3d12copy-<stamp>.csv` and `.json`; `STEP=info` prints the adapter, driver and queue features.

**CopyBufferRegions** needs the D3D12 Agility SDK 1.620 or newer: the NuGet package `Microsoft.Direct3D.D3D12`, unpacked outside the repository (check its signatures: owner Microsoft, author and repository signatures, Authenticode-signed DLLs). Point `HMAB_AGILITY_SDK` at the folder that holds `build/native`:

```sh
HMAB_AGILITY_SDK=<unpacked package folder> make diag LAB=d3d12-lab
```

The build puts the SDK's headers first for `d3d12copy` and copies `D3D12Core.dll` and `d3d12SDKLayers.dll` into `build/D3D12`; never commit them (Microsoft's license). The regions rows run only when the driver reports `D3D12_FEATURE_ASYNC_COMMANDS` Impl NATIVE; `info` prints it (`async_commands`), and the result's JSON keeps it. Without `HMAB_AGILITY_SDK` the diagnostic builds and runs as before, without those rows. `HMAB_D3D12_DEBUG=1` turns on the debug layer for the diagnostic too.
