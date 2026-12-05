# vulkan-lab

HMAB on Vulkan compute. The workload contract, variants and CSV format are defined in [../docs/hmab-protocol.md](../docs/hmab-protocol.md); the design is in [../docs/work/PLAN_vulkan.md](../docs/work/PLAN_vulkan.md). It runs the same workload as cuda-lab on the same PC, so the two labs differ only in the GPU API (`make compare`). Every shared workload ends in the same checksum in both.

## Variants

| Variant | Where the state lives |
|---|---|
| C `dual` | host-visible system memory plus device-local VRAM, `vkCmdCopyBuffer` both ways. `--upload spans` and `pages` put every range as one region into a single copy command; `gather` moves them with one dispatch |
| D `zerocopy` | host-visible system memory only (the uncached type); the GPU reads and writes it over PCIe |
| E `gpu` | VRAM only; the CPU logic runs as GPU kernels, one sync per frame (baseline) |
| F `rebar` | device-local VRAM that the CPU can address (resizable BAR). The CPU writes the state in place and never reads it; the count reads a host copy of the readback prefix. With `--inflight N` the CPU writes into N + 1 staging copies in BAR VRAM and a gather dispatch moves them into plain VRAM |

F is vulkan-lab only. Results: [decision map, question 4](../docs/decision-map.md).

## Build and run

- **Windows:**
  - LunarG Vulkan SDK (`VULKAN_SDK`), for `dxc` with SPIR-V code generation.
  - Visual Studio Build Tools, CMake, clang-cl and Python 3.
  - `build.ps1` loads the MSVC environment and builds the whole binary with clang-cl, using the CPU-phase flags of `cuda-lab/cpu-flags.txt`.
- **Linux and macOS (MoltenVK):** `make` with the system compiler; not run yet.
- **Shared code:**
  - The CPU phase is cuda-lab's `src/cpu_phase.cpp`, so both PC labs run the same CPU code.
  - The Vulkan headers are vendored in `third_party/vulkan-headers`.
  - The loader is opened at run time, so nothing links against the SDK.
  - Shaders: `shaders/hmab.hlsl`, compiled to SPIR-V and built into the binary.

```sh
make check LAB=vulkan-lab                         # every variant ends in the same state, in-flight checks included
make sweep LAB=vulkan-lab PRESET=rebar [WAIT=spin] # one grid -> vulkan-lab/results/*.csv + .json
make help LAB=vulkan-lab                          # all program flags
```

Without `make`, use `vulkan-lab/build.ps1 -Action check|sweep|sweep-all|run|help|clean`.

`HMAB_VK_VALIDATION=1` turns on the Khronos validation layer; any validation error fails the run.

## Presets

All of cuda-lab's presets, plus two:
- `rebar`: F against the copy paths, synchronous;
- `rebar-threads`: F with 1-8 CPU writer threads, synchronous and in flight.

There are no `diag`, `profile` or `usecase` targets. The ReBAR diagnostics outside the frame are in cuda-lab (`make diag LAB=cuda-lab STEP=rebar`).
