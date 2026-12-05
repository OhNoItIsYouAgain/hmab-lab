# Plan: vulkan-lab (step 4)

Written 2026-12-04 21:00 on the PC, when the user opened step 4 ([findings_0412_2040.md](findings_0412_2040.md)).

## Why

Two questions of the decision map ([../decision-map.md](../decision-map.md)) need an API that CUDA on Windows 10 does not offer:

1. **Question 4: the CPU writes straight into VRAM inside a frame.**
   - Resizable BAR beat every copy path in 30 of 36 `blockfill` cases, but only in a diagnostic without GPU work ([findings_0412_1120.md](findings_0412_1120.md)).
   - CUDA cannot use that memory on Windows 10 ([findings_0412_1600.md](findings_0412_1600.md)).
   - A Vulkan lab can put the whole state there and run the frame benchmark on it: variant F.
2. **Copy granularity in the API an emulator would use.** One `vkCmdCopyBuffer` takes many regions, at about 0.06 us per region outside the frame ([findings_0412_1100.md](findings_0412_1100.md)). Inside the frame it decides whether exact ranges need a gather kernel at all, as they do in CUDA, where each range is its own ~2 us call. D3D12's `CopyBufferRegion` takes one region per call and stays unmeasured; Vulkan is the nearest proxy.

## Design

**Lab and build:**
- `vulkan-lab/` has the same Makefile targets, CLI flags, CSV columns and preset names as the other labs (AGENTS.md section 3).
- Host code is C++17, Vulkan through the loader, headers from `third_party/vulkan-headers`.
- The CPU phase is cuda-lab's `src/cpu_phase.cpp`, compiled by clang-cl with the flags of `cuda-lab/cpu-flags.txt`. On Windows the whole binary is built by clang-cl. The CPU work is then the same machine code as in cuda-lab's `hmab.exe`, and frame times differ only in the GPU API.

**Shaders:**
- HLSL, compiled to SPIR-V by the Vulkan SDK's `dxc` at build time.
- They include `common/hmab_spec.h`, which needs one preprocessor branch for HLSL (`__HLSL_VERSION`: `typedef uint hmab_u32`). That branch is invisible to Metal, CUDA and C++, so no state changes. It is still a change to the shared header and is announced to the M1.
- `fma` in HLSL is double-only. The integrate step must use an exact fused multiply-add on floats:
  - SPIR-V `GLSL.std.450 Fma`, via `mad` with `precise`, or inline SPIR-V;
  - checked by the checksum against cuda-lab and against `--verify` (the CPU oracle with `std::fma`).

**Variants:**

| Variant | State | CPU writes | Upload | GPU integrates | CPU reads (count) |
|---|---|---|---|---|---|
| C `dual` | host-visible system memory + device-local VRAM | host copy | `full`, `spans` (one `vkCmdCopyBuffer`, one region per range), `pages`, `gather` (one compute dispatch) | VRAM | host copy, after the download (`full` / `readback`) |
| D `zerocopy` | host-visible system memory only, uncached type (see below) | in place | none | over PCIe | in place |
| F `rebar` (new) | device-local, host-visible VRAM (resizable BAR) | straight into VRAM | none | VRAM | a host copy of the readback prefix, filled by a GPU copy after each round |
| E `gpu` | VRAM | GPU kernels | none | VRAM | GPU kernels |

F has one rule of its own:
- CPU reads from that VRAM run below 0.1 GB/s, so the CPU never reads it.
- The count needs the prefix after the CPU's own writes. So the CPU also writes the spans that fall in the prefix into the host copy. That costs CPU time, counted in `cpu_ms`. It is the price of a state the CPU cannot read cheaply.

**Cross-API notes:**
- **Different command counts.** `spans` in Vulkan is one copy command per round with many regions, where cuda-lab issues one call per range. `copy_cmds` counts ranges (regions) in both labs, so the column joins; the frame time shows what one command with many regions costs.
- **D's memory type** (found in phase 1, [findings_0412_2105.md](findings_0412_2105.md)): shader stores into CPU-cached host memory, allocated or imported, ran ~40x slower than into the uncached type on this driver. D therefore uses the uncached type, and the CPU's count reads uncached memory.
- **Tracking:**
  - `mprotect` / `writewatch` need the host copy in memory the lab allocates itself (`VirtualAlloc` with `MEM_WRITE_WATCH`), imported with `VK_EXT_external_memory_host`, like cuda-lab's `cudaHostRegister`.
  - `soft` uses an ordinary host-visible allocation.
- **Waits:**
  - `block` is `vkWaitForFences`.
  - `spin` polls `vkGetFenceStatus`.
  - GPU time comes from timestamp queries.
- **Rounds in flight** (`--inflight`) came in phase 3, with a ring of N + 1 command buffers and fences.

**Portability:**
- The code keeps platform parts apart, as cuda-lab does: Windows memory and tracking calls under `_WIN32`, POSIX `mmap` / `mprotect` elsewhere.
- On macOS, Vulkan runs through MoltenVK (LunarG SDK). The lab enables the portability-enumeration flag and `VK_KHR_portability_subset` there; no other headers are needed.
- An M1 run would measure MoltenVK's translation on top of Metal, not the hardware. The M1 has no RAM/VRAM split either, so F is A there. metal-lab stays the M1's lab. A MoltenVK run is optional, as a check of the translation's overhead.

## Phases

1. **Skeleton.** Device, memory types, buffers, the integrate / spawn / count / read-pass / gather shaders, variants C (all upload policies), D, E and F; synchronous rounds. Exit: `make check LAB=vulkan-lab` passes, and the checksums equal cuda-lab's on the `check` cases. **Done 2026-12-04 21:05** ([findings_0412_2105.md](findings_0412_2105.md)).
2. **Measurements.** Presets `crossover`, `blockfill`, `gather` and `rounds` with both waits, plus a `rebar` grid. Report against cuda-lab with the same workloads. **Done 2026-12-04**: all 11 shared presets ([findings_0412_2240.md](findings_0412_2240.md)), `rebar` ([findings_0412_2120.md](findings_0412_2120.md)), the cost per copy region in the frame, ~0.03-0.04 us ([findings_0412_2130.md](findings_0412_2130.md)), `blockfill` ([findings_0412_2135.md](findings_0412_2135.md)).
3. **Rounds in flight** (`inflight`, `inflight-wide`), if phase 2 makes F or multi-region copies a candidate for the decision map. **Done 2026-12-04** with a ring of N + 1 command buffers and fences (no timeline semaphores needed: one queue, submission order). F with rounds in flight keeps its staging copies in CPU-visible VRAM ([findings_0412_2310.md](findings_0412_2310.md)).
