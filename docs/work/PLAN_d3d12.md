# Plan: d3d12-lab (the full lab)

Written 2026-12-07 on the PC, when the user opened the full lab after [findings_0712_1515.md](findings_0712_1515.md).

## Why

- **D3D12 is the API a Windows port of an Xbox title uses.** The port read in [findings_0712_1502.md](findings_0712_1502.md) copies announced ranges with one `CopyBufferRegion` each.
- **One call costs ~0.19 us of CPU** ([findings_0712_1515.md](findings_0712_1515.md)). That is ~6x Vulkan's per region and 4-6x cheaper than CUDA's per call, so the copy-granularity and gather answers of vulkan-lab and cuda-lab need not hold for D3D12.
- That diagnostic measured copies alone. The lab puts them in the frame, with the workload contract (CPU writes, GPU integration, readback, decision), next to the other two PC labs.

## Design

**Template:** a port of vulkan-lab ([PLAN_vulkan.md](PLAN_vulkan.md)).
- Same CLI flags, CSV columns (31), variants, presets and `check`.
- The CPU phase is cuda-lab's `src/cpu_phase.cpp`, built with the clang-cl lines of `cuda-lab/cpu-flags.txt`, as in vulkan-lab. Frame times then differ from vulkan-lab's only in the GPU API.
- `diag/d3d12copy.cpp` stays as the lab's `make diag` step.

**Device and queue:**
- The first hardware DXGI adapter that makes a feature level 12_0 device.
- Shader model 6.0 is required; wave lanes must be 32 for D's `integrate_mapped` (`D3D12_OPTIONS1`).
- One DIRECT queue, one fence with increasing values.
  - `--wait block`: `SetEventOnCompletion` + `WaitForSingleObject`.
  - `--wait spin`: poll `GetCompletedValue`.
- GPU time comes from a timestamp query heap, two timestamps per command list.

**Memory:**

| Vulkan memory type | D3D12 |
|---|---|
| host (system memory, CPU-cached) | `CUSTOM` heap, `WRITE_BACK`, `MEMORY_POOL_L0` |
| uncached (system memory, write-combined; D's state) | `CUSTOM`, `WRITE_COMBINE`, `L0`, UAV |
| device-local | `DEFAULT` |
| BAR (device-local, host-visible; F) | `CUSTOM`, `WRITE_COMBINE`, `L0` through NVAPI `NvAPI_D3D12_CreateHeap2` with `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` |

- **The F route**, probed 2026-12-07 on the RTX 3090, driver 621.47:
  - the hinted 64 MiB `CUSTOM` heap lands in VRAM (local usage +64 MiB, non-local +0);
  - a UAV buffer placed in it works;
  - the CPU reads it at ~0.003 GB/s.
  - An `UPLOAD` heap with the hint also lands in VRAM, but D3D12 refuses UAV buffers in it (`E_INVALIDARG`).
  - Without NVAPI no route exists on Windows 10: [findings_0412_1145.md](findings_0412_1145.md), verdict 6.
- **Tracking:** the host copy is the lab's own `VirtualAlloc` memory (`MEM_WRITE_WATCH` for `writewatch`), imported with `ID3D12Device3::OpenExistingHeapFromAddress`, and a buffer placed in it (`ALLOW_CROSS_ADAPTER`). This is the counterpart of `VK_EXT_external_memory_host` and `cudaHostRegister`.
  - **`--track mprotect` does not exist in d3d12-lab.** After the import, `VirtualProtect` on that memory fails with `ERROR_INVALID_PARAMETER` (probe 2026-12-07).
  - The opposite order fails too: memory with a read-only page cannot be imported (`E_INVALIDARG`).
  - The flag exits with 2, so `C dual mprotect` leaves this lab's variant list.
  - Write faults in D3D12 would need a CPU copy the GPU does not read, plus a CPU `memcpy` of the dirty pages into an upload buffer. That is a different variant, not this one.

**Binding:**
- One root signature for every pipeline: root UAVs `u0` state, `u1` counters, `u2` read_out; root SRVs `t0` items, `t1` gather source; 8 root constants at `b0` (Vulkan's push constants).
- Buffers are bound by GPU virtual address. There are no descriptor heaps.
- Root descriptors have no bounds checks. The D3D12 shaders therefore guard every load that vulkan-lab's shaders guard with `?:` or `&&`, which HLSL 2018 evaluates on both sides.

**Shaders:**
- `d3d12-lab/shaders/hmab.hlsl` has the kernels of vulkan-lab's `shaders/hmab.hlsl`. Changes:
  - `register()` bindings;
  - explicit guards (above);
  - the linear thread index `(group.y * 65535 + group.x) * 256 + index`, because D3D12 allows at most 65,535 groups per dimension. The host splits larger dispatches over y; the 512 MB `state` rows need it.
- Compiled per entry point by the Windows SDK's `dxc` (`-T cs_6_0`) to DXIL headers at build time.
- The integrate step is `mad` with `precise`, as in vulkan-lab. `HMAB_DT` is 2^-6, so fused or not gives the same bits. The checksum against vulkan-lab and `--verify` check it.

**Barriers:**
- Every buffer decays to `COMMON` at the end of each `ExecuteCommandLists`. So each list starts with every buffer in `COMMON`, and the lab records explicit transitions from there.
- Between dispatches that share UAVs: a UAV barrier, as Vulkan's compute-to-compute barrier.
- Debug layer: `HMAB_D3D12_DEBUG=1`. Errors and corruption messages fail the run with exit 3, as `HMAB_VK_VALIDATION=1`.

**Copies and counters:**
- `spans` and `pages`: one `CopyBufferRegion` per range. That is one call per range, where Vulkan records one command with many regions. `copy_cmds` counts ranges in both, so the column joins.
- `gather`: one dispatch.
- E's counter reset copies from a zero buffer; Vulkan uses `vkCmdFillBuffer`. Not counted in `copy_cmds`, as in Vulkan.

**Rounds in flight:** a ring of N + 1 command allocators and lists, fence values and timestamp pairs, as vulkan-lab's ring of command buffers and fences.

## Phases

1. **Skeleton.** Variants C (all upload policies, `writewatch`), D, E and F, synchronous and with rounds in flight; `make check LAB=d3d12-lab` with the debug layer.
   - Exit: `check` passes, and the checksums equal vulkan-lab's on the check cases.
   - **Done 2026-12-07 15:45** ([findings_0712_1545.md](findings_0712_1545.md)).
2. **Measurements.** The shared presets plus `rebar` and `rebar-threads`, against vulkan-lab and cuda-lab with the same workloads. Focus: the `gather` and `blockfill` grids, where one call per range costs most.
   - **Done 2026-12-07 19:00** ([findings_0712_1900.md](findings_0712_1900.md)): one `CopyBufferRegion` per range is D3D12's one loss (C spans 1.7-2.2x vulkan-lab's frame); everything else ties, and thousands of small dispatches run faster than on Vulkan. CopyBufferRegions (Agility SDK) is NATIVE on this driver but saves only 6-8 % per range.
3. **Options, if phase 2 asks for them** (phase 2 asked for none: the loss is the per-call CPU cost, which a COPY queue does not remove):
   - copies on a COPY queue, as the port does;
   - copies recorded on several threads;
   - write faults with a CPU staging copy (above).
