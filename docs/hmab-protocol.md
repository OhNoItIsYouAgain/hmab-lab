# HMAB - protocol shared by metal-lab, cuda-lab, vulkan-lab and d3d12-lab

Heterogeneous Memory Architecture Benchmark. It does not measure GPU power; it measures the cost of CPU and GPU cooperating over one state - the problem from [reddit-thread.md](reddit-thread.md): an Xbox emulator on PC has to keep two copies of memory (RAM and VRAM) and sync them every frame.

All labs implement the same workload, the same CLI flags and the same CSV format, so results line up row by row. vulkan-lab (added 2026-12-04, PC) runs the workload on Vulkan compute; its differences are marked "vulkan" below ([work/PLAN_vulkan.md](work/PLAN_vulkan.md)). d3d12-lab (added 2026-12-07, PC) is vulkan-lab ported to D3D12: the same variants, kernels and presets; its differences are marked "d3d12" ([work/PLAN_d3d12.md](work/PLAN_d3d12.md)).

## Single source of truth

`common/hmab_spec.h` - a C header compiled by the C++ host, Metal, CUDA and HLSL (the shaders of vulkan-lab and d3d12-lab, compiled by `dxc` to SPIR-V and DXIL) (`HMAB_FN`). It holds everything that decides the values in the state: the hash, slot selection, respawn values, the CPU decision (attractor from a count) and the integration constants. Labs include the header instead of copying these functions.

## Workload

State: `N` particles of 32 B (`float4 pos`, `float4 vel`), split into slots of `--span` bytes.

A frame is `--rounds` rounds. One round:

1. **CPU mutate** - the CPU overwrites `round(dirty * slots)` slots chosen by `hmab_slot(frame, round, i)` with `hmab_spawn` values (write without read; duplicate slots write equal values). CPU code computes the eight per-round seeds once with `hmab_spawn_seed(frame, round, c)` and writes `hmab_spawn_from_seed(p, seed[c], c)`, which is bit-identical to `hmab_spawn` but does not depend on the compiler hoisting the seed out of the particle loop (MSVC does not; `docs/work/findings_0312_2315.md`, `findings_0312_2325.md`). GPU kernels may keep calling `hmab_spawn`. With `--threads N` (default 1) the spans are written by N CPU threads: thread `t` writes only the spans whose slot lies in its own range (`hmab_part_range` in `common/hmab_pool.h`), and range edges fall on `--page` boundaries (`hmab_align_slots`), so no memory and no tracking page is written by two threads. The state, the slot list and the write-fault count are identical for every N; only timing changes. `--threads` applies to the mutate step; the readback count stays on one thread.
2. **CPU readback** - the CPU counts particles with `pos.x > 0` in the prefix `[0, readback * N)`. The result (an integer) is the decision for the GPU.
3. **GPU integrate** - each particle takes `--work` steps: `v = fma(cen - p, DT, v) * DAMP; p = fma(v, DT, p)`, where `cen = hmab_center(count)`. Split into `--dispatches` dispatches. With `--gpu-reads N` (default 1) the GPU first makes N-1 read-only passes over the whole state (`read_pass`: the state read as 16-byte words by consecutive threads, every word XORed into a small counter, so the pass cannot be optimized away); integrate is the N-th pass. The read passes read where the variant keeps the state (shared memory, VRAM, or host memory over PCIe for zero-copy) and write nothing to it, so the state does not depend on N.
4. **Fence** - the CPU waits for the GPU before the next round (a real dependency in both directions). `--wait block` (default) sleeps in the API's blocking wait (`waitUntilCompleted`, `cudaStreamSynchronize` with blocking sync, `vkWaitForFences`); `--wait spin` polls the completion status in a loop (`MTLCommandBuffer.status`, `cudaStreamQuery`, `vkGetFenceStatus`), like a game render thread spinning on its fence. The wait mode never changes the state, only timing: a blocking wait lets the CPU idle and the next CPU phase start slower (`docs/work/findings_0312_2340.md`).

The frame index counts from 0 including warmup.

### Rounds in flight (`--inflight N`, added 2026-12-04)

`--inflight 0` (default) is the synchronous round above. With `--inflight N`, 1 <= N <= 16, up to N rounds are in flight and the CPU no longer waits for every round. Design and reasons: `docs/work/PLAN_inflight.md`.

- Rounds are numbered globally, g = frame x rounds + round. The pipeline runs across frame boundaries and is drained before the checksum.
- The CPU cannot write the state while the GPU still integrates earlier rounds, so every variant stages its writes. There are N + 1 host-visible staging copies of the state. Round g's mutate writes into copy g mod (N + 1), and the gather kernel of `--upload gather` copies the written ranges into the state: shared buffer (A), private buffer (B), VRAM (C) or mapped host memory (D).
- The decision of round g is the count over the readback prefix of the state after round g - N; the initial state is used for g < N. The GPU copies that prefix into readback slot g mod (N + 1) after each integrate. The CPU waits on round g - N right before counting, and on round g - N - 1 before reusing the staging copy. The count does not include the CPU's own newer writes.
- E keeps everything on the GPU. After round g's integrate, a count kernel writes the decision of round g + N into a ring of N + 1 counters.
- Allowed: A, D, E and F (vulkan, d3d12); B and C with `--upload gather --download readback`. `--threads`, `--dispatches`, `--gpu-reads` and `--wait` work as before. `--state-mb` is at most 64. Other combinations exit with code 2.
- `copy_cmds` per round: gather (1 on metal, vulkan and d3d12, 2 on cuda, 0 without writes) plus 1 for the readback copy. `wait_ms` is the time blocked on old rounds, `gpu_ms` the sum of the retired rounds' GPU time.

vulkan-lab (added 2026-12-04, phase 3) has the same mode:
- Each slot has its own command buffer, fence and timestamp pair.
- The gather is one dispatch that reads the slot's item list in place, so `copy_cmds` counts 1 for it, as on metal.
- **F with rounds in flight** is vulkan-lab and d3d12-lab only. Its N + 1 staging copies are in CPU-visible VRAM and the state in plain VRAM, so the gather reads VRAM instead of system memory. It is C gather with the staging in VRAM; the double write of synchronous F disappears, since the count reads the lagged readback.
- At `--inflight 0` F is the synchronous variant in [Variants](#variants) below.

d3d12-lab has the same mode as vulkan-lab, with a ring of N + 1 command allocators and lists, fence values and timestamp pairs on one DIRECT queue.

## Variants

| Variant | Lab | Mechanism |
|---|---|---|
| A `uma` | metal | one `MTLStorageModeShared` buffer, CPU and GPU read and write it directly |
| B `dual` | metal | host copy + private GPU copy synced with blit copies; discrete-GPU discipline played out on UMA |
| C `dual` | cuda | pinned RAM (`cudaHostAlloc`) + VRAM, `cudaMemcpyAsync` both ways |
| D `zerocopy` | cuda | GPU reads and writes mapped pinned memory over PCIe |
| C `dual` | vulkan | host-visible system memory (CPU-cached type) + device-local VRAM, `vkCmdCopyBuffer` both ways |
| D `zerocopy` | vulkan | GPU reads and writes host-visible system memory over PCIe; the uncached (write-combined) type, so the CPU's count reads uncached memory (`docs/work/findings_0412_2105.md`) |
| F `rebar` | vulkan | the state in device-local, host-visible VRAM (resizable BAR): the CPU writes it in place and never reads it; the count reads a host copy of the readback prefix, which one GPU copy fills after every round and into which the CPU also writes its prefix spans (on `--threads` threads) |
| C `dual` | d3d12 | system memory (`CUSTOM` heap, write-back, CPU-cached) + VRAM (`DEFAULT` heap), `CopyBufferRegion` both ways |
| D `zerocopy` | d3d12 | GPU reads and writes system memory over PCIe; a `CUSTOM` write-combined heap, as vulkan's uncached type |
| F `rebar` | d3d12 | as vulkan F; the CPU-visible VRAM is a write-combined `CUSTOM` heap placed in VRAM by NVIDIA's NVAPI (`NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM`): NVIDIA GPUs only; D3D12 alone has no such memory on Windows 10 |
| E `gpu` | all | CPU logic (respawn, count) as GPU kernels, one sync per frame; baseline |

Copy policies for `dual` (metal B, cuda C, vulkan C and d3d12 C):

- `--upload full` - the whole state host->GPU every round (what the emulator does: "copy 32 MB").
- `--upload spans` - only the written slots, sorted and merged into contiguous ranges; one copy command per range. vulkan: one `vkCmdCopyBuffer` with one region per range; `copy_cmds` still counts one per range, so the column matches the other labs (the same holds for `pages`). d3d12: one `CopyBufferRegion` per range, as cuda's one call per range.
- `--upload pages` - `--page`-sized pages containing writes; `--track soft` derives them from the slot list, `--track mprotect` catches write faults like a recompiler (pages protected `PROT_READ`, a SIGBUS/SIGSEGV handler marks the page and lifts the protection, after the round protection goes back on the dirty pages). `--track writewatch` (cuda-lab, vulkan-lab and d3d12-lab, Windows only) allocates the host copy with `MEM_WRITE_WATCH`, calls `ResetWriteWatch` right before the CPU writes of a round (so DMA from the previous GPU phase is not reported) and `GetWriteWatch` after them; it takes no faults and finds the same pages as `mprotect`. macOS has no equivalent; metal-lab keeps `soft` and `mprotect`. d3d12-lab has no `mprotect`: the host copy must be memory D3D12 imports (`OpenExistingHeapFromAddress`), and `VirtualProtect` fails on it; the flag exits with code 2.
- `--upload gather` (added 2026-12-04) - the same ranges as `spans`, moved by one GPU kernel instead of one copy command per range. The ranges are split into items of at most 4 KiB, each an offset and a length, built on the CPU (`track_ms`). cuda C: the item list goes to a GPU buffer with one copy, then one kernel launch, a warp per item, reads pinned RAM over PCIe (zero-copy) and writes VRAM. metal B: the item list sits in a shared buffer that the kernel reads in place (no list copy on UMA); one compute dispatch, 32 threads per item, reads the shared host buffer and writes the private buffer. `up_mb` counts the state bytes, as for `spans`; the item list (8 bytes per item) is not counted. vulkan C and d3d12 C: as metal B, the item list sits in host-visible memory that the dispatch reads in place, 32 threads per item. `copy_cmds` counts the commands actually issued per round: 2 in cuda-lab (list copy and kernel), 1 in metal-lab, vulkan-lab and d3d12-lab (kernel), 0 when nothing was written. Motivation: one copy call per range costs ~2 us in CUDA (and ~1.3 us per blit in Metal), while one gather kernel costs 0.02-0.06 us per range on the PC (`docs/work/findings_0412_1130.md`).
- `--download full|readback` - the whole state or only the readback prefix from GPU to host.

Coherence rule: `full` and `pages` also copy bytes the CPU did not write, so they require `--download full`; `spans` and `gather` copy only written bytes and allow `--download readback`. The program rejects other combinations with exit code 2.

## Invariant

Within one lab, every variant and every copy policy with the same parameters ends with an identical checksum (FNV-1a 64 over the state bytes). All values come from hashes through exact float operations, and the only floating-point code (integrate) is the same kernel. Different workloads must give different checksums (the state must not stand still). `make check` verifies this.

Bit equality across labs is not required: Metal compiles with fast-math by default and CUDA has its own fma contraction rules. Observed so far: they come out equal, e.g. all 162 rows of the `inflight` preset in both wait modes (`docs/work/findings_0412_1640.md`) and the `gather` preset (`findings_0412_1520.md`). vulkan-lab gives cuda-lab's checksums in every workload of the 11 shared presets (`findings_0412_2240.md`) and in all 70 `inflight` and `inflight-wide` workloads per wait mode (`findings_0412_2310.md`).

## CSV

One row per run (`--csv`, header with `--csv-header`):

```
chip,variant,upload,download,track,wait,threads,gpu_reads,inflight,state_mb,rounds,work,dirty,span,readback,page,dispatches,frames,
frame_ms_med,frame_ms_p95,fps,cpu_ms,track_ms,encode_ms,wait_ms,gpu_ms,up_mb,down_mb,copy_cmds,faults,checksum
```

Times in ms, averaged per frame (except the frame time median and p95):

- `cpu_ms` - mutate + readback (including page fault handling under mprotect),
- `track_ms` - computing ranges to copy + re-arming protection,
- `encode_ms` - building the command buffer (the equivalent of command list translation),
- `wait_ms` - from commit to completion, `gpu_ms` - GPU busy time from timestamps,
- `up_mb`, `down_mb`, `copy_cmds`, `faults` - traffic and operation counts per frame.

`retained` in sweep tables = variant E frame time / variant frame time for the same workload. It compares architectures of different power: how much each loses to CPU-GPU cooperation relative to its own baseline.

`wait` (added 2026-12-03), `threads`, `gpu_reads` and `inflight` (added 2026-12-04) are part of the join key; CSV files written before them have no such column and were measured with `block`, 1 thread, 1 GPU pass and no rounds in flight.

## Presets (`make sweep PRESET=...`)

Every sweep takes `WAIT=block|spin` (default `block`) and `FRAMES` / `WARMUP` (default 60 / 10), e.g. `make sweep PRESET=crossover WAIT=spin`. A spin sweep writes `results/<preset>-wait-spin-<stamp>.csv`. Every lab writes a JSON with the environment next to every result CSV.

| Preset | Question |
|---|---|
| `ab` | the cost of keeping two copies on the same machine, every policy |
| `rounds` | how performance drops with CPU<->GPU exchange frequency |
| `state` | how it drops with shared state size |
| `recomp` | numbers from the recomp report: 32 MB state, ~6 MB changed in ~700 blocks, 8000 dispatches |
| `dispatches` | the cost of command count alone at the same work |
| `crossover` | dirty x readback grid with 64 KB spans: where UMA beats two memories on bandwidth |
| `latency` | little data, 32 rounds: the fixed cost of one CPU<->GPU round trip |
| `blockfill` | DirectDough's question 2: fill of a 64 KiB block at which copying the whole block beats exact ranges |
| `tracking` | DirectDough's question 3: soft / mprotect / writewatch page tracking with 1, 2, 4, 8 CPU writer threads |
| `gpureads` | DirectDough's question 1: data the CPU rewrites every frame, read by the GPU 1-32 times per frame, 1-64 MB: zero-copy vs copy-to-VRAM |
| `inflight` | rounds in flight, N = 0, 1, 2, 4, 8, 16: 32 MB / 8 rounds (spans 64 KiB and 4 KiB, dirty 0.05 and 0.2, readback 0.05 and 0.25) and 1 MB / 32 rounds; A or C/D variants with gather, and E |
| `inflight-wide` | rounds in flight on the high-touch `crossover` rows, where the M1 led in synchronous mode: 32 MB / 8 rounds / 64 KiB spans, dirty 0.2 and 0.5, readback 0.5 and 1.0, N = 0, 2, 4, 16; variants as `inflight` |
| `rebar` | vulkan-lab and d3d12-lab only: F against C spans, C gather and E, on the `crossover` grid and the `blockfill` grid (spans 256 B and 4 KiB, readback 0) |
| `rebar-threads` | vulkan-lab and d3d12-lab only: F with 1, 2, 4 and 8 CPU writer threads. Part 1: F against C spans and C gather on the `blockfill` grid (spans 256 B and 4 KiB, dirty 0.05, 0.2, 0.35, 0.5, 0.75, 0.9, readback 0). Part 2: F against C gather at 32 MB / 8 rounds / 4 KiB spans, dirty 0.2 and 0.5, readback 0.25 and 1.0, N = 0 and 4 |
| `gather` | exact ranges by one gather kernel vs one copy command per range (`--upload gather` vs `spans`), on the `blockfill` grid (download full) and the `crossover` grid (64 KiB spans) |

vulkan-lab has all presets plus `rebar` and `rebar-threads`; its `inflight` and `inflight-wide` have an F row as well. d3d12-lab has vulkan-lab's presets without the `mprotect` rows (`ab`, `recomp`, `tracking`). `--upload gather` is not in the grids that run every policy (`ab`, `recomp`), so their rows stay as before; `make check` includes it in the checksum invariant.

## Use cases (`make usecase USECASE=...`)

A use case is one workload, not a grid. The flags are the same in metal-lab and cuda-lab; each of those labs runs the path its memory model forces. `FRAMES`, `WARMUP` and `WAIT` work as for a sweep. The CSV is `results/usecase-<name>[-wait-spin][-cpu-msvc]-<stamp>.csv` with the usual JSON. `make figures` does not read these files. The definitions live in [tools/usecases.py](../tools/usecases.py). vulkan-lab has no `usecase` target: its `spans` upload is one command with many regions, so it does not pay one API call per range ([findings_0412_2105.md](work/findings_0412_2105.md)). d3d12-lab pays one call per range, but has no `usecase` target yet.

| Name | Workload | metal-lab | cuda-lab |
|---|---|---|---|
| `scattered` | 32 MB, 256-byte writes, dirty 0.9, 4 rounds, 64 KiB page, readback 0. The discrete path also downloads the whole state. Same row as `blockfill` at span 256, dirty 0.9 | `uma`: one shared buffer, no copy | `dual` with `--upload spans --download full`: one copy command per dirty range |

`scattered` is the row where a shared buffer stays near the cost of the CPU's own writes (38.1 ms on the M1, `metal-lab/results/blockfill-20261203-235928.csv`) and a discrete GPU that copies each range does not (287 ms, then 259 ms, on the RTX 3090; the calls still dominate, [findings_0412_1620.md](work/findings_0412_1620.md)). Preset `gather` batches those ranges into one kernel. That is a different question: on it the 3090 is faster than the M1. A use case does not run gather.
