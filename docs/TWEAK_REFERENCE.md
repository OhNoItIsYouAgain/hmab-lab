# Tweak reference: NVIDIA performance checklists for D3D12 and Vulkan renderers

A side note, not a result. It collects the official NVIDIA guidance a renderer, or an agent auditing one, can be checked against. It also marks which points HMAB has measured something about. The list itself is summarised from an AI chat answer (Polish, not kept in the repository). The sources below were looked up on 2026-12-04. Claims without a source or a measurement from this repository are marked [UNVERIFIED].

## Official sources

- **NVIDIA Nsight Graphics, GPU Trace.** NVIDIA's free frame profiler. A captured frame shows where GPU time goes, with NVIDIA's analysis of the bottlenecks. The chat described it as a ranked list of "performance hotspots" with DevTech advice attached [UNVERIFIED: the exact form of the analysis was not checked].
- **[Vulkan Dos and Don'ts](https://developer.nvidia.com/blog/vulkan-dos-donts)**, NVIDIA Technical Blog: best practices for performance on NVIDIA hardware in Vulkan.
- **[DX12 Dos and Don'ts](https://developer.nvidia.com/dx12-dos-and-donts)**, part of NVIDIA's **[Advanced API Performance](https://developer.nvidia.com/blog/tag/advanced-api-performance)** series. The series covers memory management, queues, synchronization, CPU-side practices and more for D3D12 (and partly Vulkan).

These are the documents to give an agent as context before it audits or refactors a renderer. The checklist below is a starting point, not a replacement for them.

## Six areas to check in a renderer

1. **PSO compilation and caching.**
   - Problem: creating pipeline state objects and compiling shaders during gameplay causes stutter.
   - Check: every needed shader and state combination is compiled on a loading screen and cached on disk (`ID3D12PipelineLibrary`, `VkPipelineCache`); nothing creates PSOs mid-frame.
   - HMAB: not measured.
2. **Batching resource barriers.**
   - Problem: single state-transition barriers between consecutive draws serialize GPU work.
   - Check: `ResourceBarrier` / `vkCmdPipelineBarrier` calls are grouped into one array before a group of draws, needless read-to-read transitions are removed, and split barriers are used where work can overlap.
   - HMAB: not measured directly. The related point that HMAB did measure is that per-call cost, not bytes, dominated many small copies. One `cudaMemcpyAsync` per range cost ~2 us, one copy kernel or one multi-region Vulkan copy under 0.1 us per range ([summary section 4](summary.md#4-copy-coarsely)).
3. **Few `ExecuteCommandLists` / `vkQueueSubmit` calls.**
   - Problem: many small submissions cost driver time on the CPU.
   - Check: record command lists on several threads, but submit them in as few calls per frame as possible (a dozen large lists rather than hundreds of small ones).
   - HMAB, related:
     - The M1 pays a fixed ~0.3-0.4 ms per CPU-GPU exchange, and rounds in flight remove most of it: 1 MB / 32 exchanges from 14.2 to 2.0 ms per frame ([findings_0412_1540.md](work/findings_0412_1540.md)).
     - Dispatch count is a cost of its own ([findings.md, H7](findings.md#h7-dispatch-count-is-its-own-cost-axis-short-gpu-bursts-pay-more-on-m1)).
     - DirectDough's emulator spends ~4.4 ms of submit-thread time per 1,000 draws.
4. **Shader register pressure and FP16.**
   - Problem: register-heavy shaders limit how many warps run at once (occupancy).
   - Check: use 16-bit types (`min16float` in HLSL, `float16_t` in GLSL) where full precision is not needed: colours, simple vectors, fog.
   - **Correction to the source:** the chat claimed this doubles arithmetic throughput on Turing, Ampere, Ada and Blackwell. On consumer Ampere (GA102, e.g. the RTX 3090 here) non-tensor FP16 throughput equals FP32 (35.6 TFLOPS each), so there is no doubling there. The gain, if any, would come from registers and bandwidth [UNVERIFIED]. Other architectures not checked.
   - HMAB: not measured.
5. **GPU-driven rendering (indirect draws and culling).**
   - Problem: the CPU tests every object's visibility and issues thousands of draw calls.
   - Check: frustum and occlusion culling in a compute shader, with `ExecuteIndirect` / `vkCmdDrawIndexedIndirect`, so the GPU builds its own draw list.
   - HMAB, related: the GPU-only variant E, which keeps the whole loop on the GPU, ran the `crossover` workload in 0.8-1.8 ms per frame on the 3090 against 3.9-46 ms for the variants that exchange with the CPU ([DOD_IDEA.md](DOD_IDEA.md)). That is a different schedule, not the same work done faster, but it shows the size of the lever.
6. **NVIDIA Streamline (DLSS, Reflex).**
   - Problem: hand-written upscaling integrations get motion-vector synchronization wrong.
   - Check: integrate NVIDIA's Streamline SDK, which exposes DLSS and Reflex through one standard pipeline, instead of writing custom layers. Its license was not checked; for code in this repository, AGENTS.md rule 1.6 applies.
   - HMAB: not in scope.

## Points HMAB adds that the checklists do not state

- **Copy granularity depends on how copies are issued.** With per-call copies (CUDA `cudaMemcpyAsync`, Metal blits) whole 64 KiB blocks beat exact ranges at almost any fill. With one gather kernel per round and a range list built from a bitmap instead of a sort, exact ranges beat whole blocks at every fill measured on the PC (1.11-1.76x) and win or tie on the M1; the range list's sort was the cost that had been left ([summary section 4](summary.md#4-copy-coarsely), [findings_0412_1520.md](work/findings_0412_1520.md)).
- **CPU writes straight into VRAM (Resizable BAR)** beat every copy path on the `blockfill` grid in 30 of 36 cases, outside the frame. Inside the frame (vulkan-lab variant F) they win without readback, and with rounds in flight whatever the readback; with 2+ threads writing 4 KiB spans the gather copy wins ([decision map, question 4](decision-map.md)). They do not scale past one writer thread, CPU reads from that memory run below 0.1 GB/s, and on Windows 10 only Vulkan and D3D12 (through NVAPI) reach it. CUDA does not: driver 621.47 exports the memory type to CUDA, but places the allocation in system RAM ([findings_0412_1600.md](work/findings_0412_1600.md)) ([summary](summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)).
- **Write tracking:** `GetWriteWatch` scales with writer threads and costs less than page-fault tracking in every case measured ([summary section 5](summary.md#5-finding-what-changed-is-the-expensive-part)).

## Profiling HMAB itself with NVIDIA's and Apple's tools

Can the profilers above analyse this benchmark and suggest fixes? Partly. Their timelines and statistics show HMAB's costs clearly. Their automatic rules did not name the main one, and they do not answer the design questions HMAB measures.

Nsight Systems 2024.5.1 and Nsight Compute 2024.3.2 were run on the PC ([findings_0412_1700.md](work/findings_0412_1700.md)), and Instruments on the M1. Statements about the Xcode GPU debugger are still from general knowledge [UNVERIFIED].

| Tool | Fits HMAB? | What it shows |
|---|---|---|
| Nsight Graphics (GPU Trace) | **No** for cuda-lab | Frame profiler for D3D12, Vulkan and OpenGL; cuda-lab is plain CUDA with no rendered frames. It fits vulkan-lab, which has no `make profile` target yet |
| Nsight Systems | **Yes**, the best fit | Timeline of CUDA API calls, copies, kernels and the gaps between them: who waits for whom and what each call costs. `nsys stats` sums it up (e.g. `cuda_api_sum`: 1.5 million `cudaMemcpyAsync` calls). Its rules (`nsys analyze`): pageable async copies, synchronous copies, synchronizing calls, GPU gaps (default threshold 500 ms) and time utilization below 50%. **No rule counts copies or looks at small ones**; the copy-size logic in `cuda_memcpy_sync` even excludes host-to-device copies of 64 KB or less |
| Nsight Compute | Yes, per kernel | One kernel in depth: memory access efficiency, occupancy, registers, stall reasons. On `gather_upload` it showed a kernel bound by PCIe reads at 25.4 GB/s (the PC's zero-copy limit), every store sector full, stalls nearly all waiting for host memory. Its guided-analysis texts were not read [UNVERIFIED] |
| Xcode Instruments, Metal System Trace (M1) | Yes | Timeline of CPU threads, command buffers and GPU work on the M1 |
| Xcode GPU debugger (M1) | Partly | Frame capture with performance hints, aimed at rendering; usable on compute command buffers |

What they caught here, measured on the PC ([findings_0412_1700.md](work/findings_0412_1700.md)):

- **The many small copies: on the timeline yes, in the rules no.** Take one round of 256-byte writes over 90% of the state:
  - With one copy call per range, the timeline shows 31,638 `cudaMemcpyAsync` calls. The GPU is idle 45% of the round: each 1.4 us copy waits ~1 us for the next call.
  - With the gather kernel, the same round is one small copy and one kernel, with the GPU busy 94% of it.

  `nsys analyze` named none of this. Its `gpu_time_util` rule even rated the gather run worse (33% utilization against 45-49%): the gather round is 14x shorter, so the fixed CPU phase is a larger share of it.
- **The GPU idling while the CPU waits after every round:** visible. `cuda_api_sync` lists the per-round `cudaStreamSynchronize`, and `gpu_gaps` with `gap=1` lists the 4-5 ms CPU phases. Neither is flagged at the default thresholds.
- **The half-line stores of the first zero-copy kernel (step 1b):** not tested. That kernel is gone; we found the problem by reading the machine code ([findings_0412_0810.md](work/findings_0412_0810.md)). The current `gather_upload` has full store sectors, so there was nothing of that kind to flag.
- **Not answered:** whether to copy, read over PCIe or write through ReBAR; whether to pipeline rounds; how unified memory compares. Those are comparisons between designs, which is what HMAB's matched runs and checksums are for.

Correction: an earlier version of this note said Nsight Systems' rules "flag patterns such as many small copies". They do not (version 2024.5.1). A person reading the timeline or `nsys stats` sees the copies; the rules do not.

Practical notes, from the PC (Windows 10, driver 621.47):
- **Nsight Systems:** the installer does not put `nsys` on PATH; add its `target-windows-x64` directory. OS-runtime tracing (`--trace=osrt`) exists only on Linux, so `make profile` traces `cuda` alone on Windows. Without administrator rights CPU sampling is off, but the CUDA trace is complete.
- **Nsight Compute** needs access to the GPU performance counters. On this PC the documented setting did not unlock them for a normal user, also after a reboot: NVIDIA Control Panel, "allow access to the GPU performance counters to all users", registry `RmProfilingAdminOnly=0`, and the same in the NVIDIA App. Only an administrator shell worked.
- **Reading an `.ncu-rep`:** `ncu --import --page details` stopped with `bad conversion` under a Polish system locale (decimal comma); that the locale is the cause is [UNVERIFIED]. The Python interface shipped with Nsight Compute (`extras/python/ncu_report.py`) reads every metric.
- **Personal data:** Nsight Compute reports also store the host name and the machine's IP addresses.

### `make profile`

One configuration recorded to a file that opens in the tool's GUI. The recording goes into a report next to the CSV numbers, as a picture of the timeline. It is not a measurement and does not replace them: profilers add overhead.

```
make profile ARGS="--variant dual --upload gather --download readback --state-mb 32 --frames 20"
make profile LAB=cuda-lab ARGS="..." [PROFILER=nsys|ncu] [KERNEL=integrate]
```

- Output: `<lab>/profiles/profile-<stamp>.<ext>` plus a JSON with the flags, the profiler and the environment, as for sweeps. On Windows, `build.ps1 -Action profile -Profiler nsys|ncu -Kernel <name> -ProfileArgs "<flags>"` does the same.
- **metal-lab** (tested on the M1, 2026-12-04): `xcrun xctrace record --template 'Metal System Trace' --output profiles/profile-<stamp>.trace --launch -- build/hmab <flags>`. A 20-frame run of 32 MB gives a 25 MB `.trace`. It holds command buffer submissions, encoders, GPU intervals, GPU counters and shader samples. Open it with `open profiles/profile-<stamp>.trace`.
- **cuda-lab** (tested on the PC, 2026-12-04, [findings_0412_1700.md](work/findings_0412_1700.md)):
  - `PROFILER=nsys` (default) runs `nsys profile --trace=cuda --output profiles/profile-<stamp> <binary> <flags>` (`cuda,osrt` on Linux) and writes a `.nsys-rep`. The useful readouts are the timeline (GUI), `nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum`, and `nsys analyze` for the rules listed above.
  - `PROFILER=ncu` runs `ncu --set full --launch-count 1 [--kernel-name <KERNEL>] --export profiles/profile-<stamp> <binary> <flags>` and writes a `.ncu-rep`; on this PC only from an administrator shell. Useful kernel names: `integrate`, `integrate_mapped`, `gather_upload`, `read_pass`.
  - `CPU_BUILD=msvc` profiles `hmab-msvc.exe`.
- **Personal data:** recordings go to `<lab>/profiles/`, a directory of their own outside `results/`, and every lab's `profiles/` is git-ignored (`*/profiles/`, so a future lab is covered too). The M1's `.trace` contains:
  - the computer's name;
  - the device UUID;
  - the full paths of the processes running at the time, including the home directory.

  Nsight Compute reports hold the host name and IP addresses.

  Recordings are not committed. A report that needs one shows a screenshot of the timeline, checked for those fields (AGENTS.md sections 1 and 4).

## Sources

- [NVIDIA: Vulkan Dos and Don'ts](https://developer.nvidia.com/blog/vulkan-dos-donts)
- [NVIDIA: DX12 Dos and Don'ts](https://developer.nvidia.com/dx12-dos-and-donts)
- [NVIDIA: Advanced API Performance series](https://developer.nvidia.com/blog/tag/advanced-api-performance)
- [NVIDIA GA102 architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf), for the FP16/FP32 throughput of consumer Ampere
