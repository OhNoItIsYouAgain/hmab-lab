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
     - The M1 pays a fixed ~0.3-0.4 ms per CPU-GPU exchange, and rounds in flight remove most of it: 1 MB / 32 exchanges from 14.2 to 2.0 ms per frame ([findings_0412_1540.md on branch `proto/inflight`](https://github.com/OhNoItIsYouAgain/hmab-lab/blob/proto/inflight/docs/work/findings_0412_1540.md)).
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
- **CPU writes straight into VRAM (Resizable BAR)** beat every copy path on the `blockfill` grid in 30 of 36 cases. They do not scale past one writer thread, CPU reads from that memory run below 0.1 GB/s, and on Windows 10 only Vulkan and D3D12 (through NVAPI) reach it. CUDA does not: driver 621.47 exports the memory type to CUDA, but places the allocation in system RAM ([findings_0412_1600.md](work/findings_0412_1600.md)) ([summary](summary.md#skipping-the-copy-the-cpu-writes-straight-into-vram)).
- **Write tracking:** `GetWriteWatch` scales with writer threads and costs less than page-fault tracking in every case measured ([summary section 5](summary.md#5-finding-what-changed-is-the-expensive-part)).

## Profiling HMAB itself with NVIDIA's and Apple's tools

Can the profilers above analyse this benchmark and suggest fixes? Partly. They find code-level patterns and attach generic advice. They do not answer the design questions HMAB measures. The tool descriptions below come from general knowledge of the tools: none of them has been run on HMAB yet, and their current documentation was not checked [UNVERIFIED].

| Tool | Fits HMAB? | What it shows |
|---|---|---|
| Nsight Graphics (GPU Trace) | **No** for cuda-lab | Frame profiler for D3D12, Vulkan and OpenGL; cuda-lab is plain CUDA with no rendered frames. It would fit a future Vulkan lab (step 4) |
| Nsight Systems | **Yes**, the best fit | Timeline of CPU threads, CUDA API calls, copies, kernels and the gaps between them: who waits for whom, and what each call costs. Its analysis rules flag patterns such as many small copies, synchronous calls that block the CPU, GPU idle gaps and low GPU utilization, each with short advice |
| Nsight Compute | Yes, per kernel | One kernel in depth: memory access efficiency, occupancy, registers. Its guided analysis flags patterns such as inefficient global stores, with an estimate of the loss |
| Xcode Instruments, Metal System Trace (M1) | Yes | Timeline of CPU threads, command buffers and GPU work on the M1 |
| Xcode GPU debugger (M1) | Partly | Frame capture with performance hints, aimed at rendering; usable on compute command buffers |

What they would likely have caught here, and what they would not:

- **Likely caught:**
  - the thousands of `cudaMemcpyAsync` calls per round, the cost that the gather kernel removed ([findings_0412_1205.md](work/findings_0412_1205.md));
  - the GPU idling while the CPU waits after every round, the cost that rounds in flight hide;
  - the half-line stores of the first zero-copy kernel in step 1b. We found those by reading the machine code ([findings_0412_0810.md](work/findings_0412_0810.md)); Nsight Compute's memory analysis flags exactly this kind of store.
- **Not answered:** whether to copy, read over PCIe or write through ReBAR; whether to pipeline rounds; how unified memory compares. Those are comparisons between designs, which is what HMAB's matched runs and checksums are for. The profilers' advice stays generic ("merge small copies", "avoid synchronization").

Practical notes: all of these are free, official tools. Nsight Compute on Windows needs access to the GPU performance counters: either a setting in the NVIDIA Control Panel (developer settings, allow access to GPU performance counters for all users) or running it as administrator.

### `make profile`

One configuration recorded to a file that opens in the tool's GUI. The recording goes into a report next to the CSV numbers, as a picture of the timeline. It is not a measurement and does not replace them: profilers add overhead.

```
make profile ARGS="--variant dual --upload gather --download readback --state-mb 32 --frames 20"
make profile LAB=cuda-lab ARGS="..." [PROFILER=nsys|ncu] [KERNEL=integrate]
```

- Output: `<lab>/profiles/profile-<stamp>.<ext>` plus a JSON with the flags, the profiler and the environment, as for sweeps. On Windows, `build.ps1 -Action profile -Profiler nsys|ncu -Kernel <name> -ProfileArgs "<flags>"` does the same.
- **metal-lab** (tested on the M1, 2026-12-04): `xcrun xctrace record --template 'Metal System Trace' --output profiles/profile-<stamp>.trace --launch -- build/hmab <flags>`. A 20-frame run of 32 MB gives a 25 MB `.trace`. It holds command buffer submissions, encoders, GPU intervals, GPU counters and shader samples. Open it with `open profiles/profile-<stamp>.trace`.
- **cuda-lab** (written on the M1, not run yet):
  - `PROFILER=nsys` (default) runs `nsys profile --trace=cuda,osrt --output profiles/profile-<stamp> <binary> <flags>` and writes a `.nsys-rep`. `nsys analyze` on that file gives the rule-based findings; take the exact rule names from `nsys analyze --help` on the PC.
  - `PROFILER=ncu` runs `ncu --set full --launch-count 1 [--kernel-name <KERNEL>] --export profiles/profile-<stamp> <binary> <flags>` and writes a `.ncu-rep`. Useful kernel names: `integrate`, `integrate_mapped`, `gather_upload`, `read_pass`.
  - `CPU_BUILD=msvc` profiles `hmab-msvc.exe`.
- **Personal data:** recordings go to `<lab>/profiles/`, a directory of their own outside `results/`, and every lab's `profiles/` is git-ignored (`*/profiles/`, so a future lab is covered too). The M1's `.trace` contains:
  - the computer's name;
  - the device UUID;
  - the full paths of the processes running at the time, including the home directory.

  Recordings are not committed. A report that needs one shows a screenshot of the timeline, checked for those fields (AGENTS.md sections 1 and 4).

## Sources

- [NVIDIA: Vulkan Dos and Don'ts](https://developer.nvidia.com/blog/vulkan-dos-donts)
- [NVIDIA: DX12 Dos and Don'ts](https://developer.nvidia.com/dx12-dos-and-donts)
- [NVIDIA: Advanced API Performance series](https://developer.nvidia.com/blog/tag/advanced-api-performance)
- [NVIDIA GA102 architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf), for the FP16/FP32 throughput of consumer Ampere
