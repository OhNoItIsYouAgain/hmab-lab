# Idea: a "living world" on the GPU, data-oriented on the CPU

A side note, not a result. It records an idea that came up next to this project and what HMAB already says about it. The architecture claims below are summarised from an AI chat answer (Polish, not kept in the repository) and are **not verified** unless a measurement from this repository is cited next to them.

## The idea

A world with tens of thousands of moving things (crowds, particles, vegetation) does not fit the classic split "the CPU computes the world, the GPU draws it": every frame the CPU would have to send the new state to VRAM and issue thousands of draw calls. The proposed split:

- **What is parallel and simple lives on the GPU** - crowd motion, wind on grass, particle collisions, fluids - as compute shaders over buffers that stay in VRAM. The GPU also decides what to draw (GPU culling writing an indirect draw list), so neither the state nor the visibility decision goes back to the CPU.
- **What branches lives on the CPU** - NPC decision trees, economy, story - in data-oriented layout (contiguous arrays, as in Unity DOTS/ECS or Unreal Mass Entity), and only a small buffer of changes goes to the GPU.

## Where a browser fits

- Three.js has a `WebGPURenderer` next to the old `WebGLRenderer`; node-based shaders (TSL) compile to WGSL.
- WebGPU is the browser API modelled on Vulkan, Metal and D3D12. The browser translates it to the native API: Vulkan on Linux and Android, usually D3D12 on Windows, Metal on macOS. JavaScript never talks to the GPU driver directly.
- [UNVERIFIED] Native projects copy the Three.js API on top of plain Vulkan (the chat named one, "three.c3"; not checked).

Consequence for anything measured here: in a browser the CPU-GPU exchange goes through one more layer (WebGPU validation and the browser's GPU process). HMAB does not measure that layer.

## What HMAB already measured that bears on it

- **Keeping the state on the GPU is the single biggest lever.** Variant E runs the CPU's part of the workload as GPU kernels and synchronizes once per frame instead of once per exchange ([hmab-protocol.md](hmab-protocol.md#variants)). In `crossover` (32 MB, 8 exchanges per frame) E takes 0.83-1.83 ms per frame on the RTX 3090 and 9.7-15.8 ms on the M1, against 3.9-46 ms for the PC variants that exchange with the CPU (`cuda-lab/results/crossover-20261204-075124.csv`, `metal-lab/results/crossover-20261203-235211.csv`). This is a different execution schedule, not the same work done faster, which is exactly the point of the idea.
- **Sending only the changes works while the changes are small, and finding them is the expensive part.** Copying only the written ranges beat the M1 while the CPU wrote and read back less than about the whole state per exchange ([summary.md, section 1](summary.md#1-how-the-transfer-strategy-changes-frame-time)). Tracking writes by page faults stops scaling at 2-4 threads; `GetWriteWatch` scales ([section 5](summary.md#5-finding-what-changed-is-the-expensive-part)). An engine that knows what it changed (an ECS change list) avoids that cost entirely; an emulator cannot.
- **A change list built the data-oriented way is cheap.** Building the list of changed ranges by sorting the written slots cost up to 26.5 ms per frame on the PC and 13 ms on the M1. A bitmap of written slots, one bit per slot in a contiguous array scanned once from run edge to run edge, builds the same ranges in 1-2 ms ([findings_0412_1520.md](work/findings_0412_1520.md), [findings_0412_1620.md](work/findings_0412_1620.md)). It is one building block of the "send only a minimal change buffer" half of the idea, not the idea itself. DirectDough's 64 KiB blocks with 4 KiB sub-bits use the same technique.
- **Copy coarsely, depending on the API.** Thousands of small CUDA or Metal copy calls cost more than the bytes ([section 4](summary.md#4-copy-coarsely)), so there a change buffer should be packed into few large uploads. Moved by one gather kernel per round (CUDA or Metal), or as regions of one Vulkan copy, a range costs under 0.1 us ([findings_0412_1100.md](work/findings_0412_1100.md#q3-cost-per-copy-range-plan-path-d), [findings_0412_1455.md](work/findings_0412_1455.md)).
- **Command count is its own cost.** At 1,000 dispatches per exchange the M1 lost 1.5x to the PC ([findings.md, H7](findings.md#h7-dispatch-count-is-its-own-cost-axis-short-gpu-bursts-pay-more-on-m1)), and DirectDough's emulator is limited by ~4.4 ms of submit time per 1,000 draws. Indirect drawing removes those commands from the CPU, which is the part of the idea most directly supported by the data here.
- **Unified memory removes the copy, not the synchronization.** On the M1 a fixed ~0.3-0.4 ms per CPU-GPU exchange dominated small states ([summary.md](summary.md#cases-where-the-pc-was-faster)). Fewer exchanges per frame matter on both architectures.

## Claims from the chat that this repository contradicts or does not support

- "The GPU is idle 80% of the time" - no measurement here; in HMAB the GPU's share depends entirely on the workload and the variant.
- "Send the change buffer through ReBAR" - DirectDough measured CPU writes into ReBAR as fine but CPU reads at ~0.10 GB/s, so ReBAR suits a write-only upload path, not anything the CPU reads back. HMAB measured it later as vulkan-lab variant F: it wins while little is read back or with rounds in flight, with one writer thread or small spans ([decision map, question 4](decision-map.md)).
- "The CPU computes the logic of hundreds of thousands of entities in a fraction of a millisecond" - plausible for simple per-entity updates in contiguous arrays, untested here; HMAB's CPU phase on 32 MB takes milliseconds.

## Possible experiments, if this becomes a direction

1. **A WebGPU lab** next to metal-lab, cuda-lab and vulkan-lab, running the same workload contract in a browser (`common/hmab_spec.h` ported to WGSL), to measure what the browser layer adds to each exchange. Same checksums as the native labs.
2. **An indirect-draw preset**: the GPU culls and writes its own draw list against a CPU that issues N draws per frame, to put a number on the draw-call argument.
3. **A change-list variant**: the CPU knows exactly what it wrote (ECS style), packs it into one buffer and uploads it in one command - the native-engine counterpart of the emulator's tracking path.
