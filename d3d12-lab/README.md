# d3d12-lab: one diagnostic, not a lab

**Status: test only.** This folder holds a single D3D12 measurement, not an HMAB lab. It does not implement the workload contract ([../common/hmab_spec.h](../common/hmab_spec.h), [../docs/hmab-protocol.md](../docs/hmab-protocol.md)): no frames, rounds, readback phase, presets or sweeps, and its results are not joined with the three labs. A full D3D12 lab is decided only if this test shows it is worth it ([../docs/work/findings_0712_1502.md](../docs/work/findings_0712_1502.md)).

## The question

How much does one `ID3D12GraphicsCommandList::CopyBufferRegion` cost? A D3D12 call copies exactly one range. Vulkan copies many ranges with one `vkCmdCopyBuffer` and pays ~0.03-0.04 us per region in the frame; CUDA pays ~1.5-2.5 us per `cudaMemcpyAsync` ([findings_0412_1100.md, Q3](../docs/work/findings_0412_1100.md#q3-cost-per-copy-range-plan-path-d)). A known D3D12 port issues one `CopyBufferRegion` per range its game announces, so the answer says whether such a port is limited by the number of copies.

## The test

`diag/d3d12copy.cpp` copies the ranges of cuda-lab's rebar blockfill grid (the "spans" paths of Q3, so the numbers line up with CUDA's and Vulkan's) from an `UPLOAD` heap buffer (system RAM) into a `DEFAULT` heap buffer (VRAM):

| Path | What |
|---|---|
| `copyq-spans` | one `CopyBufferRegion` per merged range, on a COPY queue (as the port) |
| `direct-spans` | the same on a DIRECT queue |
| `copyq-blocks` | one `CopyBufferRegion` per run of dirty 64 KiB blocks |
| `gather-spans` | one compute dispatch that copies every range (4 KiB items, one thread group each) |

Times: CPU recording, CPU issue (to `ExecuteCommandLists` + `Signal`), end to end (to the fence), and GPU timestamps, each also per command. Every row's warmup is checked range by range against the source. Details are in the source's header comment.

## Run it

Windows only: Visual Studio Build Tools with clang-cl and the Windows SDK, Python 3. The CPU phase is cuda-lab's (`cuda-lab/src/cpu_phase.cpp`, flags from `cuda-lab/cpu-flags.txt`).

```sh
make diag LAB=d3d12-lab              # build + grid -> d3d12-lab/results/diag-d3d12copy-<stamp>.csv + .json
make diag LAB=d3d12-lab STEP=info    # adapter, driver, queue features
```

Without make: `d3d12-lab/build.ps1 -Action diag [-Step info]`. The other common target names (`run`, `check`, `sweep`, ...) exit with a note.
