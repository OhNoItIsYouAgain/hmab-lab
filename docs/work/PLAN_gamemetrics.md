# Plan - workload metrics from real games, and `--trace` to replay them

Status: **proposed 2026-12-05 on the PC side; not approved, nothing measured.** Steps are not scheduled until the user decides the points at the end. The status table of the newest report in [work/](.) tracks it as "game metrics".

## Why

Every HMAB workload is synthetic. The CPU writes random spans of one fixed size, a fixed share of the state, a fixed number of times per frame, and reads back a fixed prefix. The decision map ([../decision-map.md](../decision-map.md)) shows that the best strategy depends on exactly these parameters:
- how much is written and in what spans;
- how much is read back;
- how often the CPU waits;
- how many threads write;
- how often the GPU passes over the data.

Whether a game or a scene sits where the map says gather, F or zero-copy is therefore an empirical question. No real workload has been measured yet. DirectDough's posts give per-frame totals ([../reddit-thread.md](../reddit-thread.md)), not distributions.

This plan has two parts:
1. Measure those parameters in real software. There are three sources, in rising order of effort and of relevance.
2. Feed what is measured back into the benchmark as a trace that the labs replay. A trace is a list of written ranges per exchange, with all variants run on it.

## What to measure

| HMAB parameter | Observable in a game | Tool |
|---|---|---|
| `--state-mb` | size of the memory the CPU writes and the GPU reads (mapped buffers, upload heaps; guest memory in an emulator) | GFXReconstruct, emulator counters |
| `--dirty`, `--span` | bytes the CPU writes between two submissions; the number and lengths of the ranges | GFXReconstruct page guard, refined to bytes (below); emulator invalidation counters |
| `--rounds` | fence waits by the CPU per frame | Nsight Systems, GPUView |
| `--readback` | bytes copied GPU -> CPU per frame (readback heaps, `HOST_CACHED` maps; render-target resolves in an emulator) | Nsight Systems, emulator counters |
| `--gpu-reads`, `--dispatches` | draws and dispatches that read a freshly written buffer; draws and dispatches per frame | RenderDoc or Nsight Graphics (resource usage), GFXReconstruct |
| `--threads` | threads that write mapped memory | Nsight Systems (CPU sampling), ETW |
| `--wait`, `--inflight` | whether the waiting thread spins or sleeps; frames or submissions in flight | Nsight Systems, GPUView |
| bus traffic | PCIe RX / TX bytes per frame | Nsight Systems GPU metrics |
| shader character | loads and stores per shader; L2, DRAM and system-memory traffic per draw; memory-bound or compute-bound | Nsight Graphics GPU Trace; static count over DXIL / SPIR-V |

System-memory traffic per draw answers directly whether a shader reads host memory over PCIe (zero-copy). The static count over shaders also tests the hypothesis from the project's origin, that recompiled shaders are "unwound" and move far more memory.

## Sources

### A. Native PC games, unmodified (baseline)

- **What to run:** Nsight Systems 2024.5.1 (installed; cuda-lab's `make profile PROFILER=nsys` uses it) with `--gpu-metrics-device`, over 10-20 s of a fixed scene.
- **What it gives:**
  - per-frame PCIe bytes in both directions;
  - API calls (`Map`, `CopyBufferRegion`, `vkQueueSubmit`, `vkCmdCopyBuffer`);
  - fence waits and the threads that wait;
  - frame times.
- **Output:**
  - `tools/nsys_stats.py` turns the `nsys stats` exports into one CSV row per frame, in `gamemetrics/results/`;
  - the `.nsys-rep` stays local, like any profile (paths and device identifiers).
- **Limits:**
  - Games with anti-cheat refuse the injection; single-player games only.
  - GPU metrics on GeForce need performance-counter access for non-admin users. That is a driver setting for the user to change, not for an agent.
- **Expected [ASSUMPTION]:** a native engine is designed for two memories and keeps the problem small:
  - a few to tens of MB uploaded per frame, mostly whole buffers rewritten;
  - nearly nothing read back beyond queries;
  - 1-3 submissions per frame with 2-3 frames in flight.

  In HMAB terms that is the low-dirty, in-flight corner, where gather and F both win easily. If so, native games are the reference point, not the evidence.

### B. GFXReconstruct capture: the write pattern

- **What it does:** the LunarG Vulkan SDK 1.4.363.1 already contains the GFXReconstruct layer, `gfxrecon-convert` (JSON / JSONL) and `gfxrecon-info`.
  - With page guard on (`GFXRECON_PAGE_GUARD_*`), the layer protects mapped memory and records the written pages as fill commands before each submission. That is the same mechanism as HMAB's `--track mprotect`.
  - The capture therefore holds, per submission, which pages of which mapped allocation changed, with their new contents.
- **What to run:** a Vulkan game, or an emulator with a Vulkan backend, captured for a few hundred frames. D3D12 capture needs GFXReconstruct's separate D3D12 build, a download.
- **Tool `tools/trace_from_gfxr.py`** (standard library only):
  - reads the JSONL;
  - keeps a shadow copy of every mapped allocation;
  - compares each fill with the shadow, so page-granular fills become exact changed byte ranges;
  - writes them as an HMAB trace (format below), plus a summary CSV per frame: bytes written, ranges, histogram of range lengths, submissions, threads.
- **Output:**
  - the summary CSV and traces in `gamemetrics/`, as in [Trace storage](#trace-storage-decided-2026-12-05);
  - never the capture: it contains the game's assets.
- **Check before relying on it [UNVERIFIED]:**
  - whether `gfxrecon-convert` emits the fill commands with offsets and data;
  - how page guard behaves with persistently mapped memory (`page_guard_persistent_memory`).

### C. An open-source console emulator: the console-shaped pattern

- **Why:** this is where DirectDough's problem lives. An emulator of a unified-memory console has to:
  - find what the guest CPU wrote (page protection, invalidation of buffer and texture caches);
  - copy it to VRAM;
  - bring GPU-written data, such as resolved render targets, back into guest memory.
- **What to add:** counters per guest frame:
  - invalidated ranges with offset and length;
  - uploads and their sizes;
  - readbacks and their sizes;
  - fence waits;
  - the threads involved.

  These are written as an HMAB trace directly; no capture tool is needed.
- **Candidate:** Xenia (Xbox 360; D3D12 and Vulkan backends; BSD licence). Its guest memory is shared between the CPU and GPU emulation with write watches. Whether its existing GPU trace dump already records memory writes is to be checked [UNVERIFIED].
- **Limits:**
  - games only from the user's own discs;
  - the emulator's source is a download;
  - our patch is kept as a patch file in `gamemetrics/`, never their code.

### D. DirectDough's own log (cheapest, most relevant)

His emulator is the case the benchmark was built for. A short request:
- one CSV row per frame for a fixed route;
- blocks written, with a histogram of their fill (4 KiB sub-bits set per 64 KiB block);
- blocks checked and blocks copied;
- blocks read back;
- submissions in flight;
- writer threads.

That would place his game on the decision map without any capture. Some of it is in his second post already. Sending it is the user's call; the text can be drafted on request.

## `--trace FILE`: replaying a measured pattern

A protocol change: all three labs together, plus [../hmab-protocol.md](../hmab-protocol.md).

**File format `hmab-trace v1`:** CSV with LF line endings. Comment lines start with `#`. The first comment carries `key=value` metadata.

```
# hmab-trace v1 state_bytes=33554432 rounds_per_frame=4 source=gfxr:sceneA
round,kind,offset,bytes
0,w,4096,256
0,w,81920,4096
0,r,0,1048576
1,w,8192,512
...
```

- **`round`:** the trace's own exchange index, from 0 to T-1.
- **`kind`:**
  - `w`: a range the CPU writes in that exchange; overlaps are allowed and merge as slot collisions do now;
  - `r`: the readback prefix length for that exchange, at most one per round, 0 if absent.
- **Alignment:** writers round `offset` down and `offset + bytes` up to the 32-byte particle. `offset + bytes` must not exceed `state_bytes`.
- **Replay:**
  - global round g = frame x rounds + r plays trace round g mod T;
  - `--trace` replaces `--state-mb`, `--rounds`, `--dirty`, `--span` and `--readback`, and every other flag works as now;
  - the values written stay the deterministic spawn values of the particle index and the global round, so every lab and variant must end in one checksum, as today.
- **CSV schema:** new columns `trace` (file name) and `trace_sha256` (first 16 hex digits). Empty without `--trace`.
- **Check:** `tools/trace_synth.py` writes, for a synthetic configuration, exactly the ranges the built-in generator produces. `make check` then requires `--trace` on that file to give the synthetic run's checksum in every variant, which tests the replay path in each lab.
- **Storage:** see [Trace storage](#trace-storage-decided-2026-12-05).
- **Preset `trace`:** every variant over every trace in `gamemetrics/traces/`, both wait modes, N = 0 and 4. `make decide` gains the traces as workloads, so the map is checked against real patterns.

## Trace storage (decided 2026-12-05)

A trace holds only offsets and lengths, no game data, but its size depends on how scattered the writes are. One row is ~20 bytes:

| Case | Ranges per frame | 300 frames as CSV |
|---|---:|---:|
| native game rewriting a few whole buffers [ASSUMPTION] | tens to hundreds | under 1 MB |
| DirectDough's game, ~400 copied 64 KiB blocks | ~400 blocks, more ranges inside them | a few to tens of MB |
| the most scattered synthetic row | ~126,000 | ~750 MB |

Rules:
- **A committed trace is an excerpt of at most 60 frames.** Captures can be longer; the excerpt is cut from them. The benchmark loops over a trace anyway, so 60 frames carry the pattern, but not variation over longer stretches. The summary CSV covers the whole capture and shows how representative the excerpt is.
- **It is committed gzipped (`.csv.gz`) if that is at most 5 MB.** A larger excerpt stays local, and the report says so and gives its sha256. Its summary CSV is still committed.
- **The summary CSV is always committed.** It has one row per frame and a histogram of range lengths per trace.
- **Revisit both limits after the first real trace.** The gzip ratio of a trace is an estimate until then.
- **The labs read plain CSV.** The Python sweep script and `make run` decompress a `.csv.gz` into the build directory first.

## Work, in order

| Step | Machine | What |
|---|---|---|
| 1 | PC | Source A on 2-3 native games; `tools/nsys_stats.py`; report |
| 2 | PC | Source B on one Vulkan title: check the convert output, write `tools/trace_from_gfxr.py`, summary CSV and first traces; report |
| 3 | both | `--trace` in metal-lab, cuda-lab and vulkan-lab, `trace_synth.py`, the `make check` case; protocol change |
| 4 | both | Preset `trace` on the traces from step 2 (and from C or D when available); decision map against them |
| 5 | PC | Source C, if the user wants the console-shaped pattern beyond what D gives |

Steps 1 and 2 need no protocol change and can start once the user decides points 1-3 below (point 4 is decided). Step 3 waits for at least one trace from step 2 or from D, so the format is fixed against real data.

## Decisions for the user

1. Which games or scenes: owned, single-player, no anti-cheat. Native D3D12 games need the D3D12 build of GFXReconstruct for source B; Vulkan games do not.
2. Performance-counter access for non-admin users in the NVIDIA driver (needed for GPU metrics in A). The user changes it, or the agent runs nsys elevated only if the user says so.
3. Downloads, each asked for when needed: GFXReconstruct D3D12 build, RenderDoc or Nsight Graphics (shader statistics), Xenia source (C).
4. ~~Trace size in git~~: decided 2026-12-05, see [Trace storage](#trace-storage-decided-2026-12-05).
5. Whether to send DirectDough the request in D.
