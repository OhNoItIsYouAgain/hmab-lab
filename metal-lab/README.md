# metal-lab

HMAB on Apple Silicon (Metal). The workload contract, variants and CSV format are defined in [../docs/hmab-protocol.md](../docs/hmab-protocol.md); background in [../docs/reddit-thread.md](../docs/reddit-thread.md).

A single M1 can measure two things that cannot be separated on a PC:

- **A `uma`** - one shared buffer, as UMA allows,
- **B `dual`** - the same work under discrete-GPU discipline (host copy + private GPU copy + copies every round),
- **E `gpu`** - everything on the GPU, the baseline.

The A-B difference is the pure cost of keeping two copies, with no hardware difference in between.

## Requirements

macOS on Apple Silicon, Xcode with the Metal toolchain (`xcrun metal`), Python 3 (standard library only) for the sweep script.

## Usage

```sh
make                      # build/hmab + build/hmab.metallib
make check                # invariant: every variant -> the same checksum
make sweep PRESET=ab      # ab|rounds|state|recomp|dispatches|crossover|latency|blockfill|tracking|gpureads|gather|inflight|inflight-wide
make sweep-all            # all presets in a row
make usecase USECASE=scattered   # the shared-buffer path of that workload; cuda-lab runs the copy-per-range path
make help                 # all program flags
make run ARGS="--variant uma --state-mb 64 --rounds 8"
make run ARGS="--variant dual --upload pages --track mprotect --state-mb 32 --dirty 0.1875 --span 8192"
make clean                # removes build/
```

The same targets work from the repository root (`make check`, `make run ARGS=...`).

## First measurements (Apple M1, 8-core GPU, 16 GB, 2026-12-03)

Full data: `results/*.csv`. Defaults: `--work 16 --dirty 0.2 --span 256 --readback 1`.

**`ab`** - 64 MB state, 8 exchanges per frame (times in ms per frame):

| Variant | Frame | CPU | Encode | GPU | Copies per frame |
|---|---:|---:|---:|---:|---|
| A uma | 63.8 | 40.8 | 0.2 | 19.0 | - |
| B dual full | 103.5 | 42.1 | 0.5 | 57.2 | 512 MB each way |
| B dual spans | 344.5 | 40.3 | 216.4 | 72.5 | 93 MB, 311k commands |
| B dual pages (soft) | 103.4 | 41.8 | 0.5 | 57.9 | 512 MB (16 KB pages cover everything) |
| B dual pages (mprotect) | 266.5 | 205.5 | 0.5 | 60.4 | as above + 32768 write faults |
| E gpu | 29.1 | - | 0.1 | 29.7 | - |

**`rounds`** - 32 MB, `retained` (E / variant) as exchanges per frame go 1 -> 32: A 0.50 -> 0.41, B full 0.29 -> 0.24, B spans 0.09 -> 0.08.

What this means on this hardware:

1. **Two copies cost ~1.6-1.7x frame time even on UMA** (A vs B full, at every exchange count). A blit copy on M1 reaches ~26 GB/s (~52 GB/s of memory traffic), so 64 MB both ways is ~4.8 ms per round.
2. **Exact copies lose to full copies** when writes are scattered: 256-byte spans produce hundreds of thousands of blit commands at ~0.7 us of encoding each. 5x fewer bytes are copied, yet the frame takes 3.3x longer. Same mechanism as "one thread translates 14k calls" in the recomp report.
3. **Write tracking with mprotect costs ~5 us per page fault.** With scattered writes and 16 KB pages every page gets dirty, so nothing is saved on copying and only the fault cost remains.
4. **`recomp`** (32 MB, ~6 MB changed in ~700 blocks of 8 KB, 8000 dispatches): all variants land in 25-37 ms because 8000 dispatches dominate (~2.5 us of GPU time per dispatch on M1). Pages + mprotect: 640 faults, +5 ms of CPU.
5. About 0.5 ms per round passes between commit and the end of GPU work beyond the GPU time itself (`wait_ms - gpu_ms`) - the cost of synchronization alone.

Unexplained [UNVERIFIED]: in the `dispatches` preset the CPU time of variant A grows with the dispatch count (9 -> 25 ms) although the CPU work is the same. Possibly the CPU clocks down while waiting long for the GPU; not checked.

## Limitations

- CPU logic is single-threaded by default (like the bottleneck in the report); `--threads N` splits the CPU's writes (`tracking` runs 1-8 threads). Multi-threaded command encoding is not measured.
- `--upload spans` encodes one blit per range; `--upload gather` copies the same ranges with one compute kernel per round (`docs/work/findings_0412_1205.md` for the PC side).
- Results depend on power state and temperature; measure on AC power with no other load.
