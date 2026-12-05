# Plan - step 3e: `--inflight N`, rounds in flight

Status: **approved by the user 2026-12-04; implemented and measured**: [findings_0412_1540.md](findings_0412_1540.md) (M1), [findings_0412_1640.md](findings_0412_1640.md) (PC), [findings_0412_1730.md](findings_0412_1730.md) and [findings_0412_1735.md](findings_0412_1735.md) (`inflight-wide`), vulkan-lab [findings_0412_2310.md](findings_0412_2310.md). The decisions at the end are taken as proposed. Written 2026-12-04 on the M1 side; step 3e of [findings_0412_1455.md](findings_0412_1455.md).

## Why

Every HMAB round today ends with the CPU waiting for the GPU (a fence per exchange). DirectDough's emulator does not work that way. About 20 submissions are in flight; the CPU waits only when it needs GPU-written data, about 2.7 ms per frame in total ([findings_0412_0005.md](findings_0412_0005.md#directdoughs-second-reply)). This is now the largest gap between the benchmark and his case. It also tests the thesis from a new side. The M1's lead rests on two things:
- no copies;
- a cheap exchange.

But the M1 also pays a fixed ~0.3-0.4 ms per exchange. Pipelining hides that cost, and it also forces a copy even on unified memory (below). Which of the two wins is open.

## The core problem: the CPU cannot write state the GPU is still working on

With N rounds in flight, the GPU integrates rounds g-1 ... g-N+1 over the whole state while the CPU prepares round g. A CPU write straight into that state races with the GPU, on UMA as on the PC: the result would depend on timing and the checksum would break. An emulator solves this by snapshotting the data a submission refers to, at submission time. So in this mode every variant stages its writes:

- **Staging ring:** N+1 host-visible buffers the size of the state (shared on the M1, pinned on the PC). Round g's CPU writes go into buffer g mod (N+1) at the same offsets as in the state. The existing `cpu_mutate` writes into that buffer unchanged.
- **Upload:** the existing `--upload gather` kernel copies the written ranges from the staging buffer into the state: the private buffer (M1 B), VRAM (PC C), the shared buffer (M1 A) or mapped host memory (PC D). Offsets are equal, so the gather kernel and its item list need no change.
- **Readback:** after round g's integrate, the GPU copies the readback prefix into a readback ring slot g mod (N+1). That is a blit on the M1 and a download into pinned RAM on the PC.
- **E (GPU only):** spawn, integrate and the count kernel stay on the GPU. The count after round g goes to `counters[g mod (N+1)]`.

Consequence, stated in advance: in this mode the M1's variant A also copies (a GPU scatter inside unified memory), because it can no longer write the live state. The M1 versus PC question becomes:
- a scatter and readback inside one DRAM, against the same over PCIe;
- plus each machine's fixed cost per submission.

## Semantics (identical in both labs, deterministic)

- Rounds are numbered globally, g = frame x rounds + r. The pipeline runs across frame boundaries. Frame time is the wall time per `rounds` rounds once the pipeline is full. Warmup frames fill it. The pipeline is drained before the checksum.
- The CPU's decision for round g is c_g = count of `pos.x > 0` over the readback prefix of S_(g-N), the state after round g-N's integrate (the initial state for g < N). The CPU waits on round g-N's completion, and only on it, right before computing c_g. That one wait also guarantees that staging buffer g mod (N+1) is free again.
- Round g on the GPU: gather round g's writes from staging into the state; integrate with center(c_g); copy the prefix into the readback ring.
- `--inflight 0` (the default) is today's synchronous mode, code path unchanged. There the count includes the round's own writes, and all existing results and checksums stay valid. With N >= 1 the count does not include the CPU's own later writes: the CPU sees GPU results N rounds late, which is the emulator's view [ASSUMPTION: that this is the right model of his title; his answer on readback ("blocks come back when the CPU touches them") supports it].
- Allowed with N >= 1: A, B or C with `--upload gather --download readback`, D and E. Rejected with exit code 2: `full` and `pages` (the host copy is never in sync in this mode) and `--track`. `--threads`, `--dispatches` and `--gpu-reads` work as before.
- Memory: (N+1) x state for staging. N is capped at 16 and the state at 64 MB in this mode (17 x 64 MB = 1.1 GB).

## Protocol and measurement

- CSV: new column `inflight`, part of the join key, in both labs (31 columns). `docs/hmab-protocol.md` gets a section on the mode.
- `make check`: every allowed variant ends with the same checksum for N = 1, 2 and 4, on M1 and PC alike. N = 0 rows are unchanged from today. Different N give different states, so the check also asserts that N = 1 and N = 4 differ.
- New preset `inflight`:
  - N in {0, 1, 2, 4, 8, 16};
  - workloads: 32 MB, 8 rounds, spans 64 KiB and 4 KiB, dirty 0.05 and 0.2, readback 0.05 and 0.25;
  - plus `latency` 1 MB with 32 rounds, where the M1's fixed cost per exchange dominated;
  - variants: A, B/C gather, D, E;
  - `--wait block` and `spin`.
- New timing columns are not needed: `wait_ms` becomes the time blocked on the old fence, which is DirectDough's "waiting for in-flight GPU writes".

## Predictions (written before measuring)

1. Both machines speed up from N = 0 to N = 1-2. The M1 gains more in `latency` 1 MB, where its fixed ~0.32 ms per exchange is most of the frame. Falsified if the M1 gains less than the PC there.
2. In `crossover`-like rows with a large state, the M1's lead over C narrows or flips at N >= 2: A now pays a scatter, and both hide the fence. Falsified if A's lead over C gather at N = 4 is as large as at N = 0.
3. Beyond N = 2-4 neither machine gains more than 10%. The GPU, or the CPU work of a round, becomes the limit. Falsified if frame time still falls by more than 10% from N = 4 to N = 16.

## Work, in order

1. metal-lab: the mode in `main.mm` (staging and readback rings, one command buffer per round, wait on round g-N), E's counter ring, checks, preset. Measured on the M1.
2. cuda-lab: the same, written on the M1 (one stream, an event per round); built, checked and measured on the PC by Codex. Cross-lab checksums for the `inflight` preset.
3. A report per side; the summary only after both.

Size: the largest protocol change since `--threads`; two to three sessions per lab.

## Decisions for the user

1. Staging for every variant, including the M1's A. This is the honest model, and it takes away the M1's no-copy advantage in this mode.
2. Count from GPU results N rounds late, without the CPU's own newer writes.
3. N = 0 stays the default, so all existing results stay valid.
4. Alternative, not proposed: model the emulator's tracking too (the CPU writes a host mirror, then copies the written ranges into staging). It can be added later as `--stage copy`.
