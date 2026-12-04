# Results in plain words

What two machines - an Apple M1 (8-core GPU, unified memory) and a PC with an RTX 3090 (separate RAM and VRAM over PCIe 4.0) - tell us about CPU and GPU sharing one state. Every number here comes from the raw results in `metal-lab/results/` and `cuda-lab/results/`; the figures are drawn from them by `make figures`, and [figures/data.md](figures/data.md) lists every plotted value with its source file. The run-by-run reasoning, including the dead ends, is in [work/](work/) (newest report first).

How to read the numbers: a difference under 10% is a tie (machines drift a few percent between sessions); "frame" is one simulated frame of the benchmark, made of one or more CPU-GPU exchanges.

## 1. Who wins depends on whether the PC has to mirror memory

<p align="center"><img src="figures/crossover.svg" width="900"></p>

In each exchange the CPU rewrites part of a shared 32 MB state and reads part of it back, then the GPU steps a particle simulation over all of it. The PC can do this two ways:

- **Mirror everything** - copy the whole state to VRAM and back every exchange. This is what an emulator of a unified-memory console has to do when it cannot know what the game changed. The M1 is faster in 11 of 12 cases and level in the twelfth when the CPU sleeps while waiting (1.08-1.61x), and faster in all 12 when it spins (1.56-2.09x).
- **Copy only what changed** - what a native program can do because it knows. Now the PC wins while the CPU touches little of the state: up to 4.2x faster when the CPU touches 5% per exchange. The break-even sits where the CPU writes and reads about the whole state per exchange (100-120%) when the CPU sleeps, and around half of it when it spins.

The RTX 3090 runs the GPU-only version of the same workload 11x faster than the M1. When the PC mirrors the state, none of that advantage survives; when it copies only what changed, it shows while the CPU touches little.

Across every preset where both exist, the mirroring PC loses to or ties with the M1 in 42 of 43 comparisons (crossover, `rounds`, `ab`, `recomp`, `dispatches`; both wait modes where measured). The exception is below.

### Where the PC wins for other reasons

Three cases where the PC beats the M1 even without knowing what changed. None of them is about the memory architecture, and each traces back to a cost measured separately:

- **Many GPU dispatches per exchange.** With the GPU step split into 1,000 dispatches per exchange (`dispatches`, 32 MB, 4 exchanges), the mirroring PC is 1.5x faster than the M1 (32.6 vs 50.5 ms): after every wait the M1's GPU runs its short bursts slower (30.2 ms of GPU time, more than the 18.5 ms of the entire GPU-only frame). At 4,000-16,000 dispatches both are dispatch-bound and level. Cause: [findings.md](findings.md) H7, [work/findings_0312_2340.md](work/findings_0312_2340.md).
- **A tiny state exchanged many times.** At 1 MB and 32 exchanges per frame (`latency`) the PC working in host memory is 2.7x faster (4.6 vs 12.4 ms): the M1 spends 0.39 ms per exchange, of which its GPU works 0.07 ms; the rest is a fixed per-exchange cost. At 4 MB they are level.
- **Scattered small CPU writes.** In `blockfill` with 256-byte writes into 20-90% of the state, the PC working in host memory is up to 1.6x faster (23.5 vs 38.1 ms at 90%) - entirely in the CPU phase: the PC's performance core does these scattered writes 2.2-2.4x faster than the M1 ([work/findings_0312_2350.md](work/findings_0312_2350.md)), while the M1's GPU time stays at ~5 ms.

## 2. How the CPU waits changes the answer

A CPU thread that sleeps until the GPU finishes wakes up slower: on the M1 the next CPU phase starts with a penalty of ~0.4-0.5 ms per exchange, and spinning instead of sleeping shortens M1 frames by 12-36%. The PC's copy path hardly notices the difference (5-8%). So with spinning on both machines the M1 wins more cases, with sleeping the PC does. Which one is right depends on what is modelled: a game's render thread spins on its fence, the emulator DirectDough works on waits by sleeping. Details: [work/findings_0312_2340.md](work/findings_0312_2340.md), [work/findings_0412_0005.md](work/findings_0412_0005.md).

## 3. Read data in place or copy it first?

<p align="center"><img src="figures/gpureads.svg" width="900"></p>

Data the CPU rewrites every frame, read by the GPU N times per frame:

- **On the PC, copy it to VRAM** whenever the GPU reads it more than once or it is larger than ~1-4 MB. Reading it over PCIe ("zero-copy") costs a full bus pass per read, 23-25 GB/s against 630-770 GB/s from VRAM, and loses from the first read at 4 MB and up (1.19-1.27x). It only ties at 1 MB read once.
- **On the M1 the gap is small but real**: the GPU reads CPU-written shared memory 1.1-1.9x slower than a private copy, so copying pays off after about 4-8 reads per frame. Unified memory removes the copy, not the cost of reading memory the CPU just wrote.

Details: [work/findings_0412_0845.md](work/findings_0412_0845.md) (M1), [work/findings_0412_0850.md](work/findings_0412_0850.md) (PC).

### When zero-copy does pay - and how easily it breaks

- **Where the GPU passes over the data once per exchange and the CPU writes scattered bytes and reads everything back, zero-copy is the PC's best path and as fast as unified memory.** In the `rounds` workload (32 MB, 256-byte writes, full readback, 1-32 exchanges per frame) the PC reading and writing host memory directly is within 4% of the M1 in all six cases when the CPU sleeps, within 6% when it spins, and 1.16-1.25x faster than the PC mirroring the state; with a 64 MB state it is level with the M1 too (67.5 vs 64.0 ms). In the crossover workload above it changes no verdict: each GPU pass costs it a fixed trip over PCIe (~2.3 ms at 32 MB), so copying only the changes stays ahead.
- **The way the GPU writes host memory matters more than the bus.** Our first zero-copy kernel wrote each 32-byte particle as two 16-byte halves; over PCIe that ran at ~1 GB/s and made zero-copy look 10-20x worse than it is. Writing whole 512-byte runs per warp instruction brings it to ~28 GB/s, the bus rate. The compiler can bring the bad pattern back silently: a plain `a ? b : c` before the store became two half-warp stores, and only the machine code showed it. Details: [work/findings_0412_0810.md](work/findings_0412_0810.md).

## 4. Copy coarsely

<p align="center"><img src="figures/blockfill.svg" width="760"></p>

When only parts of a 64 KiB block changed, copying exactly the changed bytes means one copy command per range, and commands cost far more than bytes (about 1.3 us per range on the M1, 2.4 us on the PC). With writes of a few hundred bytes, copying the whole block wins at any fill - up to 4x on the M1 and 12x on the PC. With 4 KiB writes the break-even is at 5-10% of the block. Copying everything in one command is often faster than copying 5x fewer bytes in thousands of commands. Details: [work/findings_0412_0005.md](work/findings_0412_0005.md), [work/findings_0412_0130.md](work/findings_0412_0130.md).

## 5. Finding what changed is the expensive part

<p align="center"><img src="figures/tracking.svg" width="900"></p>

To copy only changed blocks, a program has to find them. The classic way - protect the memory and catch the CPU's write faults - costs 5-8 us per fault on the M1 and 2-9 us on the PC, and it does not parallelize: with more writer threads the cost falls only until 2-4 threads and rises again at 8, on both machines. Windows' `GetWriteWatch` takes no faults, keeps scaling with threads and is the cheapest in every case (9.1 ms per frame on one thread down to 2.3 ms on eight, against 8-31 ms for write faults). Details: [work/findings_0412_0730.md](work/findings_0412_0730.md) (M1), [work/findings_0412_0830.md](work/findings_0412_0830.md) (PC).

## 6. What did not decide it

- **GPU compute.** 11x more on the PC, irrelevant once the CPU and GPU exchange data.
- **A faster bus, on its own.** Bandwidth matters through volume: mirroring 32 MB both ways costs ~2.6 ms per exchange at 25 GB/s, ~20 ms over the eight exchanges of a crossover frame - most of the mirroring PC's frame time. What cuts it is moving less (copy only what changed, coarsely), not a faster bus; and small copies, write faults and waits cost more than the bytes they move.
- **The CPU, once compiled fairly.** MSVC builds of the CPU phase ran 4.3x slower than clang builds of the same source (no hoisting, no vectorization); with clang on both sides the M1 and the PC's performance core are within 1.2-2.3x of each other, each winning different workloads ([work/findings_0312_2350.md](work/findings_0312_2350.md)).

## Caveats

- One machine of each kind. An M1 is the smallest Apple Silicon chip; newer chips have more memory bandwidth and GPU cores, and newer PCs have PCIe 5.0.
- The workload is synthetic: a particle simulation whose CPU and GPU steps are tuned to expose the cost of sharing state, not to mimic one game. The contract is in [hmab-protocol.md](hmab-protocol.md).
- Results come from many single runs; repeated runs of the same configuration differ by a few percent, more for dispatch-bound presets.
- The predictions written down before the PC measurements, and how they fared, are in [findings.md](findings.md) and the reports in [work/](work/).
