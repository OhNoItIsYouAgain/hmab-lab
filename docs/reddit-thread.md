# The Reddit thread this project started from

DirectDough is a pseudonym for the developer whose posts started hmab-lab: a Reddit user with a similar nickname who works on the memory bottleneck of an Xbox -> PC recompilation. No handle or thread link is kept in this repository. His three posts are below, verbatim and in order. The first came from a chat export, so its line breaks and list markers are restored; the words are his. The text stays with its author and is not covered by this repository's licenses.

What each post set in motion:
- **The original post** gave the numbers behind the workload: one memory pool on the Xbox against two on the PC, ~700 tracked memory blocks per frame, 32 MB copied when ~6 MB changed, a render thread that spins on the fence ([hmab-protocol.md](hmab-protocol.md), [findings.md](findings.md), where he is "the recomp author").
- **His first reply** proposed the CPU-GPU ping-pong this benchmark times ([work/findings_0312_2235.md](work/findings_0312_2235.md#context-who-directdough-is)).
- **His second reply** asked three questions (GPU reads over PCIe, copy granularity, write tracking with several threads) plus Resizable BAR. They became sections 3-5 of [summary.md](summary.md) and question 4 of [decision-map.md](decision-map.md) ([work/findings_0412_0005.md](work/findings_0412_0005.md#directdoughs-second-reply)).

## 1. The original post

> I've been working on the memory problem for over a week. When I saw they'd "solved" it, I was like "yeah right, mr. LARP." Now it's "oops, DMCA got us, we're stopping." Sure.
>
> I also tested their main claim, that imported pages are 10–40× slower. They aren't. Copies and reads run at about the same speed as normal driver memory (~52–56 GB/s). That was never the problem.
>
> Here's where the real bottleneck is (5090, 4K, DLSS Q, HW RT):
>
> The Xbox has one memory pool shared by the CPU and GPU. A PC has two, and the GPU reading system RAM is ~15× slower than reading VRAM. So the game's data has to live in VRAM, and the emulator keeps the two copies in sync every frame. That syncing, not GPU power, is what limits FPS:
>
> - Finding what the game wrote. We re-protect ~700 memory blocks a frame and catch the write faults. That's 7–11 ms of protection changes plus 10–15 ms of threads waiting on one global lock. We copy ~32 MB a frame when only ~6 MB actually changed.
> - One thread does the critical work. One big command list (~14k calls) takes 25–34 ms to translate on a single thread, while the other threads sit half-idle.
> - The game waits on us. GPU results have to be copied back into game memory before we signal the fence the game waits on. Its render thread spins until then, so every delay above lands straight in the frame time.
>
> At 8k+ draws a frame takes ~40 ms, and native 4K is only ~2 ms slower than DLSS. The GPU isn't the limit.
>
> Not solved, but chipping away at it: my fixed test route went from 22 to 31 FPS average.

## 2. His reply after hearing about this project

> Honestly, I'm really curious how it runs on a Mac, but I don't have one T_T. If you try it, I'd love to see the numbers.
>
> One catch, though: Apple Silicon already has unified memory, so the CPU and GPU share one pool, which is basically the Xbox setup. The problem should mostly disappear there. That makes the Mac a great control, not a repro.
>
> On the PC side, fractals won't show it, because that's pure GPU work. You need the CPU and GPU touching the same data every frame:
>
> - the CPU writes small scattered updates (a few MB) into a big buffer (~1 GB) in system RAM;
> - you find the dirty pages (GetWriteWatch, or VirtualProtect plus catching the faults) and upload only those to VRAM;
> - the GPU runs a particle step and writes results back;
> - the CPU waits for those results before the next frame.
>
> Time each step. My bet is that tracking the dirty pages and waiting for the readback eat the frame, not the GPU.
>
> Happy to DM more details if you want to feed it to your AI agent.

## 3. His answers to our questions

> Great writeup, and your read matches what we see: the win of UMA isn't bandwidth, it's not having to know what changed. Answers first, then what your results mean for us, and a few requests for the 3090 run.
>
> Setup: RTX 5090, 4K, ~30 FPS, 6-8k draws per frame. All numbers per frame.
>
> 1. Page/block sizes
> - We track 64 KiB blocks (write watch and guards), each with 16 x 4 KiB sub-bits (the Windows page). We went coarser on purpose: finer units made checking the big buffers cost more than the copies saved. Same lesson as your 311k-small-copies case.
> - Checking is the real cost, not copying: ~6,000 refresh checks a frame, ~5,600 of which copy nothing. Copies themselves are only ~1-1.5 ms a frame on the GPU, so PCIe bandwidth isn't our limit either.
>
> 2. GetWriteWatch vs VirtualProtect
> - GetWriteWatch: ~20 queries a frame, ~4.9 ms on the submitting thread, so ~0.2 ms per call over large ranges.
> - Guards (VirtualProtect + fault): ~5-10 us per fault plus re-protect, close to your macOS number. Now ~160-185 faults and ~700 guard toggles a frame, 7-11 ms summed over all threads.
> - On Windows the bigger cost was contention, not per-call latency. VirtualProtect seems to serialize on the process address-space lock: when our fault handler called VirtualQuery, each call waited ~0.15 ms, and fault handling cost 64.6 ms of thread time a frame. Without that query: 2.1 ms.
> - Our own guard lock is the next hotspot (texture threads waited up to ~27 ms a frame on it). Spinning 50 us before sleeping helped the tails a bit.
>
> 3. Readback before the fence
> - No full readback per round. GPU-written 64 KiB blocks stay GPU-side until the CPU touches one; then that block faults and comes back.
> - Keeping GPU-written data on the card cut pages compared from 40k to 14k a frame, and the merge from 16.5 to 4.6 ms.
> - No clean MB-per-frame figure for the readback part yet.
>
> 4. Spin or sleep
> - No per-round fence wait. It's pipelined, ~20+ submissions in flight; fence waits are SetEventOnCompletion + WaitForSingleObject (sleep). The round trip shows up as ~2.7 ms a frame of waiting for in-flight GPU writes.
> - Command count is now our main CPU limit, like your dispatch point: ~4.4 ms of submit-thread time per 1000 draws, 52-64k translated calls a frame.
> - Fixed sync costs are what hurt the tails: at ~29 FPS average our 1% low is only 13-16 FPS. Example: the title's own streaming thread polls I/O completion with Sleep(1) and notices 6-30 ms late.
>
> What your results suggest for us
> - Don't chase bandwidth: two copies cost 1.6x even on UMA, so faster transfers won't fix it.
> - Do what UMA does where we can: stop tracking blocks the title rewrites every frame, and let the GPU read them in place from system memory (title memory is already imported as a D3D12 heap the GPU can read). Keep tracking only for rarely written blocks.
> - When a block is mostly dirty, copy all of it instead of finding ranges.
>
> If you're up for it, three things on the 3090 would answer exactly our open questions:
> 1. Mapped zero-copy vs copy-to-VRAM for data the CPU rewrites every frame: at what size, and how many GPU reads per frame, does reading over PCIe start to lose?
> 2. The dirty fraction of a 64 KiB block at which copying the whole block beats copying the exact ranges.
> 3. GetWriteWatch (no faults) vs VirtualProtect traps on the same workload, with 1 vs several writer threads, to see the contention effect.
> Bonus: a Resizable BAR variant. We measured CPU writes into ReBAR as fine, but CPU reads at only ~0.10 GB/s, so anything that reads through BAR falls off a cliff.
>
> On code: the emulator I work on is patches on top of someone else's project, and that code isn't mine to redistribute. But I'm happy to write a small standalone sample of our tracking scheme (64 KiB blocks, write watch + guards) if it helps your harness.
>
> Looking forward to the PC numbers, and nice touch writing the predictions down first.
