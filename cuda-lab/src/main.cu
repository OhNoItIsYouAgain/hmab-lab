// HMAB NVIDIA implementation. Workload values come exclusively from hmab_spec.h.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include <cstdarg>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "hmab_pool.h"  // hmab_align_slots: thread ranges on tracking page boundaries
#include "hmab_ranges.h"
#include "hmab_spec.h"
#include "cpu_phase.h"  // Particle and the CPU half of the contract (separate host compiler)
static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

enum class Variant { Dual, ZeroCopy, Gpu };
enum class Upload { Full, Spans, Pages, Gather };
enum class Download { Full, Readback };
enum class Track { Soft, Mprotect, Writewatch };
enum class Wait { Block, Spin };

static const char* kVariantNames[] = {"dual", "zerocopy", "gpu"};
static const char* kUploadNames[] = {"full", "spans", "pages", "gather"};
static const char* kDownloadNames[] = {"full", "readback"};
static const char* kTrackNames[] = {"soft", "mprotect", "writewatch"};
static const char* kWaitNames[] = {"block", "spin"};

static constexpr size_t kMB = 1024 * 1024;

struct Config {
    Variant variant = Variant::Dual;
    Upload upload = Upload::Full;
    Download download = Download::Full;
    Track track = Track::Soft;
    Wait wait = Wait::Block;
    double state_mb = 64;
    int rounds = 8;
    int work = 16;
    double dirty = 0.2;
    size_t span = 256;
    double readback = 1.0;
    size_t page = 16384;
    int dispatches = 1;
    int threads = 1;
    int gpu_reads = 1;
    int inflight = 0;
    int frames = 60;
    int warmup = 10;
    bool csv = false;
    bool csv_header = false;
    bool verify = false;
};

// Derived sizes; the state is a whole number of span-aligned slots.
struct Shape {
    uint32_t span_particles;
    uint32_t slots;
    uint32_t particles;
    size_t bytes;
    uint32_t spans;     // spans written per round
    uint32_t readback;  // readback prefix in particles
    uint32_t align_slots;  // thread slot ranges start on tracking page boundaries
};

struct FrameStats {
    double frame_ms = 0, cpu_ms = 0, track_ms = 0, encode_ms = 0, wait_ms = 0, gpu_ms = 0;
    double up_bytes = 0, down_bytes = 0, copy_cmds = 0, faults = 0;
};

struct Range {
    size_t offset;
    size_t length;
};

// --upload gather: the spans ranges split into items of at most kGatherChunk bytes; offsets
// and lengths are multiples of 32 bytes (a particle). One warp copies one item.
struct GatherItem { uint32_t offset, length; };
static constexpr size_t kGatherChunk = 4096;

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

[[noreturn]] static void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "hmab: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}

static size_t os_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); return si.dwPageSize;
#else
    return (size_t)sysconf(_SC_PAGESIZE);
#endif
}

static double number(const char* v) {
    char* end = nullptr; errno = 0;
    double x = strtod(v, &end);
    if (end == v || *end || errno || !std::isfinite(x)) die("invalid number '%s'", v);
    return x;
}
static int integer(const char* v) {
    char* end = nullptr; errno = 0;
    long long x = strtoll(v, &end, 10);
    if (end == v || *end || errno || x < INT_MIN || x > INT_MAX) die("invalid integer '%s'", v);
    return (int)x;
}
static size_t byte_size(const char* v) {
    char* end = nullptr; errno = 0;
    unsigned long long x = strtoull(v, &end, 10);
    if (*v == '-' || end == v || *end || errno || x > SIZE_MAX) die("invalid byte size '%s'", v);
    return (size_t)x;
}

static void usage() {
    printf(
        "usage: hmab [options]\n"
        "  --variant dual|zerocopy|gpu  C: pinned RAM+VRAM, D: mapped RAM, E: GPU only (default dual)\n"
        "  --state-mb N             shared simulation state size (default 64)\n"
        "  --rounds N               CPU<->GPU exchanges per frame (default 8)\n"
        "  --work N                 GPU integration steps per particle (default 16)\n"
        "  --dirty F                fraction of state the CPU rewrites per round, 0..1 (default 0.2)\n"
        "  --span BYTES             size of one CPU write span, multiple of 32 (default 256)\n"
        "  --readback F             fraction of state the CPU reads back per round, 0..1 (default 1)\n"
        "  --dispatches N           GPU dispatches the integration is split into (default 1)\n"
        "  --frames N --warmup N    measured and warmup frames (default 60, 10)\n"
        "  --gpu-reads N            GPU passes over the whole state per round: N-1 read-only\n"
        "                           passes before the integrate pass; the state does not depend on N (default 1)\n"
        "  --threads N              CPU threads writing the spans, each its own page-aligned\n"
        "                           slot range; the state does not depend on N (default 1)\n"
        "  --wait block|spin        CPU wait for the GPU: blocking stream sync, or poll\n"
        "                           cudaStreamQuery like a game render thread (default block)\n"
        "  --inflight N             rounds in flight, 0..16 (default 0: wait for every round). N >= 1:\n"
        "                           CPU writes go through a staging ring, the CPU decides on the GPU\n"
        "                           result of round g-N; dual needs --upload gather --download readback\n"
        "dual only:\n"
        "  --upload full|spans|pages|gather  host->GPU copy policy; gather: the spans ranges copied by\n"
        "                              one kernel that reads them from pinned RAM (default full)\n"
        "  --download full|readback    GPU->host copy policy (default full)\n"
        "  --track soft|mprotect|writewatch  dirty page detection: from the slot list, write faults\n"
        "                              (Windows: VirtualProtect), or GetWriteWatch (Windows only) (default soft)\n"
        "  --page BYTES                tracking page, multiple of the OS page (default 16384)\n"
        "output:\n"
        "  --csv [--csv-header]     one CSV row instead of the human summary\n"
        "  --verify                compare final state with independent CPU integration (small runs)\n");
    printf("cpu phase build: %s\n", hmab_cpu_build());
}

template <typename E, size_t N>
static E parse_enum(const char* flag, const char* v, const char* (&names)[N]) {
    for (size_t i = 0; i < N; ++i)
        if (strcmp(v, names[i]) == 0) return static_cast<E>(i);
    die("%s: unknown value '%s'", flag, v);
}

static Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(); exit(0); }
        else if (a == "--variant") c.variant = parse_enum<Variant>("--variant", val(), kVariantNames);
        else if (a == "--upload") c.upload = parse_enum<Upload>("--upload", val(), kUploadNames);
        else if (a == "--download") c.download = parse_enum<Download>("--download", val(), kDownloadNames);
        else if (a == "--track") c.track = parse_enum<Track>("--track", val(), kTrackNames);
        else if (a == "--wait") c.wait = parse_enum<Wait>("--wait", val(), kWaitNames);
        else if (a == "--state-mb") c.state_mb = number(val());
        else if (a == "--rounds") c.rounds = integer(val());
        else if (a == "--work") c.work = integer(val());
        else if (a == "--dirty") c.dirty = number(val());
        else if (a == "--span") c.span = byte_size(val());
        else if (a == "--readback") c.readback = number(val());
        else if (a == "--page") c.page = byte_size(val());
        else if (a == "--dispatches") c.dispatches = integer(val());
        else if (a == "--threads") c.threads = integer(val());
        else if (a == "--gpu-reads") c.gpu_reads = integer(val());
        else if (a == "--inflight") c.inflight = integer(val());
        else if (a == "--frames") c.frames = integer(val());
        else if (a == "--warmup") c.warmup = integer(val());
        else if (a == "--csv") c.csv = true;
        else if (a == "--csv-header") c.csv_header = true;
        else if (a == "--verify") c.verify = true;
        else die("unknown option '%s' (see --help)", a.c_str());
    }
    size_t os_page = os_page_size();
    if (!std::isfinite(c.state_mb) || c.state_mb <= 0 || c.state_mb * kMB >= (double)UINT32_MAX * HMAB_PARTICLE_BYTES) die("--state-mb out of range");
    if (c.span < HMAB_PARTICLE_BYTES || c.span % HMAB_PARTICLE_BYTES) die("--span must be a multiple of %d", HMAB_PARTICLE_BYTES);
    if (c.state_mb * kMB < c.span) die("--state-mb is smaller than one span");
    if (!std::isfinite(c.dirty) || c.dirty < 0 || c.dirty > 1) die("--dirty must be in 0..1");
    if (!std::isfinite(c.readback) || c.readback < 0 || c.readback > 1) die("--readback must be in 0..1");
    if (c.rounds < 1 || c.frames < 1 || c.warmup < 0 || c.work < 0 || c.dispatches < 1) die("rounds, frames, dispatches >= 1; warmup, work >= 0");
    if (c.threads < 1 || c.threads > 64) die("--threads must be in 1..64");
    if (c.gpu_reads < 1 || c.gpu_reads > 256) die("--gpu-reads must be in 1..256");
    if (c.page < os_page || c.page % os_page) die("--page must be a multiple of the OS page (%zu)", os_page);
    if (c.inflight < 0 || c.inflight > 16) die("--inflight must be in 0..16");
    if (c.inflight > 0) {
        // N + 1 staging copies of the state; the host copy of dual is never in sync in this mode.
        if (c.state_mb > 64) die("--inflight needs --state-mb <= 64");
        if (c.variant == Variant::Dual && (c.upload != Upload::Gather || c.download != Download::Readback))
            die("--inflight with dual needs --upload gather --download readback");
        if (c.track != Track::Soft) die("--inflight does not take --track");
    }
    if (c.variant == Variant::Dual) {
        // A full or page-granular upload copies bytes the CPU did not write; they
        // are current on the host only if the whole state came back from the GPU.
        if (c.upload != Upload::Spans && c.upload != Upload::Gather && c.download != Download::Full)
            die("--upload %s needs --download full (otherwise stale host bytes overwrite GPU results)", kUploadNames[(int)c.upload]);
        if (c.track != Track::Soft && c.upload != Upload::Pages) die("--track %s needs --upload pages", kTrackNames[(int)c.track]);
#ifndef _WIN32
        if (c.track == Track::Writewatch) die("--track writewatch is Windows-only (GetWriteWatch)");
#endif
    }
    if (c.warmup > INT_MAX - c.frames) die("warmup + frames exceeds INT_MAX");
    return c;
}

static Shape make_shape(const Config& c) {
    Shape s{};
    if (c.span / HMAB_PARTICLE_BYTES > UINT32_MAX) die("--span out of range");
    s.span_particles = (uint32_t)(c.span / HMAB_PARTICLE_BYTES);
    s.slots = (uint32_t)((size_t)(c.state_mb * kMB) / c.span);
    if ((uint64_t)s.slots * s.span_particles > UINT32_MAX) die("particle count exceeds UINT32_MAX");
    s.particles = s.slots * s.span_particles;
    s.bytes = (size_t)s.particles * HMAB_PARTICLE_BYTES;
    if (c.page > SIZE_MAX - s.bytes) die("--page would overflow the allocation size");
    s.spans = (uint32_t)llround(c.dirty * s.slots);
    s.readback = (uint32_t)llround(c.readback * s.particles);
    s.align_slots = hmab_align_slots(c.span, c.page);
    if ((uint32_t)c.dispatches > s.particles) die("--dispatches exceeds particle count");
    return s;
}

// ---- CPU half of the contract: cpu_phase.cpp (own host compiler) ------------

static void cpu_init(Particle* st, uint32_t n) { hmab_cpu_init(st, n); }

static void cpu_mutate(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots, int threads) {
    slots.resize(sh.spans);
    CpuShape cs{sh.span_particles, sh.slots, sh.spans, sh.align_slots};
    hmab_cpu_mutate(st, cs, f, r, slots.data(), (uint32_t)threads);
}

static uint32_t cpu_count(const Particle* st, uint32_t n) { return hmab_cpu_count(st, n); }

static uint64_t fnv1a(const void* data, size_t len) {
    const uint8_t* b = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

#define CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) \
    die("%s: %s (%s:%d)", #call, cudaGetErrorString(e_), __FILE__, __LINE__); } while (0)

// Only CPU mutation faults are intercepted. CUDA DMA uses the registered physical
// pages; OS read-only protection tracks CPU writes, not device writes.
struct FaultTracker {
    uint8_t* base = nullptr;
    size_t length = 0, page = 0;
    uint8_t* dirty = nullptr;
    std::atomic<uint64_t> faults{0};  // faults of every CPU writer thread (--threads)
#ifdef _WIN32
    void* handler = nullptr;
#else
    struct sigaction previous{};
#endif
};
static FaultTracker* g_tracker = nullptr;

static bool protect_memory(void* ptr, size_t bytes, bool readonly) {
#ifdef _WIN32
    DWORD previous;
    return VirtualProtect(ptr, bytes, readonly ? PAGE_READONLY : PAGE_READWRITE, &previous) != 0;
#else
    return mprotect(ptr, bytes, readonly ? PROT_READ : PROT_READ | PROT_WRITE) == 0;
#endif
}

static bool resolve_fault(uintptr_t address) {
    FaultTracker* tr = g_tracker;
    if (!tr || address < (uintptr_t)tr->base || address - (uintptr_t)tr->base >= tr->length) return false;
    size_t pg = (address - (uintptr_t)tr->base) / tr->page;
    if (!protect_memory(tr->base + pg * tr->page, tr->page, false)) return false;
    tr->dirty[pg] = 1;
    ++tr->faults;
    return true;
}

#ifdef _WIN32
static LONG CALLBACK on_write_fault(EXCEPTION_POINTERS* info) {
    auto* ex = info->ExceptionRecord;
    if (ex->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && ex->NumberParameters >= 2 &&
        ex->ExceptionInformation[0] == 1 && resolve_fault(ex->ExceptionInformation[1]))
        return EXCEPTION_CONTINUE_EXECUTION;
    return EXCEPTION_CONTINUE_SEARCH;
}
#else
static void on_write_fault(int sig, siginfo_t* info, void* context) {
    int saved_errno = errno;
    if (info->si_code == SEGV_ACCERR && resolve_fault((uintptr_t)info->si_addr)) { errno = saved_errno; return; }
    const auto previous = g_tracker->previous;
    if (previous.sa_handler == SIG_DFL || previous.sa_handler == SIG_IGN) {
        sigaction(sig, &previous, nullptr);
        raise(sig);
    } else if (previous.sa_flags & SA_SIGINFO) previous.sa_sigaction(sig, info, context);
    else previous.sa_handler(sig);
}
#endif

static void install_tracker(FaultTracker& tr) {
    g_tracker = &tr;
#ifdef _WIN32
    tr.handler = AddVectoredExceptionHandler(1, on_write_fault);
    if (!tr.handler) die("AddVectoredExceptionHandler failed (%lu)", GetLastError());
#else
    struct sigaction sa{};
    sa.sa_sigaction = on_write_fault;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &tr.previous)) die("sigaction: %s", strerror(errno));
#endif
    if (!protect_memory(tr.base, tr.length, true)) die("initial page protection failed");
}

static void remove_tracker(FaultTracker& tr) {
    if (!protect_memory(tr.base, tr.length, false)) die("removing page protection failed");
#ifdef _WIN32
    if (!RemoveVectoredExceptionHandler(tr.handler)) die("RemoveVectoredExceptionHandler failed");
#else
    if (sigaction(SIGSEGV, &tr.previous, nullptr)) die("restoring SIGSEGV handler failed");
#endif
    g_tracker = nullptr;
}

static void page_runs(const std::vector<uint8_t>& bits, size_t page, size_t limit, std::vector<Range>& out) {
    out.clear();
    for (size_t i = 0; i < bits.size();) {
        if (!bits[i]) { ++i; continue; }
        size_t j = i + 1;
        while (j < bits.size() && bits[j]) ++j;
        size_t off = i * page;
        out.push_back({off, std::min(j * page, limit) - off});
        i = j;
    }
}

// One integration step, the same arithmetic for every variant. A CPU decision is a
// launch argument; the GPU-only decision is read from its preceding reduction.
__device__ __forceinline__ void hmab_step(float4& p4, float4& v4, uint32_t count, uint32_t work) {
    Particle q{{p4.x, p4.y, p4.z, p4.w}, {v4.x, v4.y, v4.z, v4.w}};
    float cen[3] = {hmab_center(count, 0), hmab_center(count, 1), hmab_center(count, 2)};
    for (uint32_t k = 0; k < work; ++k) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            q.vel[c] = fmaf(cen[c] - q.pos[c], HMAB_DT, q.vel[c]) * HMAB_DAMP;
            q.pos[c] = fmaf(q.vel[c], HMAB_DT, q.pos[c]);
        }
    }
    p4 = make_float4(q.pos[0], q.pos[1], q.pos[2], p4.w);
    v4 = make_float4(q.vel[0], q.vel[1], q.vel[2], v4.w);
}

// VRAM (variants C, E): every thread loads and stores its own particle as two float4.
constexpr uint32_t kIntegrateBlock = 256;
__global__ void __launch_bounds__(kIntegrateBlock)
integrate(Particle* state, HmabIntegrateParams prm, uint32_t cpu_decision, const uint32_t* gpu_decision) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= prm.count) return;
    uint32_t index = prm.offset + tid;
    float4 p4 = __ldg(reinterpret_cast<const float4*>(state[index].pos));
    float4 v4 = __ldg(reinterpret_cast<const float4*>(state[index].vel));
    hmab_step(p4, v4, gpu_decision ? *gpu_decision : cpu_decision, prm.work);
    *reinterpret_cast<float4*>(state[index].pos) = p4;
    *reinterpret_cast<float4*>(state[index].vel) = v4;
}

// Mapped host memory (variant D), step 1b: the pattern above writes 16 bytes every
// 32 per warp instruction, which runs at ~1 GB/s over PCIe; contiguous float4 runs
// at ~35 GB/s (diag pattern, docs/work/findings_0312_2315.md). Here a warp loads and
// stores its 32 particles as one contiguous 1 KiB run (lane l takes float4 l and
// l + 32, every instruction covers 512 contiguous bytes) and exchanges the halves
// with shuffles. Not used for VRAM: there the exchange only adds ~0.5 us per launch
// (+10-15% at 16,000 dispatches). Shuffles rather than shared-memory staging, which
// costs D more per launch at many dispatches. Same arithmetic, same checksums.
__device__ __forceinline__ float4 shfl4(float4 v, uint32_t src) {
    return make_float4(__shfl_sync(0xffffffffu, v.x, src), __shfl_sync(0xffffffffu, v.y, src),
                       __shfl_sync(0xffffffffu, v.z, src), __shfl_sync(0xffffffffu, v.w, src));
}
// a or b by a lane mask (all ones = b), as bit operations: with `?:` nvcc emits two
// predicated half-warp stores, i.e. the strided pattern this kernel avoids.
__device__ __forceinline__ float4 blend4(float4 a, float4 b, uint32_t m) {
    auto f = [m](float x, float y) { return __uint_as_float((__float_as_uint(x) & ~m) | (__float_as_uint(y) & m)); };
    return make_float4(f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w));
}
__global__ void __launch_bounds__(kIntegrateBlock)
integrate_mapped(Particle* state, HmabIntegrateParams prm, uint32_t cpu_decision, const uint32_t* gpu_decision) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    uint32_t first = tid - lane;  // first particle of this warp, relative to prm.offset
    if (first >= prm.count) return;  // whole warp: the shuffles below need all 32 lanes
    uint32_t n4 = 2 * min(32u, prm.count - first);  // float4 in this warp's run
    float4* run = reinterpret_cast<float4*>(state + prm.offset + first);
    float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a = lane < n4 ? run[lane] : zero, b = lane + 32 < n4 ? run[lane + 32] : zero;
    // Particle `lane` is float4 2*lane (pos) and 2*lane+1 (vel): in a for lanes 0-15, in b above.
    uint32_t upper = 0u - (uint32_t)(lane >= 16);
    float4 p4 = blend4(shfl4(a, (2 * lane) & 31), shfl4(b, (2 * lane) & 31), upper);
    float4 v4 = blend4(shfl4(a, (2 * lane + 1) & 31), shfl4(b, (2 * lane + 1) & 31), upper);
    hmab_step(p4, v4, gpu_decision ? *gpu_decision : cpu_decision, prm.work);
    // Back to run order: float4 l is half (l & 1) of particle l / 2, float4 l + 32 of particle 16 + l / 2.
    uint32_t odd = 0u - (lane & 1);
    float4 lo = blend4(shfl4(p4, lane >> 1), shfl4(v4, lane >> 1), odd);
    float4 hi = blend4(shfl4(p4, 16 + (lane >> 1)), shfl4(v4, 16 + (lane >> 1)), odd);
    if (lane < n4) run[lane] = lo;
    if (lane + 32 < n4) run[lane + 32] = hi;
}

__global__ void spawn(Particle* state, HmabSpawnParams prm) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= prm.spans * prm.span_particles) return;
    uint32_t i = tid / prm.span_particles, j = tid % prm.span_particles;
    uint32_t p = hmab_slot(prm.frame, prm.round, i, prm.slots) * prm.span_particles + j;
    // Duplicate selected spans must write the same values. Atomic stores make
    // these overlapping writes well-defined, without an extra deduplication pass.
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        atomicExch(reinterpret_cast<unsigned*>(&state[p].pos[k]), __float_as_uint(hmab_spawn(p, prm.frame, prm.round, k)));
        atomicExch(reinterpret_cast<unsigned*>(&state[p].vel[k]), __float_as_uint(hmab_spawn(p, prm.frame, prm.round, k + 4)));
    }
}

__global__ void count_positive(const Particle* state, uint32_t* out, uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = __ballot_sync(0xffffffffu, tid < n && state[tid].pos[0] > 0.0f);
    if ((threadIdx.x & 31) == 0 && mask) atomicAdd(out, (unsigned)__popc(mask));
}

// --gpu-reads: one read-only pass over the whole state, read as 16-byte words by
// consecutive threads (contiguous in VRAM and over PCIe for mapped host memory). Every
// word is XORed into *out: order-independent, so the result does not depend on the
// grouping and the pass cannot be optimized away. The state is not written.
__global__ void read_pass(const uint4* words, uint32_t* out, uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 w = tid < n ? words[tid] : make_uint4(0, 0, 0, 0);
    uint32_t v = w.x ^ w.y ^ w.z ^ w.w;
    for (int o = 16; o > 0; o >>= 1) v ^= __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0 && v) atomicXor(out, v);
}

// --upload gather: one launch copies every range of the round; a warp per item reads pinned
// RAM through its device address (16-byte loads over PCIe) and writes VRAM.
__global__ void gather_upload(const GatherItem* __restrict__ items, uint32_t n, const uint4* __restrict__ src,
                              uint4* __restrict__ dst) {
    uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    GatherItem it = items[w];
    for (uint32_t i = it.offset / 16 + lane, e = (it.offset + it.length) / 16; i < e; i += 32) dst[i] = src[i];
}

struct Gpu {
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    Wait wait = Wait::Block;
    Gpu() {
        CUDA(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync));
        CUDA(cudaGetDeviceProperties(&prop, 0));
        CUDA(cudaSetDevice(0));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    }
    ~Gpu() { cudaEventDestroy(start); cudaEventDestroy(stop); cudaStreamDestroy(stream); }
    void begin() { CUDA(cudaEventRecord(start, stream)); }
    void finish(FrameStats& s, Clock::time_point encode_start) {
        CUDA(cudaEventRecord(stop, stream));
        s.encode_ms += ms_since(encode_start);
        auto t = Clock::now();
        if (wait == Wait::Spin) {
            // Keep the CPU busy like a game render thread; BlockingSync only affects sync calls.
            cudaError_t e;
            while ((e = cudaStreamQuery(stream)) == cudaErrorNotReady) {}
            CUDA(e);
        } else {
            CUDA(cudaStreamSynchronize(stream));
        }
        s.wait_ms += ms_since(t);
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, start, stop));
        s.gpu_ms += elapsed;
    }
};

struct Run {
    const Config& c;
    const Shape& sh;
    Gpu& g;
    Particle* host = nullptr;
    Particle* device = nullptr;
    uint32_t* counters = nullptr;
    uint32_t* read_out = nullptr;  // XOR of the --gpu-reads passes (keeps them from being optimized away)
    size_t host_len = 0;
    bool registered = false, tracking = false;
    std::vector<uint32_t> slots;
    std::vector<Range> ranges;
    std::vector<uint8_t> page_bits;
    HmabSlotRuns slot_runs;
    Particle* host_dev = nullptr;                                 // --upload gather: device address of host
    GatherItem *items_host = nullptr, *items_dev = nullptr;       // ... item list (pinned) and its copy
    size_t max_items = 0;
    uint32_t n_items = 0;
    // --inflight N >= 1: rings of N + 1, slot g mod (N + 1) for global round g. Staging copies
    // of the state (mapped pinned; the gather kernel reads them through staging_dev), item lists
    // (pinned, copied to items_dev in stream order), readback prefixes (pinned), and per-round
    // start/stop events; rounds committed but not yet retired, oldest first.
    std::vector<Particle*> staging_host, staging_dev, readback_host;
    std::vector<GatherItem*> items_ring;
    std::vector<cudaEvent_t> round_start, round_stop;
    std::deque<std::pair<uint64_t, size_t>> in_flight;
    uint32_t count_init = 0;  // the decision for rounds g < N: count over the initial state
    FaultTracker tracker;
#ifdef _WIN32
    std::vector<void*> watched;  // GetWriteWatch output, one entry per OS page
#endif

    Run(const Config& cfg, const Shape& shape, Gpu& gpu) : c(cfg), sh(shape), g(gpu), slot_runs(shape.slots) {}
    ~Run() {
        if (tracking) remove_tracker(tracker);
        for (Particle* p : staging_host) cudaFreeHost(p);
        for (Particle* p : readback_host) cudaFreeHost(p);
        for (GatherItem* p : items_ring) cudaFreeHost(p);
        for (cudaEvent_t e : round_start) cudaEventDestroy(e);
        for (cudaEvent_t e : round_stop) cudaEventDestroy(e);
        if (counters) cudaFree(counters);
        if (read_out) cudaFree(read_out);
        if (items_dev) cudaFree(items_dev);
        if (items_host && c.inflight == 0) cudaFreeHost(items_host);
        if (device && c.variant != Variant::ZeroCopy) cudaFree(device);
        if (registered) {
            cudaHostUnregister(host);
#ifdef _WIN32
            VirtualFree(host, 0, MEM_RELEASE);
#else
            munmap(host, host_len);
#endif
        } else if (host) cudaFreeHost(host);
    }
    void setup() {
        CUDA(cudaMalloc((void**)&read_out, sizeof(uint32_t)));
        page_bits.assign((sh.bytes + c.page - 1) / c.page, 0);
        host_len = page_bits.size() * c.page;
        if (c.variant == Variant::Dual && c.track != Track::Soft) {
            // Own a whole reservation so protection never covers CUDA allocator metadata.
#ifdef _WIN32
            DWORD kind = MEM_COMMIT | MEM_RESERVE | (c.track == Track::Writewatch ? MEM_WRITE_WATCH : 0);
            host = (Particle*)VirtualAlloc(nullptr, host_len, kind, PAGE_READWRITE);
            if (!host) die("VirtualAlloc failed (%lu)", GetLastError());
#else
            host = (Particle*)mmap(nullptr, host_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (host == MAP_FAILED) die("mmap failed: %s", strerror(errno));
#endif
            CUDA(cudaHostRegister(host, host_len, cudaHostRegisterDefault));
            registered = true;
        } else {
            bool mapped = c.variant == Variant::ZeroCopy || (c.variant == Variant::Dual && c.upload == Upload::Gather);
            unsigned flags = mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
            CUDA(cudaHostAlloc((void**)&host, sh.bytes, flags));
        }
        cpu_init(host, sh.particles);
        count_init = cpu_count(host, sh.readback);
        if (c.variant == Variant::Dual && c.upload == Upload::Gather) {
            CUDA(cudaHostGetDevicePointer((void**)&host_dev, host, 0));
            // Every range is whole slots; each adds at most one item shorter than kGatherChunk.
            max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
            // With rounds in flight items_host points into items_ring instead (freed there).
            if (c.inflight == 0) CUDA(cudaHostAlloc((void**)&items_host, max_items * sizeof(GatherItem), cudaHostAllocDefault));
            CUDA(cudaMalloc((void**)&items_dev, max_items * sizeof(GatherItem)));
        }
        if (c.variant == Variant::ZeroCopy) {
            if (!g.prop.canMapHostMemory) die("device cannot map host memory");
            CUDA(cudaHostGetDevicePointer((void**)&device, host, 0));
        } else {
            CUDA(cudaMalloc((void**)&device, sh.bytes));
            CUDA(cudaMemcpyAsync(device, host, sh.bytes, cudaMemcpyHostToDevice, g.stream));
            CUDA(cudaStreamSynchronize(g.stream));
        }
        if (c.variant == Variant::Gpu) {
            if (c.inflight == 0) {
                CUDA(cudaMalloc((void**)&counters, (size_t)c.rounds * sizeof(uint32_t)));
            } else {
                // Ring: slot g mod (N + 1) holds the decision of round g; rounds g < N use the
                // initial state's count, later slots are written by the count after round g - N.
                std::vector<uint32_t> ring((size_t)c.inflight + 1, count_init);
                CUDA(cudaMalloc((void**)&counters, ring.size() * sizeof(uint32_t)));
                CUDA(cudaMemcpy(counters, ring.data(), ring.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
            CUDA(cudaFreeHost(host)); host = nullptr;
        }
        if (c.inflight > 0 && c.variant != Variant::Gpu) {
            size_t rb_bytes = std::max<size_t>((size_t)sh.readback * HMAB_PARTICLE_BYTES, 16);
            if (!items_dev) {
                max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
                CUDA(cudaMalloc((void**)&items_dev, max_items * sizeof(GatherItem)));
            }
            unsigned ev_flags = c.wait == Wait::Block ? cudaEventBlockingSync : cudaEventDefault;
            for (int k = 0; k <= c.inflight; ++k) {
                Particle *sh_host = nullptr, *sh_dev = nullptr, *rb = nullptr;
                GatherItem* it = nullptr;
                CUDA(cudaHostAlloc((void**)&sh_host, sh.bytes, cudaHostAllocMapped));
                CUDA(cudaHostGetDevicePointer((void**)&sh_dev, sh_host, 0));
                CUDA(cudaHostAlloc((void**)&rb, rb_bytes, cudaHostAllocDefault));
                CUDA(cudaHostAlloc((void**)&it, max_items * sizeof(GatherItem), cudaHostAllocDefault));
                staging_host.push_back(sh_host); staging_dev.push_back(sh_dev);
                readback_host.push_back(rb); items_ring.push_back(it);
                cudaEvent_t e0, e1;
                CUDA(cudaEventCreate(&e0)); CUDA(cudaEventCreateWithFlags(&e1, ev_flags));
                round_start.push_back(e0); round_stop.push_back(e1);
            }
        }
#ifdef _WIN32
        if (registered && c.track == Track::Writewatch) watched.resize(host_len / os_page_size());
#endif
        if (registered && c.track == Track::Mprotect) {
            tracker.base = (uint8_t*)host; tracker.length = host_len;
            tracker.page = c.page; tracker.dirty = page_bits.data();
            install_tracker(tracker); tracking = true;
        }
    }
    // --gpu-reads N: N-1 read-only passes over the state; the integrate pass is the N-th.
    void launch_reads() {
        uint32_t words = sh.particles * (HMAB_PARTICLE_BYTES / 16);
        for (int k = 1; k < c.gpu_reads; ++k) {
            read_pass<<<(words + 255ull) / 256, 256, 0, g.stream>>>((const uint4*)device, read_out, words);
            CUDA(cudaGetLastError());
        }
    }
    void launch_integrate(uint32_t decision, const uint32_t* gpu_count = nullptr) {
        for (int d = 0; d < c.dispatches; ++d) {
            uint32_t lo = (uint32_t)((uint64_t)sh.particles * d / c.dispatches);
            uint32_t hi = (uint32_t)((uint64_t)sh.particles * (d + 1) / c.dispatches);
            HmabIntegrateParams prm{lo, hi - lo, (uint32_t)c.work, 0};
            auto kernel = c.variant == Variant::ZeroCopy ? integrate_mapped : integrate;
            kernel<<<(prm.count + kIntegrateBlock - 1ull) / kIntegrateBlock, kIntegrateBlock, 0, g.stream>>>(device, prm, decision, gpu_count);
            CUDA(cudaGetLastError());
        }
    }
    void upload_ranges(FrameStats& s) {
        // With rounds in flight every variant stages its writes and gathers them (D included).
        const Upload policy = c.inflight > 0 ? Upload::Gather : c.upload;
        ranges.clear();
        if (policy == Upload::Full) ranges.push_back({0, sh.bytes});
        else if (policy == Upload::Spans || policy == Upload::Gather) {
            for (const HmabSlotRun& run : slot_runs.build(slots.data(), slots.size()))
                ranges.push_back({(size_t)run.first * c.span, (size_t)run.count * c.span});
        } else {
#ifdef _WIN32
            if (c.track == Track::Writewatch) {
                // CPU writes since the ResetWriteWatch before this round's mutate.
                ULONG_PTR count = watched.size();
                ULONG granularity = 0;
                if (GetWriteWatch(0, host, host_len, watched.data(), &count, &granularity) != 0)
                    die("GetWriteWatch failed (%lu)", GetLastError());
                for (ULONG_PTR i = 0; i < count; ++i)
                    page_bits[((uint8_t*)watched[i] - (uint8_t*)host) / c.page] = 1;
            }
#endif
            if (c.track == Track::Soft) {
                for (uint32_t slot : slots) {
                    size_t lo = (size_t)slot * c.span, hi = lo + c.span - 1;
                    for (size_t pg = lo / c.page; pg <= hi / c.page; ++pg) page_bits[pg] = 1;
                }
            }
            page_runs(page_bits, c.page, sh.bytes, ranges);
        }
        for (const auto& range : ranges) s.up_bytes += (double)range.length;
        if (policy == Upload::Gather) {  // the item list; its 8 bytes per item are not in up_mb
            n_items = 0;
            for (const auto& range : ranges)
                for (size_t o = 0; o < range.length; o += kGatherChunk) {
                    if (n_items == max_items) die("gather: item list overflow");
                    items_host[n_items++] = {(uint32_t)(range.offset + o), (uint32_t)std::min(kGatherChunk, range.length - o)};
                }
        }
    }
    void rearm_pages() {
        if (c.upload != Upload::Pages) return;
        if (tracking) {
            for (const auto& range : ranges) {
                size_t n = (range.length + c.page - 1) / c.page * c.page;
                if (!protect_memory((uint8_t*)host + range.offset, n, true)) die("rearming dirty pages failed");
            }
        }
        std::fill(page_bits.begin(), page_bits.end(), uint8_t{0});
    }
    // Wait until every committed round <= k has completed (oldest first; each round's GPU
    // interval is counted once, when it is retired).
    void wait_until(uint64_t k, FrameStats& s) {
        while (!in_flight.empty() && in_flight.front().first <= k) {
            size_t slot = in_flight.front().second;
            auto t = Clock::now();
            if (c.wait == Wait::Spin) {
                cudaError_t e;
                while ((e = cudaEventQuery(round_stop[slot])) == cudaErrorNotReady) {}
                CUDA(e);
            } else {
                CUDA(cudaEventSynchronize(round_stop[slot]));
            }
            s.wait_ms += ms_since(t);
            float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed, round_start[slot], round_stop[slot]));
            s.gpu_ms += elapsed;
            in_flight.pop_front();
        }
    }
    void drain() {
        FrameStats s;
        wait_until(UINT64_MAX, s);
    }
    // --inflight N >= 1, variants C and D. Round g: the CPU writes into staging slot g mod (N+1)
    // (free once round g-N-1 is done), decides on the readback of round g-N, and enqueues
    // item list copy -> gather -> integrate -> readback copy without waiting for it.
    void inflight_round(uint32_t f, uint32_t r, FrameStats& s) {
        const uint64_t N = (uint64_t)c.inflight, gi = (uint64_t)f * c.rounds + r;
        const size_t slot = (size_t)(gi % (N + 1));
        if (gi >= N + 1) wait_until(gi - N - 1, s);

        auto t = Clock::now();
        cpu_mutate(staging_host[slot], sh, f, r, slots, c.threads);
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        items_host = items_ring[slot];
        upload_ranges(s);
        s.track_ms += ms_since(t);

        if (gi >= N) wait_until(gi - N, s);
        t = Clock::now();
        uint32_t count = gi >= N ? cpu_count(readback_host[(size_t)((gi - N) % (N + 1))], sh.readback) : count_init;
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        CUDA(cudaEventRecord(round_start[slot], g.stream));
        if (n_items) {  // 2 commands: the item list copy and the gather launch
            CUDA(cudaMemcpyAsync(items_dev, items_host, n_items * sizeof(GatherItem), cudaMemcpyHostToDevice, g.stream));
            gather_upload<<<(n_items + 7) / 8, 256, 0, g.stream>>>(items_dev, n_items, (const uint4*)staging_dev[slot], (uint4*)device);
            CUDA(cudaGetLastError());
        }
        launch_reads();
        launch_integrate(count);
        size_t down = (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        if (down) CUDA(cudaMemcpyAsync(readback_host[slot], device, down, cudaMemcpyDefault, g.stream));
        CUDA(cudaEventRecord(round_stop[slot], g.stream));
        in_flight.emplace_back(gi, slot);
        s.encode_ms += ms_since(t);
        s.copy_cmds += (n_items ? 2.0 : 0.0) + (down ? 1 : 0);
        s.down_bytes += (double)down;
    }
    void frame(uint32_t f, FrameStats& s) {
        if (c.variant == Variant::Gpu) { gpu_frame(f, s); return; }
        if (c.inflight > 0) {
            for (int r = 0; r < c.rounds; ++r) inflight_round(f, (uint32_t)r, s);
            return;
        }
        for (int r = 0; r < c.rounds; ++r) {
            uint64_t faults0 = tracker.faults;
#ifdef _WIN32
            if (!watched.empty()) {
                // Reset right before the CPU writes, so DMA into the pinned pages during the
                // previous GPU phase is never reported as a CPU write.
                auto tw = Clock::now();
                if (ResetWriteWatch(host, host_len) != 0) die("ResetWriteWatch failed");
                s.track_ms += ms_since(tw);
            }
#endif
            auto t = Clock::now();
            cpu_mutate(host, sh, f, (uint32_t)r, slots, c.threads);
            uint32_t count = cpu_count(host, sh.readback);
            s.cpu_ms += ms_since(t);
            s.faults += (double)(tracker.faults - faults0);
            bool dual = c.variant == Variant::Dual;
            if (dual) { t = Clock::now(); upload_ranges(s); s.track_ms += ms_since(t); }
            t = Clock::now();
            g.begin();
            if (dual && c.upload == Upload::Gather) {
                if (n_items) {  // 2 commands: the item list copy and the gather launch
                    CUDA(cudaMemcpyAsync(items_dev, items_host, n_items * sizeof(GatherItem), cudaMemcpyHostToDevice, g.stream));
                    gather_upload<<<(n_items + 7) / 8, 256, 0, g.stream>>>(items_dev, n_items, (const uint4*)host_dev, (uint4*)device);
                    CUDA(cudaGetLastError());
                }
            } else if (dual) for (const auto& range : ranges)
                CUDA(cudaMemcpyAsync((uint8_t*)device + range.offset, (uint8_t*)host + range.offset,
                    range.length, cudaMemcpyHostToDevice, g.stream));
            launch_reads();
            launch_integrate(count);
            if (dual) {
                size_t down = c.download == Download::Full ? sh.bytes : (size_t)sh.readback * HMAB_PARTICLE_BYTES;
                if (down) CUDA(cudaMemcpyAsync(host, device, down, cudaMemcpyDeviceToHost, g.stream));
                s.down_bytes += (double)down;
                double up_cmds = c.upload == Upload::Gather ? (n_items ? 2.0 : 0.0) : (double)ranges.size();
                s.copy_cmds += up_cmds + (down ? 1 : 0);
            }
            g.finish(s, t);
            if (dual) { t = Clock::now(); rearm_pages(); s.track_ms += ms_since(t); }
        }
    }
    void gpu_frame(uint32_t f, FrameStats& s) {
        auto t = Clock::now();
        g.begin();
        if (c.inflight > 0) {
            // Round g integrates with ring[g mod (N+1)]; after it, the count over the new state's
            // prefix goes to ring[(g+N) mod (N+1)], the decision of round g+N (that slot belonged
            // to round g-1, already integrated). Same semantics as C and D in this mode.
            const uint64_t N = (uint64_t)c.inflight;
            for (int r = 0; r < c.rounds; ++r) {
                const uint64_t gi = (uint64_t)f * c.rounds + r;
                uint32_t* use = counters + gi % (N + 1);
                uint32_t* next = counters + (gi + N) % (N + 1);
                if (sh.spans) {
                    HmabSpawnParams prm{f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots, 0, 0, 0};
                    spawn<<<((uint64_t)sh.spans * sh.span_particles + 255) / 256, 256, 0, g.stream>>>(device, prm);
                    CUDA(cudaGetLastError());
                }
                launch_reads();
                launch_integrate(0, use);
                CUDA(cudaMemsetAsync(next, 0, sizeof(uint32_t), g.stream));
                if (sh.readback) {
                    count_positive<<<(sh.readback + 255ull) / 256, 256, 0, g.stream>>>(device, next, sh.readback);
                    CUDA(cudaGetLastError());
                }
            }
            g.finish(s, t);
            return;
        }
        CUDA(cudaMemsetAsync(counters, 0, (size_t)c.rounds * sizeof(uint32_t), g.stream));
        for (int r = 0; r < c.rounds; ++r) {
            if (sh.spans) {
                HmabSpawnParams prm{f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots, 0, 0, 0};
                spawn<<<((uint64_t)sh.spans * sh.span_particles + 255) / 256, 256, 0, g.stream>>>(device, prm);
                CUDA(cudaGetLastError());
            }
            if (sh.readback) {
                count_positive<<<(sh.readback + 255ull) / 256, 256, 0, g.stream>>>(device, counters + r, sh.readback);
                CUDA(cudaGetLastError());
            }
            launch_reads();
            launch_integrate(0, counters + r);
        }
        g.finish(s, t);
    }
    std::vector<Particle> final_state() {
        std::vector<Particle> out(sh.particles);
        if (c.variant == Variant::ZeroCopy) memcpy(out.data(), host, sh.bytes);
        else CUDA(cudaMemcpy(out.data(), device, sh.bytes, cudaMemcpyDeviceToHost));
        return out;
    }
};

// A serial oracle independently executes integration on the CPU. Not timed.
static void verify(const Config& c, const Shape& sh, const std::vector<Particle>& actual) {
    std::vector<Particle> state(sh.particles);
    std::vector<uint32_t> slots;
    cpu_init(state.data(), sh.particles);
    // --inflight N >= 1: the decision of round g is the count after round g - N (initial state
    // for g < N), kept in a queue of the last N counts; the writes are applied in place.
    std::deque<uint32_t> lagged((size_t)c.inflight, cpu_count(state.data(), sh.readback));
    for (int f = 0; f < c.warmup + c.frames; ++f) for (int r = 0; r < c.rounds; ++r) {
        cpu_mutate(state.data(), sh, (uint32_t)f, (uint32_t)r, slots, 1);
        uint32_t count;
        if (c.inflight == 0) count = cpu_count(state.data(), sh.readback);
        else { count = lagged.front(); lagged.pop_front(); }
        for (auto& q : state) for (int step = 0; step < c.work; ++step) for (uint32_t k = 0; k < 3; ++k) {
            q.vel[k] = std::fma(hmab_center(count, k) - q.pos[k], HMAB_DT, q.vel[k]) * HMAB_DAMP;
            q.pos[k] = std::fma(q.vel[k], HMAB_DT, q.pos[k]);
        }
        if (c.inflight > 0) lagged.push_back(cpu_count(state.data(), sh.readback));
    }
    if (memcmp(state.data(), actual.data(), sh.bytes)) {
        for (size_t i = 0; i < state.size(); ++i)
            if (memcmp(&state[i], &actual[i], sizeof(Particle))) die("CPU reference differs at particle %zu", i);
    }
    fprintf(stderr, "CPU reference OK (%u particles)\n", sh.particles);
}

static double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::min((double)(v.size() - 1), std::floor(q * (double)(v.size() - 1) + 0.5));
    return v[i];
}

int main(int argc, char** argv) {
    Config c = parse_args(argc, argv);
    Shape sh = make_shape(c);
    Gpu g;
    g.wait = c.wait;
    Run run(c, sh, g);
    run.setup();
    std::vector<FrameStats> frames;
    frames.reserve(c.frames);
    for (int f = 0; f < c.warmup + c.frames; ++f) {
        FrameStats s;
        auto t = Clock::now();
        run.frame((uint32_t)f, s);
        s.frame_ms = ms_since(t);
        if (f >= c.warmup) frames.push_back(s);
    }
    run.drain();
    auto state = run.final_state();
    uint64_t sum = fnv1a(state.data(), sh.bytes);
    if (c.verify) verify(c, sh, state);
    std::vector<double> ft;
    FrameStats m;
    for (const auto& s : frames) {
        ft.push_back(s.frame_ms);
        m.cpu_ms += s.cpu_ms; m.track_ms += s.track_ms; m.encode_ms += s.encode_ms;
        m.wait_ms += s.wait_ms; m.gpu_ms += s.gpu_ms; m.up_bytes += s.up_bytes;
        m.down_bytes += s.down_bytes; m.copy_cmds += s.copy_cmds; m.faults += s.faults;
    }
    double n = (double)frames.size();
    double med = percentile(ft, 0.5), p95 = percentile(ft, 0.95);
    bool dual = c.variant == Variant::Dual;
    const char* up = dual ? kUploadNames[(int)c.upload] : "-";
    const char* down = dual ? kDownloadNames[(int)c.download] : "-";
    const char* track = dual && c.upload == Upload::Pages ? kTrackNames[(int)c.track] : "-";
    if (c.csv) {
        if (c.csv_header)
            printf("chip,variant,upload,download,track,wait,threads,gpu_reads,inflight,state_mb,rounds,work,dirty,span,readback,page,dispatches,frames,"
                   "frame_ms_med,frame_ms_p95,fps,cpu_ms,track_ms,encode_ms,wait_ms,gpu_ms,up_mb,down_mb,copy_cmds,faults,checksum\n");
        printf("%s,%s,%s,%s,%s,%s,%d,%d,%d,%.2f,%d,%d,%.4f,%zu,%.4f,%zu,%d,%d,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.0f,%.0f,%016llx\n",
               g.prop.name, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight, (double)sh.bytes / kMB, c.rounds, c.work,
               c.dirty, c.span, c.readback, c.page, c.dispatches, c.frames, med, p95, 1000.0 / med, m.cpu_ms / n,
               m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n, m.up_bytes / n / kMB, m.down_bytes / n / kMB,
               m.copy_cmds / n, m.faults / n, (unsigned long long)sum);
    } else {
        int runtime = 0, driver = 0;
        CUDA(cudaRuntimeGetVersion(&runtime)); CUDA(cudaDriverGetVersion(&driver));
        printf("HMAB cuda-lab  %s  CUDA runtime=%d driver=%d  variant=%s upload=%s download=%s track=%s wait=%s threads=%d gpu_reads=%d inflight=%d\n",
               g.prop.name, runtime, driver, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight);
        printf("cpu phase build: %s\n", hmab_cpu_build());
        printf("state %.1f MB (%u particles), rounds %d, work %d, dirty %.3f x %zu B spans (%u/round), readback %.3f, dispatches %d\n",
               (double)sh.bytes / kMB, sh.particles, c.rounds, c.work, c.dirty, c.span, sh.spans, c.readback, c.dispatches);
        printf("frame median %.3f ms  p95 %.3f ms  (%.1f fps, %d frames)\n", med, p95, 1000.0 / med, c.frames);
        printf("per frame: cpu %.3f  track %.3f  encode %.3f  wait %.3f (CUDA event interval %.3f) ms\n",
               m.cpu_ms / n, m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n);
        if (dual) printf("traffic: up %.2f MB  down %.2f MB  copy cmds %.0f  write faults %.0f per frame\n",
               m.up_bytes / n / kMB, m.down_bytes / n / kMB, m.copy_cmds / n, m.faults / n);
        printf("checksum %016llx\n", (unsigned long long)sum);
    }
    // Push the result out before the CUDA teardown in the destructors. With stdout on a pipe it
    // would otherwise sit in the CRT buffer until process exit, and a process ended during
    // teardown would report nothing.
    fflush(stdout);
    return 0;
}
