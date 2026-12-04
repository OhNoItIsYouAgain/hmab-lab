// HMAB metal-lab: CPU and GPU ping-pong over one shared simulation state on
// Apple Silicon. Variants (see ../docs/hmab-protocol.md):
//   uma  - A: one MTLStorageModeShared buffer, CPU and GPU touch it directly
//   dual - B: discrete-GPU discipline emulated on UMA: host copy + private GPU
//          copy kept in sync by blit copies (full, dirty spans or dirty pages)
//          or by one gather kernel over the dirty spans
//   gpu  - E: CPU logic moved to GPU kernels, one sync per frame (baseline)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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

#include <mach-o/dyld.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include "hmab_pool.h"
#include "hmab_ranges.h"
#include "hmab_spec.h"

struct Particle {
    float pos[4];
    float vel[4];
};
static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

enum class Variant { Uma, Dual, Gpu };
enum class Upload { Full, Spans, Pages, Gather };
enum class Download { Full, Readback };
enum class Track { Soft, Mprotect };
enum class Wait { Block, Spin };

static const char* kVariantNames[] = {"uma", "dual", "gpu"};
static const char* kUploadNames[] = {"full", "spans", "pages", "gather"};
static const char* kDownloadNames[] = {"full", "readback"};
static const char* kTrackNames[] = {"soft", "mprotect"};
static const char* kWaitNames[] = {"block", "spin"};

static constexpr size_t kMB = 1024 * 1024;
static constexpr NSUInteger kThreadgroup = 256;

struct Config {
    Variant variant = Variant::Uma;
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
    std::string metallib;
};

// Derived sizes; the state is a whole number of span-aligned slots.
struct Shape {
    uint32_t span_particles;
    uint32_t slots;
    uint32_t particles;
    size_t bytes;
    uint32_t spans;     // spans written per round
    uint32_t readback;  // readback prefix in particles
    uint32_t align_slots;  // thread ranges start on tracking page boundaries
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
// and lengths are multiples of 32 bytes (a particle). One SIMD group copies one item. Same
// layout and split as cuda-lab, so both labs launch the same items.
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

static void usage() {
    printf(
        "usage: hmab [options]\n"
        "  --variant uma|dual|gpu   A: shared buffer, B: host+private copies, E: GPU only (default uma)\n"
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
        "  --wait block|spin        CPU wait for the GPU: sleep in waitUntilCompleted, or poll the\n"
        "                           command buffer status like a game render thread (default block)\n"
        "  --inflight N             rounds in flight, 0..16 (default 0: wait for every round). N >= 1:\n"
        "                           CPU writes go through a staging ring, the CPU decides on the GPU\n"
        "                           result of round g-N; dual needs --upload gather --download readback\n"
        "dual only:\n"
        "  --upload full|spans|pages|gather  host->GPU copy policy (default full); gather: the spans\n"
        "                              ranges copied by one compute kernel instead of one blit each\n"
        "  --download full|readback    GPU->host copy policy (default full)\n"
        "  --track soft|mprotect       dirty page detection for --upload pages (default soft)\n"
        "  --page BYTES                tracking page, multiple of the OS page (default 16384)\n"
        "output:\n"
        "  --csv [--csv-header]     one CSV row instead of the human summary\n"
        "  --metallib PATH          shader library (default: next to the binary)\n");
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
        else if (a == "--state-mb") c.state_mb = atof(val());
        else if (a == "--rounds") c.rounds = atoi(val());
        else if (a == "--work") c.work = atoi(val());
        else if (a == "--dirty") c.dirty = atof(val());
        else if (a == "--span") c.span = strtoull(val(), nullptr, 10);
        else if (a == "--readback") c.readback = atof(val());
        else if (a == "--page") c.page = strtoull(val(), nullptr, 10);
        else if (a == "--dispatches") c.dispatches = atoi(val());
        else if (a == "--threads") c.threads = atoi(val());
        else if (a == "--gpu-reads") c.gpu_reads = atoi(val());
        else if (a == "--inflight") c.inflight = atoi(val());
        else if (a == "--frames") c.frames = atoi(val());
        else if (a == "--warmup") c.warmup = atoi(val());
        else if (a == "--csv") c.csv = true;
        else if (a == "--csv-header") c.csv_header = true;
        else if (a == "--metallib") c.metallib = val();
        else die("unknown option '%s' (see --help)", a.c_str());
    }
    size_t os_page = (size_t)getpagesize();
    if (c.span < HMAB_PARTICLE_BYTES || c.span % HMAB_PARTICLE_BYTES) die("--span must be a multiple of %d", HMAB_PARTICLE_BYTES);
    if (c.state_mb * kMB < c.span) die("--state-mb is smaller than one span");
    if (c.dirty < 0 || c.dirty > 1) die("--dirty must be in 0..1");
    if (c.readback < 0 || c.readback > 1) die("--readback must be in 0..1");
    if (c.rounds < 1 || c.frames < 1 || c.warmup < 0 || c.work < 0 || c.dispatches < 1) die("rounds, frames, dispatches >= 1; warmup, work >= 0");
    if (c.threads < 1 || c.threads > 64) die("--threads must be in 1..64");
    if (c.gpu_reads < 1 || c.gpu_reads > 256) die("--gpu-reads must be in 1..256");
    if (c.inflight < 0 || c.inflight > 16) die("--inflight must be in 0..16");
    if (c.inflight > 0) {
        // N + 1 staging copies of the state; the host copy of dual is never in sync in this mode.
        if (c.state_mb > 64) die("--inflight needs --state-mb <= 64");
        if (c.variant == Variant::Dual && (c.upload != Upload::Gather || c.download != Download::Readback))
            die("--inflight with dual needs --upload gather --download readback");
    }
    if (c.page < os_page || c.page % os_page) die("--page must be a multiple of the OS page (%zu)", os_page);
    if (c.variant == Variant::Dual) {
        // A full or page-granular upload copies bytes the CPU did not write; they
        // are current on the host only if the whole state came back from the GPU.
        if (c.upload != Upload::Spans && c.upload != Upload::Gather && c.download != Download::Full)
            die("--upload %s needs --download full (otherwise stale host bytes overwrite GPU results)", kUploadNames[(int)c.upload]);
        if (c.track == Track::Mprotect && c.upload != Upload::Pages) die("--track mprotect needs --upload pages");
    }
    return c;
}

static Shape make_shape(const Config& c) {
    Shape s{};
    s.span_particles = (uint32_t)(c.span / HMAB_PARTICLE_BYTES);
    s.slots = (uint32_t)((size_t)(c.state_mb * kMB) / c.span);
    s.particles = s.slots * s.span_particles;
    s.bytes = (size_t)s.particles * HMAB_PARTICLE_BYTES;
    s.spans = (uint32_t)llround(c.dirty * s.slots);
    s.readback = (uint32_t)llround(c.readback * s.particles);
    s.align_slots = hmab_align_slots(c.span, c.page);
    if ((uint32_t)c.dispatches > s.particles) die("--dispatches exceeds particle count");
    return s;
}

// ---- CPU half of the contract ---------------------------------------------

static void cpu_init(Particle* st, uint32_t n) {
    for (uint32_t p = 0; p < n; ++p)
        for (uint32_t k = 0; k < 4; ++k) {
            st[p].pos[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k);
            st[p].vel[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k + 4);
        }
}

// Spans of (f, r) whose slot lies in [lo, hi); slots[i] is written for those spans only.
static void cpu_mutate_range(Particle* st, const Shape& sh, uint32_t f, uint32_t r, uint32_t* slots, uint32_t lo, uint32_t hi) {
    uint32_t seed[8];
    for (uint32_t k = 0; k < 8; ++k) seed[k] = hmab_spawn_seed(f, r, k);
    for (uint32_t i = 0; i < sh.spans; ++i) {
        uint32_t slot = hmab_slot(f, r, i, sh.slots);
        if (slot < lo || slot >= hi) continue;
        slots[i] = slot;
        uint32_t p0 = slot * sh.span_particles;
        for (uint32_t j = 0; j < sh.span_particles; ++j) {
            Particle& q = st[p0 + j];
            for (uint32_t k = 0; k < 4; ++k) {
                q.pos[k] = hmab_spawn_from_seed(p0 + j, seed[k], k);
                q.vel[k] = hmab_spawn_from_seed(p0 + j, seed[k + 4], k + 4);
            }
        }
    }
}

static void cpu_mutate(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots, HmabPool& pool) {
    slots.resize(sh.spans);
    uint32_t* out = slots.data();
    pool.run([&](unsigned t) {
        uint32_t lo, hi;
        hmab_part_range(t, pool.size(), sh.slots, sh.align_slots, &lo, &hi);
        cpu_mutate_range(st, sh, f, r, out, lo, hi);
    });
}

static uint32_t cpu_count(const Particle* st, uint32_t n) {
    uint32_t c = 0;
    for (uint32_t p = 0; p < n; ++p) c += st[p].pos[0] > 0.0f;
    return c;
}

static uint64_t fnv1a(const void* data, size_t len) {
    const uint8_t* b = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// ---- write-fault dirty tracking (what a recompiler does for guest memory) ---

static uint8_t* g_track_base = nullptr;
static size_t g_track_len = 0;
static size_t g_track_page = 0;
static uint8_t* g_dirty_pages = nullptr;
static std::atomic<uint64_t> g_faults{0};  // written by every CPU thread's faults
static struct sigaction g_prev_segv, g_prev_bus;

static void on_write_fault(int sig, siginfo_t* si, void* uc) {
    uint8_t* a = (uint8_t*)si->si_addr;
    if (a >= g_track_base && a < g_track_base + g_track_len) {
        size_t pg = (size_t)(a - g_track_base) / g_track_page;
        g_dirty_pages[pg] = 1;
        mprotect(g_track_base + pg * g_track_page, g_track_page, PROT_READ | PROT_WRITE);
        g_faults.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    struct sigaction* prev = sig == SIGBUS ? &g_prev_bus : &g_prev_segv;
    if (prev->sa_flags & SA_SIGINFO) prev->sa_sigaction(sig, si, uc);
    else { sigaction(sig, prev, nullptr); }  // re-fault into the default action
}

static void install_fault_tracking(uint8_t* base, size_t len, size_t page, uint8_t* dirty) {
    g_track_base = base;
    g_track_len = len;
    g_track_page = page;
    g_dirty_pages = dirty;
    struct sigaction sa {};
    sa.sa_sigaction = on_write_fault;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &g_prev_segv);
    sigaction(SIGBUS, &sa, &g_prev_bus);
}

// Runs of set bytes in a page bitmap -> byte ranges clipped to the state size.
static void page_runs(const std::vector<uint8_t>& bits, size_t page, size_t limit, std::vector<Range>& out) {
    out.clear();
    size_t n = bits.size();
    for (size_t i = 0; i < n;) {
        if (!bits[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && bits[j]) ++j;
        size_t off = i * page;
        out.push_back({off, std::min(j * page, limit) - off});
        i = j;
    }
}

// ---- Metal ------------------------------------------------------------------

struct Gpu {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> integrate, spawn, count, reads, gather, clear;
};

static std::string default_metallib() {
    char path[4096];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0) die("executable path too long");
    std::string p = path;
    return p.substr(0, p.find_last_of('/')) + "/hmab.metallib";
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) die("kernel %s missing in metallib", name.UTF8String);
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) die("pipeline %s: %s", name.UTF8String, err.localizedDescription.UTF8String);
    return ps;
}

static Gpu make_gpu(const Config& c) {
    Gpu g;
    g.device = MTLCreateSystemDefaultDevice();
    if (!g.device) die("no Metal device");
    g.queue = [g.device newCommandQueue];
    std::string path = c.metallib.empty() ? default_metallib() : c.metallib;
    NSError* err = nil;
    id<MTLLibrary> lib = [g.device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&err];
    if (!lib) die("metallib %s: %s", path.c_str(), err.localizedDescription.UTF8String);
    g.integrate = make_pipeline(g.device, lib, @"integrate");
    g.spawn = make_pipeline(g.device, lib, @"spawn");
    g.count = make_pipeline(g.device, lib, @"count_positive");
    g.reads = make_pipeline(g.device, lib, @"read_pass");
    g.gather = make_pipeline(g.device, lib, @"gather_upload");
    g.clear = make_pipeline(g.device, lib, @"clear_counter");
    return g;
}

static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, NSUInteger threads) {
    NSUInteger tg = std::min<NSUInteger>(kThreadgroup, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

// Integration split into cfg.dispatches equal ranges; `count` must already be bound at index 1.
static void encode_integrate(id<MTLComputeCommandEncoder> enc, const Gpu& g, id<MTLBuffer> state, const Shape& sh, const Config& c) {
    [enc setComputePipelineState:g.integrate];
    [enc setBuffer:state offset:0 atIndex:0];
    for (int d = 0; d < c.dispatches; ++d) {
        uint32_t lo = (uint32_t)((uint64_t)sh.particles * d / c.dispatches);
        uint32_t hi = (uint32_t)((uint64_t)sh.particles * (d + 1) / c.dispatches);
        HmabIntegrateParams prm{lo, hi - lo, (uint32_t)c.work, 0};
        [enc setBytes:&prm length:sizeof(prm) atIndex:2];
        dispatch(enc, g.integrate, hi - lo);
    }
}

// --gpu-reads N: N-1 read-only passes over the state; the integrate pass is the N-th.
static void encode_reads(id<MTLComputeCommandEncoder> enc, const Gpu& g, id<MTLBuffer> state, id<MTLBuffer> out, const Shape& sh, const Config& c) {
    if (c.gpu_reads <= 1) return;
    uint32_t words = sh.particles * (HMAB_PARTICLE_BYTES / 16);
    [enc setComputePipelineState:g.reads];
    [enc setBuffer:state offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&words length:sizeof(words) atIndex:2];
    for (int k = 1; k < c.gpu_reads; ++k) dispatch(enc, g.reads, words);
}

static double gpu_ms(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusCompleted)
        die("command buffer failed: %s", cb.error.localizedDescription.UTF8String);
    // A spin can see Completed before the timestamps are filled in; waitUntilCompleted then
    // returns at once with them set.
    [cb waitUntilCompleted];
    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    if (!(ms >= 0)) die("command buffer GPU timestamps not set (start %f, end %f)", cb.GPUStartTime, cb.GPUEndTime);
    return ms;
}

// Spin keeps the CPU busy while it waits: a blocking wait lets the core idle and
// the next CPU phase starts slower (findings_0312_2340.md).
static void commit_and_wait(id<MTLCommandBuffer> cb, FrameStats& s, Wait wait) {
    auto t = Clock::now();
    [cb commit];
    if (wait == Wait::Spin) {
        while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError) {}
    } else {
        [cb waitUntilCompleted];
    }
    s.wait_ms += ms_since(t);
    s.gpu_ms += gpu_ms(cb);
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, id<MTLBuffer> dst, size_t bytes) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    gpu_ms(cb);
}

// ---- variants -----------------------------------------------------------------

struct Run {
    const Config& c;
    const Shape& sh;
    Gpu& g;
    std::vector<uint32_t> slots;
    std::vector<Range> ranges;
    std::vector<uint8_t> page_bits;
    HmabSlotRuns slot_runs;
    HmabPool pool;

    // uma: one shared buffer
    id<MTLBuffer> shared = nil;
    // dual: host copy (page-aligned, wrapped without copy) + private GPU copy
    uint8_t* host_mem = nullptr;
    size_t host_len = 0;
    id<MTLBuffer> host = nil, priv = nil;
    // --upload gather: item list in shared memory, read in place by the kernel (no list copy on UMA)
    id<MTLBuffer> items = nil;
    size_t max_items = 0;
    uint32_t n_items = 0;
    // gpu: private state + per-round counters
    id<MTLBuffer> counters = nil;
    id<MTLBuffer> read_out = nil;  // XOR of the --gpu-reads passes (keeps them from being optimized away)
    // --inflight N >= 1: rings of N + 1 (staging copies of the state, gather item lists, readback
    // prefixes), slot g mod (N + 1) for global round g; committed command buffers, oldest first
    std::vector<id<MTLBuffer>> staging_ring, items_ring, readback_ring;
    std::deque<std::pair<uint64_t, id<MTLCommandBuffer>>> in_flight;
    uint32_t count_init = 0;  // the decision for rounds g < N: count over the initial state

    Run(const Config& c_, const Shape& sh_, Gpu& g_) : c(c_), sh(sh_), g(g_), slot_runs(sh_.slots), pool((unsigned)c_.threads) {}

    void setup() {
        read_out = [g.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> staging = [g.device newBufferWithLength:sh.bytes options:MTLResourceStorageModeShared];
        cpu_init((Particle*)staging.contents, sh.particles);
        count_init = cpu_count((const Particle*)staging.contents, sh.readback);
        switch (c.variant) {
            case Variant::Uma:
                shared = staging;
                break;
            case Variant::Dual: {
                // Whole tracking pages (--page is a multiple of the OS page): mprotect and the fault
                // handler work on whole --page pages, so they must never reach past the mapping.
                host_len = (sh.bytes + c.page - 1) / c.page * c.page;
                void* mem = mmap(nullptr, host_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (mem == MAP_FAILED) die("mmap %zu bytes failed", host_len);
                host_mem = (uint8_t*)mem;
                memcpy(host_mem, staging.contents, sh.bytes);
                host = [g.device newBufferWithBytesNoCopy:host_mem length:host_len options:MTLResourceStorageModeShared deallocator:nil];
                if (!host) die("newBufferWithBytesNoCopy failed");
                priv = [g.device newBufferWithLength:sh.bytes options:MTLResourceStorageModePrivate];
                blit_copy(g.queue, host, priv, sh.bytes);
                if (c.upload == Upload::Gather) {
                    // Every range is whole slots; each adds at most one item shorter than kGatherChunk.
                    max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
                    items = [g.device newBufferWithLength:max_items * sizeof(GatherItem) options:MTLResourceStorageModeShared];
                }
                page_bits.assign((sh.bytes + c.page - 1) / c.page, 0);
                if (c.track == Track::Mprotect) {
                    install_fault_tracking(host_mem, sh.bytes, c.page, page_bits.data());
                    protect_all();
                }
                break;
            }
            case Variant::Gpu:
                priv = [g.device newBufferWithLength:sh.bytes options:MTLResourceStorageModePrivate];
                blit_copy(g.queue, staging, priv, sh.bytes);
                if (c.inflight == 0) {
                    counters = [g.device newBufferWithLength:sizeof(uint32_t) * c.rounds options:MTLResourceStorageModeShared];
                } else {
                    // Ring: slot g mod (N + 1) holds the decision of round g; rounds g < N use the
                    // initial state's count, later slots are written by the count after round g - N.
                    counters = [g.device newBufferWithLength:sizeof(uint32_t) * (c.inflight + 1) options:MTLResourceStorageModeShared];
                    uint32_t* ring = (uint32_t*)counters.contents;
                    for (int k = 0; k <= c.inflight; ++k) ring[k] = count_init;
                }
                break;
        }
        if (c.inflight > 0 && c.variant != Variant::Gpu) {
            size_t rb_bytes = std::max<size_t>((size_t)sh.readback * HMAB_PARTICLE_BYTES, 16);
            max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
            for (int k = 0; k <= c.inflight; ++k) {
                staging_ring.push_back([g.device newBufferWithLength:sh.bytes options:MTLResourceStorageModeShared]);
                items_ring.push_back([g.device newBufferWithLength:max_items * sizeof(GatherItem) options:MTLResourceStorageModeShared]);
                readback_ring.push_back([g.device newBufferWithLength:rb_bytes options:MTLResourceStorageModeShared]);
            }
        }
    }

    void protect_all() {
        if (mprotect(host_mem, page_bits.size() * c.page, PROT_READ) != 0) die("mprotect: %s", strerror(errno));
    }

    void frame(uint32_t f, FrameStats& s) {
        if (c.variant == Variant::Gpu) return gpu_frame(f, s);
        for (int r = 0; r < c.rounds; ++r) {
            @autoreleasepool {
                if (c.inflight > 0) inflight_round(f, (uint32_t)r, s);
                else if (c.variant == Variant::Uma) uma_round(f, (uint32_t)r, s);
                else dual_round(f, (uint32_t)r, s);
            }
        }
    }

    // Wait until every committed round <= k has completed (oldest first; each command buffer's
    // GPU time is counted once, when it is retired).
    void wait_until(uint64_t k, FrameStats& s) {
        while (!in_flight.empty() && in_flight.front().first <= k) {
            id<MTLCommandBuffer> cb = in_flight.front().second;
            auto t = Clock::now();
            if (c.wait == Wait::Spin) {
                while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError) {}
            } else {
                [cb waitUntilCompleted];
            }
            s.wait_ms += ms_since(t);
            s.gpu_ms += gpu_ms(cb);
            in_flight.pop_front();
        }
    }

    void drain() {
        FrameStats s;
        wait_until(UINT64_MAX, s);
    }

    // --inflight N >= 1, variants A and B. Round g: the CPU writes into staging slot g mod (N+1)
    // (free once round g-N-1 is done), decides on the readback of round g-N, and commits
    // gather -> integrate -> readback copy without waiting for it.
    void inflight_round(uint32_t f, uint32_t r, FrameStats& s) {
        const uint64_t N = (uint64_t)c.inflight, gi = (uint64_t)f * c.rounds + r;
        const size_t slot = (size_t)(gi % (N + 1));
        id<MTLBuffer> state = c.variant == Variant::Uma ? shared : priv;
        if (gi >= N + 1) wait_until(gi - N - 1, s);

        auto t = Clock::now();
        cpu_mutate((Particle*)staging_ring[slot].contents, sh, f, r, slots, pool);
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        items = items_ring[slot];
        upload_ranges(s);
        s.track_ms += ms_since(t);

        if (gi >= N) wait_until(gi - N, s);
        t = Clock::now();
        uint32_t count = gi >= N ? cpu_count((const Particle*)readback_ring[(size_t)((gi - N) % (N + 1))].contents, sh.readback) : count_init;
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        if (n_items) {
            id<MTLComputeCommandEncoder> genc = [cb computeCommandEncoder];
            [genc setComputePipelineState:g.gather];
            [genc setBuffer:items offset:0 atIndex:0];
            [genc setBytes:&n_items length:sizeof(n_items) atIndex:1];
            [genc setBuffer:staging_ring[slot] offset:0 atIndex:2];
            [genc setBuffer:state offset:0 atIndex:3];
            dispatch(genc, g.gather, (NSUInteger)n_items * 32);
            [genc endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_reads(enc, g, state, read_out, sh, c);
        [enc setBytes:&count length:sizeof(count) atIndex:1];
        encode_integrate(enc, g, state, sh, c);
        [enc endEncoding];
        size_t down = (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        if (down) {
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromBuffer:state sourceOffset:0 toBuffer:readback_ring[slot] destinationOffset:0 size:down];
            [b endEncoding];
        }
        [cb commit];
        in_flight.emplace_back(gi, cb);
        s.encode_ms += ms_since(t);
        s.copy_cmds += (n_items ? 1 : 0) + (down ? 1 : 0);
        s.down_bytes += (double)down;
    }

    void uma_round(uint32_t f, uint32_t r, FrameStats& s) {
        auto t = Clock::now();
        Particle* st = (Particle*)shared.contents;
        cpu_mutate(st, sh, f, r, slots, pool);
        uint32_t count = cpu_count(st, sh.readback);
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_reads(enc, g, shared, read_out, sh, c);
        [enc setBytes:&count length:sizeof(count) atIndex:1];
        encode_integrate(enc, g, shared, sh, c);
        [enc endEncoding];
        s.encode_ms += ms_since(t);
        commit_and_wait(cb, s, c.wait);
    }

    void upload_ranges(FrameStats& s) {
        // With rounds in flight every variant stages its writes and gathers them (A included).
        const Upload policy = c.inflight > 0 ? Upload::Gather : c.upload;
        ranges.clear();
        switch (policy) {
            case Upload::Full:
                ranges.push_back({0, sh.bytes});
                break;
            case Upload::Spans:
            case Upload::Gather:
                for (const HmabSlotRun& run : slot_runs.build(slots.data(), slots.size()))
                    ranges.push_back({(size_t)run.first * c.span, (size_t)run.count * c.span});
                break;
            case Upload::Pages:
                if (c.track == Track::Soft) {
                    for (uint32_t slot : slots) {
                        size_t lo = (size_t)slot * c.span, hi = lo + c.span - 1;
                        for (size_t pg = lo / c.page; pg <= hi / c.page; ++pg) page_bits[pg] = 1;
                    }
                }
                page_runs(page_bits, c.page, sh.bytes, ranges);
                break;
        }
        for (const Range& rg : ranges) s.up_bytes += rg.length;
        if (policy == Upload::Gather) {  // the item list; its 8 bytes per item are not in up_mb
            GatherItem* out = (GatherItem*)items.contents;
            n_items = 0;
            for (const Range& rg : ranges)
                for (size_t o = 0; o < rg.length; o += kGatherChunk) {
                    if (n_items == max_items) die("gather: item list overflow");
                    out[n_items++] = {(uint32_t)(rg.offset + o), (uint32_t)std::min(kGatherChunk, rg.length - o)};
                }
        }
    }

    // Clear the dirty page set; under mprotect re-arm exactly the pages that faulted.
    void rearm_pages() {
        if (c.upload != Upload::Pages) return;
        if (c.track == Track::Mprotect)
            for (const Range& rg : ranges)
                if (mprotect(host_mem + rg.offset, (rg.length + c.page - 1) / c.page * c.page, PROT_READ) != 0)
                    die("mprotect: %s", strerror(errno));
        std::fill(page_bits.begin(), page_bits.end(), 0);
    }

    void dual_round(uint32_t f, uint32_t r, FrameStats& s) {
        uint64_t faults0 = g_faults;
        auto t = Clock::now();
        Particle* st = (Particle*)host_mem;
        cpu_mutate(st, sh, f, r, slots, pool);
        uint32_t count = cpu_count(st, sh.readback);
        s.cpu_ms += ms_since(t);
        s.faults += (double)(g_faults - faults0);

        t = Clock::now();
        upload_ranges(s);
        s.track_ms += ms_since(t);

        t = Clock::now();
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        double up_cmds = (double)ranges.size();
        if (c.upload == Upload::Gather) {
            up_cmds = n_items ? 1 : 0;  // one kernel; the list is read in place from shared memory
            if (n_items) {
                id<MTLComputeCommandEncoder> genc = [cb computeCommandEncoder];
                [genc setComputePipelineState:g.gather];
                [genc setBuffer:items offset:0 atIndex:0];
                [genc setBytes:&n_items length:sizeof(n_items) atIndex:1];
                [genc setBuffer:host offset:0 atIndex:2];
                [genc setBuffer:priv offset:0 atIndex:3];
                dispatch(genc, g.gather, (NSUInteger)n_items * 32);
                [genc endEncoding];
            }
        } else if (!ranges.empty()) {
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            for (const Range& rg : ranges)
                [b copyFromBuffer:host sourceOffset:rg.offset toBuffer:priv destinationOffset:rg.offset size:rg.length];
            [b endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_reads(enc, g, priv, read_out, sh, c);
        [enc setBytes:&count length:sizeof(count) atIndex:1];
        encode_integrate(enc, g, priv, sh, c);
        [enc endEncoding];
        size_t down = c.download == Download::Full ? sh.bytes : (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        if (down) {
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromBuffer:priv sourceOffset:0 toBuffer:host destinationOffset:0 size:down];
            [b endEncoding];
        }
        s.encode_ms += ms_since(t);
        s.copy_cmds += up_cmds + (down ? 1 : 0);
        s.down_bytes += (double)down;
        commit_and_wait(cb, s, c.wait);

        t = Clock::now();
        rearm_pages();
        s.track_ms += ms_since(t);
    }

    void gpu_frame(uint32_t f, FrameStats& s) {
        @autoreleasepool {
            auto t = Clock::now();
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            if (c.inflight > 0) {
                encode_gpu_inflight(cb, f);
                s.encode_ms += ms_since(t);
                commit_and_wait(cb, s, c.wait);
                return;
            }
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b fillBuffer:counters range:NSMakeRange(0, counters.length) value:0];
            [b endEncoding];
            // Serial dispatch order inside each encoder keeps spawn -> count -> integrate.
            for (int r = 0; r < c.rounds; ++r) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (sh.spans) {
                    HmabSpawnParams prm{f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots, 0, 0, 0};
                    [enc setComputePipelineState:g.spawn];
                    [enc setBuffer:priv offset:0 atIndex:0];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:1];
                    dispatch(enc, g.spawn, (NSUInteger)sh.spans * sh.span_particles);
                }
                if (sh.readback) {
                    [enc setComputePipelineState:g.count];
                    [enc setBuffer:priv offset:0 atIndex:0];
                    [enc setBuffer:counters offset:sizeof(uint32_t) * r atIndex:1];
                    [enc setBytes:&sh.readback length:sizeof(uint32_t) atIndex:2];
                    dispatch(enc, g.count, sh.readback);
                }
                encode_reads(enc, g, priv, read_out, sh, c);
                [enc setBuffer:counters offset:sizeof(uint32_t) * r atIndex:1];
                encode_integrate(enc, g, priv, sh, c);
                [enc endEncoding];
            }
            s.encode_ms += ms_since(t);
            commit_and_wait(cb, s, c.wait);
        }
    }

    // E with --inflight N >= 1: round g integrates with ring[g mod (N+1)]; after it, the count over
    // the new state's prefix goes to ring[(g+N) mod (N+1)], the decision of round g+N (that slot
    // belonged to round g-1, already integrated). Same semantics as A and B in this mode.
    void encode_gpu_inflight(id<MTLCommandBuffer> cb, uint32_t f) {
        const uint64_t N = (uint64_t)c.inflight;
        for (int r = 0; r < c.rounds; ++r) {
            const uint64_t gi = (uint64_t)f * c.rounds + r;
            const size_t use = (size_t)(gi % (N + 1)), next = (size_t)((gi + N) % (N + 1));
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (sh.spans) {
                HmabSpawnParams prm{f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots, 0, 0, 0};
                [enc setComputePipelineState:g.spawn];
                [enc setBuffer:priv offset:0 atIndex:0];
                [enc setBytes:&prm length:sizeof(prm) atIndex:1];
                dispatch(enc, g.spawn, (NSUInteger)sh.spans * sh.span_particles);
            }
            encode_reads(enc, g, priv, read_out, sh, c);
            [enc setBuffer:counters offset:sizeof(uint32_t) * use atIndex:1];
            encode_integrate(enc, g, priv, sh, c);
            // Same encoder, serial dispatch order: integrate -> clear -> count.
            [enc setComputePipelineState:g.clear];
            [enc setBuffer:counters offset:sizeof(uint32_t) * next atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            if (sh.readback) {
                [enc setComputePipelineState:g.count];
                [enc setBuffer:priv offset:0 atIndex:0];
                [enc setBuffer:counters offset:sizeof(uint32_t) * next atIndex:1];
                [enc setBytes:&sh.readback length:sizeof(uint32_t) atIndex:2];
                dispatch(enc, g.count, sh.readback);
            }
            [enc endEncoding];
        }
    }

    uint64_t checksum() {
        if (c.variant == Variant::Uma) return fnv1a(shared.contents, sh.bytes);
        id<MTLBuffer> out = [g.device newBufferWithLength:sh.bytes options:MTLResourceStorageModeShared];
        blit_copy(g.queue, priv, out, sh.bytes);
        return fnv1a(out.contents, sh.bytes);
    }
};

// ---- reporting ----------------------------------------------------------------

static double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5));
    return v[i];
}

static std::string chip_name() {
    char buf[256];
    size_t len = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) != 0) return "unknown";
    return buf;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        Config c = parse_args(argc, argv);
        Shape sh = make_shape(c);
        Gpu g = make_gpu(c);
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
        uint64_t sum = run.checksum();

        std::vector<double> ft;
        FrameStats m;
        for (const FrameStats& s : frames) {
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
                   chip_name().c_str(), kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight, (double)sh.bytes / kMB, c.rounds, c.work,
                   c.dirty, c.span, c.readback, c.page, c.dispatches, c.frames, med, p95, 1000.0 / med, m.cpu_ms / n,
                   m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n, m.up_bytes / n / kMB, m.down_bytes / n / kMB,
                   m.copy_cmds / n, m.faults / n, (unsigned long long)sum);
        } else {
            printf("HMAB metal-lab  %s  %s  variant=%s upload=%s download=%s track=%s wait=%s threads=%d gpu_reads=%d inflight=%d\n", chip_name().c_str(),
                   g.device.name.UTF8String, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight);
            printf("state %.1f MB (%u particles), rounds %d, work %d, dirty %.3f x %zu B spans (%u/round), readback %.3f, dispatches %d\n",
                   (double)sh.bytes / kMB, sh.particles, c.rounds, c.work, c.dirty, c.span, sh.spans, c.readback, c.dispatches);
            printf("frame    median %.3f ms  p95 %.3f ms  (%.1f fps, %d frames)\n", med, p95, 1000.0 / med, c.frames);
            printf("per frame: cpu %.3f  track %.3f  encode %.3f  wait %.3f (gpu busy %.3f) ms\n", m.cpu_ms / n,
                   m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n);
            if (dual)
                printf("traffic per frame: up %.2f MB  down %.2f MB  copy cmds %.0f  write faults %.0f\n",
                       m.up_bytes / n / kMB, m.down_bytes / n / kMB, m.copy_cmds / n, m.faults / n);
            printf("checksum %016llx\n", (unsigned long long)sum);
        }
        // Push the result out before teardown: with stdout on a pipe it would otherwise sit in the
        // C runtime buffer until exit (as in cuda-lab, findings_0412_1805).
        fflush(stdout);
    }
    return 0;
}
