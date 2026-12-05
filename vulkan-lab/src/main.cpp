// HMAB Vulkan implementation (docs/work/PLAN_vulkan.md). Workload values come exclusively from
// hmab_spec.h; the CPU phase is cuda-lab's cpu_phase.cpp, the shaders are shaders/hmab.hlsl.
// Variants: C dual (host-visible system memory + device-local VRAM, copies), D zerocopy (the GPU
// works on host memory over PCIe), E gpu (everything on the GPU), F rebar (the state in
// device-local, host-visible VRAM: the CPU writes it in place over resizable BAR).
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <vulkan/vulkan.h>

#include "hmab_pool.h"  // hmab_align_slots: thread ranges on tracking page boundaries
#include "hmab_ranges.h"
#include "hmab_spec.h"
#include "cpu_phase.h"  // Particle and the CPU half of the contract (cuda-lab/src, shared)

#include "integrate.h"  // SPIR-V of shaders/hmab.hlsl, one array per entry point (build/spv)
#include "integrate_mapped.h"
#include "spawn.h"
#include "count_positive.h"
#include "read_pass.h"
#include "gather.h"

static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

enum class Variant { Dual, ZeroCopy, Gpu, Rebar };
enum class Upload { Full, Spans, Pages, Gather };
enum class Download { Full, Readback };
enum class Track { Soft, Mprotect, Writewatch };
enum class Wait { Block, Spin };

static const char* kVariantNames[] = {"dual", "zerocopy", "gpu", "rebar"};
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
    uint32_t spans;        // spans written per round
    uint32_t readback;     // readback prefix in particles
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

// --upload gather: the spans ranges split into items of at most kGatherChunk bytes; offsets and
// lengths are multiples of 32 bytes (a particle). 32 threads copy one item.
struct GatherItem { uint32_t offset, length; };
static constexpr size_t kGatherChunk = 4096;
static constexpr uint32_t kGroup = 256;  // numthreads of every shader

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
        "  --variant dual|zerocopy|gpu|rebar  C: host memory + VRAM with copies, D: host memory only,\n"
        "                           E: GPU only, F: CPU-visible VRAM (resizable BAR) (default dual)\n"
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
        "  --wait block|spin        CPU wait for the GPU: vkWaitForFences, or poll vkGetFenceStatus\n"
        "                           like a game render thread (default block)\n"
        "  --inflight N             rounds in flight, 0..16 (default 0: wait for every round). N >= 1:\n"
        "                           the CPU decides on the readback of round g-N, writes into one of\n"
        "                           N+1 staging copies, and a gather dispatch moves them into the state;\n"
        "                           dual needs --upload gather --download readback; --state-mb <= 64\n"
        "dual only:\n"
        "  --upload full|spans|pages|gather  host->GPU copy policy; spans and pages: one region per range\n"
        "                              in one vkCmdCopyBuffer; gather: one dispatch reads the ranges from\n"
        "                              host memory (default full)\n"
        "  --download full|readback    GPU->host copy policy (default full)\n"
        "  --track soft|mprotect|writewatch  dirty page detection: from the slot list, write faults\n"
        "                              (Windows: VirtualProtect), or GetWriteWatch (Windows only) (default soft)\n"
        "  --page BYTES                tracking page, multiple of the OS page (default 16384)\n"
        "rebar: the CPU writes the state in VRAM and never reads it (CPU reads of BAR memory run below\n"
        "  0.1 GB/s); the count reads a host copy of the readback prefix, which the GPU copies after\n"
        "  every round and the CPU also writes its prefix spans into. With --inflight: the N+1 staging\n"
        "  copies are in CPU-visible VRAM and the state in plain VRAM (C gather with VRAM staging)\n"
        "output:\n"
        "  --csv [--csv-header]     one CSV row instead of the human summary\n"
        "  --verify                compare final state with independent CPU integration (small runs)\n"
        "environment: HMAB_VK_VALIDATION=1 enables the Khronos validation layer (errors fail the run)\n");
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

// ---- CPU half of the contract: cuda-lab/src/cpu_phase.cpp ----------------------------------

static void cpu_init(Particle* st, uint32_t n) { hmab_cpu_init(st, n); }

static void cpu_mutate(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots, int threads) {
    slots.resize(sh.spans);
    CpuShape cs{sh.span_particles, sh.slots, sh.spans, sh.align_slots};
    hmab_cpu_mutate(st, cs, f, r, slots.data(), (uint32_t)threads);
}

static uint32_t cpu_count(const Particle* st, uint32_t n) { return hmab_cpu_count(st, n); }

// rebar: the spans of (f, r) that fall in the readback prefix, written into the host copy of
// the prefix too (the same values as cpu_mutate writes into VRAM, hmab_spec.h). On --threads
// threads, each writing its own particle range of the prefix (findings_0412_2335, finding 4:
// on one thread this second write did not scale with --threads).
static void cpu_mutate_prefix(Particle* prefix, const Shape& sh, uint32_t f, uint32_t r, const std::vector<uint32_t>& slots, int threads) {
    static std::unique_ptr<HmabPool> pool;
    if (!pool || pool->size() != (unsigned)threads) pool.reset(new HmabPool((unsigned)threads));
    uint32_t seed[8];
    for (uint32_t k = 0; k < 8; ++k) seed[k] = hmab_spawn_seed(f, r, k);
    // Shape in locals (clang-cl -fno-strict-aliasing, as in cpu_phase.cpp's mutate_range).
    const uint32_t span_particles = sh.span_particles, readback = sh.readback;
    const uint32_t* list = slots.data();
    const size_t n = slots.size();
    const unsigned parts = pool->size();
    pool->run([&](unsigned t) {
        // Seed and pointers copied into the thread's own locals: read through the lambda's
        // references, every store to the prefix forced a reload (-fno-strict-aliasing) and
        // one thread took ~1.5x the time of the loop before threading.
        uint32_t sd[8];
        for (uint32_t k = 0; k < 8; ++k) sd[k] = seed[k];
        Particle* const out = prefix;
        const uint32_t* const ids = list;
        const size_t count = n;
        const uint32_t spp = span_particles;
        const uint32_t lo = (uint32_t)((uint64_t)readback * t / parts), hi = (uint32_t)((uint64_t)readback * (t + 1) / parts);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t p0 = ids[i] * spp;
            const uint32_t a = std::max(p0, lo), e = std::min(p0 + spp, hi);
            for (uint32_t p = a; p < e; ++p) {
                Particle& q = out[p];
                for (uint32_t k = 0; k < 4; ++k) {
                    q.pos[k] = hmab_spawn_from_seed(p, sd[k], k);
                    q.vel[k] = hmab_spawn_from_seed(p, sd[k + 4], k + 4);
                }
            }
        }
    });
}

static uint64_t fnv1a(const void* data, size_t len) {
    const uint8_t* b = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// ---- Write-fault tracking (as cuda-lab) ----------------------------------------------------
// Only CPU mutation faults are intercepted; the GPU's copies use the imported physical pages.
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
    if ((info->si_code == SEGV_ACCERR || sig == SIGBUS) && resolve_fault((uintptr_t)info->si_addr)) { errno = saved_errno; return; }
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
#if defined(__APPLE__)
    if (sigaction(SIGBUS, &sa, nullptr)) die("sigaction: %s", strerror(errno));
#endif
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

// ---- Vulkan: loader, function table ---------------------------------------------------------

#define HMAB_VK_INSTANCE_FUNCS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) \
    X(vkGetDeviceProcAddr)
#define HMAB_VK_DEVICE_FUNCS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) X(vkResetCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdCopyBuffer) X(vkCmdPipelineBarrier) X(vkCmdFillBuffer) \
    X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkCreateQueryPool) X(vkDestroyQueryPool) \
    X(vkGetQueryPoolResults) X(vkCreateFence) X(vkDestroyFence) X(vkResetFences) X(vkWaitForFences) \
    X(vkGetFenceStatus) X(vkQueueSubmit) X(vkDeviceWaitIdle)

#define HMAB_VK_DECLARE(name) static PFN_##name name = nullptr;
HMAB_VK_INSTANCE_FUNCS(HMAB_VK_DECLARE)
HMAB_VK_DEVICE_FUNCS(HMAB_VK_DECLARE)
static PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT = nullptr;  // optional

static const char* vk_result(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
        default: return "VkResult";
    }
}
#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) \
    die("%s: %s (%d) (%s:%d)", #call, vk_result(r_), (int)r_, __FILE__, __LINE__); } while (0)

static std::atomic<int> g_validation_errors{0};
static VKAPI_ATTR VkBool32 VKAPI_CALL on_validation(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                                    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        fprintf(stderr, "vulkan validation: %s\n", data->pMessage);
        if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ++g_validation_errors;
    }
    return VK_FALSE;
}

struct Pipelines { VkPipeline integrate, integrate_mapped, spawn, count, read_pass, gather; };

struct Vk {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    VkInstance inst = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger = nullptr;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mp{};
    uint32_t subgroup_size = 0, loader_version = 0, family = 0;
    VkDeviceSize host_import_alignment = 0;  // VK_EXT_external_memory_host, 0 if missing
    bool validation = false;
    double timestamp_ms = 0;  // milliseconds per timestamp tick
    uint64_t timestamp_mask = 0;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t host_type = UINT32_MAX, uncached_type = UINT32_MAX, device_type = UINT32_MAX, bar_type = UINT32_MAX;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    Pipelines pipe{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    // --inflight N >= 1: a ring of N + 1 slots, each with its own command buffer, fence, timestamp
    // pair and descriptor set; cmd points at the slot being recorded (main_cmd otherwise).
    VkCommandBuffer main_cmd = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> slot_cmd;
    std::vector<VkFence> slot_fence;
    std::vector<VkDescriptorSet> slot_set;
    VkQueryPool slot_queries = VK_NULL_HANDLE;
    static constexpr uint32_t kMaxSlots = 17;

    Vk() {
#if defined(_WIN32)
        lib = LoadLibraryA("vulkan-1.dll");
        auto gipa = lib ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr"))) : nullptr;
#else
#if defined(__APPLE__)
        const char* names[] = {"libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"};
#else
        const char* names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
        for (const char* n : names) if (!lib) lib = dlopen(n, RTLD_NOW | RTLD_LOCAL);
        auto gipa = lib ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr")) : nullptr;
#endif
        if (!gipa) die("Vulkan loader not found (vulkan-1.dll / libvulkan)");
        auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        auto enum_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(gipa(nullptr, "vkEnumerateInstanceVersion"));
        auto enum_layers = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(gipa(nullptr, "vkEnumerateInstanceLayerProperties"));
        auto enum_exts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(gipa(nullptr, "vkEnumerateInstanceExtensionProperties"));
        if (enum_version) enum_version(&loader_version);
        if (loader_version < VK_API_VERSION_1_1) die("Vulkan 1.1 loader required");

        const char* layer = "VK_LAYER_KHRONOS_validation";
        if (const char* env = getenv("HMAB_VK_VALIDATION"); env && strcmp(env, "0")) {
            uint32_t n = 0; enum_layers(&n, nullptr);
            std::vector<VkLayerProperties> ls(n); enum_layers(&n, ls.data());
            for (auto& l : ls) validation |= !strcmp(l.layerName, layer);
            if (!validation) die("HMAB_VK_VALIDATION is set, but the validation layer is missing (LunarG Vulkan SDK)");
        }
        std::vector<const char*> exts;
        uint32_t n = 0; enum_exts(nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> available(n); enum_exts(nullptr, &n, available.data());
        auto has_ext = [&](const char* name) {
            for (auto& e : available) if (!strcmp(e.extensionName, name)) return true;
            return false;
        };
        if (validation) exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        // MoltenVK (macOS) is a portability implementation: listed only when asked for.
        if (has_ext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "hmab-vulkan-lab";
        app.apiVersion = VK_API_VERSION_1_1;
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = validation ? 1 : 0;
        ici.ppEnabledLayerNames = &layer;
        ici.enabledExtensionCount = (uint32_t)exts.size();
        ici.ppEnabledExtensionNames = exts.data();
        VK(create_instance(&ici, nullptr, &inst));
#define HMAB_VK_LOAD_INSTANCE(name) name = reinterpret_cast<PFN_##name>(gipa(inst, #name)); \
        if (!name) die("missing Vulkan function %s", #name);
        HMAB_VK_INSTANCE_FUNCS(HMAB_VK_LOAD_INSTANCE)
        if (validation) {
            auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(gipa(inst, "vkCreateDebugUtilsMessengerEXT"));
            destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(gipa(inst, "vkDestroyDebugUtilsMessengerEXT"));
            VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            mi.pfnUserCallback = on_validation;
            VK(create(inst, &mi, nullptr, &messenger));
        }
        pick_device();
        create_device();
        create_pipelines();
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = family;
        VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        VK(vkAllocateCommandBuffers(dev, &cai, &cmd));
        main_cmd = cmd;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(dev, &fi, nullptr, &fence));
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2;
        VK(vkCreateQueryPool(dev, &qi, nullptr, &queries));
    }
    ~Vk() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            vkDestroyQueryPool(dev, queries, nullptr);
            vkDestroyFence(dev, fence, nullptr);
            for (VkFence f : slot_fence) vkDestroyFence(dev, f, nullptr);
            if (slot_queries) vkDestroyQueryPool(dev, slot_queries, nullptr);
            vkDestroyCommandPool(dev, pool, nullptr);
            if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
            for (VkPipeline p : {pipe.integrate, pipe.integrate_mapped, pipe.spawn, pipe.count, pipe.read_pass, pipe.gather})
                vkDestroyPipeline(dev, p, nullptr);
            vkDestroyPipelineLayout(dev, layout, nullptr);
            vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (messenger) destroy_messenger(inst, messenger, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        // The loader stays loaded until process exit (unloading it races driver threads).
    }

    // The first discrete GPU, else the first device; one queue family with compute.
    void pick_device() {
        uint32_t n = 0;
        VK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
        if (!n) die("no Vulkan device");
        std::vector<VkPhysicalDevice> pds(n);
        VK(vkEnumeratePhysicalDevices(inst, &n, pds.data()));
        pd = pds[0];
        for (auto c : pds) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(c, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = c; break; }
        }
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, &sg};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &hostp};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        props = p2.properties;
        if (props.apiVersion < VK_API_VERSION_1_1) die("the device does not support Vulkan 1.1");
        subgroup_size = sg.subgroupSize;
        VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if ((sg.supportedOperations & need) != need || !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
            die("the device lacks subgroup ballot/arithmetic/shuffle in compute shaders");
        host_import_alignment = hostp.minImportedHostPointerAlignment;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> fams(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nf, fams.data());
        family = UINT32_MAX;
        for (uint32_t i = 0; i < nf && family == UINT32_MAX; ++i)
            if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) family = i;
        if (family == UINT32_MAX) die("no compute queue");
        if (fams[family].timestampValidBits == 0) die("the compute queue has no timestamps");
        timestamp_mask = fams[family].timestampValidBits >= 64 ? ~0ull : (1ull << fams[family].timestampValidBits) - 1;
        timestamp_ms = props.limits.timestampPeriod * 1e-6;
        // Memory types: host = host-visible system memory, cached if offered (like cudaHostAlloc);
        // uncached = host-visible system memory without HOST_CACHED (write-combined for the CPU);
        // device = device-local only; bar = device-local and host-visible, the largest heap.
        const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        auto heap = [&](uint32_t t) { return mp.memoryHeaps[mp.memoryTypes[t].heapIndex].size; };
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            bool local = f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, visible = (f & hv) == hv;
            if (visible && !local && (host_type == UINT32_MAX ||
                ((f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && !(mp.memoryTypes[host_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))))
                host_type = i;
            if (visible && !local && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && uncached_type == UINT32_MAX) uncached_type = i;
            if (local && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && device_type == UINT32_MAX) device_type = i;
            if (local && visible && (bar_type == UINT32_MAX || heap(i) > heap(bar_type))) bar_type = i;
        }
        if (host_type == UINT32_MAX) die("no host-visible system memory type");
        if (uncached_type == UINT32_MAX) uncached_type = host_type;
        if (device_type == UINT32_MAX) {  // unified memory (e.g. MoltenVK on Apple Silicon): every type is local
            for (uint32_t i = 0; i < mp.memoryTypeCount && device_type == UINT32_MAX; ++i)
                if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) device_type = i;
        }
        if (device_type == UINT32_MAX) die("no device-local memory type");
    }

    void create_device() {
        uint32_t n = 0;
        VK(vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr));
        std::vector<VkExtensionProperties> es(n);
        VK(vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, es.data()));
        auto has = [&](const char* name) {
            for (auto& e : es) if (!strcmp(e.extensionName, name)) return true;
            return false;
        };
        std::vector<const char*> exts;
        bool host_import = has(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (host_import) exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        else host_import_alignment = 0;
        if (has("VK_KHR_portability_subset")) exts.push_back("VK_KHR_portability_subset");
        float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family; q.queueCount = 1; q.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q;
        dci.enabledExtensionCount = (uint32_t)exts.size(); dci.ppEnabledExtensionNames = exts.data();
        VK(vkCreateDevice(pd, &dci, nullptr, &dev));
#define HMAB_VK_LOAD_DEVICE(name) name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(dev, #name)); \
        if (!name) die("missing Vulkan function %s", #name);
        HMAB_VK_DEVICE_FUNCS(HMAB_VK_LOAD_DEVICE)
        if (host_import)
            vkGetMemoryHostPointerPropertiesEXT = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
        vkGetDeviceQueue(dev, family, 0, &queue);
    }

    VkPipeline pipeline(const unsigned char* code, size_t size, const char* entry) {
        std::vector<uint32_t> words((size + 3) / 4);
        memcpy(words.data(), code, size);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = size; si.pCode = words.data();
        VkShaderModule mod;
        VK(vkCreateShaderModule(dev, &si, nullptr, &mod));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = entry;
        ci.layout = layout;
        VkPipeline p;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        vkDestroyShaderModule(dev, mod, nullptr);
        return p;
    }

    void create_pipelines() {
        VkDescriptorSetLayoutBinding b[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 5; li.pBindings = b;
        VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &set_layout));
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pr;
        VK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));
        pipe.integrate = pipeline(spv_integrate, sizeof spv_integrate, "integrate");
        pipe.integrate_mapped = pipeline(spv_integrate_mapped, sizeof spv_integrate_mapped, "integrate_mapped");
        pipe.spawn = pipeline(spv_spawn, sizeof spv_spawn, "spawn");
        pipe.count = pipeline(spv_count_positive, sizeof spv_count_positive, "count_positive");
        pipe.read_pass = pipeline(spv_read_pass, sizeof spv_read_pass, "read_pass");
        pipe.gather = pipeline(spv_gather, sizeof spv_gather, "gather");
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * (1 + kMaxSlots)};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1 + kMaxSlots; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool; ai.descriptorSetCount = 1; ai.pSetLayouts = &set_layout;
        VK(vkAllocateDescriptorSets(dev, &ai, &set));
    }

    // Recording and submission of one command buffer; finish() waits like the --wait mode.
    void make_slots(uint32_t n) {
        if (n > kMaxSlots) die("too many slots");
        slot_cmd.resize(n); slot_fence.resize(n); slot_set.resize(n);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = n;
        VK(vkAllocateCommandBuffers(dev, &cai, slot_cmd.data()));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        for (auto& f : slot_fence) VK(vkCreateFence(dev, &fi, nullptr, &f));
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2 * n;
        VK(vkCreateQueryPool(dev, &qi, nullptr, &slot_queries));
        std::vector<VkDescriptorSetLayout> layouts(n, set_layout);
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool; ai.descriptorSetCount = n; ai.pSetLayouts = layouts.data();
        VK(vkAllocateDescriptorSets(dev, &ai, slot_set.data()));
    }
    // Slot k may be recorded only after its previous round was waited for (wait_slot).
    void begin_slot(uint32_t k) {
        cmd = slot_cmd[k];
        VK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, slot_queries, 2 * k, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot_queries, 2 * k);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &slot_set[k], 0, nullptr);
        // Rounds run in submission order on one queue: this round's gather and integrate write the
        // state that the previous round's integrate wrote and its readback copy read.
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void submit_slot(uint32_t k) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot_queries, 2 * k + 1);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, slot_fence[k]));
        cmd = main_cmd;
    }
    // Waits like the --wait mode; adds the wait and the slot's GPU interval.
    void wait_slot(uint32_t k, Wait wait, FrameStats& s) {
        auto t = Clock::now();
        if (wait == Wait::Spin) {
            VkResult r;
            while ((r = vkGetFenceStatus(dev, slot_fence[k])) == VK_NOT_READY) {}
            VK(r);
        } else {
            VK(vkWaitForFences(dev, 1, &slot_fence[k], VK_TRUE, UINT64_MAX));
        }
        s.wait_ms += ms_since(t);
        VK(vkResetFences(dev, 1, &slot_fence[k]));
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(dev, slot_queries, 2 * k, 2, sizeof ts, ts, sizeof ts[0], VK_QUERY_RESULT_64_BIT));
        s.gpu_ms += (double)((ts[1] - ts[0]) & timestamp_mask) * timestamp_ms;
    }
    void begin() {
        cmd = main_cmd;
        VK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, queries, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    void barrier(VkPipelineStageFlags src_stage, VkAccessFlags src, VkPipelineStageFlags dst_stage, VkAccessFlags dst) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = src; mb.dstAccessMask = dst;
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void compute_to_compute() {
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void dispatch(VkPipeline p, uint64_t threads, const uint32_t (&push)[8]) {
        uint64_t groups = (threads + kGroup - 1) / kGroup;
        if (!groups) return;
        if (groups > props.limits.maxComputeWorkGroupCount[0]) die("dispatch of %llu groups exceeds the device limit", (unsigned long long)groups);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
        vkCmdDispatch(cmd, (uint32_t)groups, 1, 1);
    }
    // Ends and submits the buffer; returns after the GPU finished, adds encode, wait and GPU time.
    void finish(FrameStats& s, Clock::time_point encode_start, Wait wait) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        s.encode_ms += ms_since(encode_start);
        auto t = Clock::now();
        if (wait == Wait::Spin) {
            VkResult r;
            while ((r = vkGetFenceStatus(dev, fence)) == VK_NOT_READY) {}
            VK(r);
        } else {
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        s.wait_ms += ms_since(t);
        VK(vkResetFences(dev, 1, &fence));
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(dev, queries, 0, 2, sizeof ts, ts, sizeof ts[0], VK_QUERY_RESULT_64_BIT));
        s.gpu_ms += (double)((ts[1] - ts[0]) & timestamp_mask) * timestamp_ms;
    }
};

// One buffer with its memory: allocated from a memory type, or imported from host memory the
// lab allocated itself (for write tracking, as cuda-lab's cudaHostRegister).
struct Buffer {
    Vk* vk = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    size_t size = 0;
    static constexpr VkBufferUsageFlags kUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    void create(Vk& v, size_t bytes, uint32_t type, void* import = nullptr) {
        vk = &v;
        size = std::max<size_t>(bytes, 16);
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, import ? &ext : nullptr};
        bi.size = size; bi.usage = kUsage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK(vkCreateBuffer(v.dev, &bi, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(v.dev, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        VkImportMemoryHostPointerInfoEXT host{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        if (import) {
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            VK(vkGetMemoryHostPointerPropertiesEXT(v.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, import, &hp));
            uint32_t bits = hp.memoryTypeBits & req.memoryTypeBits;
            type = UINT32_MAX;
            for (uint32_t i = 0; i < v.mp.memoryTypeCount && type == UINT32_MAX; ++i)
                if ((bits >> i & 1) && (v.mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) type = i;
            if (type == UINT32_MAX) die("no memory type can import the host allocation");
            host.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            host.pHostPointer = import;
            ai.pNext = &host;
            ai.allocationSize = size;
        } else {
            if (!(req.memoryTypeBits >> type & 1)) die("memory type %u cannot back a storage buffer", type);
            ai.allocationSize = req.size;
        }
        ai.memoryTypeIndex = type;
        VK(vkAllocateMemory(v.dev, &ai, nullptr, &mem));
        VK(vkBindBufferMemory(v.dev, buf, mem, 0));
        if (import) map = import;
        else if (v.mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            VK(vkMapMemory(v.dev, mem, 0, VK_WHOLE_SIZE, 0, &map));
    }
    void destroy() {
        if (!vk) return;
        vkDestroyBuffer(vk->dev, buf, nullptr);
        vkFreeMemory(vk->dev, mem, nullptr);  // also unmaps
        vk = nullptr;
    }
};

static void copy_region(VkCommandBuffer cmd, const Buffer& from, const Buffer& to, size_t offset, size_t length) {
    VkBufferCopy r{offset, offset, length};
    vkCmdCopyBuffer(cmd, from.buf, to.buf, 1, &r);
}

struct Run {
    const Config& c;
    const Shape& sh;
    Vk& vk;
    // C: host = the CPU's copy (system memory), device = VRAM. D: host is the state, device unused.
    // E: device only. F: device = the state in CPU-visible VRAM, host = the CPU's copy of the
    // readback prefix.
    Buffer host, device, counters, items, read_out;
    Particle* cpu = nullptr;      // the CPU's view: host.map (C, D), the BAR mapping (F)
    void* own = nullptr;          // tracking: our own reservation, imported into Vulkan
    size_t host_len = 0;
    bool tracking = false;
    std::vector<uint32_t> slots;
    std::vector<Range> ranges;
    std::vector<VkBufferCopy> regions;
    std::vector<uint8_t> page_bits;
    HmabSlotRuns slot_runs;
    size_t max_items = 0;
    uint32_t n_items = 0;
    // --inflight N >= 1: rings of N + 1, slot g mod (N + 1) for global round g: staging copies of
    // the state (written by the CPU), item lists (read in place by gather), readback prefixes
    // (filled by a GPU copy); rounds submitted but not yet retired, oldest first.
    std::vector<Buffer> stage_ring, items_ring, readback;
    std::deque<std::pair<uint64_t, uint32_t>> in_flight;
    uint32_t cur_slot = 0;
    uint32_t count_init = 0;  // the decision for rounds g < N: count over the initial state
    FaultTracker tracker;
#ifdef _WIN32
    std::vector<void*> watched;  // GetWriteWatch output, one entry per OS page
#endif

    Run(const Config& cfg, const Shape& shape, Vk& v) : c(cfg), sh(shape), vk(v), slot_runs(shape.slots) {}
    ~Run() {
        if (vk.dev) vkDeviceWaitIdle(vk.dev);
        if (tracking) remove_tracker(tracker);
        for (Buffer* b : {&host, &device, &counters, &items, &read_out}) b->destroy();
        for (auto* ring : {&stage_ring, &items_ring, &readback}) for (Buffer& b : *ring) b.destroy();
        if (own) {
#ifdef _WIN32
            VirtualFree(own, 0, MEM_RELEASE);
#else
            munmap(own, host_len);
#endif
        }
    }

    // One-off transfer outside the timed frames.
    void copy_now(const Buffer& from, const Buffer& to, size_t bytes) {
        FrameStats ignored;
        vk.begin();
        copy_region(vk.cmd, from, to, 0, bytes);
        vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        vk.finish(ignored, Clock::now(), Wait::Block);
    }

    void setup() {
        read_out.create(vk, 16, vk.device_type);
        page_bits.assign((sh.bytes + c.page - 1) / c.page, 0);
        host_len = page_bits.size() * c.page;
        std::vector<Particle> init(sh.particles);
        cpu_init(init.data(), sh.particles);
        count_init = cpu_count(init.data(), sh.readback);
        const bool rebar_inflight = c.variant == Variant::Rebar && c.inflight > 0;
        if (c.variant == Variant::Dual && c.track != Track::Soft) {
            // Own a whole reservation so protection never covers driver allocations; Vulkan
            // imports it (VK_EXT_external_memory_host).
            if (!vk.host_import_alignment) die("--track %s needs VK_EXT_external_memory_host", kTrackNames[(int)c.track]);
            if (host_len % vk.host_import_alignment) die("--page must be a multiple of %llu for the host import", (unsigned long long)vk.host_import_alignment);
#ifdef _WIN32
            DWORD kind = MEM_COMMIT | MEM_RESERVE | (c.track == Track::Writewatch ? MEM_WRITE_WATCH : 0);
            own = VirtualAlloc(nullptr, host_len, kind, PAGE_READWRITE);
            if (!own) die("VirtualAlloc failed (%lu)", GetLastError());
#else
            own = mmap(nullptr, host_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (own == MAP_FAILED) die("mmap failed: %s", strerror(errno));
#endif
            host.create(vk, host_len, vk.host_type, own);
        } else if (c.variant == Variant::Dual) {
            host.create(vk, sh.bytes, vk.host_type);
        } else if (c.variant == Variant::ZeroCopy) {
            // Not the cached type: on the RTX 3090 with driver 621.47, shader stores into CPU-cached
            // host memory (allocated or imported) ran ~40x slower than into uncached memory, while
            // shader loads and copies ran at bus speed (docs/work/findings_0412_2105.md). The price:
            // the CPU's count reads uncached memory.
            host.create(vk, sh.bytes, vk.uncached_type);
        }
        if (c.variant == Variant::Dual || c.variant == Variant::ZeroCopy) {
            cpu = (Particle*)host.map;
            memcpy(cpu, init.data(), sh.bytes);
        }
        if (c.variant == Variant::Dual || c.variant == Variant::Gpu || rebar_inflight) {
            device.create(vk, sh.bytes, vk.device_type);
            Buffer staging;
            staging.create(vk, sh.bytes, vk.host_type);
            memcpy(staging.map, init.data(), sh.bytes);
            copy_now(staging, device, sh.bytes);
            staging.destroy();
        }
        if (c.variant == Variant::ZeroCopy && vk.subgroup_size != 32)
            die("zerocopy's integrate_mapped needs a subgroup size of 32 (device: %u)", vk.subgroup_size);
        if (c.variant == Variant::Rebar && vk.bar_type == UINT32_MAX)
            die("--variant rebar: no DEVICE_LOCAL|HOST_VISIBLE memory type (resizable BAR off?)");
        if (c.variant == Variant::Rebar && !rebar_inflight) {
            if (vk.bar_type == UINT32_MAX) die("--variant rebar: no DEVICE_LOCAL|HOST_VISIBLE memory type (resizable BAR off?)");
            device.create(vk, sh.bytes, vk.bar_type);
            cpu = (Particle*)device.map;
            memcpy(cpu, init.data(), sh.bytes);  // the CPU writes VRAM directly from here on
            host.create(vk, (size_t)sh.readback * HMAB_PARTICLE_BYTES, vk.host_type);
            memcpy(host.map, init.data(), (size_t)sh.readback * HMAB_PARTICLE_BYTES);
        }
        if (c.variant == Variant::Gpu && c.inflight == 0) counters.create(vk, (size_t)c.rounds * sizeof(uint32_t), vk.device_type);
        if (c.variant == Variant::Gpu && c.inflight > 0) {
            // Ring: slot g mod (N + 1) holds the decision of round g; rounds g < N use the
            // initial state's count, later slots are written by the count after round g - N.
            size_t bytes = ((size_t)c.inflight + 1) * sizeof(uint32_t);
            counters.create(vk, bytes, vk.device_type);
            Buffer init_ring;
            init_ring.create(vk, bytes, vk.host_type);
            for (int k = 0; k <= c.inflight; ++k) ((uint32_t*)init_ring.map)[k] = count_init;
            copy_now(init_ring, counters, bytes);
            init_ring.destroy();
        }
        if (c.variant == Variant::Dual && c.upload == Upload::Gather && c.inflight == 0) {
            // Every range is whole slots; each adds at most one item shorter than kGatherChunk.
            max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
            items.create(vk, max_items * sizeof(GatherItem), vk.host_type);  // read in place by the shader
        }
        // Descriptor set: 0 state, 1 counters, 2 items, 3 gather source, 4 read_out; unused
        // bindings point at read_out.
        const Buffer& state = c.variant == Variant::ZeroCopy ? host : device;
        const Buffer* bind[5] = {&state, counters.vk ? &counters : &read_out, items.vk ? &items : &read_out,
                                 items.vk ? &host : &read_out, &read_out};
        VkDescriptorBufferInfo info[5];
        VkWriteDescriptorSet w[5];
        for (int i = 0; i < 5; ++i) {
            info[i] = {bind[i]->buf, 0, VK_WHOLE_SIZE};
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstSet = vk.set; w[i].dstBinding = (uint32_t)i; w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(vk.dev, 5, w, 0, nullptr);
        if (c.inflight > 0 && c.variant != Variant::Gpu) setup_slots(state);
#ifdef _WIN32
        if (own && c.track == Track::Writewatch) watched.resize(host_len / os_page_size());
#endif
        if (own && c.track == Track::Mprotect) {
            tracker.base = (uint8_t*)own; tracker.length = host_len;
            tracker.page = c.page; tracker.dirty = page_bits.data();
            install_tracker(tracker); tracking = true;
        }
    }

    // --inflight N >= 1, variants C, D and F: the rings and one descriptor set per slot (0 state,
    // 2 the slot's items, 3 the slot's staging copy). F keeps its staging copies in CPU-visible
    // VRAM, so the gather reads VRAM instead of system memory over PCIe.
    void setup_slots(const Buffer& state) {
        const uint32_t n = (uint32_t)c.inflight + 1;
        max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
        const uint32_t staging_type = c.variant == Variant::Rebar ? vk.bar_type : vk.host_type;
        stage_ring.resize(n); items_ring.resize(n); readback.resize(n);
        vk.make_slots(n);
        for (uint32_t k = 0; k < n; ++k) {
            stage_ring[k].create(vk, sh.bytes, staging_type);
            items_ring[k].create(vk, max_items * sizeof(GatherItem), vk.host_type);
            readback[k].create(vk, (size_t)sh.readback * HMAB_PARTICLE_BYTES, vk.host_type);
            const Buffer* bind[5] = {&state, &read_out, &items_ring[k], &stage_ring[k], &read_out};
            VkDescriptorBufferInfo info[5];
            VkWriteDescriptorSet w[5];
            for (int i = 0; i < 5; ++i) {
                info[i] = {bind[i]->buf, 0, VK_WHOLE_SIZE};
                w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w[i].dstSet = vk.slot_set[k]; w[i].dstBinding = (uint32_t)i; w[i].descriptorCount = 1;
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &info[i];
            }
            vkUpdateDescriptorSets(vk.dev, 5, w, 0, nullptr);
        }
    }
    // Wait until every submitted round <= k has completed, oldest first; each round's GPU
    // interval is counted once, when it is retired.
    void wait_until(uint64_t k, FrameStats& s) {
        while (!in_flight.empty() && in_flight.front().first <= k) {
            vk.wait_slot(in_flight.front().second, c.wait, s);
            in_flight.pop_front();
        }
    }
    void drain() {
        FrameStats ignored;
        wait_until(UINT64_MAX, ignored);
    }

    // --gpu-reads N: N-1 read-only passes over the state; the integrate pass is the N-th.
    void record_reads() {
        if (c.gpu_reads < 2) return;
        uint32_t words = sh.particles * (HMAB_PARTICLE_BYTES / 16);
        uint32_t push[8] = {words};
        for (int k = 1; k < c.gpu_reads; ++k) vk.dispatch(vk.pipe.read_pass, words, push);
        vk.compute_to_compute();  // the integrate pass writes what the reads read
    }
    // The dispatches of one integration touch disjoint ranges, so no barriers between them.
    void record_integrate(uint32_t decision, int gpu_counter = -1) {
        VkPipeline p = c.variant == Variant::ZeroCopy ? vk.pipe.integrate_mapped : vk.pipe.integrate;
        for (int d = 0; d < c.dispatches; ++d) {
            uint32_t lo = (uint32_t)((uint64_t)sh.particles * d / c.dispatches);
            uint32_t hi = (uint32_t)((uint64_t)sh.particles * (d + 1) / c.dispatches);
            // integrate_mapped needs whole waves: round its thread count up to 32 (the shader masks).
            uint64_t threads = c.variant == Variant::ZeroCopy ? (hi - lo + 31ull) / 32 * 32 : hi - lo;
            uint32_t push[8] = {lo, hi - lo, (uint32_t)c.work, decision, gpu_counter >= 0 ? 1u : 0u,
                                (uint32_t)std::max(gpu_counter, 0)};
            vk.dispatch(p, threads, push);
        }
    }

    void upload_ranges(FrameStats& s) {
        // With rounds in flight every variant stages its writes and gathers them (D and F included).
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
                if (GetWriteWatch(0, own, host_len, watched.data(), &count, &granularity) != 0)
                    die("GetWriteWatch failed (%lu)", GetLastError());
                for (ULONG_PTR i = 0; i < count; ++i)
                    page_bits[((uint8_t*)watched[i] - (uint8_t*)own) / c.page] = 1;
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
            GatherItem* list = (GatherItem*)(c.inflight > 0 ? items_ring[cur_slot].map : items.map);
            for (const auto& range : ranges)
                for (size_t o = 0; o < range.length; o += kGatherChunk) {
                    if (n_items == max_items) die("gather: item list overflow");
                    list[n_items++] = {(uint32_t)(range.offset + o), (uint32_t)std::min(kGatherChunk, range.length - o)};
                }
        } else {
            regions.clear();
            for (const auto& range : ranges) regions.push_back({range.offset, range.offset, range.length});
        }
    }
    void rearm_pages() {
        if (c.upload != Upload::Pages) return;
        if (tracking) {
            for (const auto& range : ranges) {
                size_t n = (range.length + c.page - 1) / c.page * c.page;
                if (!protect_memory((uint8_t*)own + range.offset, n, true)) die("rearming dirty pages failed");
            }
        }
        std::fill(page_bits.begin(), page_bits.end(), uint8_t{0});
    }

    // --inflight N >= 1, variants C, D and F. Round g: the CPU writes into staging slot g mod (N+1)
    // (free once round g-N-1 is done), decides on the readback of round g-N, and submits
    // gather -> integrate -> readback copy without waiting for it.
    void inflight_round(uint32_t f, uint32_t r, FrameStats& s) {
        const uint64_t N = (uint64_t)c.inflight, gi = (uint64_t)f * c.rounds + r;
        const uint32_t slot = (uint32_t)(gi % (N + 1));
        if (gi >= N + 1) wait_until(gi - N - 1, s);

        auto t = Clock::now();
        cpu_mutate((Particle*)stage_ring[slot].map, sh, f, r, slots, c.threads);
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        cur_slot = slot;
        upload_ranges(s);
        s.track_ms += ms_since(t);

        if (gi >= N) wait_until(gi - N, s);
        t = Clock::now();
        uint32_t count = gi >= N ? cpu_count((const Particle*)readback[(size_t)((gi - N) % (N + 1))].map, sh.readback) : count_init;
        s.cpu_ms += ms_since(t);

        t = Clock::now();
        const Buffer& state = c.variant == Variant::ZeroCopy ? host : device;
        vk.begin_slot(slot);
        if (n_items) {  // 1 command: the gather dispatch reads the slot's item list in place
            uint32_t push[8] = {n_items};
            vk.dispatch(vk.pipe.gather, (uint64_t)n_items * 32, push);
            vk.compute_to_compute();
        }
        record_reads();
        record_integrate(count);
        size_t down = (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        if (down) {
            vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            copy_region(vk.cmd, state, readback[slot], 0, down);
            vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        }
        vk.submit_slot(slot);
        in_flight.emplace_back(gi, slot);
        s.encode_ms += ms_since(t);
        s.copy_cmds += (n_items ? 1.0 : 0.0) + (down ? 1 : 0);
        s.down_bytes += (double)down;
    }

    void frame(uint32_t f, FrameStats& s) {
        if (c.variant == Variant::Gpu) { gpu_frame(f, s); return; }
        if (c.inflight > 0) {
            for (int r = 0; r < c.rounds; ++r) inflight_round(f, (uint32_t)r, s);
            return;
        }
        const bool dual = c.variant == Variant::Dual, rebar = c.variant == Variant::Rebar;
        const size_t prefix = (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        for (int r = 0; r < c.rounds; ++r) {
            uint64_t faults0 = tracker.faults;
#ifdef _WIN32
            if (!watched.empty()) {
                // Reset right before the CPU writes, so the GPU's copies into these pages during
                // the previous round are never reported as CPU writes.
                auto tw = Clock::now();
                if (ResetWriteWatch(own, host_len) != 0) die("ResetWriteWatch failed");
                s.track_ms += ms_since(tw);
            }
#endif
            auto t = Clock::now();
            cpu_mutate(cpu, sh, f, (uint32_t)r, slots, c.threads);
            uint32_t count;
            if (rebar) {
                // The CPU never reads its VRAM: its prefix spans go into the host copy too.
                cpu_mutate_prefix((Particle*)host.map, sh, f, (uint32_t)r, slots, c.threads);
                count = cpu_count((const Particle*)host.map, sh.readback);
            } else {
                count = cpu_count(cpu, sh.readback);
            }
            s.cpu_ms += ms_since(t);
            s.faults += (double)(tracker.faults - faults0);
            if (dual) { t = Clock::now(); upload_ranges(s); s.track_ms += ms_since(t); }
            t = Clock::now();
            vk.begin();
            if (dual && c.upload == Upload::Gather) {
                if (n_items) {
                    uint32_t push[8] = {n_items};
                    vk.dispatch(vk.pipe.gather, (uint64_t)n_items * 32, push);
                    vk.compute_to_compute();
                }
            } else if (dual && !regions.empty()) {
                // One copy command, one region per range.
                vkCmdCopyBuffer(vk.cmd, host.buf, device.buf, (uint32_t)regions.size(), regions.data());
                vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            record_reads();
            record_integrate(count);
            size_t down = 0;
            if (dual) down = c.download == Download::Full ? sh.bytes : prefix;
            if (rebar) down = prefix;
            if (down) {
                vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                copy_region(vk.cmd, device, host, 0, down);
                vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            } else {
                vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            }
            s.down_bytes += (double)down;
            if (dual) {
                double up_cmds = c.upload == Upload::Gather ? (n_items ? 1.0 : 0.0) : (double)regions.size();
                s.copy_cmds += up_cmds + (down ? 1 : 0);
            }
            if (rebar) s.copy_cmds += down ? 1 : 0;
            vk.finish(s, t, c.wait);
            if (dual) { t = Clock::now(); rearm_pages(); s.track_ms += ms_since(t); }
        }
    }

    void gpu_frame(uint32_t f, FrameStats& s) {
        if (c.inflight > 0) { gpu_frame_inflight(f, s); return; }
        auto t = Clock::now();
        vk.begin();
        vkCmdFillBuffer(vk.cmd, counters.buf, 0, (VkDeviceSize)c.rounds * sizeof(uint32_t), 0);
        vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        for (int r = 0; r < c.rounds; ++r) {
            if (sh.spans) {
                uint32_t push[8] = {f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots};
                vk.dispatch(vk.pipe.spawn, (uint64_t)sh.spans * sh.span_particles, push);
                vk.compute_to_compute();
            }
            if (sh.readback) {
                uint32_t push[8] = {sh.readback, (uint32_t)r};
                vk.dispatch(vk.pipe.count, sh.readback, push);
                vk.compute_to_compute();
            }
            record_reads();
            record_integrate(0, r);
            vk.compute_to_compute();
        }
        vk.finish(s, t, c.wait);
    }

    // Round g integrates with ring[g mod (N+1)]; after it, the count over the new state's prefix
    // goes to ring[(g+N) mod (N+1)], the decision of round g+N (that slot belonged to round g-1,
    // already integrated). Same semantics as C, D and F in this mode.
    void gpu_frame_inflight(uint32_t f, FrameStats& s) {
        const uint64_t N = (uint64_t)c.inflight;
        auto t = Clock::now();
        vk.begin();
        for (int r = 0; r < c.rounds; ++r) {
            const uint64_t gi = (uint64_t)f * c.rounds + r;
            const uint32_t use = (uint32_t)(gi % (N + 1)), next = (uint32_t)((gi + N) % (N + 1));
            if (sh.spans) {
                uint32_t push[8] = {f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots};
                vk.dispatch(vk.pipe.spawn, (uint64_t)sh.spans * sh.span_particles, push);
                vk.compute_to_compute();
            }
            record_reads();
            record_integrate(0, (int)use);
            // The fill overwrites a counter the previous round's integrate read.
            vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdFillBuffer(vk.cmd, counters.buf, (VkDeviceSize)next * sizeof(uint32_t), sizeof(uint32_t), 0);
            vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (sh.readback) {
                uint32_t push[8] = {sh.readback, next};
                vk.dispatch(vk.pipe.count, sh.readback, push);
            }
            vk.compute_to_compute();
        }
        vk.finish(s, t, c.wait);
    }

    std::vector<Particle> final_state() {
        std::vector<Particle> out(sh.particles);
        if (c.variant == Variant::ZeroCopy) {
            memcpy(out.data(), host.map, sh.bytes);
        } else {
            Buffer staging;
            staging.create(vk, sh.bytes, vk.host_type);
            copy_now(device, staging, sh.bytes);
            memcpy(out.data(), staging.map, sh.bytes);
            staging.destroy();
        }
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
    uint64_t sum = 0;
    double med = 0, p95 = 0, n = 0;
    FrameStats m;
    std::string chip;
    char versions[160] = "";
    {
        Vk vk;
        chip = vk.props.deviceName;
        snprintf(versions, sizeof versions, "Vulkan loader %u.%u.%u, device API %u.%u.%u, driver 0x%x, subgroup %u",
                 VK_API_VERSION_MAJOR(vk.loader_version), VK_API_VERSION_MINOR(vk.loader_version), VK_API_VERSION_PATCH(vk.loader_version),
                 VK_API_VERSION_MAJOR(vk.props.apiVersion), VK_API_VERSION_MINOR(vk.props.apiVersion), VK_API_VERSION_PATCH(vk.props.apiVersion),
                 vk.props.driverVersion, vk.subgroup_size);
        Run run(c, sh, vk);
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
        sum = fnv1a(state.data(), sh.bytes);
        if (c.verify) verify(c, sh, state);
        std::vector<double> ft;
        for (const auto& s : frames) {
            ft.push_back(s.frame_ms);
            m.cpu_ms += s.cpu_ms; m.track_ms += s.track_ms; m.encode_ms += s.encode_ms;
            m.wait_ms += s.wait_ms; m.gpu_ms += s.gpu_ms; m.up_bytes += s.up_bytes;
            m.down_bytes += s.down_bytes; m.copy_cmds += s.copy_cmds; m.faults += s.faults;
        }
        n = (double)frames.size();
        med = percentile(ft, 0.5); p95 = percentile(ft, 0.95);
    }
    if (g_validation_errors) {
        fprintf(stderr, "hmab: %d Vulkan validation errors\n", g_validation_errors.load());
        return 3;
    }
    bool dual = c.variant == Variant::Dual;
    const char* up = dual ? kUploadNames[(int)c.upload] : "-";
    const char* down = dual ? kDownloadNames[(int)c.download] : c.variant == Variant::Rebar ? "readback" : "-";
    const char* track = dual && c.upload == Upload::Pages ? kTrackNames[(int)c.track] : "-";
    if (c.csv) {
        if (c.csv_header)
            printf("chip,variant,upload,download,track,wait,threads,gpu_reads,inflight,state_mb,rounds,work,dirty,span,readback,page,dispatches,frames,"
                   "frame_ms_med,frame_ms_p95,fps,cpu_ms,track_ms,encode_ms,wait_ms,gpu_ms,up_mb,down_mb,copy_cmds,faults,checksum\n");
        printf("%s,%s,%s,%s,%s,%s,%d,%d,%d,%.2f,%d,%d,%.4f,%zu,%.4f,%zu,%d,%d,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.0f,%.0f,%016llx\n",
               chip.c_str(), kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight, (double)sh.bytes / kMB, c.rounds, c.work,
               c.dirty, c.span, c.readback, c.page, c.dispatches, c.frames, med, p95, 1000.0 / med, m.cpu_ms / n,
               m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n, m.up_bytes / n / kMB, m.down_bytes / n / kMB,
               m.copy_cmds / n, m.faults / n, (unsigned long long)sum);
    } else {
        printf("HMAB vulkan-lab  %s  %s  variant=%s upload=%s download=%s track=%s wait=%s threads=%d gpu_reads=%d inflight=%d\n",
               chip.c_str(), versions, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight);
        printf("cpu phase build: %s\n", hmab_cpu_build());
        printf("state %.1f MB (%u particles), rounds %d, work %d, dirty %.3f x %zu B spans (%u/round), readback %.3f, dispatches %d\n",
               (double)sh.bytes / kMB, sh.particles, c.rounds, c.work, c.dirty, c.span, sh.spans, c.readback, c.dispatches);
        printf("frame median %.3f ms  p95 %.3f ms  (%.1f fps, %d frames)\n", med, p95, 1000.0 / med, c.frames);
        printf("per frame: cpu %.3f  track %.3f  encode %.3f  wait %.3f (GPU timestamps %.3f) ms\n",
               m.cpu_ms / n, m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n);
        if (dual || c.variant == Variant::Rebar)
            printf("traffic: up %.2f MB  down %.2f MB  copy cmds %.0f  write faults %.0f per frame\n",
                   m.up_bytes / n / kMB, m.down_bytes / n / kMB, m.copy_cmds / n, m.faults / n);
        printf("checksum %016llx\n", (unsigned long long)sum);
    }
    fflush(stdout);
    return 0;
}
