// HMAB D3D12 implementation (docs/work/PLAN_d3d12.md), a port of vulkan-lab/src/main.cpp. Workload
// values come exclusively from hmab_spec.h; the CPU phase is cuda-lab's cpu_phase.cpp, the shaders
// are shaders/hmab.hlsl (vulkan-lab's kernels). Windows only.
// Variants: C dual (system memory + VRAM, copies), D zerocopy (the GPU works on system memory over
// PCIe), E gpu (everything on the GPU), F rebar (the state in CPU-visible VRAM, through NVAPI's
// NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM: the CPU writes it in place over resizable BAR).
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

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "nvapi.h"  // third_party/nvapi: CPU-visible VRAM for variant F

#include "hmab_pool.h"  // hmab_align_slots: thread ranges on tracking page boundaries
#include "hmab_ranges.h"
#include "hmab_spec.h"
#include "cpu_phase.h"  // Particle and the CPU half of the contract (cuda-lab/src, shared)

#include "integrate.h"  // DXIL of shaders/hmab.hlsl, one array per entry point (build/dxil)
#include "integrate_mapped.h"
#include "spawn.h"
#include "count_positive.h"
#include "read_pass.h"
#include "gather.h"

using Microsoft::WRL::ComPtr;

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
static constexpr size_t k64K = 65536;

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
static constexpr uint32_t kGroup = 256;         // numthreads of every shader
static constexpr uint32_t kMaxGroupsX = 65535;  // D3D12's limit per dimension (shaders: kGroupsX)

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
    SYSTEM_INFO si; GetSystemInfo(&si); return si.dwPageSize;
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
        "  --variant dual|zerocopy|gpu|rebar  C: system memory + VRAM with copies, D: system memory only,\n"
        "                           E: GPU only, F: CPU-visible VRAM (NVAPI, resizable BAR) (default dual)\n"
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
        "  --wait block|spin        CPU wait for the GPU: SetEventOnCompletion + WaitForSingleObject,\n"
        "                           or poll ID3D12Fence::GetCompletedValue like a game render thread (default block)\n"
        "  --inflight N             rounds in flight, 0..16 (default 0: wait for every round). N >= 1:\n"
        "                           the CPU decides on the readback of round g-N, writes into one of\n"
        "                           N+1 staging copies, and a gather dispatch moves them into the state;\n"
        "                           dual needs --upload gather --download readback; --state-mb <= 64\n"
        "dual only:\n"
        "  --upload full|spans|pages|gather  host->GPU copy policy; spans and pages: one CopyBufferRegion\n"
        "                              per range; gather: one dispatch reads the ranges from system\n"
        "                              memory (default full)\n"
        "  --download full|readback    GPU->host copy policy (default full)\n"
        "  --track soft|writewatch     dirty page detection: from the slot list, or GetWriteWatch\n"
        "                              (default soft). mprotect does not exist here: VirtualProtect\n"
        "                              fails on memory imported into D3D12 (docs/work/PLAN_d3d12.md)\n"
        "  --page BYTES                tracking page, multiple of the OS page (default 16384)\n"
        "rebar: the CPU writes the state in VRAM and never reads it (CPU reads of BAR memory run below\n"
        "  0.1 GB/s); the count reads a host copy of the readback prefix, which the GPU copies after\n"
        "  every round and the CPU also writes its prefix spans into. With --inflight: the N+1 staging\n"
        "  copies are in CPU-visible VRAM and the state in plain VRAM (C gather with VRAM staging)\n"
        "output:\n"
        "  --csv [--csv-header]     one CSV row instead of the human summary\n"
        "  --verify                compare final state with independent CPU integration (small runs)\n"
        "environment: HMAB_D3D12_DEBUG=1 enables the D3D12 debug layer (errors fail the run)\n");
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
        if (c.track == Track::Mprotect)
            die("--track mprotect is not available in d3d12-lab: VirtualProtect fails on memory imported into D3D12 "
                "(docs/work/PLAN_d3d12.md); use --track writewatch");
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
// the prefix too (the same values as cpu_mutate writes into VRAM, hmab_spec.h), on --threads
// threads, each writing its own particle range of the prefix. As vulkan-lab.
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
        // Seed and pointers copied into the thread's own locals (vulkan-lab: read through the
        // lambda's references, every store forced a reload under -fno-strict-aliasing).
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

static size_t round_up(size_t x, size_t to) { return (x + to - 1) / to * to; }

// ---- D3D12 ----------------------------------------------------------------------------------

static ID3D12Device* g_dev = nullptr;  // for the removal reason in error messages

[[noreturn]] static void hr_fail(const char* call, HRESULT hr, const char* file, int line) {
    HRESULT why = g_dev ? g_dev->GetDeviceRemovedReason() : S_OK;
    if (FAILED(why))
        die("%s: HRESULT 0x%08lx, device removed (reason 0x%08lx) (%s:%d)", call, (unsigned long)hr, (unsigned long)why, file, line);
    die("%s: HRESULT 0x%08lx (%s:%d)", call, (unsigned long)hr, file, line);
}
#define HR(call) do { HRESULT hr_ = (call); if (FAILED(hr_)) hr_fail(#call, hr_, __FILE__, __LINE__); } while (0)

static D3D12_RESOURCE_DESC buffer_desc(size_t bytes, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    return rd;
}

// Where a buffer lives (docs/work/PLAN_d3d12.md, Memory): host = system memory, CPU-cached
// (Vulkan's HOST_CACHED type, cudaHostAlloc); uncached = system memory, write-combined for the
// CPU (D's state); device = VRAM; bar = CPU-visible VRAM through NVAPI (F).
enum class Mem { Host, Uncached, Device, Bar };

struct Dx;

// One buffer and the state it is in within the command list being recorded. Every buffer decays
// to COMMON when an ExecuteCommandLists completes, so each list starts from COMMON (Dx::use).
struct Buffer {
    ComPtr<ID3D12Resource> res;
    ComPtr<ID3D12Heap> heap;  // placed buffers: NVAPI's heap (bar) or the imported host memory
    void* map = nullptr;
    bool imported = false;
    size_t size = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    bool touched = false;  // used in the list being recorded

    explicit operator bool() const { return res != nullptr; }
    void create(Dx& dx, size_t bytes, Mem mem, void* import = nullptr);
    void destroy() {
        if (res && map && !imported) res->Unmap(0, nullptr);
        res.Reset();
        heap.Reset();
        map = nullptr;
    }
};

struct Pipelines { ComPtr<ID3D12PipelineState> integrate, integrate_mapped, spawn, count, read_pass, gather; };

// Root arguments of one command list (vulkan-lab's descriptor set): UAVs u0 state, u1 counters,
// u2 read_out; SRVs t0 items, t1 gather source. Unused slots point at read_out (UAV) and at a
// dummy buffer (SRV), so no buffer is bound in two states.
struct Binding { Buffer* uav[3]; Buffer* srv[2]; };

struct Dx {
    bool debug = false;
    ComPtr<IDXGIFactory6> factory;
    ComPtr<IDXGIAdapter3> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    LARGE_INTEGER umd{};
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12Device3> dev3;  // OpenExistingHeapFromAddress (tracking)
    ComPtr<ID3D12InfoQueue> info;
    int shader_model = 0;  // major * 10 + minor
    uint32_t wave_min = 0, wave_max = 0;
    bool nvapi = false;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    uint64_t fence_value = 0;
    HANDLE event = nullptr;
    double timestamp_ms = 0;  // milliseconds per timestamp tick
    ComPtr<ID3D12RootSignature> root;
    Pipelines pipe{};
    ComPtr<ID3D12QueryHeap> queries;  // two timestamps per list: main 0-1, slot k 2+2k, 3+2k
    ComPtr<ID3D12Resource> stamps;    // READBACK heap, resolved timestamps, mapped
    const uint64_t* stamp_map = nullptr;
    struct List {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12GraphicsCommandList> list;
        uint64_t value = 0;  // fence value of its last submission
        uint32_t query = 0;  // first of its two timestamps
    };
    // --inflight N >= 1: a ring of N + 1 slots, each with its own allocator, list, fence value,
    // timestamp pair and binding; cmd points at the list being recorded.
    List main_list;
    std::vector<List> slots;
    List* cur = nullptr;
    ID3D12GraphicsCommandList* cmd = nullptr;
    Binding main_bind{};
    std::vector<Binding> slot_bind;
    const Binding* bind = nullptr;
    std::vector<D3D12_RESOURCE_BARRIER> pending;
    std::vector<Buffer*> touched;
    static constexpr uint32_t kMaxSlots = 17;

    Dx() {
        if (const char* env = getenv("HMAB_D3D12_DEBUG"); env && strcmp(env, "0")) {
            ComPtr<ID3D12Debug> dbg;
            if (FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))))
                die("HMAB_D3D12_DEBUG is set, but the D3D12 debug layer is missing (Windows optional feature Graphics Tools)");
            dbg->EnableDebugLayer();
            debug = true;
        }
        HR(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
        pick_device();
        g_dev = dev.Get();
        if (debug) {
            HR(dev.As(&info));
            // Keep warnings and worse, without a limit; errors and corruption fail the run.
            D3D12_MESSAGE_SEVERITY keep[] = {D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_WARNING};
            D3D12_INFO_QUEUE_FILTER filter{};
            filter.AllowList.NumSeverities = 3;
            filter.AllowList.pSeverityList = keep;
            HR(info->PushStorageFilter(&filter));
            HR(info->SetMessageCountLimit(UINT64_MAX));
        }
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        HR(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
        uint64_t freq = 0;
        HR(queue->GetTimestampFrequency(&freq));
        timestamp_ms = 1000.0 / (double)freq;
        HR(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) die("CreateEvent failed (%lu)", GetLastError());
        create_pipelines();
        D3D12_QUERY_HEAP_DESC qh{};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 2 * (1 + kMaxSlots);
        HR(dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&queries)));
        D3D12_HEAP_PROPERTIES rb{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC rd = buffer_desc(qh.Count * sizeof(uint64_t), D3D12_RESOURCE_FLAG_NONE);
        HR(dev->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&stamps)));
        void* p = nullptr;
        HR(stamps->Map(0, nullptr, &p));
        stamp_map = (const uint64_t*)p;
        make_list(main_list, 0);
    }
    ~Dx() {
        if (dev) idle();
        if (event) CloseHandle(event);
        g_dev = nullptr;
    }

    // The first hardware adapter by DXGI's high-performance order (the discrete GPU first) that
    // makes a feature level 12_0 device with shader model 6.0.
    void pick_device() {
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> a;
            if (factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == DXGI_ERROR_NOT_FOUND)
                die("no D3D12 hardware adapter");
            DXGI_ADAPTER_DESC1 d;
            HR(a->GetDesc1(&d));
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            if (FAILED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) continue;
            desc = d;
            a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd);  // user-mode driver version
            HR(a.As(&adapter));
            break;
        }
        HR(dev.As(&dev3));
        // The highest shader model the runtime knows, from 6.7 down.
        const D3D_SHADER_MODEL models[] = {D3D_SHADER_MODEL_6_7, D3D_SHADER_MODEL_6_6, D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_4,
                                           D3D_SHADER_MODEL_6_3, D3D_SHADER_MODEL_6_2, D3D_SHADER_MODEL_6_1, D3D_SHADER_MODEL_6_0};
        for (D3D_SHADER_MODEL m : models) {
            D3D12_FEATURE_DATA_SHADER_MODEL sm{m};
            if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm))) {
                shader_model = (sm.HighestShaderModel >> 4) * 10 + (sm.HighestShaderModel & 0xf);
                break;
            }
        }
        if (shader_model < 60) die("the device does not support shader model 6.0");
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
        HR(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof o1));
        if (!o1.WaveOps) die("the device lacks wave operations");
        wave_min = o1.WaveLaneCountMin;
        wave_max = o1.WaveLaneCountMax;
    }

    void create_pipelines() {
        D3D12_ROOT_PARAMETER rp[6]{};
        const D3D12_ROOT_PARAMETER_TYPE types[5] = {D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV,
                                                    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV};
        const UINT regs[5] = {0, 1, 2, 0, 1};
        for (int i = 0; i < 5; ++i) {
            rp[i].ParameterType = types[i];
            rp[i].Descriptor.ShaderRegister = regs[i];
            rp[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        rp[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        rp[5].Constants.ShaderRegister = 0;
        rp[5].Constants.Num32BitValues = 8;
        rp[5].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd{6, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> blob, err;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err)))
            die("D3D12SerializeRootSignature: %s", err ? (const char*)err->GetBufferPointer() : "failed");
        HR(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
        auto pso = [&](const unsigned char* code, size_t size) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = root.Get();
            pd.CS = {code, size};
            ComPtr<ID3D12PipelineState> p;
            HR(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p)));
            return p;
        };
        pipe.integrate = pso(dxil_integrate, sizeof dxil_integrate);
        pipe.integrate_mapped = pso(dxil_integrate_mapped, sizeof dxil_integrate_mapped);
        pipe.spawn = pso(dxil_spawn, sizeof dxil_spawn);
        pipe.count = pso(dxil_count_positive, sizeof dxil_count_positive);
        pipe.read_pass = pso(dxil_read_pass, sizeof dxil_read_pass);
        pipe.gather = pso(dxil_gather, sizeof dxil_gather);
    }

    void make_list(List& l, uint32_t query) {
        HR(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&l.alloc)));
        HR(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, l.alloc.Get(), nullptr, IID_PPV_ARGS(&l.list)));
        HR(l.list->Close());
        l.query = query;
    }
    void make_slots(uint32_t n) {
        if (n > kMaxSlots) die("too many slots");
        slots.resize(n);
        slot_bind.resize(n);
        for (uint32_t k = 0; k < n; ++k) make_list(slots[k], 2 + 2 * k);
    }

    // Debug layer messages: warnings and worse are printed (the first 20), errors and
    // corruption counted. Returns the count.
    int debug_errors() {
        if (!info) return 0;
        int errors = 0, printed = 0;
        const UINT64 n = info->GetNumStoredMessagesAllowedByRetrievalFilter();
        for (UINT64 i = 0; i < n; ++i) {
            SIZE_T len = 0;
            if (FAILED(info->GetMessage(i, nullptr, &len))) continue;
            std::vector<char> buf(len);
            auto* m = (D3D12_MESSAGE*)buf.data();
            if (FAILED(info->GetMessage(i, m, &len))) continue;
            bool error = m->Severity == D3D12_MESSAGE_SEVERITY_ERROR || m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION;
            errors += error;
            if (printed++ < 20) fprintf(stderr, "d3d12 debug layer %s: %s\n", error ? "error" : "warning", m->pDescription);
        }
        info->ClearStoredMessages();
        return errors;
    }

    // Recording: each list starts with every buffer in COMMON (decay at the end of the previous
    // ExecuteCommandLists); transitions are collected and recorded before the next command.
    void start(List& l, const Binding* b) {
        HR(l.alloc->Reset());
        HR(l.list->Reset(l.alloc.Get(), nullptr));
        cur = &l;
        cmd = l.list.Get();
        cmd->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, l.query);
        bind = b && b->uav[0] ? b : nullptr;
        if (bind) {
            cmd->SetComputeRootSignature(root.Get());
            for (UINT i = 0; i < 3; ++i) cmd->SetComputeRootUnorderedAccessView(i, bind->uav[i]->va);
            for (UINT i = 0; i < 2; ++i) cmd->SetComputeRootShaderResourceView(3 + i, bind->srv[i]->va);
        }
    }
    void begin() { start(main_list, &main_bind); }
    // Slot k may be recorded only after its previous round was waited for (wait_slot).
    void begin_slot(uint32_t k) { start(slots[k], &slot_bind[k]); }
    void use(Buffer& b, D3D12_RESOURCE_STATES s) {
        if (!b.touched) {
            b.touched = true;
            b.state = D3D12_RESOURCE_STATE_COMMON;
            touched.push_back(&b);
        }
        if (b.state == s) return;
        D3D12_RESOURCE_BARRIER br{};
        br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        br.Transition.pResource = b.res.Get();
        br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        br.Transition.StateBefore = b.state;
        br.Transition.StateAfter = s;
        pending.push_back(br);
        b.state = s;
    }
    void flush() {
        if (pending.empty()) return;
        cmd->ResourceBarrier((UINT)pending.size(), pending.data());
        pending.clear();
    }
    // Vulkan's compute-to-compute barrier: every UAV write before it completes first.
    void compute_to_compute() {
        D3D12_RESOURCE_BARRIER br{};
        br.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        br.UAV.pResource = nullptr;
        pending.push_back(br);
    }
    // More than kMaxGroupsX groups are split over y (the shaders rebuild the linear index).
    void dispatch(ID3D12PipelineState* p, uint64_t threads, const uint32_t (&push)[8]) {
        uint64_t groups = (threads + kGroup - 1) / kGroup;
        if (!groups) return;
        uint64_t gx = std::min<uint64_t>(groups, kMaxGroupsX), gy = (groups + kMaxGroupsX - 1) / kMaxGroupsX;
        if (gy > kMaxGroupsX) die("dispatch of %llu groups exceeds the device limit", (unsigned long long)groups);
        if (!bind) die("dispatch without root arguments");
        for (Buffer* b : bind->uav) use(*b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (Buffer* b : bind->srv) use(*b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        flush();
        cmd->SetPipelineState(p);
        cmd->SetComputeRoot32BitConstants(5, 8, push, 0);
        cmd->Dispatch((UINT)gx, (UINT)gy, 1);
    }
    void copy(Buffer& to, size_t to_offset, Buffer& from, size_t from_offset, size_t length) {
        use(from, D3D12_RESOURCE_STATE_COPY_SOURCE);
        use(to, D3D12_RESOURCE_STATE_COPY_DEST);
        flush();
        cmd->CopyBufferRegion(to.res.Get(), to_offset, from.res.Get(), from_offset, length);
    }
    // Ends the list and submits it with a fence signal.
    void submit() {
        flush();
        cmd->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, cur->query + 1);
        cmd->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, cur->query, 2, stamps.Get(), cur->query * sizeof(uint64_t));
        HR(cmd->Close());
        ID3D12CommandList* lists[] = {cmd};
        queue->ExecuteCommandLists(1, lists);
        cur->value = ++fence_value;
        HR(queue->Signal(fence.Get(), cur->value));
        for (Buffer* b : touched) b->touched = false;  // decayed to COMMON
        touched.clear();
        cur = nullptr;
        cmd = nullptr;
    }
    void wait_value(uint64_t v, Wait wait) {
        if (wait == Wait::Spin) {
            while (fence->GetCompletedValue() < v) {}
        } else {
            HR(fence->SetEventOnCompletion(v, event));
            if (WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0) die("WaitForSingleObject failed (%lu)", GetLastError());
        }
        // A removed device completes every fence value (UINT64_MAX).
        if (HRESULT why = dev->GetDeviceRemovedReason(); FAILED(why)) die("device removed (reason 0x%08lx)", (unsigned long)why);
    }
    double gpu_interval(const List& l) const {
        return (double)(stamp_map[l.query + 1] - stamp_map[l.query]) * timestamp_ms;
    }
    void submit_slot(uint32_t) { submit(); }
    // Waits like the --wait mode; adds the wait and the slot's GPU interval.
    void wait_slot(uint32_t k, Wait wait, FrameStats& s) {
        auto t = Clock::now();
        wait_value(slots[k].value, wait);
        s.wait_ms += ms_since(t);
        s.gpu_ms += gpu_interval(slots[k]);
    }
    // Ends and submits the main list; returns after the GPU finished, adds encode, wait and GPU time.
    void finish(FrameStats& s, Clock::time_point encode_start, Wait wait) {
        List& l = *cur;
        submit();
        s.encode_ms += ms_since(encode_start);
        auto t = Clock::now();
        wait_value(l.value, wait);
        s.wait_ms += ms_since(t);
        s.gpu_ms += gpu_interval(l);
    }
    void idle() {
        HR(queue->Signal(fence.Get(), ++fence_value));
        HR(fence->SetEventOnCompletion(fence_value, event));
        WaitForSingleObject(event, INFINITE);
    }
    uint64_t local_usage() {
        DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        HR(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi));
        return vi.CurrentUsage;
    }
};

void Buffer::create(Dx& dx, size_t bytes, Mem mem, void* import) {
    size = std::max<size_t>(bytes, 16);
    D3D12_RESOURCE_FLAGS uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (import) {
        // The lab's own VirtualAlloc reservation (tracking), as vulkan-lab's host import: a heap
        // over the whole reservation and a cross-adapter buffer placed at its start.
        HR(dx.dev3->OpenExistingHeapFromAddress(import, IID_PPV_ARGS(&heap)));
        D3D12_RESOURCE_DESC rd = buffer_desc(size, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
        HR(dx.dev->CreatePlacedResource(heap.Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res)));
        map = import;
        imported = true;
    } else if (mem == Mem::Bar) {
        // CPU-visible VRAM: a write-combined CUSTOM heap that NVAPI places in VRAM. An UPLOAD heap
        // with the same hint also lands in VRAM, but takes no UAV buffers.
        if (!dx.nvapi) {
            if (NvAPI_Initialize() != NVAPI_OK) die("--variant rebar needs NVAPI (an NVIDIA GPU and driver): NvAPI_Initialize failed");
            dx.nvapi = true;
        }
        D3D12_HEAP_DESC hd{};
        hd.SizeInBytes = round_up(size, k64K);
        hd.Properties = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0};
        hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
        NV_HEAP_PARAMS np{};
        np.version = NV_HEAP_PARAMS_VER;
        np.NVHeapFlags = NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM;
        const uint64_t before = dx.local_usage();
        NvAPI_Status st = NvAPI_D3D12_CreateHeap2(dx.dev.Get(), &hd, &np, __uuidof(ID3D12Heap), (void**)heap.GetAddressOf());
        if (st != NVAPI_OK) die("--variant rebar: NvAPI_D3D12_CreateHeap2 with NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM failed (%d)", (int)st);
        // The placement, from this process's local video memory (DXGI); small heaps may share pages.
        const uint64_t grown = dx.local_usage() - before;
        if (hd.SizeInBytes >= kMB && grown < hd.SizeInBytes / 2)
            die("--variant rebar: the CPU-visible VRAM heap is not in VRAM (local video memory +%llu of %llu bytes)",
                (unsigned long long)grown, (unsigned long long)hd.SizeInBytes);
        D3D12_RESOURCE_DESC rd = buffer_desc(size, uav);
        HR(dx.dev->CreatePlacedResource(heap.Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res)));
        HR(res->Map(0, nullptr, &map));
    } else {
        D3D12_HEAP_PROPERTIES hp{};
        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
        if (mem == Mem::Host) hp = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0};
        if (mem == Mem::Uncached) { hp = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0}; flags = uav; }
        if (mem == Mem::Device) { hp.Type = D3D12_HEAP_TYPE_DEFAULT; flags = uav; }
        D3D12_RESOURCE_DESC rd = buffer_desc(size, flags);
        HR(dx.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res)));
        if (mem != Mem::Device) HR(res->Map(0, nullptr, &map));
    }
    va = res->GetGPUVirtualAddress();
}

struct Run {
    const Config& c;
    const Shape& sh;
    Dx& dx;
    // C: host = the CPU's copy (system memory), device = VRAM. D: host is the state, device unused.
    // E: device only. F: device = the state in CPU-visible VRAM, host = the CPU's copy of the
    // readback prefix. dummy: unused SRV slots; zeros: E's counter reset.
    Buffer host, device, counters, items, read_out, dummy, zeros;
    Particle* cpu = nullptr;      // the CPU's view: host.map (C, D), the BAR mapping (F)
    void* own = nullptr;          // tracking: our own reservation, imported into D3D12
    size_t host_len = 0;
    std::vector<uint32_t> slots;
    std::vector<Range> ranges;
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
    std::vector<void*> watched;  // GetWriteWatch output, one entry per OS page

    Run(const Config& cfg, const Shape& shape, Dx& d) : c(cfg), sh(shape), dx(d), slot_runs(shape.slots) {}
    ~Run() {
        if (dx.dev) dx.idle();
        for (Buffer* b : {&host, &device, &counters, &items, &read_out, &dummy, &zeros}) b->destroy();
        for (auto* ring : {&stage_ring, &items_ring, &readback}) for (Buffer& b : *ring) b.destroy();
        if (own) VirtualFree(own, 0, MEM_RELEASE);
    }

    // One-off transfer outside the timed frames.
    void copy_now(Buffer& from, Buffer& to, size_t bytes) {
        FrameStats ignored;
        dx.begin();
        dx.copy(to, 0, from, 0, bytes);
        dx.finish(ignored, Clock::now(), Wait::Block);
    }

    void setup() {
        read_out.create(dx, 16, Mem::Device);
        dummy.create(dx, 16, Mem::Device);
        page_bits.assign((sh.bytes + c.page - 1) / c.page, 0);
        host_len = page_bits.size() * c.page;
        std::vector<Particle> init(sh.particles);
        cpu_init(init.data(), sh.particles);
        count_init = cpu_count(init.data(), sh.readback);
        const bool rebar_inflight = c.variant == Variant::Rebar && c.inflight > 0;
        if (c.variant == Variant::Dual && c.track != Track::Soft) {
            // Own a whole reservation, imported into D3D12 (OpenExistingHeapFromAddress); a placed
            // buffer covers whole 64 KiB pages, so the reservation is rounded up to them.
            own = VirtualAlloc(nullptr, round_up(host_len, k64K), MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE);
            if (!own) die("VirtualAlloc failed (%lu)", GetLastError());
            host.create(dx, host_len, Mem::Host, own);
        } else if (c.variant == Variant::Dual) {
            host.create(dx, sh.bytes, Mem::Host);
        } else if (c.variant == Variant::ZeroCopy) {
            // Write-combined, as vulkan-lab's uncached type: there, shader stores into CPU-cached
            // host memory ran ~40x slower than into uncached memory (findings_0412_2105). The
            // price: the CPU's count reads uncached memory.
            host.create(dx, sh.bytes, Mem::Uncached);
        }
        if (c.variant == Variant::Dual || c.variant == Variant::ZeroCopy) {
            cpu = (Particle*)host.map;
            memcpy(cpu, init.data(), sh.bytes);
        }
        if (c.variant == Variant::Dual || c.variant == Variant::Gpu || rebar_inflight) {
            device.create(dx, sh.bytes, Mem::Device);
            Buffer staging;
            staging.create(dx, sh.bytes, Mem::Host);
            memcpy(staging.map, init.data(), sh.bytes);
            copy_now(staging, device, sh.bytes);
            staging.destroy();
        }
        if (c.variant == Variant::ZeroCopy && (dx.wave_min != 32 || dx.wave_max != 32))
            die("zerocopy's integrate_mapped needs 32 wave lanes (device: %u-%u)", dx.wave_min, dx.wave_max);
        if (c.variant == Variant::Rebar && !rebar_inflight) {
            device.create(dx, sh.bytes, Mem::Bar);
            cpu = (Particle*)device.map;
            memcpy(cpu, init.data(), sh.bytes);  // the CPU writes VRAM directly from here on
            host.create(dx, (size_t)sh.readback * HMAB_PARTICLE_BYTES, Mem::Host);
            memcpy(host.map, init.data(), (size_t)sh.readback * HMAB_PARTICLE_BYTES);
        }
        if (c.variant == Variant::Gpu) {
            // E's counters, and zeros to reset them (vulkan-lab: vkCmdFillBuffer). Without
            // rounds in flight one counter per round; with them a ring: slot g mod (N + 1) holds
            // the decision of round g, rounds g < N use the initial state's count.
            const size_t n = c.inflight > 0 ? (size_t)c.inflight + 1 : (size_t)c.rounds;
            const size_t bytes = n * sizeof(uint32_t);
            counters.create(dx, bytes, Mem::Device);
            zeros.create(dx, bytes, Mem::Device);
            Buffer init_ring;
            init_ring.create(dx, bytes, Mem::Host);
            memset(init_ring.map, 0, bytes);
            copy_now(init_ring, zeros, bytes);
            if (c.inflight > 0) {
                for (size_t k = 0; k < n; ++k) ((uint32_t*)init_ring.map)[k] = count_init;
                copy_now(init_ring, counters, bytes);
            }
            init_ring.destroy();
        }
        if (c.variant == Variant::Dual && c.upload == Upload::Gather && c.inflight == 0) {
            // Every range is whole slots; each adds at most one item shorter than kGatherChunk.
            max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
            items.create(dx, max_items * sizeof(GatherItem), Mem::Host);  // read in place by the shader
        }
        Buffer& state = c.variant == Variant::ZeroCopy ? host : device;
        dx.main_bind = {{&state, counters ? &counters : &read_out, &read_out},
                        {items ? &items : &dummy, items ? &host : &dummy}};
        if (c.inflight > 0 && c.variant != Variant::Gpu) setup_slots(state);
        if (own && c.track == Track::Writewatch) watched.resize(host_len / os_page_size());
    }

    // --inflight N >= 1, variants C, D and F: the rings and one binding per slot (u0 state, t0
    // the slot's items, t1 the slot's staging copy). F keeps its staging copies in CPU-visible
    // VRAM, so the gather reads VRAM instead of system memory over PCIe.
    void setup_slots(Buffer& state) {
        const uint32_t n = (uint32_t)c.inflight + 1;
        max_items = (size_t)sh.slots + sh.bytes / kGatherChunk + 1;
        const Mem staging = c.variant == Variant::Rebar ? Mem::Bar : Mem::Host;
        stage_ring.resize(n); items_ring.resize(n); readback.resize(n);
        dx.make_slots(n);
        for (uint32_t k = 0; k < n; ++k) {
            stage_ring[k].create(dx, sh.bytes, staging);
            items_ring[k].create(dx, max_items * sizeof(GatherItem), Mem::Host);
            readback[k].create(dx, (size_t)sh.readback * HMAB_PARTICLE_BYTES, Mem::Host);
            dx.slot_bind[k] = {{&state, &read_out, &read_out}, {&items_ring[k], &stage_ring[k]}};
        }
    }
    // Wait until every submitted round <= k has completed, oldest first; each round's GPU
    // interval is counted once, when it is retired.
    void wait_until(uint64_t k, FrameStats& s) {
        while (!in_flight.empty() && in_flight.front().first <= k) {
            dx.wait_slot(in_flight.front().second, c.wait, s);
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
        for (int k = 1; k < c.gpu_reads; ++k) dx.dispatch(dx.pipe.read_pass.Get(), words, push);
        dx.compute_to_compute();  // the integrate pass writes what the reads read
    }
    // The dispatches of one integration touch disjoint ranges, so no barriers between them.
    void record_integrate(uint32_t decision, int gpu_counter = -1) {
        ID3D12PipelineState* p = c.variant == Variant::ZeroCopy ? dx.pipe.integrate_mapped.Get() : dx.pipe.integrate.Get();
        for (int d = 0; d < c.dispatches; ++d) {
            uint32_t lo = (uint32_t)((uint64_t)sh.particles * d / c.dispatches);
            uint32_t hi = (uint32_t)((uint64_t)sh.particles * (d + 1) / c.dispatches);
            // integrate_mapped needs whole waves: round its thread count up to 32 (the shader masks).
            uint64_t threads = c.variant == Variant::ZeroCopy ? (hi - lo + 31ull) / 32 * 32 : hi - lo;
            uint32_t push[8] = {lo, hi - lo, (uint32_t)c.work, decision, gpu_counter >= 0 ? 1u : 0u,
                                (uint32_t)std::max(gpu_counter, 0)};
            dx.dispatch(p, threads, push);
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
            if (c.track == Track::Writewatch) {
                // CPU writes since the ResetWriteWatch before this round's mutate.
                ULONG_PTR count = watched.size();
                ULONG granularity = 0;
                if (GetWriteWatch(0, own, host_len, watched.data(), &count, &granularity) != 0)
                    die("GetWriteWatch failed (%lu)", GetLastError());
                for (ULONG_PTR i = 0; i < count; ++i)
                    page_bits[((uint8_t*)watched[i] - (uint8_t*)own) / c.page] = 1;
            }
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
        }
    }
    void rearm_pages() {
        if (c.upload != Upload::Pages) return;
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
        Buffer& state = c.variant == Variant::ZeroCopy ? host : device;
        dx.begin_slot(slot);
        if (n_items) {  // 1 command: the gather dispatch reads the slot's item list in place
            uint32_t push[8] = {n_items};
            dx.dispatch(dx.pipe.gather.Get(), (uint64_t)n_items * 32, push);
            dx.compute_to_compute();
        }
        record_reads();
        record_integrate(count);
        size_t down = (size_t)sh.readback * HMAB_PARTICLE_BYTES;
        if (down) dx.copy(readback[slot], 0, state, 0, down);
        dx.submit_slot(slot);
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
            if (!watched.empty()) {
                // Reset right before the CPU writes, so the GPU's copies into these pages during
                // the previous round are never reported as CPU writes.
                auto tw = Clock::now();
                if (ResetWriteWatch(own, host_len) != 0) die("ResetWriteWatch failed");
                s.track_ms += ms_since(tw);
            }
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
            if (dual) { t = Clock::now(); upload_ranges(s); s.track_ms += ms_since(t); }
            t = Clock::now();
            dx.begin();
            if (dual && c.upload == Upload::Gather) {
                if (n_items) {
                    uint32_t push[8] = {n_items};
                    dx.dispatch(dx.pipe.gather.Get(), (uint64_t)n_items * 32, push);
                    dx.compute_to_compute();
                }
            } else if (dual) {
                // One CopyBufferRegion per range (D3D12 copies one range per call).
                for (const auto& range : ranges) dx.copy(device, range.offset, host, range.offset, range.length);
            }
            record_reads();
            record_integrate(count);
            size_t down = 0;
            if (dual) down = c.download == Download::Full ? sh.bytes : prefix;
            if (rebar) down = prefix;
            if (down) dx.copy(host, 0, device, 0, down);
            s.down_bytes += (double)down;
            if (dual) {
                double up_cmds = c.upload == Upload::Gather ? (n_items ? 1.0 : 0.0) : (double)ranges.size();
                s.copy_cmds += up_cmds + (down ? 1 : 0);
            }
            if (rebar) s.copy_cmds += down ? 1 : 0;
            dx.finish(s, t, c.wait);
            if (dual) { t = Clock::now(); rearm_pages(); s.track_ms += ms_since(t); }
        }
    }

    void gpu_frame(uint32_t f, FrameStats& s) {
        if (c.inflight > 0) { gpu_frame_inflight(f, s); return; }
        auto t = Clock::now();
        dx.begin();
        dx.copy(counters, 0, zeros, 0, (size_t)c.rounds * sizeof(uint32_t));
        for (int r = 0; r < c.rounds; ++r) {
            if (sh.spans) {
                uint32_t push[8] = {f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots};
                dx.dispatch(dx.pipe.spawn.Get(), (uint64_t)sh.spans * sh.span_particles, push);
                dx.compute_to_compute();
            }
            if (sh.readback) {
                uint32_t push[8] = {sh.readback, (uint32_t)r};
                dx.dispatch(dx.pipe.count.Get(), sh.readback, push);
                dx.compute_to_compute();
            }
            record_reads();
            record_integrate(0, r);
            dx.compute_to_compute();
        }
        dx.finish(s, t, c.wait);
    }

    // Round g integrates with ring[g mod (N+1)]; after it, the count over the new state's prefix
    // goes to ring[(g+N) mod (N+1)], the decision of round g+N (that slot belonged to round g-1,
    // already integrated). Same semantics as C, D and F in this mode.
    void gpu_frame_inflight(uint32_t f, FrameStats& s) {
        const uint64_t N = (uint64_t)c.inflight;
        auto t = Clock::now();
        dx.begin();
        for (int r = 0; r < c.rounds; ++r) {
            const uint64_t gi = (uint64_t)f * c.rounds + r;
            const uint32_t use = (uint32_t)(gi % (N + 1)), next = (uint32_t)((gi + N) % (N + 1));
            if (sh.spans) {
                uint32_t push[8] = {f, (uint32_t)r, sh.spans, sh.span_particles, sh.slots};
                dx.dispatch(dx.pipe.spawn.Get(), (uint64_t)sh.spans * sh.span_particles, push);
                dx.compute_to_compute();
            }
            record_reads();
            record_integrate(0, (int)use);
            // The reset overwrites a counter the previous round's integrate read: the transition
            // of counters to COPY_DEST waits for it.
            dx.copy(counters, (size_t)next * sizeof(uint32_t), zeros, 0, sizeof(uint32_t));
            if (sh.readback) {
                uint32_t push[8] = {sh.readback, next};
                dx.dispatch(dx.pipe.count.Get(), sh.readback, push);
            }
            dx.compute_to_compute();
        }
        dx.finish(s, t, c.wait);
    }

    std::vector<Particle> final_state() {
        std::vector<Particle> out(sh.particles);
        if (c.variant == Variant::ZeroCopy) {
            memcpy(out.data(), host.map, sh.bytes);
        } else {
            Buffer staging;
            staging.create(dx, sh.bytes, Mem::Host);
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
    char chip[256] = "";
    char versions[160] = "";
    int debug_errors = 0;
    {
        Dx dx;
        WideCharToMultiByte(CP_UTF8, 0, dx.desc.Description, -1, chip, sizeof chip, nullptr, nullptr);
        const uint32_t hi = (uint32_t)dx.umd.HighPart, lo = (uint32_t)dx.umd.LowPart;
        snprintf(versions, sizeof versions, "D3D12 shader model %d.%d, driver %u.%u.%u.%u, wave lanes %u-%u",
                 dx.shader_model / 10, dx.shader_model % 10, hi >> 16, hi & 0xffff, lo >> 16, lo & 0xffff, dx.wave_min, dx.wave_max);
        {
            Run run(c, sh, dx);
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
        debug_errors = dx.debug_errors();
    }
    if (debug_errors) {
        fprintf(stderr, "hmab: %d D3D12 debug layer errors\n", debug_errors);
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
               chip, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight, (double)sh.bytes / kMB, c.rounds, c.work,
               c.dirty, c.span, c.readback, c.page, c.dispatches, c.frames, med, p95, 1000.0 / med, m.cpu_ms / n,
               m.track_ms / n, m.encode_ms / n, m.wait_ms / n, m.gpu_ms / n, m.up_bytes / n / kMB, m.down_bytes / n / kMB,
               m.copy_cmds / n, m.faults / n, (unsigned long long)sum);
    } else {
        printf("HMAB d3d12-lab  %s  %s  variant=%s upload=%s download=%s track=%s wait=%s threads=%d gpu_reads=%d inflight=%d\n",
               chip, versions, kVariantNames[(int)c.variant], up, down, track, kWaitNames[(int)c.wait], c.threads, c.gpu_reads, c.inflight);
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
