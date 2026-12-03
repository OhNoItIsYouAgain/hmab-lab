// Step 0 diagnosis: the HMAB CPU phase alone, without CUDA.
// cpu_mutate / cpu_count are copied verbatim from src/main.cu so the same source
// can be built by different host compilers (MSVC cl, clang-cl) and pinned to one
// logical processor. Prints one CSV row; the checksum must not depend on the
// compiler or the core.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "hmab_spec.h"

struct alignas(16) Particle { float pos[4]; float vel[4]; };

struct Shape { uint32_t span_particles, slots, particles, spans, readback; };

static void cpu_init(Particle* st, uint32_t n) {
    for (uint32_t p = 0; p < n; ++p)
        for (uint32_t k = 0; k < 4; ++k) {
            st[p].pos[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k);
            st[p].vel[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k + 4);
        }
}

static void cpu_mutate(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots) {
    slots.resize(sh.spans);
    for (uint32_t i = 0; i < sh.spans; ++i) {
        uint32_t slot = hmab_slot(f, r, i, sh.slots);
        slots[i] = slot;
        uint32_t p0 = slot * sh.span_particles;
        for (uint32_t j = 0; j < sh.span_particles; ++j) {
            Particle& q = st[p0 + j];
            for (uint32_t k = 0; k < 4; ++k) {
                q.pos[k] = hmab_spawn(p0 + j, f, r, k);
                q.vel[k] = hmab_spawn(p0 + j, f, r, k + 4);
            }
        }
    }
}

// Diagnostic only (not the contract code): same bytes as cpu_mutate, with the
// per-(frame, round, component) hash that hmab_spawn recomputes for every
// particle computed once per round. If this is much faster, the compiler did
// not hoist the loop-invariant hash in cpu_mutate.
static void cpu_mutate_hoisted(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots) {
    uint32_t inner[8];
    for (uint32_t c = 0; c < 8; ++c) inner[c] = hmab_hash(f * 0x9E3779B1u + r * 0x632BE5ABu + c * 0x27D4EB2Fu);
    slots.resize(sh.spans);
    for (uint32_t i = 0; i < sh.spans; ++i) {
        uint32_t slot = hmab_slot(f, r, i, sh.slots);
        slots[i] = slot;
        uint32_t p0 = slot * sh.span_particles;
        for (uint32_t j = 0; j < sh.span_particles; ++j) {
            uint32_t p = p0 + j;
            Particle& q = st[p];
            for (uint32_t k = 0; k < 3; ++k) {
                q.pos[k] = hmab_unit(hmab_hash(p ^ inner[k]));
                q.vel[k] = hmab_unit(hmab_hash(p ^ inner[k + 4])) * (1.0f / 128.0f);
            }
            q.pos[3] = 1.0f;
            q.vel[3] = 0.0f;
        }
    }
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

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

#ifdef _WIN32
// EfficiencyClass of a logical processor: higher is faster (P-core) on hybrid Intel.
static int efficiency_class(int cpu) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* base = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, base, &len)) return -1;
    for (DWORD off = 0; off < len;) {
        auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data() + off);
        for (WORD g = 0; g < e->Processor.GroupCount; ++g)
            if (e->Processor.GroupMask[g].Group == 0 && (e->Processor.GroupMask[g].Mask >> cpu & 1))
                return e->Processor.EfficiencyClass;
        off += e->Size;
    }
    return -1;
}
static bool pin_to(int cpu) { return SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu) != 0; }
#else
// No thread pinning on macOS (QoS only); --cpu is rejected there.
static int efficiency_class(int) { return -1; }
static bool pin_to(int) { return false; }
#endif

int main(int argc, char** argv) {
    double state_mb = 32, dirty = 0.5, readback = 0.0;
    size_t span = 65536;
    int rounds = 8, frames = 30, warmup = 5, cpu = -1;
    const char* mem = "malloc";
    const char* impl = "ref";
    bool header = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto v = [&]() { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--state-mb") state_mb = atof(v());
        else if (a == "--dirty") dirty = atof(v());
        else if (a == "--readback") readback = atof(v());
        else if (a == "--span") span = strtoull(v(), nullptr, 10);
        else if (a == "--rounds") rounds = atoi(v());
        else if (a == "--frames") frames = atoi(v());
        else if (a == "--warmup") warmup = atoi(v());
        else if (a == "--cpu") cpu = atoi(v());
        else if (a == "--mem") mem = v();
        else if (a == "--impl") impl = v();
        else if (a == "--header") header = true;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (cpu >= 0 && !pin_to(cpu)) { fprintf(stderr, "affinity failed\n"); return 2; }
    bool hoisted = !strcmp(impl, "hoisted");
    if (!hoisted && strcmp(impl, "ref")) { fprintf(stderr, "--impl must be ref or hoisted\n"); return 2; }
    Shape sh{};
    sh.span_particles = (uint32_t)(span / 32);
    sh.slots = (uint32_t)((size_t)(state_mb * 1048576) / span);
    sh.particles = sh.slots * sh.span_particles;
    sh.spans = (uint32_t)llround(dirty * sh.slots);
    sh.readback = (uint32_t)llround(readback * sh.particles);
    size_t bytes = (size_t)sh.particles * 32;
    Particle* st = nullptr;
#ifdef _WIN32
    if (!strcmp(mem, "virtualalloc")) st = (Particle*)VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    else st = (Particle*)_aligned_malloc(bytes, 4096);
#else
    mem = "malloc";
    st = (Particle*)aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
#endif
    if (!st) { fprintf(stderr, "allocation failed\n"); return 2; }
    cpu_init(st, sh.particles);
    std::vector<uint32_t> slots;
    std::vector<double> mut, cnt;
    uint32_t sink = 0;
    for (int f = 0; f < warmup + frames; ++f) {
        double m = 0, c = 0;
        for (int r = 0; r < rounds; ++r) {
            auto t = Clock::now();
            if (hoisted) cpu_mutate_hoisted(st, sh, (uint32_t)f, (uint32_t)r, slots);
            else cpu_mutate(st, sh, (uint32_t)f, (uint32_t)r, slots);
            m += ms_since(t);
            t = Clock::now();
            sink += cpu_count(st, sh.readback);
            c += ms_since(t);
        }
        if (f >= warmup) { mut.push_back(m); cnt.push_back(c); }
    }
    std::sort(mut.begin(), mut.end());
    std::sort(cnt.begin(), cnt.end());
    double mutated = (double)sh.spans * sh.span_particles * rounds;  // particles written per frame
#if defined(__CUDACC__)
    const char* compiler = "nvcc+msvc";
#elif defined(__clang__) && defined(_MSC_VER)
    const char* compiler = "clang-cl";
#elif defined(__clang__)
    const char* compiler = "clang";
#else
    const char* compiler = "msvc";
#endif
#if defined(__AVX2__)
    const char* isa = "avx2";
#elif defined(__aarch64__) || defined(_M_ARM64)
    const char* isa = "arm64";
#elif defined(__SSE4_2__)
    const char* isa = "sse4.2";
#else
    const char* isa = "sse2";
#endif
    if (header) printf("compiler,isa,impl,mem,cpu,eff_class,state_mb,rounds,dirty,span,readback,mutate_ms_med,count_ms_med,ns_per_particle,checksum,sink\n");
    printf("%s,%s,%s,%s,%d,%d,%.2f,%d,%.4f,%zu,%.4f,%.4f,%.4f,%.3f,%016llx,%u\n", compiler, isa, impl, mem, cpu,
           cpu >= 0 ? efficiency_class(cpu) : -1, (double)bytes / 1048576, rounds, dirty, span, readback,
           mut[mut.size() / 2], cnt[cnt.size() / 2], mutated ? mut[mut.size() / 2] * 1e6 / mutated : 0.0,
           (unsigned long long)fnv1a(st, bytes), sink);
    return 0;
}
