// Step 0b diagnosis: why the HMAB CPU phase runs slower inside metal-lab (hmab,
// variant uma) than the same code alone (cpu_bench). cpu_init / cpu_mutate_range /
// cpu_count / fnv1a are copied verbatim from src/main.mm (cpu_mutate here is its
// --threads 1 form). Each --mode changes one
// variable around that code:
//   malloc          aligned_alloc memory, rounds back to back (= cpu_bench)
//   malloc-sleep    as malloc, the thread sleeps --gap-us between rounds
//   shared          state in an MTLStorageModeShared buffer, back to back
//   shared-sleep    as shared, sleep between rounds
//   gpu-other       shared state; between rounds the GPU integrates a separate
//                   buffer of the same size (GPU busy, state untouched by the GPU)
//   gpu-state       the GPU integrates the state itself (= hmab --variant uma)
//   gpu-state-spin  as gpu-state, the CPU polls the command buffer instead of
//                   blocking in waitUntilCompleted
// Prints one CSV row. Modes without GPU writes to the state end in the cpu_bench
// checksum; gpu-state and gpu-state-spin end in the hmab checksum.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "hmab_spec.h"

struct Particle {
    float pos[4];
    float vel[4];
};
static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

struct Shape {
    uint32_t span_particles, slots, particles, spans, readback;
    size_t bytes;
};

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

static void cpu_mutate(Particle* st, const Shape& sh, uint32_t f, uint32_t r, std::vector<uint32_t>& slots) {
    slots.resize(sh.spans);
    cpu_mutate_range(st, sh, f, r, slots.data(), 0, sh.slots);  // = hmab --threads 1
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

[[noreturn]] static void die(const char* msg, const char* arg = "") {
    fprintf(stderr, "cpu_phase: %s%s\n", msg, arg);
    exit(2);
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static const char* kModes[] = {"malloc", "malloc-sleep", "shared", "shared-sleep", "gpu-other", "gpu-state", "gpu-state-spin"};

int main(int argc, char** argv) {
    @autoreleasepool {
        double state_mb = 32, dirty = 0.5, readback = 0.0;
        size_t span = 65536;
        int rounds = 8, frames = 30, warmup = 5, work = 16, gap_us = 0;
        std::string mode = "malloc", metallib;
        bool header = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto v = [&]() -> const char* { if (i + 1 >= argc) die("missing value for ", a.c_str()); return argv[++i]; };
            if (a == "--mode") mode = v();
            else if (a == "--state-mb") state_mb = atof(v());
            else if (a == "--dirty") dirty = atof(v());
            else if (a == "--readback") readback = atof(v());
            else if (a == "--span") span = strtoull(v(), nullptr, 10);
            else if (a == "--rounds") rounds = atoi(v());
            else if (a == "--frames") frames = atoi(v());
            else if (a == "--warmup") warmup = atoi(v());
            else if (a == "--work") work = atoi(v());
            else if (a == "--gap-us") gap_us = atoi(v());
            else if (a == "--metallib") metallib = v();
            else if (a == "--header") header = true;
            else die("unknown option ", a.c_str());
        }
        if (std::find_if(std::begin(kModes), std::end(kModes), [&](const char* m) { return mode == m; }) == std::end(kModes))
            die("unknown --mode ", mode.c_str());
        bool use_malloc = mode.rfind("malloc", 0) == 0;
        bool sleep_gap = mode.find("-sleep") != std::string::npos;
        bool gpu = mode.rfind("gpu", 0) == 0;
        bool gpu_on_state = mode.rfind("gpu-state", 0) == 0;
        bool spin = mode == "gpu-state-spin";
        if (sleep_gap && gap_us <= 0) die("sleep modes need --gap-us > 0");

        Shape sh{};
        sh.span_particles = (uint32_t)(span / HMAB_PARTICLE_BYTES);
        sh.slots = (uint32_t)((size_t)(state_mb * 1048576) / span);
        sh.particles = sh.slots * sh.span_particles;
        sh.bytes = (size_t)sh.particles * HMAB_PARTICLE_BYTES;
        sh.spans = (uint32_t)llround(dirty * sh.slots);
        sh.readback = (uint32_t)llround(readback * sh.particles);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> state_buf = nil, scratch = nil;
        Particle* st = nullptr;
        if (use_malloc) {
            st = (Particle*)aligned_alloc(16384, (sh.bytes + 16383) / 16384 * 16384);
            if (!st) die("allocation failed");
        } else {
            state_buf = [dev newBufferWithLength:sh.bytes options:MTLResourceStorageModeShared];
            st = (Particle*)state_buf.contents;
        }
        cpu_init(st, sh.particles);

        id<MTLComputePipelineState> integrate = nil;
        if (gpu) {
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib.c_str())] error:&err];
            if (!lib) die("metallib: ", metallib.c_str());
            integrate = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"integrate"] error:&err];
            if (!integrate) die("integrate pipeline failed");
            if (!gpu_on_state) {
                scratch = [dev newBufferWithLength:sh.bytes options:MTLResourceStorageModeShared];
                cpu_init((Particle*)scratch.contents, sh.particles);
            }
        }

        std::vector<uint32_t> slots;
        std::vector<double> mut, cnt, gap;
        for (int f = 0; f < warmup + frames; ++f) {
            double m = 0, c = 0, g = 0;
            for (int r = 0; r < rounds; ++r) {
                auto t = Clock::now();
                cpu_mutate(st, sh, (uint32_t)f, (uint32_t)r, slots);
                m += ms_since(t);
                t = Clock::now();
                uint32_t count = cpu_count(st, sh.readback);
                c += ms_since(t);

                t = Clock::now();
                if (sleep_gap) {
                    std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                } else if (gpu) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        HmabIntegrateParams prm{0, sh.particles, (uint32_t)work, 0};
                        [enc setComputePipelineState:integrate];
                        [enc setBuffer:(gpu_on_state ? state_buf : scratch) offset:0 atIndex:0];
                        [enc setBytes:&count length:sizeof(count) atIndex:1];
                        [enc setBytes:&prm length:sizeof(prm) atIndex:2];
                        NSUInteger tg = std::min<NSUInteger>(256, integrate.maxTotalThreadsPerThreadgroup);
                        [enc dispatchThreads:MTLSizeMake(sh.particles, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        if (spin) {
                            while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError) {}
                        } else {
                            [cb waitUntilCompleted];
                        }
                        if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed");
                    }
                }
                g += ms_since(t);
            }
            if (f >= warmup) { mut.push_back(m); cnt.push_back(c); gap.push_back(g); }
        }
        if (header) printf("mode,state_mb,rounds,dirty,span,readback,work,gap_us,mutate_ms_med,count_ms_med,cpu_ms_med,gap_ms_med,checksum\n");
        std::vector<double> cpu(mut.size());
        for (size_t i = 0; i < mut.size(); ++i) cpu[i] = mut[i] + cnt[i];
        printf("%s,%.2f,%d,%.4f,%zu,%.4f,%d,%d,%.4f,%.4f,%.4f,%.4f,%016llx\n", mode.c_str(), (double)sh.bytes / 1048576, rounds,
               dirty, span, readback, work, gap_us, median(mut), median(cnt), median(cpu), median(gap),
               (unsigned long long)fnv1a(st, sh.bytes));
    }
    return 0;
}
