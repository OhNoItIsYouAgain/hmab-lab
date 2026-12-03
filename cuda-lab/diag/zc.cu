// Step 0 diagnosis with CUDA:
//   cpu   - HMAB CPU phase (main.cu's cpu_mutate + cpu_count) on different host
//           memory kinds and after the operation that precedes it in each variant.
//   gpu   - bandwidth of the integrate access pattern on VRAM vs mapped host memory,
//           over state sizes, plus plain copy-engine bandwidth for reference.
// One CSV row per measurement on stdout.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "hmab_spec.h"

struct alignas(16) Particle { float pos[4]; float vel[4]; };
struct Shape { uint32_t span_particles, slots, particles, spans, readback; };

#define CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s (%d)\n", #call, cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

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
static uint32_t cpu_count(const Particle* st, uint32_t n) {
    uint32_t c = 0;
    for (uint32_t p = 0; p < n; ++p) c += st[p].pos[0] > 0.0f;
    return c;
}

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// Same body as main.cu integrate (CPU decision only).
__global__ void integrate(Particle* state, uint32_t n, uint32_t work, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p4 = __ldg(reinterpret_cast<const float4*>(state[i].pos));
    float4 v4 = __ldg(reinterpret_cast<const float4*>(state[i].vel));
    Particle q{{p4.x, p4.y, p4.z, p4.w}, {v4.x, v4.y, v4.z, v4.w}};
    float cen[3] = {hmab_center(count, 0), hmab_center(count, 1), hmab_center(count, 2)};
    for (uint32_t k = 0; k < work; ++k) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            q.vel[c] = fmaf(cen[c] - q.pos[c], HMAB_DT, q.vel[c]) * HMAB_DAMP;
            q.pos[c] = fmaf(q.vel[c], HMAB_DT, q.pos[c]);
        }
    }
    *reinterpret_cast<float4*>(state[i].pos) = make_float4(q.pos[0], q.pos[1], q.pos[2], p4.w);
    *reinterpret_cast<float4*>(state[i].vel) = make_float4(q.vel[0], q.vel[1], q.vel[2], v4.w);
}
// Pure streaming patterns over the same bytes, one float4 per thread (fully coalesced).
__global__ void read_only(const float4* a, size_t n, float* out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    float s = 0;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) { float4 v = __ldg(a + i); s += v.x + v.y + v.z + v.w; }
    if (s == 12345.678f) *out = s;
}
__global__ void write_only(float4* a, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = make_float4(1, 2, 3, 4);
}
__global__ void rmw(float4* a, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) { float4 v = a[i]; v.x += 1; a[i] = v; }
}

// Access-pattern variants of integrate (work 0), to isolate what breaks on mapped memory.
// Each thread owns one 32-byte particle and touches it as two 16-byte halves.
__global__ void p_read2x16(const Particle* s, uint32_t n, float* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 a = __ldg(reinterpret_cast<const float4*>(s[i].pos)), b = __ldg(reinterpret_cast<const float4*>(s[i].vel));
    if (a.x + b.x == 12345.678f) *out = a.y;
}
__global__ void p_write2x16(Particle* s, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    *reinterpret_cast<float4*>(s[i].pos) = make_float4(1, 2, 3, 4);
    *reinterpret_cast<float4*>(s[i].vel) = make_float4(5, 6, 7, 8);
}
__global__ void p_rmw2x16_plain(Particle* s, uint32_t n) {  // like integrate, without __ldg
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 a = *reinterpret_cast<float4*>(s[i].pos), b = *reinterpret_cast<float4*>(s[i].vel);
    a.x += 1; b.x += 1;
    *reinterpret_cast<float4*>(s[i].pos) = a;
    *reinterpret_cast<float4*>(s[i].vel) = b;
}
// Block-cooperative: the block reads and writes its particles as one contiguous run of
// float4 (every warp instruction covers 512 contiguous bytes), via shared memory.
__global__ void p_rmw_staged(Particle* s, uint32_t n) {
    __shared__ float4 buf[512];
    uint32_t base = blockIdx.x * 256;
    float4* v = reinterpret_cast<float4*>(s + base);
    uint32_t count4 = 2 * min(256u, n - base);
    for (uint32_t k = threadIdx.x; k < count4; k += 256) buf[k] = v[k];
    __syncthreads();
    if (base + threadIdx.x < n) { buf[2 * threadIdx.x].x += 1; buf[2 * threadIdx.x + 1].x += 1; }
    __syncthreads();
    for (uint32_t k = threadIdx.x; k < count4; k += 256) v[k] = buf[k];
}

static void pattern_mode(bool header) {
    if (header) printf("mode,kernel,mem,state_mb,ms_med,gbps\n");
    float* out; CUDA(cudaMalloc((void**)&out, 4));
    cudaEvent_t a, b; CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    for (double mb : {1.0, 32.0}) {
        size_t bytes = (size_t)(mb * 1048576);
        uint32_t n = (uint32_t)(bytes / 32), blocks = (n + 255) / 256;
        Particle *dev, *host, *mapped;
        CUDA(cudaMalloc((void**)&dev, bytes));
        CUDA(cudaHostAlloc((void**)&host, bytes, cudaHostAllocMapped));
        CUDA(cudaHostGetDevicePointer((void**)&mapped, host, 0));
        memset(host, 0, bytes); CUDA(cudaMemset(dev, 0, bytes));
        for (int which = 0; which < 2; ++which) {
            Particle* p = which ? mapped : dev;
            const char* names[] = {"integrate_w0", "read_2x16", "write_2x16", "rmw_2x16_plain", "rmw_staged"};
            for (int k = 0; k < 5; ++k) {
                std::vector<double> t;
                for (int it = 0; it < 12; ++it) {
                    CUDA(cudaEventRecord(a));
                    switch (k) {
                        case 0: integrate<<<blocks, 256>>>(p, n, 0, 7); break;
                        case 1: p_read2x16<<<blocks, 256>>>(p, n, out); break;
                        case 2: p_write2x16<<<blocks, 256>>>(p, n); break;
                        case 3: p_rmw2x16_plain<<<blocks, 256>>>(p, n); break;
                        case 4: p_rmw_staged<<<blocks, 256>>>(p, n); break;
                    }
                    CUDA(cudaGetLastError());
                    CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
                    float ms; CUDA(cudaEventElapsedTime(&ms, a, b));
                    if (it >= 2) t.push_back(ms);
                }
                double ms = median(t), traffic = (k == 1 || k == 2) ? bytes : 2.0 * bytes;
                printf("pattern,%s,%s,%.2f,%.4f,%.2f\n", names[k], which ? "mapped" : "vram", mb, ms, traffic / ms / 1e6);
                fflush(stdout);
            }
        }
        cudaFree(dev); cudaFreeHost(host);
    }
}

static Shape shape(double mb, size_t span, double dirty, double readback) {
    Shape sh{};
    sh.span_particles = (uint32_t)(span / 32);
    sh.slots = (uint32_t)((size_t)(mb * 1048576) / span);
    sh.particles = sh.slots * sh.span_particles;
    sh.spans = (uint32_t)llround(dirty * sh.slots);
    sh.readback = (uint32_t)llround(readback * sh.particles);
    return sh;
}

// mem: pageable | pinned | mapped.  pre: none | d2h (full download before each round,
// as in C dual full) | h2d (full upload) | kernel (integrate on the mapped buffer, as in D).
static void cpu_mode(const char* mem, const char* pre, double mb, double dirty, double readback, int rounds, int frames, int cpu, bool header) {
    if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
    Shape sh = shape(mb, 65536, dirty, readback);
    size_t bytes = (size_t)sh.particles * 32;
    Particle* host = nullptr; Particle* dev = nullptr; Particle* mapped_dev = nullptr;
    if (!strcmp(mem, "pageable")) host = (Particle*)_aligned_malloc(bytes, 4096);
    else if (!strcmp(mem, "pinned")) CUDA(cudaHostAlloc((void**)&host, bytes, cudaHostAllocDefault));
    else { CUDA(cudaHostAlloc((void**)&host, bytes, cudaHostAllocMapped)); CUDA(cudaHostGetDevicePointer((void**)&mapped_dev, host, 0)); }
    CUDA(cudaMalloc((void**)&dev, bytes));
    cpu_init(host, sh.particles);
    CUDA(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
    std::vector<uint32_t> slots;
    std::vector<double> mut, cnt;
    for (int f = 0; f < frames + 3; ++f) {
        double m = 0, c = 0;
        for (int r = 0; r < rounds; ++r) {
            if (!strcmp(pre, "d2h")) CUDA(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost));
            else if (!strcmp(pre, "h2d")) CUDA(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
            else if (!strcmp(pre, "kernel")) {
                Particle* target = mapped_dev ? mapped_dev : dev;
                integrate<<<(sh.particles + 255) / 256, 256>>>(target, sh.particles, 16, 7);
                CUDA(cudaDeviceSynchronize());
            }
            auto t = Clock::now();
            cpu_mutate(host, sh, f, r, slots);
            m += ms_since(t);
            t = Clock::now();
            volatile uint32_t sink = cpu_count(host, sh.readback); (void)sink;
            c += ms_since(t);
        }
        if (f >= 3) { mut.push_back(m); cnt.push_back(c); }
    }
    if (header) printf("mode,mem,pre,cpu,state_mb,rounds,dirty,readback,mutate_ms_med,count_ms_med\n");
    printf("cpu,%s,%s,%d,%.2f,%d,%.4f,%.4f,%.4f,%.4f\n", mem, pre, cpu, (double)bytes / 1048576, rounds, dirty, readback, median(mut), median(cnt));
    cudaFree(dev);
    if (!strcmp(mem, "pageable")) _aligned_free(host); else cudaFreeHost(host);
}

static void gpu_mode(bool header) {
    if (header) printf("mode,kernel,mem,state_mb,ms_med,gbps\n");
    float* out; CUDA(cudaMalloc((void**)&out, 4));
    cudaEvent_t a, b; CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    const double sizes[] = {0.25, 0.5, 1, 2, 3, 4, 6, 8, 16, 32, 64};
    for (double mb : sizes) {
        size_t bytes = (size_t)(mb * 1048576);
        uint32_t n = (uint32_t)(bytes / 32);
        Particle *dev, *host, *mapped;
        CUDA(cudaMalloc((void**)&dev, bytes));
        CUDA(cudaHostAlloc((void**)&host, bytes, cudaHostAllocMapped));
        CUDA(cudaHostGetDevicePointer((void**)&mapped, host, 0));
        memset(host, 0, bytes); CUDA(cudaMemset(dev, 0, bytes));
        for (int which = 0; which < 2; ++which) {
            Particle* p = which ? mapped : dev;
            const char* mem = which ? "mapped" : "vram";
            for (int k = 0; k < 6; ++k) {
                const char* names[] = {"integrate_w16", "integrate_w0", "read_float4", "write_float4", "rmw_float4", "integrate_w16_x8"};
                std::vector<double> t;
                for (int it = 0; it < 12; ++it) {
                    CUDA(cudaEventRecord(a));
                    size_t n4 = bytes / 16;
                    int grid = 82 * 16;
                    switch (k) {
                        case 0: integrate<<<(n + 255) / 256, 256>>>(p, n, 16, 7); break;
                        case 1: integrate<<<(n + 255) / 256, 256>>>(p, n, 0, 7); break;
                        case 2: read_only<<<grid, 256>>>((const float4*)p, n4, out); break;
                        case 3: write_only<<<grid, 256>>>((float4*)p, n4); break;
                        case 4: rmw<<<grid, 256>>>((float4*)p, n4); break;
                        case 5: for (int r = 0; r < 8; ++r) integrate<<<(n + 255) / 256, 256>>>(p, n, 16, 7); break;
                    }
                    CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
                    float ms; CUDA(cudaEventElapsedTime(&ms, a, b));
                    if (it >= 2) t.push_back(ms);
                }
                double ms = median(t);
                double traffic = (k == 2 || k == 3) ? bytes : 2.0 * bytes;  // bytes crossing the memory interface
                if (k == 5) traffic *= 8;
                printf("gpu,%s,%s,%.2f,%.4f,%.2f\n", names[k], mem, mb, ms, traffic / ms / 1e6);
            }
        }
        // Copy engines, pinned host <-> VRAM.
        for (int dir = 0; dir < 2; ++dir) {
            std::vector<double> t;
            for (int it = 0; it < 12; ++it) {
                CUDA(cudaEventRecord(a));
                if (dir) CUDA(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost));
                else CUDA(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice));
                CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
                float ms; CUDA(cudaEventElapsedTime(&ms, a, b));
                if (it >= 2) t.push_back(ms);
            }
            double ms = median(t);
            printf("gpu,%s,pinned,%.2f,%.4f,%.2f\n", dir ? "memcpy_d2h" : "memcpy_h2d", mb, ms, bytes / ms / 1e6);
        }
        fflush(stdout);
        cudaFree(dev); cudaFreeHost(host);
    }
    // Same 32 MB integrate (work 16), split into back-to-back launches over chunks of
    // the buffer: if mapped-memory throughput depends on the range one kernel spans,
    // the cost is address translation, not PCIe bandwidth.
    const size_t bytes = 32 * 1048576;
    Particle *dev, *host, *mapped;
    CUDA(cudaMalloc((void**)&dev, bytes));
    CUDA(cudaHostAlloc((void**)&host, bytes, cudaHostAllocMapped));
    CUDA(cudaHostGetDevicePointer((void**)&mapped, host, 0));
    memset(host, 0, bytes); CUDA(cudaMemset(dev, 0, bytes));
    const size_t chunks_kb[] = {64, 256, 512, 1024, 2048, 4096, 8192, 32768};
    for (int which = 0; which < 2; ++which) {
        Particle* p = which ? mapped : dev;
        for (size_t kb : chunks_kb) {
            uint32_t per = (uint32_t)(kb * 1024 / 32), n = (uint32_t)(bytes / 32);
            std::vector<double> t;
            for (int it = 0; it < 12; ++it) {
                CUDA(cudaEventRecord(a));
                for (uint32_t lo = 0; lo < n; lo += per)
                    integrate<<<(std::min(per, n - lo) + 255) / 256, 256>>>(p + lo, std::min(per, n - lo), 16, 7);
                CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
                float ms; CUDA(cudaEventElapsedTime(&ms, a, b));
                if (it >= 2) t.push_back(ms);
            }
            double ms = median(t);
            char name[48]; snprintf(name, sizeof name, "integrate_w16_chunk%zuk", kb);
            printf("gpu,%s,%s,32.00,%.4f,%.2f\n", name, which ? "mapped" : "vram", ms, 2.0 * bytes / ms / 1e6);
        }
    }
    cudaFree(dev); cudaFreeHost(host);
}

int main(int argc, char** argv) {
    CUDA(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync));
    std::string mode = argc > 1 ? argv[1] : "";
    const char* mem = "pinned"; const char* pre = "none";
    double mb = 32, dirty = 0.5, readback = 0.0; int rounds = 8, frames = 20, cpu = -1; bool header = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto v = [&]() { return argv[++i]; };
        if (a == "--mem") mem = v(); else if (a == "--pre") pre = v();
        else if (a == "--state-mb") mb = atof(v()); else if (a == "--dirty") dirty = atof(v());
        else if (a == "--readback") readback = atof(v()); else if (a == "--rounds") rounds = atoi(v());
        else if (a == "--frames") frames = atoi(v()); else if (a == "--cpu") cpu = atoi(v());
        else if (a == "--header") header = true;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (mode == "cpu") cpu_mode(mem, pre, mb, dirty, readback, rounds, frames, cpu, header);
    else if (mode == "gpu") gpu_mode(header);
    else if (mode == "pattern") pattern_mode(header);
    else { fprintf(stderr, "usage: zc cpu|gpu|pattern [options]\n"); return 2; }
    return 0;
}
