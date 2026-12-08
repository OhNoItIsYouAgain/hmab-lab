// Shared against private GPU reads on Apple silicon (findings_0412_0845, Q1): the GPU reads a
// CPU-written MTLStorageModeShared buffer at 25-55 GB/s and a private copy at 47-62 GB/s, also on
// read passes after the first one of a frame. Two explanations were left untested:
//   (a) mapping: shared memory uses the CPU's 16 KiB pages, private memory may get GPU-side
//       mappings that are cheaper to walk (TLB);
//   (b) the coherent path: every GPU access to shared memory goes through it, whatever the CPU did
//       (the narrow form, lines the CPU left dirty, would cost the first pass only).
// One process measures one configuration; scripts/diag.py (step `shared`) runs the grid.
//
//   --alloc private   newBufferWithLength, MTLStorageModePrivate (the reference)
//           shared    newBufferWithLength, MTLStorageModeShared (= hmab --variant uma)
//           heap      a buffer from a shared MTLHeap
//           nocopy    newBufferWithBytesNoCopy on mmap memory (= hmab --variant dual's host buffer)
//   --touch none      the GPU fills the buffer; the CPU never writes it
//           once      the CPU fills it once, before the first frame
//           frame     the CPU rewrites all of it before every command buffer (the gpureads case)
//   Modes for findings_0712_1930's hypothesis (the cost is lines the CPU wrote, held in its caches):
//           evict     as once, then the CPU writes an unrelated 64 MB buffer before the first frame
//           flush     as once, then DC CIVAC (clean and invalidate to the point of coherency) on every
//                     line of the buffer before the first frame. Not sys_dcache_flush: on arm64 macOS that
//                     is only `dsb ish; ret` (disassembled, macOS 26.7.3), it maintains no line
//           gpu-over  as once, then the GPU rewrites the buffer (same values) before the first frame
//           read      the GPU fills it; the CPU reads all of it before every command buffer
//           page-touch the GPU fills it; the CPU rewrites one 16-byte word per 16 KiB page (same
//                     value) before every command buffer
//           frame-e   as frame, the CPU's writes from a background-QoS thread. Not the efficiency cores:
//                     on macOS 26.7.3 such a thread (also via the pthread attribute or PRIO_DARWIN_BG) ran a
//                     CPU-bound loop as fast as a default one, while `taskpolicy -b` on the process made it
//                     2.6x slower (findings_0812_1315). So frame-e is a second frame row, not an E-core test
// setup_ms: the one-off CPU work after the first fill (evict, flush; gpu-over: its command buffer,
// waited); prep_ms_med: the CPU work before each command buffer (frame, frame-e, read, page-touch);
// copy_ms: GPU time of one blit of as many CPU-written bytes into a private buffer (separate buffers).
//   --pattern seq     consecutive threads read consecutive 16-byte words (= read_pass in hmab.metal)
//             line    consecutive threads read different 128-byte lines of the same 16 KiB page
//             page    consecutive threads read different 16 KiB pages
// Every pattern reads every word exactly once per pass (a permutation), so the bytes are the same;
// line and page lose coalescing alike, and only page also walks a new page per thread.
//
// Each frame runs two command buffers: one read pass, then 1 + --passes read passes. pass_ms is
// (second - first) / passes: the cost of passes after the first, as the gpureads slope. first_ms is
// the single-pass buffer (launch and, with --touch frame, the first read after the CPU's writes).
// GPU times are GPUEndTime - GPUStartTime. Every pass XORs every word into its own counter, which
// must equal the XOR computed on the CPU (exit 3 otherwise).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char* kShaders = R"(
#include <metal_stdlib>
using namespace metal;
struct Params { uint words; uint pages; uint pattern; uint pass; };
static inline uint word_of(uint t, constant Params& p) {
    if (p.pattern == 1) { uint pg = t >> 10, j = t & 1023u; return (pg << 10) | ((j & 127u) << 3) | (j >> 7); }
    if (p.pattern == 2) return ((t % p.pages) << 10) | (t / p.pages);
    return t;
}
static inline uint4 value_of(uint w) { return uint4(w * 2654435761u, w ^ 0x9e3779b9u, w + 1u, ~w); }
kernel void fill(device uint4* buf [[buffer(0)]], constant Params& p [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    if (t < p.words) buf[t] = value_of(t);
}
kernel void read_words(device const uint4* buf [[buffer(0)]], device atomic_uint* out [[buffer(1)]],
                       constant Params& p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint4 w = t < p.words ? buf[word_of(t, p)] : uint4(0);
    uint v = simd_xor(w.x ^ w.y ^ w.z ^ w.w);
    if (simd_is_first() && v) atomic_fetch_xor_explicit(out + p.pass, v, memory_order_relaxed);
}
)";

struct Params {
    uint32_t words, pages, pattern, pass;
};

static const uint32_t kWordsPerPage = 16384 / 16;  // the shader's 1024 (shifts by 10)

static void cpu_fill(uint32_t* p, uint32_t words) {
    for (uint32_t w = 0; w < words; ++w) {
        p[4 * w + 0] = w * 2654435761u;
        p[4 * w + 1] = w ^ 0x9e3779b9u;
        p[4 * w + 2] = w + 1u;
        p[4 * w + 3] = ~w;
    }
}

// As cpu_fill, from a thread lowered to background QoS (measured on P-core speed, see frame-e above).
static void cpu_fill_background(uint32_t* p, uint32_t words) {
    std::thread t([=] {
        (void)pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
        cpu_fill(p, words);
    });
    t.join();
}

// One word per 16 KiB page rewritten with the value it already holds.
static void cpu_touch_pages(uint32_t* p, uint32_t words) {
    for (uint32_t w = 0; w < words; w += kWordsPerPage) {
        p[4 * w + 0] = w * 2654435761u;
        p[4 * w + 1] = w ^ 0x9e3779b9u;
        p[4 * w + 2] = w + 1u;
        p[4 * w + 3] = ~w;
    }
}

static volatile uint64_t g_sink;  // keeps the CPU's reads and the eviction writes from being optimized away

static void cpu_read_all(const uint32_t* p, uint32_t words) {
    uint64_t s = 0;
    for (size_t i = 0; i < (size_t)words * 4; ++i) s += p[i];
    g_sink = g_sink + s;
}

// Writes an unrelated 64 MB buffer (8x the M1's system-level cache, 5x its performance-cluster L2).
static void cpu_evict() {
    const size_t n = (size_t)64 << 20;
    uint8_t* other = (uint8_t*)aligned_alloc(16384, n);
    if (!other) return;
    memset(other, 0x5a, n);
    uint64_t s = 0;
    for (size_t i = 0; i < n; i += 4096) s += other[i];
    g_sink = g_sink + s;
    free(other);
}

// DC CIVAC is allowed at EL0 on macOS; reading CTR_EL0 is not (SIGILL), so the stride is fixed. The M1's
// line is 128 B (hw.cachelinesize); a 64 B stride reaches every line even of a 64 B level.
static void cpu_clean_invalidate(const void* p, size_t bytes) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < bytes; i += 64) asm volatile("dc civac, %0" ::"r"(b + i) : "memory");
    asm volatile("dsb ish" ::: "memory");
}

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static uint32_t expected_xor(uint32_t words) {
    uint32_t x = 0;
    for (uint32_t w = 0; w < words; ++w) x ^= (w * 2654435761u) ^ (w ^ 0x9e3779b9u) ^ (w + 1u) ^ ~w;
    return x;
}

[[noreturn]] static void die(const char* msg, const char* arg = "", int code = 2) {
    fprintf(stderr, "shared_read: %s%s\n", msg, arg);
    exit(code);
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static int pick(const std::string& s, const char* const* names, int n, const char* what) {
    for (int i = 0; i < n; ++i)
        if (s == names[i]) return i;
    die(what, s.c_str());
}

static const char* kAllocs[] = {"private", "shared", "heap", "nocopy"};
enum Touch { kNone, kOnce, kFrame, kEvict, kFlush, kGpuOver, kRead, kPageTouch, kFrameE, kTouchCount };
static const char* kTouches[] = {"none", "once", "frame", "evict", "flush", "gpu-over", "read", "page-touch", "frame-e"};
static_assert(sizeof(kTouches) / sizeof(kTouches[0]) == kTouchCount, "one name per touch mode");
static const char* kPatterns[] = {"seq", "line", "page"};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string alloc_s = "shared", touch_s = "none", pattern_s = "seq";
        int size_mb = 4, passes = 16, frames = 30, warmup = 5;
        bool header = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto v = [&]() -> const char* { if (i + 1 >= argc) die("missing value for ", a.c_str()); return argv[++i]; };
            if (a == "--alloc") alloc_s = v();
            else if (a == "--touch") touch_s = v();
            else if (a == "--pattern") pattern_s = v();
            else if (a == "--size-mb") size_mb = atoi(v());
            else if (a == "--passes") passes = atoi(v());
            else if (a == "--frames") frames = atoi(v());
            else if (a == "--warmup") warmup = atoi(v());
            else if (a == "--header") header = true;
            else die("unknown option ", a.c_str());
        }
        int alloc = pick(alloc_s, kAllocs, 4, "unknown --alloc ");
        int touch = pick(touch_s, kTouches, kTouchCount, "unknown --touch ");
        uint32_t pattern = (uint32_t)pick(pattern_s, kPatterns, 3, "unknown --pattern ");
        if (size_mb < 1 || size_mb > 1024) die("--size-mb must be in 1..1024");
        if (passes < 1 || passes > 256) die("--passes must be in 1..256");
        if (frames < 1 || warmup < 0) die("--frames must be >= 1, --warmup >= 0");
        if (alloc == 0 && touch != kNone) die("--alloc private takes --touch none only (the CPU cannot reach it)");
        const bool gpu_fills = touch == kNone || touch == kRead || touch == kPageTouch;

        const size_t bytes = (size_t)size_mb << 20;
        const uint32_t words = (uint32_t)(bytes / 16);
        const uint32_t pages = words / kWordsPerPage;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kShaders) options:nil error:&err];
        if (!lib) die("shader compile failed: ", err.localizedDescription.UTF8String);
        id<MTLComputePipelineState> fill = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fill"] error:&err];
        id<MTLComputePipelineState> reads = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read_words"] error:&err];
        if (!fill || !reads) die("pipeline creation failed");

        id<MTLBuffer> buf = nil;
        id<MTLHeap> heap = nil;
        void* host = nullptr;
        switch (alloc) {
            case 0: buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; break;
            case 1: buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; break;
            case 2: {
                MTLSizeAndAlign sa = [dev heapBufferSizeAndAlignWithLength:bytes options:MTLResourceStorageModeShared];
                MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
                hd.storageMode = MTLStorageModeShared;
                hd.hazardTrackingMode = MTLHazardTrackingModeTracked;  // as the plain buffers
                hd.size = sa.size;
                heap = [dev newHeapWithDescriptor:hd];
                if (!heap) die("newHeapWithDescriptor failed");
                buf = [heap newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                break;
            }
            case 3:
                host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);  // bytes: whole 16 KiB pages
                if (host == MAP_FAILED) die("mmap failed");
                buf = [dev newBufferWithBytesNoCopy:host length:bytes options:MTLResourceStorageModeShared deallocator:nil];
                break;
        }
        if (!buf) die("buffer allocation failed");

        const NSUInteger tg = std::min<NSUInteger>(256, reads.maxTotalThreadsPerThreadgroup);
        const NSUInteger tg_fill = std::min<NSUInteger>(256, fill.maxTotalThreadsPerThreadgroup);
        auto gpu_fill = [&]() {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Params p{words, pages, 0, 0};
            [enc setComputePipelineState:fill];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fill, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) die("fill failed");
        };
        uint32_t* host_words = alloc == 0 ? nullptr : (uint32_t*)buf.contents;
        if (gpu_fills) gpu_fill();
        else if (touch == kFrameE) cpu_fill_background(host_words, words);
        else cpu_fill(host_words, words);

        double setup_ms = 0;
        {
            auto t = Clock::now();
            if (touch == kEvict) cpu_evict();
            else if (touch == kFlush) cpu_clean_invalidate(host_words, bytes);
            else if (touch == kGpuOver) gpu_fill();
            setup_ms = ms_since(t);
        }

        const uint32_t want = expected_xor(words);
        id<MTLBuffer> out = [dev newBufferWithLength:sizeof(uint32_t) * (passes + 1) options:MTLResourceStorageModeShared];

        // One command buffer of n read passes; returns its GPU time in ms and checks every counter.
        std::vector<double> prep;
        auto run = [&](int n) -> double {
            auto t = Clock::now();
            if (touch == kFrame) cpu_fill(host_words, words);
            else if (touch == kFrameE) cpu_fill_background(host_words, words);
            else if (touch == kRead) cpu_read_all(host_words, words);
            else if (touch == kPageTouch) cpu_touch_pages(host_words, words);
            prep.push_back(ms_since(t));
            memset(out.contents, 0, out.length);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:reads];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                for (int k = 0; k < n; ++k) {
                    Params p{words, pages, pattern, (uint32_t)k};
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) die("read command buffer failed");
                const uint32_t* got = (const uint32_t*)out.contents;
                for (int k = 0; k < n; ++k)
                    if (got[k] != want) {
                        char msg[96];
                        snprintf(msg, sizeof msg, "pass %d read xor %08x, expected %08x", k, got[k], want);
                        die(msg, "", 3);
                    }
                return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        };

        std::vector<double> first, multi, per_pass;
        for (int f = 0; f < warmup + frames; ++f) {
            if (f == warmup) prep.clear();
            double t1 = run(1);
            double tn = run(1 + passes);
            if (f >= warmup) {
                first.push_back(t1);
                multi.push_back(tn);
                per_pass.push_back((tn - t1) / passes);
            }
        }
        // copy_ms: GPU time of one blit of a freshly CPU-written shared buffer of this size into a private
        // one (what copying to private costs; prices --touch flush against a copy). Separate buffers, measured
        // after the timed frames: its CPU writes would otherwise share the CPU's caches with the measured buffer.
        double copy_ms = 0;
        @autoreleasepool {
            id<MTLBuffer> src = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> dst = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!src || !dst) die("copy buffers allocation failed");
            cpu_fill((uint32_t*)src.contents, words);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) die("copy failed");
            copy_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double pass_ms = median(per_pass);
        if (header) printf("alloc,touch,pattern,size_mb,passes,frames,first_ms_med,multi_ms_med,pass_ms_med,pass_gbps,setup_ms,prep_ms_med,copy_ms,xor\n");
        printf("%s,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.1f,%.3f,%.4f,%.4f,%08x\n", kAllocs[alloc], kTouches[touch], kPatterns[pattern], size_mb,
               passes, frames, median(first), median(multi), pass_ms, pass_ms > 0 ? (double)bytes / 1e9 / (pass_ms / 1e3) : 0.0,
               setup_ms, median(prep), copy_ms, want);
        if (host) {
            buf = nil;
            munmap(host, bytes);
        }
    }
    return 0;
}
