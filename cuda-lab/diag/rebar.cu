// Step 3d diagnosis: CPU access to CPU-visible VRAM (the Resizable BAR window) against
// host memory, plus the copy the dual variant needs instead. The VRAM comes from Vulkan
// (a DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type, mapped write-combined);
// CUDA only provides pinned host memory, VRAM and the copies. One CSV row per measurement.
//
//   write    sequential 16-byte stores over the buffer, split over T threads
//   read     sequential 16-byte loads (XOR-reduced)
//   read_nt  the same with MOVNTDQA streaming loads (the instruction meant for reading
//            write-combined memory)
//   count    hmab_cpu_count over the buffer: the HMAB readback reduction (4 of 32 bytes)
//   mutate   hmab_cpu_mutate of one round (src/cpu_phase.cpp, built by cl here), per
//            workload, on T threads
//   upload   after the mutate on pinned memory: the ranges variant C spans would copy
//            (merged spans, cudaMemcpyAsync each, then sync), timed on the CPU
//   copy     one cudaMemcpyAsync of the whole buffer, pinned -> VRAM, for reference
//
// Reads from CPU-visible VRAM are slow (uncached, one PCIe round trip each), so the read
// tests use a 1 MB buffer for mem=rebar and report GB/s, not a 64 MB time.
// HMAB_VK_VALIDATION=1 enables the Khronos validation layer if the Vulkan SDK is installed.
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
#include <immintrin.h>
#define VK_USE_PLATFORM_WIN32_KHR
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "hmab_pool.h"
#include "hmab_spec.h"
#include "cpu_phase.h"

#define CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s (%d)\n", #call, cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
[[noreturn]] static void die(const char* msg) { fprintf(stderr, "rebar: %s\n", msg); exit(2); }

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static const size_t kMB = 1u << 20;

// ---- CPU-visible VRAM from Vulkan (no export: plain allocation, mapped) ----------------
struct Bar {
    HMODULE lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    uint32_t type = 0;
    double heap_mib = 0;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;

    Bar(size_t bytes, const unsigned char uuid[16]) {
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) die("vulkan-1.dll not found");
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr")));
        auto CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        auto EnumerateLayers = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(gipa(nullptr, "vkEnumerateInstanceLayerProperties"));
        const char* layer = "VK_LAYER_KHRONOS_validation";
        bool validation = false;
        if (const char* env = getenv("HMAB_VK_VALIDATION"); env && strcmp(env, "0")) {
            uint32_t n = 0; EnumerateLayers(&n, nullptr);
            std::vector<VkLayerProperties> ls(n); EnumerateLayers(&n, ls.data());
            for (auto& l : ls) validation |= !strcmp(l.layerName, layer);
            fprintf(stderr, validation ? "rebar: validation layer on\n" : "rebar: HMAB_VK_VALIDATION set, but no validation layer (Vulkan SDK)\n");
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "hmab-diag-rebar";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = validation ? 1 : 0;
        ici.ppEnabledLayerNames = &layer;
        if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) die("vkCreateInstance failed");
        DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));
        auto EnumeratePD = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(inst, "vkEnumeratePhysicalDevices"));
        auto Props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2"));
        auto MemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
        auto CreateDevice = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));
        auto GetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
        uint32_t n = 0; EnumeratePD(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> pds(n); EnumeratePD(inst, &n, pds.data());
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        for (auto c : pds) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            Props2(c, &p2);
            if (!memcmp(id.deviceUUID, uuid, VK_UUID_SIZE)) pd = c;
        }
        if (!pd) die("no Vulkan device with the CUDA device's UUID");
        VkPhysicalDeviceMemoryProperties mp; MemProps(pd, &mp);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        type = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mp.memoryTypes[i].propertyFlags & want) == want &&
                (type == UINT32_MAX || mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size > mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size))
                type = i;
        if (type == UINT32_MAX) die("no DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type");
        heap_mib = (double)mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size / kMB;
        float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueCount = 1; q.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q;
        if (CreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) die("vkCreateDevice failed");
        DestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(GetDeviceProcAddr(dev, "vkDestroyDevice"));
        FreeMemory = reinterpret_cast<PFN_vkFreeMemory>(GetDeviceProcAddr(dev, "vkFreeMemory"));
        auto Allocate = reinterpret_cast<PFN_vkAllocateMemory>(GetDeviceProcAddr(dev, "vkAllocateMemory"));
        auto Map = reinterpret_cast<PFN_vkMapMemory>(GetDeviceProcAddr(dev, "vkMapMemory"));
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = bytes; ai.memoryTypeIndex = type;
        if (Allocate(dev, &ai, nullptr, &mem) != VK_SUCCESS) die("vkAllocateMemory from the CPU-visible VRAM type failed");
        if (Map(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS) die("vkMapMemory failed");
    }
    ~Bar() {
        FreeMemory(dev, mem, nullptr);  // also unmaps
        DestroyDevice(dev, nullptr);
        DestroyInstance(inst, nullptr);
        FreeLibrary(lib);
    }
};

// ---- raw CPU access patterns --------------------------------------------------------
static void write16(char* p, size_t n) {
    __m128i v = _mm_set1_epi32(0x3f800000);
    for (size_t i = 0; i < n; i += 16) _mm_store_si128((__m128i*)(p + i), v);
    _mm_sfence();
}
static unsigned read16(const char* p, size_t n) {
    __m128i a = _mm_setzero_si128();
    for (size_t i = 0; i < n; i += 16) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*)(p + i)));
    return (unsigned)_mm_cvtsi128_si32(a);
}
static unsigned read16_nt(const char* p, size_t n) {
    __m128i a = _mm_setzero_si128();
    for (size_t i = 0; i < n; i += 16) a = _mm_xor_si128(a, _mm_stream_load_si128((__m128i*)(p + i)));
    return (unsigned)_mm_cvtsi128_si32(a);
}
static volatile unsigned g_sink;

struct Row { const char* test; std::string mem, workload; unsigned threads; double mb, ms; };
static void emit(const Row& r) {
    double gbps = r.ms > 0 && r.mb > 0 ? r.mb * kMB / (r.ms * 1e6) : 0;
    printf("%s,%s,%s,%u,%.3f,%.4f,%.3f\n", r.test, r.mem.c_str(), r.workload.c_str(), r.threads, r.mb, r.ms, gbps);
    fflush(stdout);
}

// Time fn() `reps` times after one warmup call; median in ms.
template <typename F> static double timed(int reps, F fn) {
    fn();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) { auto t0 = Clock::now(); fn(); t.push_back(ms_since(t0)); }
    return median(t);
}

struct Workload { const char* name; size_t span; double dirty; };
static const Workload kWorkloads[] = {
    {"span64k d0.05", 65536, 0.05},  // crossover rows: 32 MB, 64 KiB spans
    {"span64k d0.5", 65536, 0.5},
    {"span256 d0.2", 256, 0.2},      // ab / rounds-like scattered spans
};

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "--header")) printf("test,mem,workload,threads,mb,ms_med,gbps\n");
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    const size_t big = 64 * kMB;
    Bar bar(big, (const unsigned char*)prop.uuid.bytes);
    fprintf(stderr, "rebar: %s, Vulkan memory type %u, CPU-visible VRAM heap %.0f MiB\n", prop.name, bar.type, bar.heap_mib);
    char* pinned = nullptr;
    CUDA(cudaHostAlloc((void**)&pinned, big, cudaHostAllocDefault));
    char* pageable = (char*)VirtualAlloc(nullptr, big, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    char* vram = nullptr;
    CUDA(cudaMalloc((void**)&vram, big));
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct Mem { const char* name; char* p; } mems[] = {{"rebar", (char*)bar.ptr}, {"pinned", pinned}, {"pageable", pageable}};
    for (auto& m : mems) memset(m.p, 0, big);
    const unsigned thread_counts[] = {1, 2, 4, 8};

    // write / read / read_nt: bandwidth over 64 MB (1 MB for reads of rebar)
    for (unsigned t : thread_counts) {
        HmabPool pool(t);
        for (auto& m : mems) {
            auto split = [&](size_t n, auto fn) {
                pool.run([&](unsigned k) { size_t len = n / t; fn(m.p + len * k, len); });
            };
            emit({"write", m.name, "", t, 64, timed(5, [&] { split(big, write16); })});
            size_t rn = !strcmp(m.name, "rebar") ? kMB : big;
            int reps = !strcmp(m.name, "rebar") ? 3 : 5;
            emit({"read", m.name, "", t, (double)rn / kMB, timed(reps, [&] { split(rn, [](char* p, size_t n) { g_sink = read16(p, n); }); })});
            emit({"read_nt", m.name, "", t, (double)rn / kMB, timed(reps, [&] { split(rn, [](char* p, size_t n) { g_sink = read16_nt(p, n); }); })});
        }
    }
    // count: the readback reduction, single-threaded as in hmab (1 MB of rebar, 64 MB else)
    for (auto& m : mems) {
        size_t n = !strcmp(m.name, "rebar") ? kMB : big;
        emit({"count", m.name, "", 1, (double)n / kMB, timed(3, [&] { g_sink = hmab_cpu_count((const Particle*)m.p, (uint32_t)(n / sizeof(Particle))); })});
    }
    // copy: whole-buffer pinned -> VRAM
    emit({"copy", "pinned", "", 1, 64, timed(5, [&] {
        CUDA(cudaMemcpyAsync(vram, pinned, big, cudaMemcpyHostToDevice, stream)); CUDA(cudaStreamSynchronize(stream)); })});

    // mutate on rebar vs pinned (32 MB state), and the upload C spans needs after it
    const size_t state = 32 * kMB;
    for (const auto& w : kWorkloads) {
        CpuShape cs{};
        cs.span_particles = (uint32_t)(w.span / sizeof(Particle));
        cs.slots = (uint32_t)(state / w.span);
        cs.spans = (uint32_t)llround(w.dirty * cs.slots);
        cs.align_slots = hmab_align_slots(w.span, 16384);
        std::vector<uint32_t> slots(cs.spans);
        double written_mb = (double)cs.spans * w.span / kMB;
        for (unsigned t : thread_counts) {
            for (auto& m : mems) {
                if (!strcmp(m.name, "pageable")) continue;
                uint32_t round = 0;
                emit({"mutate", m.name, w.name, t, written_mb, timed(9, [&] {
                    hmab_cpu_mutate((Particle*)m.p, cs, 0, round++, slots.data(), t); })});
            }
        }
        // upload of the merged spans of one round (variant C spans), pinned -> VRAM
        hmab_cpu_mutate((Particle*)pinned, cs, 0, 0, slots.data(), 1);
        std::vector<uint32_t> s(slots);
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 0; i < s.size();) {
            size_t j = i + 1;
            while (j < s.size() && s[j] == s[j - 1] + 1) ++j;
            ranges.push_back({(size_t)s[i] * w.span, (j - i) * w.span});
            i = j;
        }
        double up_mb = 0;
        for (auto& r : ranges) up_mb += (double)r.second / kMB;
        emit({"upload", "pinned", w.name, 1, up_mb, timed(9, [&] {
            for (auto& r : ranges) CUDA(cudaMemcpyAsync(vram + r.first, pinned + r.first, r.second, cudaMemcpyHostToDevice, stream));
            CUDA(cudaStreamSynchronize(stream)); })});
        fprintf(stderr, "rebar: %s: %zu upload ranges\n", w.name, ranges.size());
    }
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(vram));
    CUDA(cudaFreeHost(pinned));
    VirtualFree(pageable, 0, MEM_RELEASE);
    return 0;
}
