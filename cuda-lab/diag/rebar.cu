// Step 3d diagnosis: CPU access to CPU-visible VRAM (the Resizable BAR window) against
// host memory, plus the copies the dual variant needs instead. The VRAM comes from Vulkan
// (a DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type, mapped write-combined);
// CUDA only provides pinned host memory, VRAM and the copies. CSV on stdout.
//
// rebar info       key=value lines: device, driver, Vulkan versions, memory types and heaps,
//                  and whether the CPU-visible VRAM type is allowed for an exportable buffer
//                  (on driver 610.88 it was not, so CUDA could not import it; 621.47 allows it)
// rebar import     CSV test,call,result,detail: the Vulkan -> CUDA chain variant F needs, one
//                  row per call, for the CPU-visible VRAM type and a DEVICE_LOCAL control:
//                  export, Win32 handle, cudaImportExternalMemory, mapped buffer, bytes checked
//                  both ways over 64 MiB, kernel and CPU read rates (see import_type below)
// rebar bw         one row per test:
//   write    sequential 16-byte stores over the buffer, split over T threads
//   read     sequential 16-byte loads (XOR-reduced)
//   read_nt  the same with MOVNTDQA streaming loads (the instruction meant for reading
//            write-combined memory)
//   count    hmab_cpu_count over the buffer: the HMAB readback reduction (4 of 32 bytes)
//   mutate   hmab_cpu_mutate of one round (src/cpu_phase.cpp, built as in hmab.exe for
//            rebar.exe, as in hmab-msvc.exe for rebar-msvc.exe), per workload, on T threads
//   upload   after the mutate on pinned memory: the ranges variant C spans would copy
//            (merged spans, cudaMemcpyAsync each, then sync), timed on the CPU
//   copy     one cudaMemcpyAsync of the whole buffer, pinned -> VRAM, for reference
// rebar blockfill  the blockfill grid (32 MB, spans 256 B / 4 KiB, fills 0.01-0.9, 64 KiB
//                  blocks), one round of CPU writes per row and path:
//   rebar-direct   hmab_cpu_mutate writes straight into CPU-visible VRAM (compiler's stores)
//   rebar-memcpy   each span generated in an L1-resident buffer, then memcpy into VRAM
//   rebar-nt       the same, copied with 16-byte non-temporal stores (MOVNTDQ)
//   cuda-spans     hmab_cpu_mutate into pinned RAM, then one cudaMemcpyAsync per merged written
//                  range (as variant C spans), stream sync
//   cuda-blocks    the same, one cudaMemcpyAsync per run of dirty 64 KiB blocks (C pages)
//   cuda-gather-spans   hmab_cpu_mutate into pinned RAM, then the merged ranges, split into
//                       items of at most 4 KiB, are uploaded as one list (one cudaMemcpyAsync)
//                       and one gather kernel launch copies them: one warp per item reads the
//                       pinned RAM over PCIe (16-byte loads) and writes VRAM; stream sync
//   cuda-gather-blocks  the same with the runs of dirty 64 KiB blocks
//   vk-spans-cmds    hmab_cpu_mutate into a Vulkan host buffer, then one vkCmdCopyBuffer per
//                     merged range (one region each), one submit, fence wait
//   vk-spans-regions  the same ranges as the regions of a single vkCmdCopyBuffer
//   vk-blocks-regions the runs of dirty 64 KiB blocks as regions of a single vkCmdCopyBuffer
// issue_ms: enqueueing the copies (cudaMemcpyAsync calls / recording + vkQueueSubmit);
// copy_ms: from the first enqueue to the end of the sync, so it includes issue_ms.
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
static const VkMemoryPropertyFlags kBarFlags =
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

// ---- Vulkan: the CUDA device's twin, its memory types, one CPU-visible VRAM allocation --
struct Vk {
    HMODULE lib = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mp{};
    VkDevice dev = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    uint32_t loader_version = 0;
    bool validation_layer = false, external_win32 = false;
    uint32_t bar_type = UINT32_MAX;
    double bar_heap_mib = 0;

    template <typename F> F ip(const char* name) { return reinterpret_cast<F>(gipa(inst, name)); }
    template <typename F> F dp(const char* name) { return reinterpret_cast<F>(gdpa(dev, name)); }

    explicit Vk(const unsigned char uuid[16]) {
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) die("vulkan-1.dll not found");
        gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr")));
        auto version = ip<PFN_vkEnumerateInstanceVersion>("vkEnumerateInstanceVersion");
        if (version) version(&loader_version);
        auto layers = ip<PFN_vkEnumerateInstanceLayerProperties>("vkEnumerateInstanceLayerProperties");
        const char* layer = "VK_LAYER_KHRONOS_validation";
        uint32_t n = 0; layers(&n, nullptr);
        std::vector<VkLayerProperties> ls(n); layers(&n, ls.data());
        for (auto& l : ls) validation_layer |= !strcmp(l.layerName, layer);
        bool validation = false;
        if (const char* env = getenv("HMAB_VK_VALIDATION"); env && strcmp(env, "0")) {
            validation = validation_layer;
            fprintf(stderr, validation ? "rebar: validation layer on\n" : "rebar: HMAB_VK_VALIDATION set, but no validation layer (Vulkan SDK)\n");
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "hmab-diag-rebar";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = validation ? 1 : 0;
        ici.ppEnabledLayerNames = &layer;
        if (ip<PFN_vkCreateInstance>("vkCreateInstance")(&ici, nullptr, &inst) != VK_SUCCESS) die("vkCreateInstance failed");
        auto enumerate = ip<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        auto props2 = ip<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        n = 0; enumerate(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> pds(n); enumerate(inst, &n, pds.data());
        for (auto c : pds) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            props2(c, &p2);
            if (!memcmp(id.deviceUUID, uuid, VK_UUID_SIZE)) { pd = c; props = p2.properties; }
        }
        if (!pd) die("no Vulkan device with the CUDA device's UUID");
        ip<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties")(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mp.memoryTypes[i].propertyFlags & kBarFlags) == kBarFlags &&
                (bar_type == UINT32_MAX || heap_of(i) > heap_of(bar_type)))
                bar_type = i;
        if (bar_type == UINT32_MAX) die("no DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type");
        bar_heap_mib = (double)heap_of(bar_type) / kMB;
        auto exts = ip<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
        n = 0; exts(pd, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> es(n); exts(pd, nullptr, &n, es.data());
        for (auto& e : es) external_win32 |= !strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        const char* ext = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;  // only for the info query
        float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueCount = 1; q.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q;
        dci.enabledExtensionCount = external_win32 ? 1 : 0; dci.ppEnabledExtensionNames = &ext;
        if (ip<PFN_vkCreateDevice>("vkCreateDevice")(pd, &dci, nullptr, &dev) != VK_SUCCESS) die("vkCreateDevice failed");
        gdpa = ip<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
    }
    ~Vk() {
        dp<PFN_vkDestroyDevice>("vkDestroyDevice")(dev, nullptr);
        ip<PFN_vkDestroyInstance>("vkDestroyInstance")(inst, nullptr);
        FreeLibrary(lib);
    }
    VkDeviceSize heap_of(uint32_t type) const { return mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size; }

    // memoryTypeBits of a 4 MiB storage buffer, optionally created as exportable.
    uint32_t buffer_bits(VkExternalMemoryHandleTypeFlagBits handle) {
        VkExternalMemoryBufferCreateInfo e{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        e.handleTypes = handle;
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, handle ? &e : nullptr};
        b.size = 4 * kMB;
        b.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buf;
        if (dp<PFN_vkCreateBuffer>("vkCreateBuffer")(dev, &b, nullptr, &buf) != VK_SUCCESS) return 0;
        VkMemoryRequirements r{};
        dp<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(dev, buf, &r);
        dp<PFN_vkDestroyBuffer>("vkDestroyBuffer")(dev, buf, nullptr);
        return r.memoryTypeBits;
    }
    uint32_t export_features(VkExternalMemoryHandleTypeFlagBits handle) {
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.handleType = handle;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        ip<PFN_vkGetPhysicalDeviceExternalBufferProperties>("vkGetPhysicalDeviceExternalBufferProperties")(pd, &bi, &bp);
        return bp.externalMemoryProperties.externalMemoryFeatures;
    }
};

// One mapped allocation from the CPU-visible VRAM type (plain, not exportable).
struct Bar {
    Vk& vk;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    char* ptr = nullptr;
    Bar(Vk& v, size_t bytes) : vk(v) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = bytes; ai.memoryTypeIndex = vk.bar_type;
        if (vk.dp<PFN_vkAllocateMemory>("vkAllocateMemory")(vk.dev, &ai, nullptr, &mem) != VK_SUCCESS)
            die("vkAllocateMemory from the CPU-visible VRAM type failed");
        void* p = nullptr;
        if (vk.dp<PFN_vkMapMemory>("vkMapMemory")(vk.dev, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) die("vkMapMemory failed");
        ptr = (char*)p;
    }
    ~Bar() { vk.dp<PFN_vkFreeMemory>("vkFreeMemory")(vk.dev, mem, nullptr); }  // also unmaps
};

// Vulkan copies RAM -> VRAM (paths vk-*): a host-visible buffer the CPU writes (the cached
// host type if there is one, like pinned RAM), a device-local buffer, one command buffer.
struct VkCopy {
    Vk& vk;
    VkBuffer src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
    VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    char* host = nullptr;
    size_t size = 0;
    PFN_vkBeginCommandBuffer Begin;
    PFN_vkEndCommandBuffer End;
    PFN_vkCmdCopyBuffer CmdCopy;
    PFN_vkQueueSubmit Submit;
    PFN_vkWaitForFences Wait;
    PFN_vkResetFences ResetFences;
    PFN_vkResetCommandBuffer ResetCb;

    VkBuffer buffer(size_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid,
                    VkMemoryPropertyFlags prefer, VkDeviceMemory& mem) {
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        b.size = bytes; b.usage = usage;
        VkBuffer buf;
        if (vk.dp<PFN_vkCreateBuffer>("vkCreateBuffer")(vk.dev, &b, nullptr, &buf) != VK_SUCCESS) die("vkCreateBuffer failed");
        VkMemoryRequirements r{};
        vk.dp<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(vk.dev, buf, &r);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < vk.mp.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags f = vk.mp.memoryTypes[i].propertyFlags;
            if (!(r.memoryTypeBits >> i & 1) || (f & want) != want || (f & avoid)) continue;
            if (type == UINT32_MAX || ((f & prefer) == prefer && (vk.mp.memoryTypes[type].propertyFlags & prefer) != prefer)) type = i;
        }
        if (type == UINT32_MAX) die("no memory type for a copy buffer");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = r.size; ai.memoryTypeIndex = type;
        if (vk.dp<PFN_vkAllocateMemory>("vkAllocateMemory")(vk.dev, &ai, nullptr, &mem) != VK_SUCCESS) die("vkAllocateMemory failed");
        vk.dp<PFN_vkBindBufferMemory>("vkBindBufferMemory")(vk.dev, buf, mem, 0);
        return buf;
    }
    VkCopy(Vk& v, size_t bytes) : vk(v) {
        src = buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, src_mem);
        dst = buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0, dst_mem);
        size = bytes;
        void* p = nullptr;
        if (vk.dp<PFN_vkMapMemory>("vkMapMemory")(vk.dev, src_mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) die("vkMapMemory failed");
        host = (char*)p;
        vk.dp<PFN_vkGetDeviceQueue>("vkGetDeviceQueue")(vk.dev, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        vk.dp<PFN_vkCreateCommandPool>("vkCreateCommandPool")(vk.dev, &pci, nullptr, &pool);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        vk.dp<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(vk.dev, &cai, &cb);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk.dp<PFN_vkCreateFence>("vkCreateFence")(vk.dev, &fci, nullptr, &fence);
        Begin = vk.dp<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        End = vk.dp<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        CmdCopy = vk.dp<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
        Submit = vk.dp<PFN_vkQueueSubmit>("vkQueueSubmit");
        Wait = vk.dp<PFN_vkWaitForFences>("vkWaitForFences");
        ResetFences = vk.dp<PFN_vkResetFences>("vkResetFences");
        ResetCb = vk.dp<PFN_vkResetCommandBuffer>("vkResetCommandBuffer");
    }
    ~VkCopy() {
        vk.dp<PFN_vkDestroyFence>("vkDestroyFence")(vk.dev, fence, nullptr);
        vk.dp<PFN_vkDestroyCommandPool>("vkDestroyCommandPool")(vk.dev, pool, nullptr);
        vk.dp<PFN_vkDestroyBuffer>("vkDestroyBuffer")(vk.dev, src, nullptr);
        vk.dp<PFN_vkDestroyBuffer>("vkDestroyBuffer")(vk.dev, dst, nullptr);
        vk.dp<PFN_vkFreeMemory>("vkFreeMemory")(vk.dev, src_mem, nullptr);
        vk.dp<PFN_vkFreeMemory>("vkFreeMemory")(vk.dev, dst_mem, nullptr);
    }
    // Check: copy the whole device buffer back to a fresh host buffer and compare the ranges
    // with the source, so the timed copies are known to have landed in VRAM.
    void verify(const std::vector<std::pair<size_t, size_t>>& ranges) {
        VkDeviceMemory rb_mem;
        VkBuffer rb = buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, rb_mem);
        void* p = nullptr;
        vk.dp<PFN_vkMapMemory>("vkMapMemory")(vk.dev, rb_mem, 0, VK_WHOLE_SIZE, 0, &p);
        ResetCb(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        Begin(cb, &bi);
        VkBufferCopy all{0, 0, size};
        CmdCopy(cb, dst, rb, 1, &all);
        End(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        Submit(queue, 1, &si, fence);
        Wait(vk.dev, 1, &fence, VK_TRUE, UINT64_MAX);
        ResetFences(vk.dev, 1, &fence);
        for (auto& r : ranges)
            if (memcmp((char*)p + r.first, host + r.first, r.second)) die("Vulkan copy: VRAM differs from the source");
        vk.dp<PFN_vkDestroyBuffer>("vkDestroyBuffer")(vk.dev, rb, nullptr);
        vk.dp<PFN_vkFreeMemory>("vkFreeMemory")(vk.dev, rb_mem, nullptr);
    }
    // Copies the ranges in one submission: one vkCmdCopyBuffer per range (regions = false)
    // or one vkCmdCopyBuffer with every range as a region. issue_ms: recording + submit.
    void copy(const std::vector<std::pair<size_t, size_t>>& ranges, bool regions, double& issue_ms, double& total_ms) {
        static std::vector<VkBufferCopy> rs;
        auto t0 = Clock::now();
        ResetCb(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        Begin(cb, &bi);
        if (regions) {
            rs.clear();
            for (auto& r : ranges) rs.push_back({r.first, r.first, r.second});
            if (!rs.empty()) CmdCopy(cb, src, dst, (uint32_t)rs.size(), rs.data());
        } else {
            for (auto& r : ranges) { VkBufferCopy c{r.first, r.first, r.second}; CmdCopy(cb, src, dst, 1, &c); }
        }
        End(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        if (Submit(queue, 1, &si, fence) != VK_SUCCESS) die("vkQueueSubmit failed");
        issue_ms = ms_since(t0);
        if (Wait(vk.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) die("vkWaitForFences failed");
        ResetFences(vk.dev, 1, &fence);
        total_ms = ms_since(t0);
    }
};

static void info(Vk& vk, const cudaDeviceProp& prop) {
    auto ver = [](uint32_t v) { return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." + std::to_string(VK_API_VERSION_PATCH(v)); };
    uint32_t d = vk.props.driverVersion;  // NVIDIA packs major.minor in 10.8 bits
    printf("device=%s\n", prop.name);
    printf("cpu_phase_build=%s\n", hmab_cpu_build());  // compiler of the CPU phase linked into this binary
    printf("vulkan_driver_version=%u.%02u\n", d >> 22, (d >> 14) & 0xff);
    printf("vulkan_device_api=%s\n", ver(vk.props.apiVersion).c_str());
    printf("vulkan_loader=%s\n", ver(vk.loader_version).c_str());
    printf("vulkan_validation_layer=%s\n", vk.validation_layer ? "installed (Vulkan SDK)" : "not installed");
    for (uint32_t i = 0; i < vk.mp.memoryTypeCount; ++i)
        printf("memory_type_%u=flags 0x%x heap %u (%.0f MiB)\n", i, vk.mp.memoryTypes[i].propertyFlags,
               vk.mp.memoryTypes[i].heapIndex, (double)vk.heap_of(i) / kMB);
    printf("cpu_visible_vram_type=%u\n", vk.bar_type);
    printf("cpu_visible_vram_heap_mib=%.0f\n", vk.bar_heap_mib);
    printf("buffer_memory_type_bits_plain=0x%x\n", vk.buffer_bits((VkExternalMemoryHandleTypeFlagBits)0));
    if (!vk.external_win32) { printf("buffer_export=VK_KHR_external_memory_win32 not supported\n"); return; }
    struct { const char* name; VkExternalMemoryHandleTypeFlagBits h; } handles[] = {
        {"opaque_win32", VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT},
        {"opaque_win32_kmt", VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT},
        {"d3d12_resource", VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT}};
    for (auto& h : handles) {
        uint32_t bits = vk.buffer_bits(h.h);
        printf("buffer_memory_type_bits_%s=0x%x (external features 0x%x; CPU-visible VRAM type %s)\n", h.name, bits,
               vk.export_features(h.h), (bits >> vk.bar_type) & 1 ? "allowed" : "excluded");
    }
}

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

// Merged runs of the written spans (variant C spans).
static void span_ranges(std::vector<uint32_t> s, size_t span, std::vector<std::pair<size_t, size_t>>& out) {
    out.clear();
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    for (size_t i = 0; i < s.size();) {
        size_t j = i + 1;
        while (j < s.size() && s[j] == s[j - 1] + 1) ++j;
        out.push_back({(size_t)s[i] * span, (j - i) * span});
        i = j;
    }
}

static void bw(Vk& vk) {
    const size_t big = 64 * kMB;
    Bar bar(vk, big);
    char* pinned = nullptr;
    CUDA(cudaHostAlloc((void**)&pinned, big, cudaHostAllocDefault));
    char* pageable = (char*)VirtualAlloc(nullptr, big, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    char* vram = nullptr;
    CUDA(cudaMalloc((void**)&vram, big));
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct Mem { const char* name; char* p; } mems[] = {{"rebar", bar.ptr}, {"pinned", pinned}, {"pageable", pageable}};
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
        hmab_cpu_mutate((Particle*)pinned, cs, 0, 0, slots.data(), 1);
        std::vector<std::pair<size_t, size_t>> ranges;
        span_ranges(slots, w.span, ranges);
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
}

// ---- blockfill grid ----------------------------------------------------------------
enum class Store { Memcpy, Stream };

// Paths cuda-gather-*: one item = up to kGatherChunk bytes of one range (offsets and lengths
// are multiples of 32 bytes). One warp per item, so an item list of a few large ranges still
// keeps thousands of PCIe reads in flight.
struct GatherItem { uint32_t off, len; };
static const size_t kGatherChunk = 4096;
__global__ void gather_kernel(const GatherItem* __restrict__ items, uint32_t n, const int4* __restrict__ src,
                              int4* __restrict__ dst) {
    uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    GatherItem it = items[w];
    for (uint32_t i = it.off / 16 + lane, e = (it.off + it.len) / 16; i < e; i += 32) dst[i] = src[i];
}

// The spans of (f, r) in slot range [lo, hi), generated like cpu_phase.cpp's mutate_range
// (bit-identical values) into an L1-resident buffer, then copied into dst span by span.
static void mutate_staged(char* dst, const CpuShape& sh, uint32_t f, uint32_t r, uint32_t* slots,
                          uint32_t lo, uint32_t hi, Store store) {
    alignas(64) Particle buf[4096 / sizeof(Particle)];
    uint32_t seed[8];
    for (uint32_t k = 0; k < 8; ++k) seed[k] = hmab_spawn_seed(f, r, k);
    const uint32_t spans = sh.spans, nslots = sh.slots, span_particles = sh.span_particles;
    const size_t span_bytes = (size_t)span_particles * sizeof(Particle);
    for (uint32_t i = 0; i < spans; ++i) {
        uint32_t slot = hmab_slot(f, r, i, nslots);
        if (slot < lo || slot >= hi) continue;
        slots[i] = slot;
        uint32_t p0 = slot * span_particles;
        for (uint32_t j = 0; j < span_particles; ++j)
            for (uint32_t k = 0; k < 4; ++k) {
                buf[j].pos[k] = hmab_spawn_from_seed(p0 + j, seed[k], k);
                buf[j].vel[k] = hmab_spawn_from_seed(p0 + j, seed[k + 4], k + 4);
            }
        char* out = dst + (size_t)p0 * sizeof(Particle);
        if (store == Store::Memcpy) {
            memcpy(out, buf, span_bytes);
        } else {
            const __m128i* src = (const __m128i*)buf;
            for (size_t b = 0; b < span_bytes / 16; ++b) _mm_stream_si128((__m128i*)out + b, src[b]);
        }
    }
    _mm_sfence();
}

static void blockfill(Vk& vk) {
    const size_t state = 32 * kMB, block = 65536;
    const char* dirties[] = {"0.01", "0.02", "0.05", "0.1", "0.2", "0.35", "0.5", "0.75", "0.9"};  // hmab.py BLOCKFILL_DIRTY
    const size_t spans_b[] = {256, 4096};
    const unsigned thread_counts[] = {1, 4};  // 4: best thread count of the tracking preset
    const int reps = 7;
    Bar bar(vk, state);
    VkCopy vc(vk, state);
    char* pinned = nullptr;
    CUDA(cudaHostAlloc((void**)&pinned, state, cudaHostAllocDefault));
    char* vram = nullptr;
    CUDA(cudaMalloc((void**)&vram, state));
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // cuda-gather-*: the kernel reads the pinned state through its device address; the item
    // list is built in pinned memory and uploaded to a device buffer each round.
    char* pinned_dev = nullptr;
    CUDA(cudaHostGetDevicePointer((void**)&pinned_dev, pinned, 0));
    const size_t max_items = 2 * state / 256;  // items are >= 256 bytes; x2 for split remainders
    GatherItem *items_host = nullptr, *items_dev = nullptr;
    CUDA(cudaHostAlloc((void**)&items_host, max_items * sizeof(GatherItem), cudaHostAllocDefault));
    CUDA(cudaMalloc((void**)&items_dev, max_items * sizeof(GatherItem)));
    std::vector<char> vram_back(state);  // VRAM read back for the gather check
    memset(bar.ptr, 0, state); _mm_sfence();
    memset(pinned, 0, state);
    memset(vc.host, 0, state);
    std::vector<std::pair<size_t, size_t>> ranges;
    std::vector<uint8_t> dirty_blocks(state / block);
    auto block_runs = [&](const std::vector<uint32_t>& slots, size_t span) {
        std::fill(dirty_blocks.begin(), dirty_blocks.end(), uint8_t{0});
        for (uint32_t s : slots) dirty_blocks[(size_t)s * span / block] = 1;  // span <= block, aligned
        ranges.clear();
        for (size_t b = 0; b < dirty_blocks.size();) {
            if (!dirty_blocks[b]) { ++b; continue; }
            size_t e = b;
            while (e < dirty_blocks.size() && dirty_blocks[e]) ++e;
            ranges.push_back({b * block, (e - b) * block});
            b = e;
        }
    };
    const char* paths[] = {"rebar-direct", "rebar-memcpy", "rebar-nt", "cuda-spans", "cuda-blocks",
                           "cuda-gather-spans", "cuda-gather-blocks", "vk-spans-cmds", "vk-spans-regions",
                           "vk-blocks-regions"};
    for (size_t span : spans_b) for (const char* dtext : dirties) for (unsigned t : thread_counts) {
        double dirty = atof(dtext);
        CpuShape cs{};
        cs.span_particles = (uint32_t)(span / sizeof(Particle));
        cs.slots = (uint32_t)(state / span);
        cs.spans = (uint32_t)llround(dirty * cs.slots);
        cs.align_slots = hmab_align_slots(span, block);
        std::vector<uint32_t> slots(cs.spans);
        HmabPool pool(t);
        for (const char* path : paths) {
            std::vector<double> cpu, prep, issue, copy, total;
            double copy_mb = 0, copies = 0;
            bool cuda = !strncmp(path, "cuda", 4), vkp = !strncmp(path, "vk", 2);
            bool blocks = strstr(path, "blocks") != nullptr, gather = strstr(path, "gather") != nullptr;
            uint32_t n_items = 0;
            // The cuda-* paths before this one leave the same bytes in VRAM (same rounds):
            // clear it, so the check after the loop sees only what the gather kernel wrote.
            if (gather) CUDA(cudaMemset(vram, 0xA5, state));
            for (int rep = -1; rep < reps; ++rep) {  // rep -1: warmup
                uint32_t round = (uint32_t)(rep + 1);
                auto t0 = Clock::now();
                if (!strcmp(path, "rebar-direct") || cuda || vkp) {
                    char* dst = cuda ? pinned : vkp ? vc.host : bar.ptr;
                    hmab_cpu_mutate((Particle*)dst, cs, 1, round, slots.data(), t);
                } else {
                    Store store = !strcmp(path, "rebar-nt") ? Store::Stream : Store::Memcpy;
                    pool.run([&](unsigned k) {
                        uint32_t lo, hi;
                        hmab_part_range(k, pool.size(), cs.slots, cs.align_slots, &lo, &hi);
                        mutate_staged(bar.ptr, cs, 1, round, slots.data(), lo, hi, store);
                    });
                }
                double c = ms_since(t0), p = 0, is = 0, x = 0;
                if (cuda || vkp) {
                    auto t1 = Clock::now();
                    if (blocks) block_runs(slots, span); else span_ranges(slots, span, ranges);
                    if (gather) {  // building the item list is part of this path's preparation
                        n_items = 0;
                        for (auto& rg : ranges)
                            for (size_t o = 0; o < rg.second; o += kGatherChunk) {
                                if (n_items == max_items) die("gather: item list too long");
                                items_host[n_items++] = {(uint32_t)(rg.first + o), (uint32_t)std::min(kGatherChunk, rg.second - o)};
                            }
                    }
                    p = ms_since(t1);
                    if (gather) {
                        auto t2 = Clock::now();
                        CUDA(cudaMemcpyAsync(items_dev, items_host, n_items * sizeof(GatherItem), cudaMemcpyHostToDevice, stream));
                        const unsigned threads = 256, warps = threads / 32;
                        gather_kernel<<<(n_items + warps - 1) / warps, threads, 0, stream>>>(items_dev, n_items, (const int4*)pinned_dev, (int4*)vram);
                        CUDA(cudaGetLastError());
                        is = ms_since(t2);
                        CUDA(cudaStreamSynchronize(stream));
                        x = ms_since(t2);
                    } else if (cuda) {
                        auto t2 = Clock::now();
                        for (auto& rg : ranges) CUDA(cudaMemcpyAsync(vram + rg.first, pinned + rg.first, rg.second, cudaMemcpyHostToDevice, stream));
                        is = ms_since(t2);
                        CUDA(cudaStreamSynchronize(stream));
                        x = ms_since(t2);
                    } else {
                        vc.copy(ranges, strstr(path, "regions") != nullptr, is, x);
                    }
                    copy_mb = 0;
                    for (auto& rg : ranges) copy_mb += (double)rg.second / kMB;
                    copies = (double)ranges.size();
                }
                if (rep < 0) continue;
                cpu.push_back(c); prep.push_back(p); issue.push_back(is); copy.push_back(x); total.push_back(c + p + x);
            }
            if (vkp && t == 1 && !strcmp(dtext, "0.01")) {
                vc.verify(ranges);  // last round's ranges, copied from the current host bytes
                fprintf(stderr, "rebar: span %zu: %s copies verified in VRAM\n", span, path);
            }
            if (gather) {  // every row: the last round's ranges must hold the current pinned bytes
                CUDA(cudaMemcpy(vram_back.data(), vram, state, cudaMemcpyDeviceToHost));
                for (auto& rg : ranges)
                    if (memcmp(vram_back.data() + rg.first, pinned + rg.first, rg.second)) die("gather: VRAM differs from the source");
                if (t == 1 && !strcmp(dtext, "0.01"))
                    fprintf(stderr, "rebar: span %zu: %s copies verified in VRAM (%u items; checked in every row)\n", span, path, n_items);
            }
            printf("%zu,%s,%u,%s,%.4f,%.3f,%.0f,%.4f,%.4f,%.4f,%.4f,%.4f\n", span, dtext, t, path, (double)cs.spans * span / kMB,
                   copy_mb, copies, median(cpu), median(prep), median(issue), median(copy), median(total));
            fflush(stdout);
        }
        // Check once per span size that the staged paths write the same bytes as the HMAB code.
        if (t == 1 && !strcmp(dtext, "0.01")) {
            for (Store store : {Store::Memcpy, Store::Stream}) {
                hmab_cpu_mutate((Particle*)pinned, cs, 2, 0, slots.data(), 1);
                mutate_staged(bar.ptr, cs, 2, 0, slots.data(), 0, cs.slots, store);
                std::vector<char> back(span);
                for (uint32_t s : slots) {
                    memcpy(back.data(), bar.ptr + (size_t)s * span, span);  // slow uncached reads, 1% of the state
                    if (memcmp(back.data(), pinned + (size_t)s * span, span)) die("staged mutate differs from hmab_cpu_mutate");
                }
            }
            fprintf(stderr, "rebar: span %zu: staged writes match hmab_cpu_mutate\n", span);
        }
    }
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(items_dev));
    CUDA(cudaFreeHost(items_host));
    CUDA(cudaFree(vram));
    CUDA(cudaFreeHost(pinned));
}

// ---- import: the whole Vulkan -> CUDA chain for variant F (step 3d-F path (a)) ---------
// One row per call (test,call,result,detail); a failed call is a result. For each memory
// type tried: an exportable buffer (OPAQUE_WIN32), dedicated allocation with export,
// vkGetMemoryWin32HandleKHR, cudaImportExternalMemory, cudaExternalMemoryGetMappedBuffer, then
// the bytes both ways over the whole 64 MiB (CPU writes through the Vulkan mapping, a kernel
// checks; a kernel writes, the CPU reads it all back), where the memory is (cudaMemGetInfo
// drop, kernel read rate through the imported pointer, CPU read rate of the mapping).
static const size_t kImportBytes = 64 * kMB;
static void irow(const char* test, const char* call, const std::string& result, const std::string& detail = "") {
    printf("%s,\"%s\",%s,\"%s\"\n", test, call, result.c_str(), detail.c_str());
    fflush(stdout);
}
static std::string cu_text(cudaError_t e) { return e == cudaSuccess ? "ok" : std::string(cudaGetErrorName(e)); }
static std::string vk_text(VkResult r) { return r == VK_SUCCESS ? "ok" : "VkResult " + std::to_string((int)r); }
static std::string fmt(const char* f, double v) { char b[64]; snprintf(b, sizeof b, f, v); return b; }
static std::string hex(uint32_t v) { char b[16]; snprintf(b, sizeof b, "0x%x", v); return b; }

__global__ void check_kernel(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* bad) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (p[i] != (seed ^ (uint32_t)i)) atomicAdd(bad, 1ull);
}
__global__ void fill_kernel(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = seed ^ (uint32_t)i;
}
__global__ void read_kernel(const int4* p, size_t n, unsigned long long* sink) {
    int x = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = p[i];
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x7fffffff) atomicAdd(sink, 1ull);  // keeps the loads
}
// Kernel read rate of kImportBytes through d: best of 5, CUDA events.
static std::string gpu_read_rate(const void* d) {
    unsigned long long* sink = nullptr;
    CUDA(cudaMalloc(&sink, sizeof *sink));
    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    float best = 1e9f;
    for (int i = 0; i < 5; ++i) {
        cudaEventRecord(a);
        read_kernel<<<1024, 256>>>((const int4*)d, kImportBytes / 16, sink);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    cudaError_t e = cudaGetLastError();
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaFree(sink);
    return e != cudaSuccess ? cu_text(e) : fmt("%.1f GB/s", kImportBytes / (best / 1e3) / 1e9);
}

static void import_type(Vk& vk, const char* test, uint32_t type, bool dedicated) {
    auto& v = vk;
    const VkExternalMemoryHandleTypeFlagBits ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    irow(test, "memory_type", "ok", std::to_string(type) + ", flags " + hex(v.mp.memoryTypes[type].propertyFlags) +
         ", heap " + std::to_string(v.mp.memoryTypes[type].heapIndex));
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = ht;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ebi};
    bci.size = kImportBytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = v.dp<PFN_vkCreateBuffer>("vkCreateBuffer")(v.dev, &bci, nullptr, &buf);
    irow(test, "vkCreateBuffer(external OPAQUE_WIN32)", vk_text(r), "64 MiB");
    if (r != VK_SUCCESS) return;
    VkMemoryRequirements req{};
    v.dp<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(v.dev, buf, &req);
    bool allowed = (req.memoryTypeBits >> type) & 1;
    irow(test, "memoryTypeBits", allowed ? "ok" : "excluded", hex(req.memoryTypeBits) + " (type " + std::to_string(type) + ")");
    auto destroy_buf = [&] { v.dp<PFN_vkDestroyBuffer>("vkDestroyBuffer")(v.dev, buf, nullptr); };
    if (!allowed) { destroy_buf(); return; }
    size_t free0 = 0, free1 = 0, total = 0;
    CUDA(cudaMemGetInfo(&free0, &total));
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dai.buffer = buf;
    VkExportMemoryAllocateInfo exi{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, dedicated ? &dai : nullptr};
    exi.handleTypes = ht;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exi};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = v.dp<PFN_vkAllocateMemory>("vkAllocateMemory")(v.dev, &mai, nullptr, &mem);
    CUDA(cudaMemGetInfo(&free1, &total));
    irow(test, dedicated ? "vkAllocateMemory(dedicated, export OPAQUE_WIN32)" : "vkAllocateMemory(export OPAQUE_WIN32)", vk_text(r),
         fmt("%.0f MiB", (double)req.size / kMB) + "; CUDA free device memory " +
         fmt("%+.0f MiB", ((double)free1 - (double)free0) / kMB));
    if (r != VK_SUCCESS) { destroy_buf(); return; }
    auto free_mem = [&] { v.dp<PFN_vkFreeMemory>("vkFreeMemory")(v.dev, mem, nullptr); destroy_buf(); };
    r = v.dp<PFN_vkBindBufferMemory>("vkBindBufferMemory")(v.dev, buf, mem, 0);
    irow(test, "vkBindBufferMemory", vk_text(r));
    void* host = nullptr;
    bool host_visible = v.mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (host_visible) {
        r = v.dp<PFN_vkMapMemory>("vkMapMemory")(v.dev, mem, 0, VK_WHOLE_SIZE, 0, &host);
        irow(test, "vkMapMemory", vk_text(r));
        if (r != VK_SUCCESS) host = nullptr;
    }
    VkMemoryGetWin32HandleInfoKHR hi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    hi.memory = mem;
    hi.handleType = ht;
    HANDLE h = nullptr;
    auto get_handle = v.dp<PFN_vkGetMemoryWin32HandleKHR>("vkGetMemoryWin32HandleKHR");
    r = get_handle ? get_handle(v.dev, &hi, &h) : VK_ERROR_EXTENSION_NOT_PRESENT;
    irow(test, "vkGetMemoryWin32HandleKHR", vk_text(r));
    if (r != VK_SUCCESS || !h) { free_mem(); return; }
    cudaExternalMemoryHandleDesc d{};
    d.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    d.handle.win32.handle = h;
    d.size = req.size;
    d.flags = dedicated ? cudaExternalMemoryDedicated : 0;
    cudaExternalMemory_t ext = nullptr;
    cudaError_t e = cudaImportExternalMemory(&ext, &d);
    irow(test, dedicated ? "cudaImportExternalMemory(OpaqueWin32, dedicated)" : "cudaImportExternalMemory(OpaqueWin32)", cu_text(e), fmt("size %.0f MiB", (double)req.size / kMB));
    CloseHandle(h);  // CUDA does not take ownership of Win32 handles
    if (e != cudaSuccess) { cudaGetLastError(); free_mem(); return; }
    cudaExternalMemoryBufferDesc bd{};
    bd.size = kImportBytes;
    void* dptr = nullptr;
    e = cudaExternalMemoryGetMappedBuffer(&dptr, ext, &bd);
    irow(test, "cudaExternalMemoryGetMappedBuffer", cu_text(e));
    if (e == cudaSuccess) {
        size_t n = kImportBytes / 4;
        unsigned long long* bad = nullptr;
        CUDA(cudaMallocManaged(&bad, sizeof *bad));
        if (host) {
            // CPU writes through the Vulkan mapping, the kernel checks every word.
            uint32_t* p = (uint32_t*)host;
            for (size_t i = 0; i < n; ++i) p[i] = 0x1234u ^ (uint32_t)i;
            _mm_sfence();
            *bad = 0;
            check_kernel<<<256, 256>>>((const uint32_t*)dptr, n, 0x1234u, bad);
            e = cudaDeviceSynchronize();
            irow(test, "cpu_write_gpu_read", e != cudaSuccess ? cu_text(e) : *bad == 0 ? "ok" : "mismatch",
                 std::to_string(*bad) + " of " + std::to_string(n) + " words differ");
            // The kernel writes another pattern, the CPU reads every word back (16-byte loads).
            fill_kernel<<<256, 256>>>((uint32_t*)dptr, n, 0xBEEFu);
            e = cudaDeviceSynchronize();
            size_t diff = 0;
            auto t0 = Clock::now();
            for (size_t i = 0; i < n && e == cudaSuccess; i += 4) {
                __m128i w = _mm_load_si128((const __m128i*)(p + i));
                alignas(16) uint32_t q[4];
                _mm_store_si128((__m128i*)q, w);
                for (int k = 0; k < 4; ++k) diff += q[k] != (0xBEEFu ^ (uint32_t)(i + k));
            }
            double s = ms_since(t0) / 1e3;
            irow(test, "gpu_write_cpu_read", e != cudaSuccess ? cu_text(e) : diff == 0 ? "ok" : "mismatch",
                 std::to_string(diff) + " of " + std::to_string(n) + " words differ");
            irow(test, "cpu_read_rate", "ok", fmt("%.3f GB/s", kImportBytes / s / 1e9) + " (the 64 MiB check above, 16-byte loads)");
        } else {
            *bad = 0;  // before any launch: no CPU access to managed memory while a kernel runs (Windows)
            fill_kernel<<<256, 256>>>((uint32_t*)dptr, n, 0xBEEFu);
            check_kernel<<<256, 256>>>((const uint32_t*)dptr, n, 0xBEEFu, bad);
            e = cudaDeviceSynchronize();
            irow(test, "gpu_write_gpu_read", e != cudaSuccess ? cu_text(e) : *bad == 0 ? "ok" : "mismatch",
                 std::to_string(*bad) + " of " + std::to_string(n) + " words differ (not host-visible)");
        }
        irow(test, "gpu_read_rate", "ok", gpu_read_rate(dptr) + " (kernel reads 64 MiB through the imported pointer)");
        cudaFree(bad);
        cudaFree(dptr);
    }
    cudaDestroyExternalMemory(ext);
    cudaGetLastError();
    free_mem();  // also unmaps
}

static void import_chain(Vk& vk) {
    printf("test,call,result,detail\n");
    irow("setup", "vulkan_driver_version", "ok", std::to_string(vk.props.driverVersion >> 22) + "." +
         fmt("%02.0f", (double)((vk.props.driverVersion >> 14) & 0xff)));
    irow("setup", "VK_KHR_external_memory_win32", vk.external_win32 ? "ok" : "not supported");
    if (!vk.external_win32) return;
    // References: the same kernel on cudaMalloc VRAM and on zero-copy pinned RAM.
    void* vram = nullptr;
    CUDA(cudaMalloc(&vram, kImportBytes));
    irow("reference", "gpu_read_rate", "ok", gpu_read_rate(vram) + " (cudaMalloc VRAM)");
    CUDA(cudaFree(vram));
    void* pinned = nullptr;
    CUDA(cudaHostAlloc(&pinned, kImportBytes, cudaHostAllocMapped));
    void* pd = nullptr;
    CUDA(cudaHostGetDevicePointer(&pd, pinned, 0));
    irow("reference", "gpu_read_rate", "ok", gpu_read_rate(pd) + " (pinned RAM, zero-copy)");
    CUDA(cudaFreeHost(pinned));
    // Variant F: the CPU-visible VRAM type. Control: the largest DEVICE_LOCAL-only type, the
    // memory every Vulkan-CUDA interop sample exports.
    // Placement reference: a plain (not exportable) allocation of the CPU-visible VRAM type, as
    // rebar bw and blockfill use it.
    {
        size_t f0 = 0, f1 = 0, t = 0;
        CUDA(cudaMemGetInfo(&f0, &t));
        Bar plain(vk, kImportBytes);
        CUDA(cudaMemGetInfo(&f1, &t));
        irow("bar-plain", "vkAllocateMemory", "ok", "type " + std::to_string(vk.bar_type) + ", 64 MiB, not exportable; CUDA free device memory " +
             fmt("%+.0f MiB", ((double)f1 - (double)f0) / kMB));
        write16(plain.ptr, 4 * kMB);
        auto t0 = Clock::now();
        g_sink = read16(plain.ptr, 4 * kMB);
        irow("bar-plain", "cpu_read_rate", "ok", fmt("%.3f GB/s", 4.0 * kMB / (ms_since(t0) / 1e3) / 1e9) + " (4 MiB, 16-byte loads)");
    }
    import_type(vk, "bar", vk.bar_type, true);
    import_type(vk, "bar-nodedicated", vk.bar_type, false);
    uint32_t local = UINT32_MAX;
    for (uint32_t i = 0; i < vk.mp.memoryTypeCount; ++i)
        if (vk.mp.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT &&
            (local == UINT32_MAX || vk.heap_of(i) > vk.heap_of(local)))
            local = i;
    if (local != UINT32_MAX) import_type(vk, "vram-control", local, true);
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "";
    bool header = argc > 2 && !strcmp(argv[2], "--header");
    if (mode != "info" && mode != "bw" && mode != "blockfill" && mode != "import")
        die("usage: rebar info | import | bw [--header] | blockfill [--header]");
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    Vk vk((const unsigned char*)prop.uuid.bytes);
    fprintf(stderr, "rebar: %s, Vulkan memory type %u, CPU-visible VRAM heap %.0f MiB\n", prop.name, vk.bar_type, vk.bar_heap_mib);
    if (mode == "info") {
        info(vk, prop);
    } else if (mode == "import") {
        import_chain(vk);
    } else if (mode == "bw") {
        if (header) printf("test,mem,workload,threads,mb,ms_med,gbps\n");
        bw(vk);
    } else {
        if (header) printf("span,dirty,threads,path,written_mb,copy_mb,copies,cpu_ms,prep_ms,issue_ms,copy_ms,total_ms\n");
        blockfill(vk);
    }
    return 0;
}
