// Step 3d-F probe: can CUDA get CPU-visible VRAM on Windows 10 through NVIDIA's NVAPI D3D12
// extension? Vulkan's CPU-visible VRAM type cannot be exported on this driver
// (findings_0412_1100 Q1); NVAPI documents a hint that places a D3D12 upload heap or upload
// resource in CPU-visible VRAM (NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM /
// NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM). The probe runs the chain of the plan and records
// every call:
//   NvAPI_D3D12_QueryCpuVisibleVidmem -> NvAPI_D3D12_CreateHeap2 / NvAPI_D3D12_CreateCommittedResource
//   with the hint, without and with D3D12_HEAP_FLAG_SHARED -> ID3D12Device::CreateSharedHandle
//   -> cudaImportExternalMemory (D3D12 heap / D3D12 resource) -> cudaExternalMemoryGetMappedBuffer
//   -> CPU writes through Map checked by a CUDA kernel, kernel writes read back by the CPU.
// Controls without the hint: a plain upload heap (unshared and shared), the NVAPI call with the
// hint off, a shared default (GPU-only) heap imported into CUDA (does the import path work at
// all?), and a D3D12 custom heap in the GPU's memory pool (L1) with CPU access.
// For the unshared NVAPI allocations, cudaHostRegister of their CPU mapping is tried too: the
// device pointer it returns is checked against the same bytes and its GPU read rate measured
// (references: cudaMalloc VRAM, zero-copy pinned RAM).
// Placement of each allocation: the change of this process's DXGI video memory usage, local
// (VRAM) and non-local (system memory) segment groups, plus the CPU read rate of a mapped
// buffer (CPU reads of VRAM through the BAR run at 0.03-0.09 GB/s, findings_0412_1100 Q4).
// CSV on stdout: test,call,result,detail. Failed calls are results: exit code 0.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <cuda_runtime.h>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <immintrin.h>
#include "nvapi.h"

static const size_t kBytes = 64u << 20;

static void row(const char* test, const char* call, const std::string& result, const std::string& detail = "") {
    printf("%s,%s,%s,\"%s\"\n", test, call, result.c_str(), detail.c_str());
    fflush(stdout);
}
static std::string hr_text(HRESULT hr) {
    if (SUCCEEDED(hr)) return "ok";
    char b[32];
    snprintf(b, sizeof b, "HRESULT 0x%08lx", (unsigned long)hr);
    return b;
}
static std::string nv_text(NvAPI_Status s) {
    if (s == NVAPI_OK) return "ok";
    NvAPI_ShortString m = {};
    NvAPI_GetErrorMessage(s, m);
    return std::string("NvAPI ") + std::to_string((int)s) + " " + m;
}
static std::string cu_text(cudaError_t e) { return e == cudaSuccess ? "ok" : std::string(cudaGetErrorName(e)); }
static std::string mib(int64_t b) { return std::to_string(b / (1 << 20)) + " MiB"; }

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

static D3D12_RESOURCE_DESC buffer_desc() {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = kBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return rd;
}

struct Probe {
    ID3D12Device* dev = nullptr;
    IDXGIAdapter3* adapter = nullptr;
    bool nvapi = false;

    struct Usage { int64_t local = 0, nonlocal = 0; };
    Usage usage() {
        Usage u;
        DXGI_QUERY_VIDEO_MEMORY_INFO i{};
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &i))) u.local = (int64_t)i.CurrentUsage;
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &i))) u.nonlocal = (int64_t)i.CurrentUsage;
        return u;
    }
    static std::string placement(const Usage& a, const Usage& b) {
        return "VRAM " + std::string(b.local >= a.local ? "+" : "") + mib(b.local - a.local) +
               ", system " + std::string(b.nonlocal >= a.nonlocal ? "+" : "") + mib(b.nonlocal - a.nonlocal);
    }
    // CPU read rate of a mapped buffer: 16-byte loads over 4 MiB.
    static std::string read_rate(const char* p) {
        const size_t n = 4u << 20;
        __m128i acc = _mm_setzero_si128();
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; i += 16) acc = _mm_xor_si128(acc, _mm_load_si128((const __m128i*)(p + i)));
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        volatile int sink = _mm_cvtsi128_si32(acc); (void)sink;
        char b[64];
        snprintf(b, sizeof b, "%.2f GB/s", n / s / 1e9);
        return b;
    }
    // Also: can CUDA take the CPU mapping itself, without a shared handle? cudaHostRegister of
    // the mapped range, default and as I/O memory (the flag meant for other devices' BARs).
    void cpu_read(const char* test, ID3D12Resource* buf, bool try_register) {
        void* host = nullptr;
        D3D12_RANGE none{0, 0};
        HRESULT hr = buf->Map(0, &none, &host);
        row(test, "cpu_read_rate", hr_text(hr), SUCCEEDED(hr) ? read_rate((const char*)host) + " (4 MiB, 16-byte loads)" : "Map failed");
        if (FAILED(hr)) return;
        if (try_register) {
            // The registered range gets a device address; the GPU's read rate through it tells
            // whether the GPU reaches its own VRAM directly or goes out over PCIe and back.
            const struct { unsigned flag; const char* name; } regs[] = {
                {cudaHostRegisterMapped, "cudaHostRegister(Mapped)"},
                {cudaHostRegisterMapped | cudaHostRegisterIoMemory, "cudaHostRegister(Mapped|IoMemory)"}};
            for (auto& r : regs) {
                cudaError_t e = cudaHostRegister(host, kBytes, r.flag);
                row(test, r.name, cu_text(e), "the CPU mapping of this buffer");
                if (e != cudaSuccess) { cudaGetLastError(); continue; }
                void* d = nullptr;
                e = cudaHostGetDevicePointer(&d, host, 0);
                row(test, "cudaHostGetDevicePointer", cu_text(e), e == cudaSuccess ? (d == host ? "same address as the CPU" : "own device address") : "");
                if (e == cudaSuccess) {
                    check_pair(test, (uint32_t*)host, d);
                    row(test, "gpu_read_rate", "ok", gpu_read_rate(d) + " (kernel reads 64 MiB through the registered pointer)");
                }
                cudaHostUnregister(host);
                cudaGetLastError();
            }
        }
        buf->Unmap(0, nullptr);
    }
    // GPU read rate of a device pointer: a kernel reads 64 MiB as int4, best of 5, CUDA events.
    static std::string gpu_read_rate(const void* d) {
        unsigned long long* bad = nullptr;
        cudaMalloc(&bad, sizeof *bad);
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        float best = 1e9f;
        for (int i = 0; i < 5; ++i) {
            cudaEventRecord(a);
            read_kernel<<<1024, 256>>>((const int4*)d, kBytes / 16, bad);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            if (ms < best) best = ms;
        }
        cudaError_t e = cudaGetLastError();
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(bad);
        if (e != cudaSuccess) return cu_text(e);
        char s[64];
        snprintf(s, sizeof s, "%.1f GB/s", kBytes / (best / 1e3) / 1e9);
        return s;
    }
    // CPU writes a pattern through h, the kernel checks it through d; the kernel writes another,
    // the CPU reads the first 4 KiB back.
    void check_pair(const char* test, uint32_t* h, void* dptr) {
        size_t n = kBytes / 4;
        for (size_t i = 0; i < n; ++i) h[i] = 0x1234u ^ (uint32_t)i;
        _mm_sfence();
        unsigned long long* bad = nullptr;
        cudaMallocManaged(&bad, sizeof *bad);
        *bad = 0;
        check_kernel<<<256, 256>>>((const uint32_t*)dptr, n, 0x1234u, bad);
        cudaError_t e = cudaDeviceSynchronize();
        row(test, "cpu_write_gpu_read", e != cudaSuccess ? cu_text(e) : *bad == 0 ? "ok" : "mismatch",
            std::to_string(*bad) + " of " + std::to_string(n) + " words differ");
        fill_kernel<<<256, 256>>>((uint32_t*)dptr, n, 0xBEEFu);
        e = cudaDeviceSynchronize();
        size_t diff = 0;
        for (size_t i = 0; i < 1024 && e == cudaSuccess; ++i) diff += h[i] != (0xBEEFu ^ (uint32_t)i);
        row(test, "gpu_write_cpu_read", e != cudaSuccess ? cu_text(e) : diff == 0 ? "ok" : "mismatch",
            std::to_string(diff) + " of 1024 words differ");
        cudaFree(bad);
        cudaGetLastError();
    }
    // Imported memory: through Map when the buffer is CPU-visible, else only a kernel write.
    void verify(const char* test, ID3D12Resource* buf, void* dptr) {
        size_t n = kBytes / 4;
        if (!buf) {
            fill_kernel<<<256, 256>>>((uint32_t*)dptr, n, 0xBEEFu);
            row(test, "gpu_write", cu_text(cudaDeviceSynchronize()), "kernel writes all 64 MiB of the imported memory");
            return;
        }
        void* host = nullptr;
        D3D12_RANGE none{0, 0};
        HRESULT hr = buf->Map(0, &none, &host);
        row(test, "ID3D12Resource::Map", hr_text(hr));
        if (FAILED(hr)) return;
        check_pair(test, (uint32_t*)host, dptr);
        buf->Unmap(0, nullptr);
    }
    // Shared handle -> CUDA import -> mapped buffer -> verify.
    void import(const char* test, ID3D12Pageable* obj, bool heap, ID3D12Resource* cpu_buf, uint64_t size) {
        HANDLE h = nullptr;
        HRESULT hr = dev->CreateSharedHandle(obj, nullptr, GENERIC_ALL, nullptr, &h);
        row(test, "ID3D12Device::CreateSharedHandle", hr_text(hr));
        if (FAILED(hr)) return;
        cudaExternalMemoryHandleDesc d{};
        d.type = heap ? cudaExternalMemoryHandleTypeD3D12Heap : cudaExternalMemoryHandleTypeD3D12Resource;
        d.handle.win32.handle = h;
        d.size = size;
        d.flags = heap ? 0 : cudaExternalMemoryDedicated;
        cudaExternalMemory_t ext = nullptr;
        cudaError_t e = cudaImportExternalMemory(&ext, &d);
        row(test, heap ? "cudaImportExternalMemory(D3D12Heap)" : "cudaImportExternalMemory(D3D12Resource)", cu_text(e),
            "size " + mib((int64_t)size));
        CloseHandle(h);  // CUDA does not take ownership of Win32 handles
        if (e != cudaSuccess) { cudaGetLastError(); return; }
        cudaExternalMemoryBufferDesc bd{};
        bd.size = kBytes;
        void* dptr = nullptr;
        e = cudaExternalMemoryGetMappedBuffer(&dptr, ext, &bd);
        row(test, "cudaExternalMemoryGetMappedBuffer", cu_text(e));
        if (e == cudaSuccess) { verify(test, cpu_buf, dptr); cudaFree(dptr); }
        cudaDestroyExternalMemory(ext);
        cudaGetLastError();
    }

    // A 64 MiB heap of the given type, through NvAPI_D3D12_CreateHeap2 (hint on or off) or
    // plain ID3D12Device::CreateHeap; a buffer placed in it; for shared heaps the CUDA import.
    void heap_test(const char* test, D3D12_HEAP_TYPE type, bool use_nvapi, bool hint, bool shared) {
        D3D12_HEAP_DESC hd{};
        hd.SizeInBytes = kBytes;
        hd.Properties.Type = type;
        hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | (shared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE);
        std::string what = std::string(type == D3D12_HEAP_TYPE_UPLOAD ? "UPLOAD" : "DEFAULT") + " heap" +
                           (use_nvapi ? (hint ? ", CPUVISIBLE_VIDMEM" : ", NV flag NONE") : "") + (shared ? ", SHARED" : "");
        Usage before = usage();
        ID3D12Heap* heap = nullptr;
        std::string result;
        if (use_nvapi) {
            NV_HEAP_PARAMS np{};
            np.version = NV_HEAP_PARAMS_VER;
            np.NVHeapFlags = hint ? NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM : NV_D3D12_HEAP_FLAG_NONE;
            result = nv_text(NvAPI_D3D12_CreateHeap2(dev, &hd, &np, __uuidof(ID3D12Heap), (void**)&heap));
        } else {
            result = hr_text(dev->CreateHeap(&hd, IID_PPV_ARGS(&heap)));
        }
        Usage after = usage();
        row(test, use_nvapi ? "NvAPI_D3D12_CreateHeap2" : "ID3D12Device::CreateHeap", result,
            what + (heap ? "; " + placement(before, after) : ""));
        if (!heap) return;
        D3D12_RESOURCE_DESC rd = buffer_desc();
        ID3D12Resource* buf = nullptr;
        D3D12_RESOURCE_STATES st = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COMMON;
        HRESULT hr = dev->CreatePlacedResource(heap, 0, &rd, st, nullptr, IID_PPV_ARGS(&buf));
        row(test, "ID3D12Device::CreatePlacedResource", hr_text(hr));
        bool cpu = type == D3D12_HEAP_TYPE_UPLOAD && buf;
        if (cpu) cpu_read(test, buf, use_nvapi && hint);
        if (shared) import(test, heap, true, cpu ? buf : nullptr, kBytes);
        if (buf) buf->Release();
        heap->Release();
    }
    // A 64 MiB upload buffer through NvAPI_D3D12_CreateCommittedResource with the hint.
    void committed_test(const char* test, bool shared) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC rd = buffer_desc();
        NV_RESOURCE_PARAMS rp{};
        rp.version = NV_RESOURCE_PARAMS_VER;
        rp.NVResourceFlags = NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM;
        Usage before = usage();
        ID3D12Resource* buf = nullptr;
        NvAPI_Status s = NvAPI_D3D12_CreateCommittedResource(dev, &hp, shared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE, &rd,
                                                             D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, &rp,
                                                             __uuidof(ID3D12Resource), (void**)&buf, nullptr);
        Usage after = usage();
        row(test, "NvAPI_D3D12_CreateCommittedResource", nv_text(s), std::string("UPLOAD buffer, CPUVISIBLE_VIDMEM") +
            (shared ? ", SHARED" : "") + (buf ? "; " + placement(before, after) : ""));
        if (!buf) return;
        cpu_read(test, buf, !shared);
        if (shared) {
            D3D12_RESOURCE_ALLOCATION_INFO ai = dev->GetResourceAllocationInfo(0, 1, &rd);
            import(test, buf, false, buf, ai.SizeInBytes);
        }
        buf->Release();
    }
    // Control without NVAPI: a custom heap in the GPU's own memory pool (L1) with CPU access.
    void custom_l1_test(const char* test, bool shared) {
        D3D12_HEAP_DESC hd{};
        hd.SizeInBytes = kBytes;
        hd.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
        hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
        hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
        hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | (shared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE);
        ID3D12Heap* heap = nullptr;
        HRESULT hr = dev->CreateHeap(&hd, IID_PPV_ARGS(&heap));
        row(test, "ID3D12Device::CreateHeap", hr_text(hr), std::string("CUSTOM, WRITE_COMBINE, POOL_L1") + (shared ? ", SHARED" : ""));
        if (heap) heap->Release();
    }
};

int main() {
    cudaError_t e = cudaSetDevice(0);
    cudaDeviceProp prop{};
    if (e == cudaSuccess) e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) { fprintf(stderr, "nvapi_probe: CUDA: %s\n", cudaGetErrorString(e)); return 2; }
    printf("test,call,result,detail\n");
    row("setup", "cudaGetDeviceProperties", "ok", prop.name);

    IDXGIFactory4* factory = nullptr;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    row("setup", "CreateDXGIFactory1", hr_text(hr));
    if (FAILED(hr)) return 0;
    LUID luid;
    memcpy(&luid, prop.luid, sizeof luid);  // the D3D12 device must be the CUDA device
    Probe p;
    hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&p.adapter));
    row("setup", "IDXGIFactory4::EnumAdapterByLuid", hr_text(hr), "CUDA device LUID");
    if (FAILED(hr)) return 0;
    hr = D3D12CreateDevice(p.adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&p.dev));
    row("setup", "D3D12CreateDevice", hr_text(hr));
    if (FAILED(hr)) return 0;
    D3D12_FEATURE_DATA_ARCHITECTURE arch{};
    if (SUCCEEDED(p.dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof arch)))
        row("setup", "CheckFeatureSupport(ARCHITECTURE)", "ok", std::string("UMA=") + (arch.UMA ? "1" : "0") +
            " CacheCoherentUMA=" + (arch.CacheCoherentUMA ? "1" : "0"));

    // References for gpu_read_rate: the kernel on plain VRAM and on pinned RAM (zero-copy).
    void* vram = nullptr;
    if (cudaMalloc(&vram, kBytes) == cudaSuccess) {
        cudaMemset(vram, 0, kBytes);
        row("reference", "gpu_read_rate", "ok", Probe::gpu_read_rate(vram) + " (cudaMalloc VRAM)");
        cudaFree(vram);
    }
    void* pinned = nullptr;
    if (cudaHostAlloc(&pinned, kBytes, cudaHostAllocMapped) == cudaSuccess) {
        memset(pinned, 0, kBytes);
        void* d = nullptr;
        cudaHostGetDevicePointer(&d, pinned, 0);
        row("reference", "gpu_read_rate", "ok", Probe::gpu_read_rate(d) + " (pinned RAM, zero-copy)");
        cudaFreeHost(pinned);
    }

    NvAPI_Status s = NvAPI_Initialize();
    row("setup", "NvAPI_Initialize", nv_text(s));
    p.nvapi = s == NVAPI_OK;
    if (p.nvapi) {
        NvU32 drv = 0;
        NvAPI_ShortString branch = {};
        if (NvAPI_SYS_GetDriverAndBranchVersion(&drv, branch) == NVAPI_OK)
            row("setup", "NvAPI_SYS_GetDriverAndBranchVersion", "ok", std::to_string(drv / 100) + "." + std::to_string(drv % 100) + " " + branch);
        NvU64 total = 0, fr = 0;
        s = NvAPI_D3D12_QueryCpuVisibleVidmem(p.dev, &total, &fr);
        row("query", "NvAPI_D3D12_QueryCpuVisibleVidmem", nv_text(s), "total " + mib((int64_t)total) + ", free " + mib((int64_t)fr));
        p.heap_test("nv-heap", D3D12_HEAP_TYPE_UPLOAD, true, true, false);
        p.heap_test("nv-heap-shared", D3D12_HEAP_TYPE_UPLOAD, true, true, true);
        p.heap_test("nv-heap-nohint-shared", D3D12_HEAP_TYPE_UPLOAD, true, false, true);
        p.committed_test("nv-committed", false);
        p.committed_test("nv-committed-shared", true);
    }
    p.heap_test("upload", D3D12_HEAP_TYPE_UPLOAD, false, false, false);
    p.heap_test("upload-shared", D3D12_HEAP_TYPE_UPLOAD, false, false, true);
    p.heap_test("default-shared", D3D12_HEAP_TYPE_DEFAULT, false, false, true);
    p.custom_l1_test("custom-l1", false);
    p.custom_l1_test("custom-l1-shared", true);
    if (p.nvapi) NvAPI_Unload();
    p.dev->Release();
    p.adapter->Release();
    factory->Release();
    return 0;
}
