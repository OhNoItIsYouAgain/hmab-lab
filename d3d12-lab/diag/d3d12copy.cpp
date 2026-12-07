// d3d12copy: the cost of one ID3D12GraphicsCommandList::CopyBufferRegion, against one
// compute dispatch that gathers the same ranges. A single diagnostic, not an HMAB lab: no
// frames, no rounds, no readback phase, no shared CLI (d3d12-lab/README.md).
//
// Why: Vulkan copies many ranges with one vkCmdCopyBuffer (an array of regions), and a region
// cost ~0.03-0.04 us in the frame; CUDA issues one cudaMemcpyAsync per range at ~1.5-2.5 us
// (docs/work/findings_0412_1100.md, Q3). D3D12's CopyBufferRegion copies exactly one range per
// call, and a known D3D12 port issues one per announced range (docs/work/findings_0712_1502.md).
//
// Workload: the ranges of cuda-lab's rebar blockfill grid, "spans" paths (findings_0412_1100,
// Q3): a 32 MB state, spans of 256 B or 4 KiB, fills 0.01-0.9 of the slots, the slots written
// by hmab_cpu_mutate (cuda-lab/src/cpu_phase.cpp, built as in hmab.exe) on one thread, merged
// into maximal runs (common/hmab_ranges.h); also the runs of dirty 64 KiB blocks.
// Source: a D3D12 UPLOAD heap buffer (system RAM, write-combined), as the port's upload arenas.
// Destination: a DEFAULT heap buffer (VRAM).
//
// Paths, each one command list, one ExecuteCommandLists, one fence wait:
//   copyq-spans    one CopyBufferRegion per merged range, on a COPY queue (as the port)
//   direct-spans   the same on a DIRECT queue
//   copyq-blocks   one CopyBufferRegion per run of dirty 64 KiB blocks, COPY queue
//   gather-spans   one compute dispatch on a DIRECT queue: the ranges split into items of at
//                  most 4 KiB (as cuda-gather-spans), one 64-thread group per item reads the
//                  upload heap over PCIe (16-byte loads) and writes VRAM; the item list is
//                  written by the CPU into an upload buffer as part of the issue
// Columns:
//   record_ms  the CPU recording the copies or the dispatch (and the item list) only
//   issue_ms   from the allocator reset to ExecuteCommandLists + Signal returning, CPU
//   copy_ms    from the allocator reset to the fence completing (includes issue_ms)
//   gpu_ms     timestamps around the copies inside the list (empty if the queue has none)
//   per_*_us   the column divided by the number of commands (copies, or items for gather)
// Medians of 7 runs after 1 warmup. The warmup of every row is checked: the destination is
// zeroed, the path runs, the destination is read back and every range must equal the source.
//
// Usage: d3d12copy info | grid [--header]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include "cpu_phase.h"
#include "hmab_pool.h"
#include "hmab_ranges.h"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] static void die(const char* what, HRESULT hr = S_OK) {
    fprintf(stderr, "d3d12copy: %s (HRESULT 0x%08lx)\n", what, (unsigned long)hr);
    exit(1);
}
#define HR(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) die(#x, hr_); } while (0)

template <typename T> struct Com {
    T* p = nullptr;
    ~Com() { if (p) p->Release(); }
    T* operator->() const { return p; }
    T** put() { return &p; }
    operator T*() const { return p; }
};

static const size_t kMB = 1u << 20;
static const size_t kState = 32 * kMB;
static const size_t kBlock = 65536;
static const size_t kChunk = 4096;  // gather item: at most 4 KiB of one range
static const int kReps = 7;

// One 64-thread group per item; items beyond 65535 go to the second dispatch dimension.
static const char* kGatherHlsl = R"(
ByteAddressBuffer src : register(t0);
ByteAddressBuffer items : register(t1);
RWByteAddressBuffer dst : register(u0);
cbuffer C : register(b0) { uint count; uint width; };
[numthreads(64, 1, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupThreadID) {
    uint i = g.y * width + g.x;
    if (i >= count) return;
    uint2 it = items.Load2(i * 8);
    for (uint o = it.x + t * 16; o < it.x + it.y; o += 64 * 16) dst.Store4(o, src.Load4(o));
}
)";

struct Range { uint64_t off, len; };

struct Dx {
    Com<IDXGIFactory4> factory;
    Com<IDXGIAdapter1> adapter;
    Com<ID3D12Device> dev;
    DXGI_ADAPTER_DESC1 desc{};
    LARGE_INTEGER umd{};
    bool copy_timestamps = false;
};

static void open_device(Dx& dx) {
    HR(CreateDXGIFactory2(0, IID_PPV_ARGS(dx.factory.put())));
    // The first hardware adapter that makes a D3D12 device (this machine: the one NVIDIA GPU).
    for (UINT i = 0;; ++i) {
        Com<IDXGIAdapter1> a;
        if (dx.factory->EnumAdapters1(i, a.put()) == DXGI_ERROR_NOT_FOUND) die("no D3D12 hardware adapter");
        DXGI_ADAPTER_DESC1 d;
        a->GetDesc1(&d);
        if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (SUCCEEDED(D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(dx.dev.put())))) {
            dx.desc = d;
            a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &dx.umd);
            dx.adapter.p = a.p;
            a.p = nullptr;
            break;
        }
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
    if (SUCCEEDED(dx.dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof o3)))
        dx.copy_timestamps = o3.CopyQueueTimestampQueriesSupported;
}

static Com<ID3D12Resource>* buffer(ID3D12Device* dev, D3D12_HEAP_TYPE heap, uint64_t size, D3D12_RESOURCE_FLAGS flags,
                                   D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{heap};
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    auto* r = new Com<ID3D12Resource>;
    HR(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(r->put())));
    return r;
}

struct Queue {
    D3D12_COMMAND_LIST_TYPE type;
    Com<ID3D12CommandQueue> q;
    Com<ID3D12CommandAllocator> alloc;
    Com<ID3D12GraphicsCommandList> list;
    Com<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t value = 0;
    Com<ID3D12QueryHeap> qh;
    Com<ID3D12Resource>* qrb = nullptr;  // readback of the two timestamps
    uint64_t freq = 0;

    Queue(Dx& dx, D3D12_COMMAND_LIST_TYPE t) : type(t) {
        D3D12_COMMAND_QUEUE_DESC qd{t};
        HR(dx.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(q.put())));
        HR(dx.dev->CreateCommandAllocator(t, IID_PPV_ARGS(alloc.put())));
        HR(dx.dev->CreateCommandList(0, t, alloc, nullptr, IID_PPV_ARGS(list.put())));
        HR(list->Close());
        HR(dx.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.put())));
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (t != D3D12_COMMAND_LIST_TYPE_COPY || dx.copy_timestamps) {
            D3D12_QUERY_HEAP_DESC hd{t == D3D12_COMMAND_LIST_TYPE_COPY ? D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
                                                                        : D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
            HR(dx.dev->CreateQueryHeap(&hd, IID_PPV_ARGS(qh.put())));
            qrb = buffer(dx.dev, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            HR(q->GetTimestampFrequency(&freq));
        }
    }
    ~Queue() { delete qrb; if (event) CloseHandle(event); }
    void begin() {
        HR(alloc->Reset());
        HR(list->Reset(alloc, nullptr));
    }
    void stamp(UINT i) { if (qh) list->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, i); }
    // Close, execute, signal. Returns after the signal is queued.
    void submit() {
        if (qh) list->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, *qrb, 0);
        HR(list->Close());
        ID3D12CommandList* l = list;
        q->ExecuteCommandLists(1, &l);
        HR(q->Signal(fence, ++value));
    }
    void wait() {
        if (fence->GetCompletedValue() < value) {
            HR(fence->SetEventOnCompletion(value, event));
            WaitForSingleObject(event, INFINITE);
        }
    }
    double gpu_ms() {
        if (!qh) return -1;
        void* p = nullptr;
        D3D12_RANGE r{0, 16};
        HR((*qrb)->Map(0, &r, &p));
        uint64_t t[2];
        memcpy(t, p, 16);
        D3D12_RANGE none{0, 0};
        (*qrb)->Unmap(0, &none);
        return t[1] > t[0] ? (double)(t[1] - t[0]) * 1e3 / (double)freq : 0;
    }
};

static void barrier(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    l->ResourceBarrier(1, &b);
}

static std::string adapter_name(const Dx& dx) {
    char b[256];
    WideCharToMultiByte(CP_UTF8, 0, dx.desc.Description, -1, b, sizeof b, nullptr, nullptr);
    return b;
}
static std::string umd_version(const Dx& dx) {
    uint64_t v = (uint64_t)dx.umd.QuadPart;
    char b[64];
    snprintf(b, sizeof b, "%u.%u.%u.%u", (unsigned)(v >> 48), (unsigned)(v >> 32 & 0xffff), (unsigned)(v >> 16 & 0xffff),
             (unsigned)(v & 0xffff));
    return b;
}

static void info(Dx& dx) {
    printf("adapter=%s\n", adapter_name(dx).c_str());
    printf("umd_driver_version=%s\n", umd_version(dx).c_str());
    printf("dedicated_video_memory_mib=%llu\n", (unsigned long long)(dx.desc.DedicatedVideoMemory / kMB));
    printf("copy_queue_timestamps=%s\n", dx.copy_timestamps ? "yes" : "no");
    printf("cpu_phase_build=%s\n", hmab_cpu_build());
    printf("source=UPLOAD heap buffer (system RAM); destination=DEFAULT heap buffer (VRAM); state_mb=%zu\n", kState / kMB);
}

struct Row {
    std::string path;
    size_t span;
    std::string fill;
    size_t ranges, commands, bytes;
    double record_ms, issue_ms, copy_ms, gpu_ms;
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void grid(Dx& dx, bool header) {
    Queue copyq(dx, D3D12_COMMAND_LIST_TYPE_COPY), direct(dx, D3D12_COMMAND_LIST_TYPE_DIRECT);
    std::unique_ptr<Com<ID3D12Resource>> src(buffer(dx.dev, D3D12_HEAP_TYPE_UPLOAD, kState, D3D12_RESOURCE_FLAG_NONE,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ));
    std::unique_ptr<Com<ID3D12Resource>> zero(buffer(dx.dev, D3D12_HEAP_TYPE_UPLOAD, kState, D3D12_RESOURCE_FLAG_NONE,
                                                     D3D12_RESOURCE_STATE_GENERIC_READ));
    std::unique_ptr<Com<ID3D12Resource>> dst(buffer(dx.dev, D3D12_HEAP_TYPE_DEFAULT, kState,
                                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON));
    std::unique_ptr<Com<ID3D12Resource>> back(buffer(dx.dev, D3D12_HEAP_TYPE_READBACK, kState, D3D12_RESOURCE_FLAG_NONE,
                                                     D3D12_RESOURCE_STATE_COPY_DEST));
    const size_t max_items = 2 * kState / 256;
    std::unique_ptr<Com<ID3D12Resource>> items(buffer(dx.dev, D3D12_HEAP_TYPE_UPLOAD, max_items * 8, D3D12_RESOURCE_FLAG_NONE,
                                                      D3D12_RESOURCE_STATE_GENERIC_READ));
    char *src_p = nullptr, *zero_p = nullptr;
    uint32_t* items_p = nullptr;
    HR((*src)->Map(0, nullptr, (void**)&src_p));
    HR((*zero)->Map(0, nullptr, (void**)&zero_p));
    HR((*items)->Map(0, nullptr, (void**)&items_p));
    memset(zero_p, 0, kState);

    // Gather pipeline: compiled at run time (FXC, cs_5_1); root SRVs and UAV, two root constants.
    Com<ID3DBlob> cs, err;
    if (FAILED(D3DCompile(kGatherHlsl, strlen(kGatherHlsl), "gather", nullptr, nullptr, "main", "cs_5_1",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, cs.put(), err.put())))
        die(err ? (const char*)err->GetBufferPointer() : "D3DCompile failed");
    D3D12_ROOT_PARAMETER rp[4]{};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[0].Descriptor.ShaderRegister = 0;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[1].Descriptor.ShaderRegister = 1;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[2].Descriptor.ShaderRegister = 0;
    rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[3].Constants.ShaderRegister = 0;
    rp[3].Constants.Num32BitValues = 2;
    D3D12_ROOT_SIGNATURE_DESC rsd{4, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    Com<ID3DBlob> rsb, rs_err;
    HR(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, rsb.put(), rs_err.put()));
    Com<ID3D12RootSignature> rs;
    HR(dx.dev->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(rs.put())));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    Com<ID3D12PipelineState> pso;
    HR(dx.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(pso.put())));

    if (header)
        printf("path,span,fill,ranges,commands,mb,record_ms,issue_ms,copy_ms,gpu_ms,per_record_us,per_issue_us,per_copy_us,per_gpu_us\n");
    const char* fills[] = {"0.01", "0.02", "0.05", "0.1", "0.2", "0.35", "0.5", "0.75", "0.9"};  // hmab.py BLOCKFILL_DIRTY
    const size_t spans_b[] = {256, 4096};
    std::vector<Particle> state(kState / sizeof(Particle));
    std::vector<Range> spans, blocks;
    std::vector<uint32_t> item_list;
    std::vector<uint8_t> dirty_blocks(kState / kBlock);

    for (size_t span : spans_b) for (const char* ftext : fills) {
        CpuShape sh{};
        sh.span_particles = (uint32_t)(span / sizeof(Particle));
        sh.slots = (uint32_t)(kState / span);
        sh.spans = (uint32_t)llround(atof(ftext) * sh.slots);
        sh.align_slots = hmab_align_slots(span, kBlock);
        std::vector<uint32_t> slots(sh.spans);
        hmab_cpu_init(state.data(), (uint32_t)state.size());
        hmab_cpu_mutate(state.data(), sh, 0, 0, slots.data(), 1);
        memcpy(src_p, state.data(), kState);
        HmabSlotRuns runs(sh.slots);
        spans.clear();
        for (const HmabSlotRun& r : runs.build(slots.data(), slots.size())) spans.push_back({(uint64_t)r.first * span, (uint64_t)r.count * span});
        std::fill(dirty_blocks.begin(), dirty_blocks.end(), uint8_t{0});
        for (uint32_t s : slots) dirty_blocks[(size_t)s * span / kBlock] = 1;
        blocks.clear();
        for (size_t b = 0; b < dirty_blocks.size();) {
            if (!dirty_blocks[b]) { ++b; continue; }
            size_t e = b;
            while (e < dirty_blocks.size() && dirty_blocks[e]) ++e;
            blocks.push_back({b * kBlock, (e - b) * kBlock});
            b = e;
        }

        struct Path { const char* name; Queue* q; const std::vector<Range>* ranges; bool gather; };
        const Path paths[] = {{"copyq-spans", &copyq, &spans, false}, {"direct-spans", &direct, &spans, false},
                              {"copyq-blocks", &copyq, &blocks, false}, {"gather-spans", &direct, &spans, true}};
        for (const Path& p : paths) {
            const std::vector<Range>& rr = *p.ranges;
            size_t bytes = 0;
            for (const Range& r : rr) bytes += r.len;
            std::vector<double> rec, iss, cpy, gpu;
            size_t commands = rr.size();
            for (int rep = -1; rep < kReps; ++rep) {
                if (rep < 0) {  // check run: zero the destination first
                    direct.begin();
                    barrier(direct.list, *dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                    direct.list->CopyBufferRegion(*dst, 0, *zero, 0, kState);
                    barrier(direct.list, *dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                    direct.submit();
                    direct.wait();
                }
                Queue& q = *p.q;
                auto t0 = Clock::now();
                q.begin();
                double record = 0;
                if (!p.gather) {
                    barrier(q.list, *dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                    q.stamp(0);
                    auto tr = Clock::now();
                    for (const Range& r : rr) q.list->CopyBufferRegion(*dst, r.off, *src, r.off, r.len);
                    record = ms_since(tr);
                    q.stamp(1);
                    barrier(q.list, *dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                } else {
                    barrier(q.list, *dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    auto tr = Clock::now();
                    size_t n = 0;
                    for (const Range& r : rr)
                        for (uint64_t o = r.off; o < r.off + r.len; o += kChunk) {
                            items_p[2 * n] = (uint32_t)o;
                            items_p[2 * n + 1] = (uint32_t)std::min<uint64_t>(kChunk, r.off + r.len - o);
                            ++n;
                        }
                    commands = n;
                    const UINT width = 65535;
                    UINT gx = (UINT)std::min<size_t>(n, width), gy = (UINT)((n + width - 1) / width);
                    q.list->SetComputeRootSignature(rs);
                    q.list->SetPipelineState(pso);
                    q.list->SetComputeRootShaderResourceView(0, (*src)->GetGPUVirtualAddress());
                    q.list->SetComputeRootShaderResourceView(1, (*items)->GetGPUVirtualAddress());
                    q.list->SetComputeRootUnorderedAccessView(2, (*dst)->GetGPUVirtualAddress());
                    UINT consts[2] = {(UINT)n, width};
                    q.list->SetComputeRoot32BitConstants(3, 2, consts, 0);
                    q.stamp(0);
                    if (n) q.list->Dispatch(gx, gy, 1);
                    q.stamp(1);
                    record = ms_since(tr);
                    barrier(q.list, *dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
                }
                q.submit();
                double issue = ms_since(t0);
                q.wait();
                double total = ms_since(t0);
                if (rep < 0) {  // check: read the destination back, compare every range
                    direct.begin();
                    barrier(direct.list, *dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    direct.list->CopyBufferRegion(*back, 0, *dst, 0, kState);
                    barrier(direct.list, *dst, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                    direct.submit();
                    direct.wait();
                    char* b = nullptr;
                    HR((*back)->Map(0, nullptr, (void**)&b));
                    const char* want = (const char*)state.data();
                    for (const Range& r : rr)
                        if (memcmp(b + r.off, want + r.off, r.len)) die(("copy check failed: " + std::string(p.name)).c_str());
                    D3D12_RANGE none{0, 0};
                    (*back)->Unmap(0, &none);
                    continue;
                }
                rec.push_back(record);
                iss.push_back(issue);
                cpy.push_back(total);
                gpu.push_back(q.gpu_ms());
            }
            double g = median(gpu), c = (double)std::max<size_t>(commands, 1);
            double mr = median(rec), mi = median(iss), mc = median(cpy);
            char gtext[32] = "", gper[32] = "";
            if (g >= 0) { snprintf(gtext, sizeof gtext, "%.4f", g); snprintf(gper, sizeof gper, "%.4f", g * 1e3 / c); }
            printf("%s,%zu,%s,%zu,%zu,%.3f,%.4f,%.4f,%.4f,%s,%.4f,%.4f,%.4f,%s\n", p.name, span, ftext, rr.size(), commands,
                   (double)bytes / kMB, mr, mi, mc, gtext, mr * 1e3 / c, mi * 1e3 / c, mc * 1e3 / c, gper);
            fflush(stdout);
        }
        fprintf(stderr, "d3d12copy: span %zu fill %s: %zu ranges, %zu block runs, checked\n", span, ftext, spans.size(), blocks.size());
    }
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "info" && mode != "grid") {
        fprintf(stderr, "usage: d3d12copy info | grid [--header]\n");
        return 2;
    }
    Dx dx;
    open_device(dx);
    if (mode == "info") info(dx);
    else grid(dx, argc > 2 && !strcmp(argv[2], "--header"));
    return 0;
}
