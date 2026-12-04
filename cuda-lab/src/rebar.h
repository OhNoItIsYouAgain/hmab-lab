// Variant rebar (step 3d, UNFINISHED - see docs/work/findings_0412_1100.md): the state
// lives in CPU-visible VRAM. Vulkan allocates it from a DEVICE_LOCAL | HOST_VISIBLE memory
// type (all of VRAM with Resizable BAR, a 256 MiB window without), maps it for the CPU and
// exports it as an OS handle; main.cu imports that handle into CUDA
// (cudaImportExternalMemory) and gets a device pointer to the same memory.
//
// Status on the PC (Windows 10, RTX 3090, driver of AGENTS.md): rebar_alloc fails. The
// driver offers the BAR memory type for a plain buffer (memoryTypeBits 0x3b) but not for an
// exportable one (0x1b with OPAQUE_WIN32 / D3D12_RESOURCE, 0x3 with OPAQUE_WIN32_KMT), so
// CUDA cannot import it. Untested elsewhere (Linux OPAQUE_FD may behave differently).
//
// This file needs no CUDA headers. Vulkan comes from the loader at run time
// (vulkan-1.dll / libvulkan.so.1); the headers are vendored in third_party/vulkan-headers.
// HMAB_VK_VALIDATION=1 enables the Khronos validation layer if the Vulkan SDK is
// installed (messages on stderr).
#pragma once
#include <stddef.h>

struct RebarMemory {
    void* host = nullptr;          // CPU mapping of the VRAM
    size_t bytes = 0;              // requested size
    unsigned long long alloc_bytes = 0;  // size of the Vulkan allocation (pass to the CUDA import)
    bool dedicated = false;        // dedicated allocation (cudaExternalMemoryDedicated)
    void* win32_handle = nullptr;  // Windows: OPAQUE_WIN32 handle, the importer closes it
    int fd = -1;                   // Linux: OPAQUE_FD, ownership passes to CUDA on import
    char info[192] = {};           // memory type and heap, for the summary output
    void* impl = nullptr;
};

// Allocates `bytes` of CPU-visible VRAM on the Vulkan device whose UUID equals
// device_uuid (cudaDeviceProp::uuid), maps it and exports it. Returns false and writes the
// reason to err (no loader, no matching device, no exportable CPU-visible VRAM type large
// enough, export failed); nothing is left allocated then.
bool rebar_alloc(size_t bytes, const unsigned char device_uuid[16], RebarMemory& out, char* err, size_t err_len);
// Releases the Vulkan side. Call after CUDA has destroyed its import.
void rebar_free(RebarMemory& m);
