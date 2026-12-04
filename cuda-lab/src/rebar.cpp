// Vulkan side of variant rebar (step 3d, unfinished): allocate CPU-visible VRAM, map it,
// export it. See rebar.h. The CUDA import is in main.cu, so this file needs no CUDA headers.
#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS  // getenv
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#else
#include <dlfcn.h>
#endif
#define VK_NO_PROTOTYPES  // every entry point comes from the loader via vkGetInstanceProcAddr
#include <vulkan/vulkan.h>

#include "rebar.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#ifdef _WIN32
const VkExternalMemoryHandleTypeFlagBits kHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
const char* const kMemoryExtension = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
const char* const kLoaderName = "vulkan-1.dll";
#else
const VkExternalMemoryHandleTypeFlagBits kHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
const char* const kMemoryExtension = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
const char* const kLoaderName = "libvulkan.so.1";
#endif
const char* const kValidationLayer = "VK_LAYER_KHRONOS_validation";
const VkMemoryPropertyFlags kWanted =
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
const double kMiB = 1024.0 * 1024.0;

struct Impl {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool mapped = false;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkDestroyDebugUtilsMessengerEXT DestroyMessenger = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
};

void destroy(Impl* v) {
    if (!v) return;
    if (v->mapped) v->UnmapMemory(v->device, v->memory);
    if (v->memory) v->FreeMemory(v->device, v->memory, nullptr);
    if (v->buffer) v->DestroyBuffer(v->device, v->buffer, nullptr);
    if (v->device) v->DestroyDevice(v->device, nullptr);
    if (v->messenger) v->DestroyMessenger(v->instance, v->messenger, nullptr);
    if (v->instance) v->DestroyInstance(v->instance, nullptr);
#ifdef _WIN32
    if (v->lib) FreeLibrary(v->lib);
#else
    if (v->lib) dlclose(v->lib);
#endif
    delete v;
}

bool fail(Impl* v, char* err, size_t len, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, len, fmt, ap);
    va_end(ap);
    destroy(v);
    return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                          VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    const char* level = severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT     ? "error"
                        : severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT ? "warning"
                                                                                      : "info";
    fprintf(stderr, "vulkan %s: %s\n", level, data->pMessage);
    return VK_FALSE;
}

template <typename F>
F proc(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, const char* name) {
    return reinterpret_cast<F>(gipa(instance, name));
}

}  // namespace

bool rebar_alloc(size_t bytes, const unsigned char device_uuid[16], RebarMemory& out, char* err, size_t err_len) {
    out = RebarMemory{};
    Impl* v = new Impl;

    // ---- loader and instance --------------------------------------------------------
    PFN_vkGetInstanceProcAddr gipa = nullptr;
#ifdef _WIN32
    v->lib = LoadLibraryA(kLoaderName);
    if (v->lib) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(v->lib, "vkGetInstanceProcAddr")));
#else
    v->lib = dlopen(kLoaderName, RTLD_NOW | RTLD_LOCAL);
    if (v->lib) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(v->lib, "vkGetInstanceProcAddr"));
#endif
    if (!gipa) return fail(v, err, err_len, "Vulkan loader %s not found (it comes with the GPU driver)", kLoaderName);
    auto EnumerateInstanceVersion = proc<PFN_vkEnumerateInstanceVersion>(gipa, VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    auto EnumerateInstanceLayerProperties = proc<PFN_vkEnumerateInstanceLayerProperties>(gipa, VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties");
    auto EnumerateInstanceExtensionProperties = proc<PFN_vkEnumerateInstanceExtensionProperties>(gipa, VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    auto CreateInstance = proc<PFN_vkCreateInstance>(gipa, VK_NULL_HANDLE, "vkCreateInstance");
    uint32_t loader_version = VK_API_VERSION_1_0;
    if (EnumerateInstanceVersion) EnumerateInstanceVersion(&loader_version);
    if (!CreateInstance || loader_version < VK_API_VERSION_1_1)
        return fail(v, err, err_len, "Vulkan loader is older than 1.1");

    // Optional validation: HMAB_VK_VALIDATION=1 and the Khronos layer from the Vulkan SDK.
    const char* env = getenv("HMAB_VK_VALIDATION");
    bool validation = false, debug_utils = false;
    if (env && strcmp(env, "0") != 0) {
        uint32_t n = 0;
        EnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> layers(n);
        EnumerateInstanceLayerProperties(&n, layers.data());
        for (const auto& l : layers) validation |= strcmp(l.layerName, kValidationLayer) == 0;
        if (!validation) fprintf(stderr, "hmab: HMAB_VK_VALIDATION is set but %s is not installed (Vulkan SDK); continuing without it\n", kValidationLayer);
        n = 0;
        EnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        EnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
        for (const auto& e : exts) debug_utils |= strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
        debug_utils &= validation;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "hmab";
    app.apiVersion = VK_API_VERSION_1_1;
    const char* inst_ext = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = validation ? 1u : 0u;
    ici.ppEnabledLayerNames = &kValidationLayer;
    ici.enabledExtensionCount = debug_utils ? 1u : 0u;
    ici.ppEnabledExtensionNames = &inst_ext;
    VkResult res = CreateInstance(&ici, nullptr, &v->instance);
    if (res != VK_SUCCESS) return fail(v, err, err_len, "vkCreateInstance failed (%d)", (int)res);
    VkInstance inst = v->instance;
    v->DestroyInstance = proc<PFN_vkDestroyInstance>(gipa, inst, "vkDestroyInstance");
    if (debug_utils) {
        auto CreateMessenger = proc<PFN_vkCreateDebugUtilsMessengerEXT>(gipa, inst, "vkCreateDebugUtilsMessengerEXT");
        v->DestroyMessenger = proc<PFN_vkDestroyDebugUtilsMessengerEXT>(gipa, inst, "vkDestroyDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        mci.pfnUserCallback = on_message;
        if (CreateMessenger && v->DestroyMessenger) CreateMessenger(inst, &mci, nullptr, &v->messenger);
    }
    auto EnumeratePhysicalDevices = proc<PFN_vkEnumeratePhysicalDevices>(gipa, inst, "vkEnumeratePhysicalDevices");
    auto GetPhysicalDeviceProperties2 = proc<PFN_vkGetPhysicalDeviceProperties2>(gipa, inst, "vkGetPhysicalDeviceProperties2");
    auto GetPhysicalDeviceMemoryProperties = proc<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa, inst, "vkGetPhysicalDeviceMemoryProperties");
    auto GetPhysicalDeviceExternalBufferProperties = proc<PFN_vkGetPhysicalDeviceExternalBufferProperties>(gipa, inst, "vkGetPhysicalDeviceExternalBufferProperties");
    auto EnumerateDeviceExtensionProperties = proc<PFN_vkEnumerateDeviceExtensionProperties>(gipa, inst, "vkEnumerateDeviceExtensionProperties");
    auto CreateDevice = proc<PFN_vkCreateDevice>(gipa, inst, "vkCreateDevice");
    auto GetDeviceProcAddr = proc<PFN_vkGetDeviceProcAddr>(gipa, inst, "vkGetDeviceProcAddr");

    // ---- the CUDA device's Vulkan twin (same UUID) ----------------------------------
    uint32_t count = 0;
    EnumeratePhysicalDevices(inst, &count, nullptr);
    std::vector<VkPhysicalDevice> pds(count);
    EnumeratePhysicalDevices(inst, &count, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};
    for (VkPhysicalDevice cand : pds) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        GetPhysicalDeviceProperties2(cand, &p2);
        if (memcmp(id.deviceUUID, device_uuid, VK_UUID_SIZE) == 0) {
            pd = cand;
            memcpy(name, p2.properties.deviceName, sizeof name);
            break;
        }
    }
    if (!pd) return fail(v, err, err_len, "no Vulkan device has the CUDA device's UUID (%u Vulkan devices)", count);
    {
        uint32_t n = 0;
        EnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        EnumerateDeviceExtensionProperties(pd, nullptr, &n, exts.data());
        bool found = false;
        for (const auto& e : exts) found |= strcmp(e.extensionName, kMemoryExtension) == 0;
        if (!found) return fail(v, err, err_len, "%s does not support %s", name, kMemoryExtension);
    }
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    {
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.usage = usage;
        bi.handleType = kHandleType;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        GetPhysicalDeviceExternalBufferProperties(pd, &bi, &bp);
        if (!(bp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
            return fail(v, err, err_len, "%s cannot export buffer memory as an opaque handle", name);
    }
    VkPhysicalDeviceMemoryProperties mp{};
    GetPhysicalDeviceMemoryProperties(pd, &mp);
    // Largest CPU-visible VRAM heap, for the error message: ~all of VRAM with Resizable BAR,
    // 256 MiB without.
    VkDeviceSize bar_heap = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mp.memoryTypes[i].propertyFlags & kWanted) == kWanted && mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size > bar_heap)
            bar_heap = mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size;

    // ---- logical device, buffer, memory ---------------------------------------------
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &kMemoryExtension;
    res = CreateDevice(pd, &dci, nullptr, &v->device);
    if (res != VK_SUCCESS) return fail(v, err, err_len, "vkCreateDevice failed (%d)", (int)res);
    VkDevice dev = v->device;
    auto dproc = [&](const char* fn) { return GetDeviceProcAddr(dev, fn); };
    v->DestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(dproc("vkDestroyDevice"));
    v->DestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(dproc("vkDestroyBuffer"));
    v->FreeMemory = reinterpret_cast<PFN_vkFreeMemory>(dproc("vkFreeMemory"));
    v->UnmapMemory = reinterpret_cast<PFN_vkUnmapMemory>(dproc("vkUnmapMemory"));
    auto CreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(dproc("vkCreateBuffer"));
    auto GetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(dproc("vkGetBufferMemoryRequirements"));
    auto AllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(dproc("vkAllocateMemory"));
    auto BindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(dproc("vkBindBufferMemory"));
    auto MapMemory = reinterpret_cast<PFN_vkMapMemory>(dproc("vkMapMemory"));
#ifdef _WIN32
    auto GetMemoryHandle = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(dproc("vkGetMemoryWin32HandleKHR"));
#else
    auto GetMemoryHandle = reinterpret_cast<PFN_vkGetMemoryFdKHR>(dproc("vkGetMemoryFdKHR"));
#endif
    if (!GetMemoryHandle) return fail(v, err, err_len, "%s: memory export entry point missing", name);

    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = kHandleType;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ebi};
    bci.size = bytes;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    res = CreateBuffer(dev, &bci, nullptr, &v->buffer);
    if (res != VK_SUCCESS) return fail(v, err, err_len, "vkCreateBuffer of %.1f MiB failed (%d)", bytes / kMiB, (int)res);
    VkMemoryRequirements req{};
    GetBufferMemoryRequirements(dev, v->buffer, &req);

    // CPU-visible VRAM: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, on the largest heap that fits.
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryType& t = mp.memoryTypes[i];
        if (!(req.memoryTypeBits & (1u << i)) || (t.propertyFlags & kWanted) != kWanted) continue;
        if (mp.memoryHeaps[t.heapIndex].size < req.size) continue;
        if (type == UINT32_MAX || mp.memoryHeaps[t.heapIndex].size > mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size) type = i;
    }
    if (type == UINT32_MAX)
        return fail(v, err, err_len, "%s: no exportable CPU-visible VRAM memory type holds %.1f MiB (largest CPU-visible VRAM heap: "
                    "%.0f MiB, 256 MiB without Resizable BAR; memory types allowed for an exportable buffer: 0x%x)",
                    name, req.size / kMiB, bar_heap / kMiB, req.memoryTypeBits);
    const VkMemoryType& mt = mp.memoryTypes[type];
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dai.buffer = v->buffer;
    VkExportMemoryAllocateInfo exi{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dai};
    exi.handleTypes = kHandleType;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exi};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    res = AllocateMemory(dev, &mai, nullptr, &v->memory);
    if (res != VK_SUCCESS)
        return fail(v, err, err_len, "vkAllocateMemory of %.1f MiB from CPU-visible VRAM heap %u (%.0f MiB) failed (%d)",
                    req.size / kMiB, mt.heapIndex, mp.memoryHeaps[mt.heapIndex].size / kMiB, (int)res);
    res = BindBufferMemory(dev, v->buffer, v->memory, 0);
    if (res != VK_SUCCESS) return fail(v, err, err_len, "vkBindBufferMemory failed (%d)", (int)res);
    void* host = nullptr;
    res = MapMemory(dev, v->memory, 0, VK_WHOLE_SIZE, 0, &host);
    if (res != VK_SUCCESS || !host) return fail(v, err, err_len, "vkMapMemory failed (%d)", (int)res);
    v->mapped = true;

    // ---- export for CUDA --------------------------------------------------------------
#ifdef _WIN32
    VkMemoryGetWin32HandleInfoKHR hi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    hi.memory = v->memory;
    hi.handleType = kHandleType;
    HANDLE handle = nullptr;
    res = GetMemoryHandle(dev, &hi, &handle);
    if (res != VK_SUCCESS || !handle) return fail(v, err, err_len, "vkGetMemoryWin32HandleKHR failed (%d)", (int)res);
    out.win32_handle = handle;
#else
    VkMemoryGetFdInfoKHR fi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fi.memory = v->memory;
    fi.handleType = kHandleType;
    int fd = -1;
    res = GetMemoryHandle(dev, &fi, &fd);
    if (res != VK_SUCCESS || fd < 0) return fail(v, err, err_len, "vkGetMemoryFdKHR failed (%d)", (int)res);
    out.fd = fd;
#endif
    out.host = host;
    out.bytes = bytes;
    out.alloc_bytes = req.size;
    out.dedicated = true;
    out.impl = v;
    snprintf(out.info, sizeof out.info, "Vulkan memory type %u (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT%s), heap %u of %.0f MiB%s",
             type, (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "|HOST_CACHED" : "", mt.heapIndex,
             mp.memoryHeaps[mt.heapIndex].size / kMiB, validation ? ", validation layer on" : "");
    return true;
}

void rebar_free(RebarMemory& m) {
    destroy(static_cast<Impl*>(m.impl));
    m = RebarMemory{};
}
