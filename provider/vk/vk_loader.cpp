// SPDX-License-Identifier: MIT
// Dynamic Vulkan function loading and small resource helpers.
#include "vk_loader.h"

#include <cstdint>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fsr411::vk {
namespace {

void SetErr(std::string* err, const char* msg)
{
    if (err)
        *err = msg;
}

std::string ResultErr(const char* what, VkResult res)
{
    return std::string("vk_loader: ") + what + " failed (" + std::to_string(static_cast<int>(res)) + ")";
}

// Returns the handle of the Vulkan loader library, loading it if necessary.
// The library is intentionally never unloaded: live VkDevice/VkInstance objects
// may still reference its code.
void* LoadVulkanLibrary()
{
#if defined(_WIN32)
    static HMODULE module = nullptr;
    if (!module)
    {
        module = GetModuleHandleA("vulkan-1.dll");
        if (!module)
            module = LoadLibraryA("vulkan-1.dll");
    }
    return module;
#else
    static void* lib = nullptr;
    if (!lib)
        lib = dlopen("libvulkan.so.1", RTLD_LAZY);
    return lib;
#endif
}

PFN_vkVoidFunction GetInstanceProc(void* module, const char* name)
{
    if (!module || !name)
        return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<PFN_vkVoidFunction>(GetProcAddress(static_cast<HMODULE>(module), name));
#else
    return reinterpret_cast<PFN_vkVoidFunction>(dlsym(module, name));
#endif
}

template<typename Fn>
bool LoadRequiredInstance(void* module, const char* name, Fn* out, std::string* err)
{
    const PFN_vkVoidFunction p = GetInstanceProc(module, name);
    if (!p)
    {
        if (err)
            *err = std::string("vk_loader: missing instance function ") + name;
        return false;
    }
    *out = reinterpret_cast<Fn>(p);
    return true;
}

template<typename Fn>
bool LoadRequiredDevice(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa, const char* name, Fn* out, std::string* err)
{
    const PFN_vkVoidFunction p = gdpa(dev, name);
    if (!p)
    {
        if (err)
            *err = std::string("vk_loader: missing device function ") + name;
        return false;
    }
    *out = reinterpret_cast<Fn>(p);
    return true;
}

template<typename Fn>
void LoadOptionalDevice(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa, const char* name, Fn* out)
{
    const PFN_vkVoidFunction p = gdpa(dev, name);
    *out = p ? reinterpret_cast<Fn>(p) : nullptr;
}

bool IsDepthStencilFormat(VkFormat fmt, bool* hasDepth, bool* hasStencil)
{
    switch (fmt)
    {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
        *hasDepth = true;
        *hasStencil = false;
        return true;
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        *hasDepth = true;
        *hasStencil = true;
        return true;
    case VK_FORMAT_S8_UINT:
        *hasDepth = false;
        *hasStencil = true;
        return true;
    default:
        return false;
    }
}

}  // namespace

bool VkFuncs::Load(VkDevice dev, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa, std::string* err)
{
    if (err)
        err->clear();

    if (dev == VK_NULL_HANDLE)
    {
        SetErr(err, "vk_loader: null VkDevice");
        return false;
    }
    if (phys == VK_NULL_HANDLE)
    {
        SetErr(err, "vk_loader: null VkPhysicalDevice");
        return false;
    }
    if (!gdpa)
    {
        SetErr(err, "vk_loader: null vkGetDeviceProcAddr");
        return false;
    }

    device = dev;
    physDevice = phys;
    getDeviceProcAddr = gdpa;

    // Resolve instance-level physical-device entry points directly from the
    // Vulkan loader module. No hidden VkInstance is created.
    void* module = LoadVulkanLibrary();
    if (!module)
    {
        SetErr(err, "vk_loader: unable to load vulkan-1.dll / libvulkan.so.1");
        return false;
    }

    if (!LoadRequiredInstance(module, "vkGetPhysicalDeviceProperties", &GetPhysicalDeviceProperties, err))
        return false;
    if (!LoadRequiredInstance(module, "vkGetPhysicalDeviceMemoryProperties", &GetPhysicalDeviceMemoryProperties, err))
        return false;
    if (!LoadRequiredInstance(module, "vkGetPhysicalDeviceFormatProperties", &GetPhysicalDeviceFormatProperties, err))
        return false;
    if (!LoadRequiredInstance(module, "vkGetPhysicalDeviceFeatures", &GetPhysicalDeviceFeatures, err))
        return false;

    GetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        GetInstanceProc(module, "vkGetPhysicalDeviceFeatures2"));

    // Required device functions.
    if (!LoadRequiredDevice(dev, gdpa, "vkCreateBuffer", &CreateBuffer, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyBuffer", &DestroyBuffer, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkGetBufferMemoryRequirements", &GetBufferMemoryRequirements, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkBindBufferMemory", &BindBufferMemory, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateImage", &CreateImage, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyImage", &DestroyImage, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkGetImageMemoryRequirements", &GetImageMemoryRequirements, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkBindImageMemory", &BindImageMemory, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateImageView", &CreateImageView, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyImageView", &DestroyImageView, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateSampler", &CreateSampler, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroySampler", &DestroySampler, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkAllocateMemory", &AllocateMemory, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkFreeMemory", &FreeMemory, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkMapMemory", &MapMemory, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkUnmapMemory", &UnmapMemory, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkFlushMappedMemoryRanges", &FlushMappedMemoryRanges, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkInvalidateMappedMemoryRanges", &InvalidateMappedMemoryRanges, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateShaderModule", &CreateShaderModule, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyShaderModule", &DestroyShaderModule, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateDescriptorSetLayout", &CreateDescriptorSetLayout, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyDescriptorSetLayout", &DestroyDescriptorSetLayout, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCreatePipelineLayout", &CreatePipelineLayout, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyPipelineLayout", &DestroyPipelineLayout, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCreateComputePipelines", &CreateComputePipelines, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyPipeline", &DestroyPipeline, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCreateDescriptorPool", &CreateDescriptorPool, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkDestroyDescriptorPool", &DestroyDescriptorPool, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkResetDescriptorPool", &ResetDescriptorPool, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkAllocateDescriptorSets", &AllocateDescriptorSets, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkUpdateDescriptorSets", &UpdateDescriptorSets, err)) return false;

    if (!LoadRequiredDevice(dev, gdpa, "vkCmdBindPipeline", &CmdBindPipeline, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdBindDescriptorSets", &CmdBindDescriptorSets, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdDispatch", &CmdDispatch, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdPipelineBarrier", &CmdPipelineBarrier, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdCopyBuffer", &CmdCopyBuffer, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdFillBuffer", &CmdFillBuffer, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdClearColorImage", &CmdClearColorImage, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdCopyImage", &CmdCopyImage, err)) return false;
    if (!LoadRequiredDevice(dev, gdpa, "vkCmdCopyImageToBuffer", &CmdCopyImageToBuffer, err)) return false;

    // Optional device functions.
    LoadOptionalDevice(dev, gdpa, "vkCreateQueryPool", &CreateQueryPool);
    LoadOptionalDevice(dev, gdpa, "vkDestroyQueryPool", &DestroyQueryPool);
    LoadOptionalDevice(dev, gdpa, "vkCmdResetQueryPool", &CmdResetQueryPool);
    LoadOptionalDevice(dev, gdpa, "vkCmdWriteTimestamp", &CmdWriteTimestamp);
    LoadOptionalDevice(dev, gdpa, "vkGetQueryPoolResults", &GetQueryPoolResults);

    // Core 1.0 physical device metadata.
    props = {};
    GetPhysicalDeviceProperties(phys, &props);
    apiVersion = props.apiVersion;

    minUboAlign = props.limits.minUniformBufferOffsetAlignment;
    if (minUboAlign < static_cast<VkDeviceSize>(16))
        minUboAlign = 16;
    maxUboRange = props.limits.maxUniformBufferRange;
    if (maxUboRange == 0)
        maxUboRange = 16384;

    memProps = {};
    GetPhysicalDeviceMemoryProperties(phys, &memProps);

    VkPhysicalDeviceFeatures features = {};
    GetPhysicalDeviceFeatures(phys, &features);
    hwInt16 = features.shaderInt16 != VK_FALSE;
    hwStorageWriteNoFmt = features.shaderStorageImageWriteWithoutFormat != VK_FALSE;
    hwStorageReadNoFmt = features.shaderStorageImageReadWithoutFormat != VK_FALSE;

    // Extended feature queries only when the implementation supports them.
    if (apiVersion >= VK_API_VERSION_1_1)
    {
        if (!GetPhysicalDeviceFeatures2)
        {
            SetErr(err, "vk_loader: missing instance function vkGetPhysicalDeviceFeatures2");
            return false;
        }

        VkPhysicalDeviceFeatures2 f2 = {};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

        VkPhysicalDeviceVulkan12Features f12 = {};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

        VkPhysicalDeviceVulkan13Features f13 = {};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dotKhr = {};
        dotKhr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;

        void* chain = nullptr;
        if (apiVersion >= VK_API_VERSION_1_3)
        {
            // 1.3 core replaces the KHR integer dot product struct.
            f13.pNext = chain;
            chain = &f13;
        }
        else if (apiVersion >= VK_API_VERSION_1_2)
        {
            // 1.2 exposes integer dot product only via the KHR extension struct.
            dotKhr.pNext = chain;
            chain = &dotKhr;
        }
        if (apiVersion >= VK_API_VERSION_1_2)
        {
            f12.pNext = chain;
            chain = &f12;
        }
        f2.pNext = chain;

        GetPhysicalDeviceFeatures2(phys, &f2);

        if (apiVersion >= VK_API_VERSION_1_2)
        {
            hwFloat16 = f12.shaderFloat16 != VK_FALSE;
            hwInt8 = f12.shaderInt8 != VK_FALSE;
            hwSeparateDepthStencil = f12.separateDepthStencilLayouts != VK_FALSE;
        }
        if (apiVersion >= VK_API_VERSION_1_3)
            hwIntDotProduct = f13.shaderIntegerDotProduct != VK_FALSE;
        else if (apiVersion >= VK_API_VERSION_1_2)
            hwIntDotProduct = dotKhr.shaderIntegerDotProduct != VK_FALSE;
    }

    return true;
}

uint32_t VkFuncs::FindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred) const
{
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    {
        if ((typeBits & (1u << i)) == 0)
            continue;
        const VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
        if ((flags & required) != required)
            continue;
        if (preferred == 0 || (flags & preferred) == preferred)
            return i;
        if (fallback == UINT32_MAX)
            fallback = i;
    }
    return fallback;
}

bool VkFuncs::FormatSupportsStorageImage(VkFormat fmt) const
{
    if (!GetPhysicalDeviceFormatProperties || physDevice == VK_NULL_HANDLE)
        return false;
    VkFormatProperties fp = {};
    GetPhysicalDeviceFormatProperties(physDevice, fmt, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

bool VkFuncs::FormatSupportsSampledImage(VkFormat fmt) const
{
    if (!GetPhysicalDeviceFormatProperties || physDevice == VK_NULL_HANDLE)
        return false;
    VkFormatProperties fp = {};
    GetPhysicalDeviceFormatProperties(physDevice, fmt, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
}

VkDeviceSize VkFuncs::AlignUbo(VkDeviceSize sz) const
{
    const VkDeviceSize align = minUboAlign != 0 ? minUboAlign : 16;
    return ((sz + align - 1) / align) * align;
}

bool CreateBuffer(const VkFuncs& vk, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkMemoryPropertyFlags reqMem, VkMemoryPropertyFlags prefMem,
                  bool mapPersistent, VkBuf* out, std::string* err)
{
    if (!out)
    {
        SetErr(err, "vk_loader: null VkBuf out");
        return false;
    }
    *out = VkBuf{};
    if (vk.device == VK_NULL_HANDLE || !vk.CreateBuffer || !vk.GetBufferMemoryRequirements ||
        !vk.AllocateMemory || !vk.BindBufferMemory || !vk.DestroyBuffer || !vk.FreeMemory)
    {
        SetErr(err, "vk_loader: VkFuncs not loaded");
        return false;
    }
    if (size == 0)
    {
        SetErr(err, "vk_loader: zero-size buffer");
        return false;
    }

    VkBufferCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkResult res = vk.CreateBuffer(vk.device, &ci, nullptr, &out->buf);
    if (res != VK_SUCCESS)
    {
        if (err)
            *err = ResultErr("vkCreateBuffer", res);
        *out = VkBuf{};
        return false;
    }

    VkMemoryRequirements req = {};
    vk.GetBufferMemoryRequirements(vk.device, out->buf, &req);

    const uint32_t typeIndex = vk.FindMemoryType(req.memoryTypeBits, reqMem, prefMem);
    if (typeIndex == UINT32_MAX)
    {
        vk.DestroyBuffer(vk.device, out->buf, nullptr);
        *out = VkBuf{};
        SetErr(err, "vk_loader: no suitable memory type for buffer");
        return false;
    }

    VkMemoryAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = typeIndex;

    res = vk.AllocateMemory(vk.device, &ai, nullptr, &out->mem);
    if (res != VK_SUCCESS)
    {
        vk.DestroyBuffer(vk.device, out->buf, nullptr);
        if (err)
            *err = ResultErr("vkAllocateMemory", res);
        *out = VkBuf{};
        return false;
    }

    res = vk.BindBufferMemory(vk.device, out->buf, out->mem, 0);
    if (res != VK_SUCCESS)
    {
        vk.DestroyBuffer(vk.device, out->buf, nullptr);
        vk.FreeMemory(vk.device, out->mem, nullptr);
        if (err)
            *err = ResultErr("vkBindBufferMemory", res);
        *out = VkBuf{};
        return false;
    }

    out->size = size;
    out->coherent = typeIndex < vk.memProps.memoryTypeCount &&
                    (vk.memProps.memoryTypes[typeIndex].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    if (mapPersistent)
    {
        if (!vk.MapMemory)
        {
            vk.DestroyBuffer(vk.device, out->buf, nullptr);
            vk.FreeMemory(vk.device, out->mem, nullptr);
            SetErr(err, "vk_loader: vkMapMemory not loaded");
            *out = VkBuf{};
            return false;
        }
        res = vk.MapMemory(vk.device, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped);
        if (res != VK_SUCCESS)
        {
            vk.DestroyBuffer(vk.device, out->buf, nullptr);
            vk.FreeMemory(vk.device, out->mem, nullptr);
            if (err)
                *err = ResultErr("vkMapMemory", res);
            *out = VkBuf{};
            return false;
        }
    }

    return true;
}

void DestroyBuffer(const VkFuncs& vk, VkBuf* b)
{
    if (!b)
        return;
    if (vk.device != VK_NULL_HANDLE)
    {
        if (b->mapped && b->mem != VK_NULL_HANDLE && vk.UnmapMemory)
            vk.UnmapMemory(vk.device, b->mem);
        if (b->buf != VK_NULL_HANDLE && vk.DestroyBuffer)
            vk.DestroyBuffer(vk.device, b->buf, nullptr);
        if (b->mem != VK_NULL_HANDLE && vk.FreeMemory)
            vk.FreeMemory(vk.device, b->mem, nullptr);
    }
    *b = VkBuf{};
}

bool CreateImage2D(const VkFuncs& vk, uint32_t w, uint32_t h, VkFormat fmt,
                   VkImageUsageFlags usage, VkImg* out, std::string* err)
{
    if (!out)
    {
        SetErr(err, "vk_loader: null VkImg out");
        return false;
    }
    *out = VkImg{};
    if (vk.device == VK_NULL_HANDLE || !vk.CreateImage || !vk.GetImageMemoryRequirements ||
        !vk.AllocateMemory || !vk.BindImageMemory || !vk.CreateImageView || !vk.DestroyImage ||
        !vk.DestroyImageView || !vk.FreeMemory)
    {
        SetErr(err, "vk_loader: VkFuncs not loaded");
        return false;
    }
    if (w == 0 || h == 0 || fmt == VK_FORMAT_UNDEFINED)
    {
        SetErr(err, "vk_loader: invalid image parameters");
        return false;
    }

    out->format = fmt;
    out->width = w;
    out->height = h;
    out->layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent.width = w;
    ci.extent.height = h;
    ci.extent.depth = 1;
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult res = vk.CreateImage(vk.device, &ci, nullptr, &out->img);
    if (res != VK_SUCCESS)
    {
        if (err)
            *err = ResultErr("vkCreateImage", res);
        *out = VkImg{};
        return false;
    }

    VkMemoryRequirements req = {};
    vk.GetImageMemoryRequirements(vk.device, out->img, &req);

    const uint32_t typeIndex = vk.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (typeIndex == UINT32_MAX)
    {
        vk.DestroyImage(vk.device, out->img, nullptr);
        *out = VkImg{};
        SetErr(err, "vk_loader: no device-local memory type for image");
        return false;
    }

    VkMemoryAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = typeIndex;

    res = vk.AllocateMemory(vk.device, &ai, nullptr, &out->mem);
    if (res != VK_SUCCESS)
    {
        vk.DestroyImage(vk.device, out->img, nullptr);
        if (err)
            *err = ResultErr("vkAllocateMemory", res);
        *out = VkImg{};
        return false;
    }

    res = vk.BindImageMemory(vk.device, out->img, out->mem, 0);
    if (res != VK_SUCCESS)
    {
        vk.DestroyImage(vk.device, out->img, nullptr);
        vk.FreeMemory(vk.device, out->mem, nullptr);
        if (err)
            *err = ResultErr("vkBindImageMemory", res);
        *out = VkImg{};
        return false;
    }

    bool hasDepth = false;
    bool hasStencil = false;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (IsDepthStencilFormat(fmt, &hasDepth, &hasStencil))
    {
        aspect = 0;
        if (hasDepth)
            aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
        if (hasStencil)
            aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }

    VkImageViewCreateInfo vi = {};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    vi.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    vi.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    vi.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    vi.subresourceRange.aspectMask = aspect;
    vi.subresourceRange.baseMipLevel = 0;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.baseArrayLayer = 0;
    vi.subresourceRange.layerCount = 1;

    res = vk.CreateImageView(vk.device, &vi, nullptr, &out->view);
    if (res != VK_SUCCESS)
    {
        vk.DestroyImage(vk.device, out->img, nullptr);
        vk.FreeMemory(vk.device, out->mem, nullptr);
        if (err)
            *err = ResultErr("vkCreateImageView", res);
        *out = VkImg{};
        return false;
    }

    return true;
}

void DestroyImage2D(const VkFuncs& vk, VkImg* img)
{
    if (!img)
        return;
    if (vk.device != VK_NULL_HANDLE)
    {
        if (img->view != VK_NULL_HANDLE && vk.DestroyImageView)
            vk.DestroyImageView(vk.device, img->view, nullptr);
        if (img->img != VK_NULL_HANDLE && vk.DestroyImage)
            vk.DestroyImage(vk.device, img->img, nullptr);
        if (img->mem != VK_NULL_HANDLE && vk.FreeMemory)
            vk.FreeMemory(vk.device, img->mem, nullptr);
    }
    *img = VkImg{};
}

}  // namespace fsr411::vk
