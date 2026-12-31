// SPDX-License-Identifier: MIT
// FFX 2.4 format/usage -> Vulkan mapping, FFX resource state -> Vulkan layout
// mapping, and core Vulkan 1.0 barrier helpers.
#include "vk_formats.h"

#include "ffx_api_types.h"

namespace fsr411::vk {
namespace {

void SetErr(std::string* err, const char* msg)
{
    if (err)
        *err = msg;
}

void SetFormatErr(std::string* err, const char* what, uint32_t ffxFormat)
{
    if (err)
        *err = std::string("vk_formats: ") + what + " " + std::to_string(ffxFormat);
}

inline bool HasUsage(uint32_t usage, FfxApiResourceUsage bit)
{
    return (usage & static_cast<uint32_t>(bit)) != 0;
}

inline bool HasState(uint32_t state, FfxApiResourceState bit)
{
    return (state & static_cast<uint32_t>(bit)) != 0;
}

}  // namespace

bool IsSupportedDepthFormat(uint32_t ffxFormat)
{
    switch (ffxFormat)
    {
    case FFX_API_SURFACE_FORMAT_R32_FLOAT:
    case FFX_API_SURFACE_FORMAT_R32_UINT:
    case FFX_API_SURFACE_FORMAT_R16_UNORM:
    case FFX_API_SURFACE_FORMAT_R32_TYPELESS:
    case FFX_API_SURFACE_FORMAT_R16_TYPELESS:
        return true;
    default:
        return false;
    }
}

bool ResolveFfxFormat(uint32_t ffxFormat, uint32_t ffxUsage, bool forStorageWrite,
                      bool separateDepthStencil, ResolvedFormat* out, std::string* err)
{
    if (!out)
    {
        SetErr(err, "vk_formats: ResolveFfxFormat called with null output");
        return false;
    }
    if (err)
        err->clear();

    const bool depthTarget = HasUsage(ffxUsage, FFX_API_RESOURCE_USAGE_DEPTHTARGET);
    const bool stencilTarget = HasUsage(ffxUsage, FFX_API_RESOURCE_USAGE_STENCILTARGET);

    ResolvedFormat rf;

    if (depthTarget)
    {
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        bool hasStencil = false;

        switch (ffxFormat)
        {
        case FFX_API_SURFACE_FORMAT_R32_FLOAT:
        case FFX_API_SURFACE_FORMAT_R32_TYPELESS:
            if (stencilTarget)
            {
                fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
                hasStencil = true;
            }
            else
            {
                fmt = VK_FORMAT_D32_SFLOAT;
            }
            break;

        case FFX_API_SURFACE_FORMAT_R32_UINT:
            // SDK 2.4 maps D24_UNORM_S8_UINT / X8_D24_UNORM_PACK32 -> R32_UINT.
            fmt = VK_FORMAT_D24_UNORM_S8_UINT;
            hasStencil = true;
            break;

        case FFX_API_SURFACE_FORMAT_R16_UNORM:
        case FFX_API_SURFACE_FORMAT_R16_TYPELESS:
            if (stencilTarget)
            {
                fmt = VK_FORMAT_D16_UNORM_S8_UINT;
                hasStencil = true;
            }
            else
            {
                fmt = VK_FORMAT_D16_UNORM;
            }
            break;

        default:
            SetFormatErr(err, "unsupported FFX depth format", ffxFormat);
            return false;
        }

        rf.imageFormat = fmt;
        rf.viewFormat = fmt;
        rf.viewAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (hasStencil && !separateDepthStencil)
            rf.barrierAspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        else
            rf.barrierAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        rf.isDepth = true;
        rf.isSrgb = false;

        *out = rf;
        return true;
    }

    // Non-depth color/float/unorm/uint formats (reverse of SDK 2.4
    // ffxApiGetSurfaceFormatVK, plus typeless aliases).
    VkFormat imageFormat = VK_FORMAT_UNDEFINED;
    bool isSrgb = false;

    switch (ffxFormat)
    {
    case FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT:
    case FFX_API_SURFACE_FORMAT_R32G32B32A32_TYPELESS:
        imageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R32G32B32A32_UINT:
        imageFormat = VK_FORMAT_R32G32B32A32_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R32G32B32_FLOAT:
        imageFormat = VK_FORMAT_R32G32B32_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT:
    case FFX_API_SURFACE_FORMAT_R16G16B16A16_TYPELESS:
        imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R32G32_FLOAT:
    case FFX_API_SURFACE_FORMAT_R32G32_TYPELESS:
        imageFormat = VK_FORMAT_R32G32_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R32_UINT:
        imageFormat = VK_FORMAT_R32_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM:
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_TYPELESS:
        imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_SNORM:
        imageFormat = VK_FORMAT_R8G8B8A8_SNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB:
        imageFormat = VK_FORMAT_R8G8B8A8_SRGB;
        isSrgb = true;
        break;
    case FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM:
    case FFX_API_SURFACE_FORMAT_B8G8R8A8_TYPELESS:
        imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
        break;
    case FFX_API_SURFACE_FORMAT_B8G8R8A8_SRGB:
        imageFormat = VK_FORMAT_B8G8R8A8_SRGB;
        isSrgb = true;
        break;
    case FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT:
        imageFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        break;
    case FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM:
    case FFX_API_SURFACE_FORMAT_R10G10B10A2_TYPELESS:
        imageFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        break;
    case FFX_API_SURFACE_FORMAT_R16G16_FLOAT:
    case FFX_API_SURFACE_FORMAT_R16G16_TYPELESS:
        imageFormat = VK_FORMAT_R16G16_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R16G16_UINT:
        imageFormat = VK_FORMAT_R16G16_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R16G16_SINT:
        imageFormat = VK_FORMAT_R16G16_SINT;
        break;
    case FFX_API_SURFACE_FORMAT_R16_FLOAT:
        imageFormat = VK_FORMAT_R16_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R16_UINT:
        imageFormat = VK_FORMAT_R16_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R16_UNORM:
    case FFX_API_SURFACE_FORMAT_R16_TYPELESS:
        imageFormat = VK_FORMAT_R16_UNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R16_SNORM:
        imageFormat = VK_FORMAT_R16_SNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R8_UNORM:
    case FFX_API_SURFACE_FORMAT_R8_TYPELESS:
        imageFormat = VK_FORMAT_R8_UNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R8_UINT:
        imageFormat = VK_FORMAT_R8_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R8G8_UNORM:
    case FFX_API_SURFACE_FORMAT_R8G8_TYPELESS:
        imageFormat = VK_FORMAT_R8G8_UNORM;
        break;
    case FFX_API_SURFACE_FORMAT_R8G8_UINT:
        imageFormat = VK_FORMAT_R8G8_UINT;
        break;
    case FFX_API_SURFACE_FORMAT_R32_FLOAT:
    case FFX_API_SURFACE_FORMAT_R32_TYPELESS:
        imageFormat = VK_FORMAT_R32_SFLOAT;
        break;
    case FFX_API_SURFACE_FORMAT_R9G9B9E5_SHAREDEXP:
        imageFormat = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        break;
    default:
        SetFormatErr(err, "unsupported FFX surface format", ffxFormat);
        return false;
    }

    VkFormat viewFormat = imageFormat;
    if (isSrgb && forStorageWrite)
    {
        viewFormat = (imageFormat == VK_FORMAT_R8G8B8A8_SRGB) ? VK_FORMAT_R8G8B8A8_UNORM
                                                             : VK_FORMAT_B8G8R8A8_UNORM;
    }

    rf.imageFormat = imageFormat;
    rf.viewFormat = viewFormat;
    rf.viewAspect = VK_IMAGE_ASPECT_COLOR_BIT;
    rf.barrierAspect = VK_IMAGE_ASPECT_COLOR_BIT;
    rf.isDepth = false;
    rf.isSrgb = isSrgb;

    *out = rf;
    return true;
}

bool ResolveDepthFormat(uint32_t ffxFormat, uint32_t ffxUsage, bool separateDepthStencil,
                        ResolvedFormat* out, std::string* err)
{
    if (!IsSupportedDepthFormat(ffxFormat))
    {
        SetFormatErr(err, "unsupported FFX depth format", ffxFormat);
        return false;
    }
    return ResolveFfxFormat(ffxFormat,
                            ffxUsage | static_cast<uint32_t>(FFX_API_RESOURCE_USAGE_DEPTHTARGET),
                            /*forStorageWrite=*/false, separateDepthStencil, out, err);
}

VkStateInfo FfxStateToVk(uint32_t ffxState, bool isDepth)
{
    const VkImageLayout readOnlyLayout = isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (HasState(ffxState, FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        info.stageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        info.accessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        return info;
    }

    if (HasState(ffxState, FFX_API_RESOURCE_STATE_RENDER_TARGET))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        info.stageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        info.accessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        return info;
    }

    if (HasState(ffxState, FFX_API_RESOURCE_STATE_PRESENT))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        info.stageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        info.accessMask = 0;
        return info;
    }

    if (HasState(ffxState, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_GENERAL;
        info.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        info.accessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        return info;
    }

    if (HasState(ffxState, FFX_API_RESOURCE_STATE_COPY_DEST))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        info.stageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.accessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        return info;
    }

    const bool copySrc = HasState(ffxState, FFX_API_RESOURCE_STATE_COPY_SRC);
    const bool computeRead = HasState(ffxState, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    const bool pixelRead = HasState(ffxState, FFX_API_RESOURCE_STATE_PIXEL_READ);

    if (copySrc && computeRead)
    {
        // FFX_API_RESOURCE_STATE_GENERIC_READ = COPY_SRC | COMPUTE_READ.
        VkStateInfo info;
        info.layout = readOnlyLayout;
        info.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.accessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        return info;
    }

    if (copySrc)
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        info.stageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.accessMask = VK_ACCESS_TRANSFER_READ_BIT;
        return info;
    }

    if (pixelRead && computeRead)
    {
        // FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ = PIXEL_READ | COMPUTE_READ.
        VkStateInfo info;
        info.layout = readOnlyLayout;
        info.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        info.accessMask = VK_ACCESS_SHADER_READ_BIT;
        return info;
    }

    if (computeRead)
    {
        VkStateInfo info;
        info.layout = readOnlyLayout;
        info.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        info.accessMask = VK_ACCESS_SHADER_READ_BIT;
        return info;
    }

    if (pixelRead)
    {
        VkStateInfo info;
        info.layout = readOnlyLayout;
        info.stageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        info.accessMask = VK_ACCESS_SHADER_READ_BIT;
        return info;
    }

    // FFX_API_RESOURCE_STATE_COMMON, zero, or any unhandled combination.
    VkStateInfo info;
    info.layout = VK_IMAGE_LAYOUT_GENERAL;
    info.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    info.accessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    return info;
}

VkStateInfo FfxStateToVkSrc(uint32_t ffxState, bool isDepth)
{
    if (HasState(ffxState, FFX_API_RESOURCE_STATE_PRESENT))
    {
        VkStateInfo info;
        info.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        info.stageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        info.accessMask = 0;
        return info;
    }
    return FfxStateToVk(ffxState, isDepth);
}

VkImageTransition PlanStateTransition(uint32_t fromState, uint32_t toState, bool isDepth)
{
    const VkStateInfo src = FfxStateToVkSrc(fromState, isDepth);
    const VkStateInfo dst = FfxStateToVk(toState, isDepth);

    VkImageTransition t;
    t.oldLayout = src.layout;
    t.newLayout = dst.layout;
    t.srcStage = src.stageMask;
    t.srcAccess = src.accessMask;
    t.dstStage = dst.stageMask;
    t.dstAccess = dst.accessMask;
    return t;
}

void CmdImageBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkImage img,
                     VkImageAspectFlags aspect,
                     VkImageLayout oldLayout, VkImageLayout newLayout,
                     VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                     VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
{
    if (!vk.CmdPipelineBarrier || cmd == VK_NULL_HANDLE || img == VK_NULL_HANDLE)
        return;
    if (oldLayout == newLayout && srcAccess == 0 && dstAccess == 0)
        return;

    if (srcStage == 0)
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (dstStage == 0)
        dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    VkImageMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.pNext = nullptr;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = img;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    vk.CmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void CmdBufferBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkBuffer buf,
                      VkDeviceSize offset, VkDeviceSize size,
                      VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                      VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
{
    if (!vk.CmdPipelineBarrier || cmd == VK_NULL_HANDLE || buf == VK_NULL_HANDLE)
        return;

    if (srcStage == 0)
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (dstStage == 0)
        dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    VkBufferMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.pNext = nullptr;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buf;
    barrier.offset = offset;
    barrier.size = size;

    vk.CmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void CmdComputeBufferBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkBuffer buf)
{
    CmdBufferBarrier(vk, cmd, buf, 0, VK_WHOLE_SIZE,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void CmdComputeImageBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkImage img,
                            VkImageAspectFlags aspect,
                            VkImageLayout oldLayout, VkImageLayout newLayout)
{
    VkAccessFlags srcAccess = 0;
    switch (oldLayout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        srcAccess = 0;
        break;
    case VK_IMAGE_LAYOUT_GENERAL:
        srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        srcAccess = VK_ACCESS_SHADER_READ_BIT;
        break;
    default:
        srcAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        break;
    }

    VkAccessFlags dstAccess = 0;
    switch (newLayout)
    {
    case VK_IMAGE_LAYOUT_GENERAL:
        dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        dstAccess = VK_ACCESS_SHADER_READ_BIT;
        break;
    default:
        dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        break;
    }

    CmdImageBarrier(vk, cmd, img, aspect, oldLayout, newLayout,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, srcAccess,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstAccess);
}

}  // namespace fsr411::vk
