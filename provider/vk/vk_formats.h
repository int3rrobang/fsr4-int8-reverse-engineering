// SPDX-License-Identifier: MIT
// FFX 2.4 surface format / resource usage -> Vulkan format + aspect mapping,
// FfxApiResourceState -> VkImageLayout / stage / access mapping, and
// core Vulkan 1.0 barrier helpers (no synchronization2 dependency).
#ifndef FSR411_VK_FORMATS_H
#define FSR411_VK_FORMATS_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "vk_loader.h"

namespace fsr411::vk {

// Result of mapping an FFX surface format + usage to Vulkan formats/aspects.
struct ResolvedFormat
{
    VkFormat imageFormat = VK_FORMAT_UNDEFINED;                     // actual image format (may be depth or sRGB)
    VkFormat viewFormat = VK_FORMAT_UNDEFINED;                      // format for VkImageView (sRGB -> UNORM for storage)
    VkImageAspectFlags viewAspect = VK_IMAGE_ASPECT_COLOR_BIT;      // DEPTH only for sampled depth(+stencil)
    VkImageAspectFlags barrierAspect = VK_IMAGE_ASPECT_COLOR_BIT;   // DEPTH|STENCIL for combined depth+stencil barriers
    bool isDepth = false;
    bool isSrgb = false;
};

// True when ffxFormat can be resolved as a depth format (R32_FLOAT, R32_UINT,
// R16_UNORM, R32_TYPELESS, R16_TYPELESS).
bool IsSupportedDepthFormat(uint32_t ffxFormat);

// Maps FFX 2.4 surface format + usage flags to Vulkan image/view formats and
// aspects. `forStorageWrite` selects the linear UNORM view format for sRGB
// images used as storage targets. `separateDepthStencil` selects DEPTH-only
// barriers for combined depth+stencil formats when the device supports
// separate depth/stencil layouts.
bool ResolveFfxFormat(uint32_t ffxFormat, uint32_t ffxUsage, bool forStorageWrite,
                      bool separateDepthStencil, ResolvedFormat* out, std::string* err);

// Depth-resource wrapper: requires a supported depth format and forces depth
// target semantics even when the caller forgot FFX_API_RESOURCE_USAGE_DEPTHTARGET.
bool ResolveDepthFormat(uint32_t ffxFormat, uint32_t ffxUsage, bool separateDepthStencil,
                        ResolvedFormat* out, std::string* err);

// Destination-side transition info for an FFX resource state.
// PRESENT maps to PRESENT_SRC_KHR with BOTTOM_OF_PIPE_BIT and zero access.
struct VkStateInfo
{
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags stageMask = 0;
    VkAccessFlags accessMask = 0;
};

// Maps an FFX resource state to layout + stage/access masks for the
// destination (consumer) side of a barrier. Never adds graphics-stage bits
// unless the FFX state explicitly requests pixel/RT/depth usage.
VkStateInfo FfxStateToVk(uint32_t ffxState, bool isDepth);

// Source-side (producer) variant of FfxStateToVk. Identical except PRESENT
// maps to TOP_OF_PIPE_BIT with zero access, as required when transitioning a
// swapchain image away from PRESENT_SRC_KHR.
VkStateInfo FfxStateToVkSrc(uint32_t ffxState, bool isDepth);

// Complete transition plan between two FFX resource states (e.g. moving an
// imported resource into a working state and restoring it afterwards).
struct VkImageTransition
{
    VkImageLayout oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkAccessFlags srcAccess = 0;
    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    VkAccessFlags dstAccess = 0;
};

VkImageTransition PlanStateTransition(uint32_t fromState, uint32_t toState, bool isDepth);

// Core 1.0 image memory barrier. Uses VK_QUEUE_FAMILY_IGNORED and a single
// mip level / array layer. No-op when layout and both access masks are
// unchanged (oldLayout == newLayout, srcAccess == 0, dstAccess == 0).
void CmdImageBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkImage img,
                     VkImageAspectFlags aspect,
                     VkImageLayout oldLayout, VkImageLayout newLayout,
                     VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                     VkPipelineStageFlags dstStage, VkAccessFlags dstAccess);

// Core 1.0 buffer memory barrier. Uses VK_QUEUE_FAMILY_IGNORED.
void CmdBufferBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkBuffer buf,
                      VkDeviceSize offset, VkDeviceSize size,
                      VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                      VkPipelineStageFlags dstStage, VkAccessFlags dstAccess);

// Compute-to-compute full-buffer barrier:
// SHADER_WRITE -> SHADER_READ | SHADER_WRITE at COMPUTE_SHADER_BIT, VK_WHOLE_SIZE.
void CmdComputeBufferBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkBuffer buf);

// Compute-to-compute image layout/hazard barrier. Infers access masks from
// old/new layouts:
//   old GENERAL -> SHADER_WRITE, SHADER_READ_ONLY -> SHADER_READ, UNDEFINED -> 0
//   new GENERAL -> SHADER_READ | SHADER_WRITE, SHADER_READ_ONLY -> SHADER_READ
void CmdComputeImageBarrier(const VkFuncs& vk, VkCommandBuffer cmd, VkImage img,
                            VkImageAspectFlags aspect,
                            VkImageLayout oldLayout, VkImageLayout newLayout);

}  // namespace fsr411::vk

#endif  // FSR411_VK_FORMATS_H
