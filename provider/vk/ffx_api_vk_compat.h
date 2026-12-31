// SPDX-License-Identifier: MIT
// Clean-room FFX API Vulkan compatibility header.
//
// Supplies the FFX API 2.4 Vulkan backend descriptors and upscale descriptors
// that SDK 2.0.0 (FidelityFX-SDK_WithFSR4_int8) lacks, while deferring to the
// SDK's own definitions when compiled against SDK 2.4.0 headers.
//
// Include <vulkan/vulkan_core.h> (or <vulkan/vulkan.h>) before this header
// when the Vulkan descriptors are needed. This header never includes Vulkan
// itself, so D3D12 translation units can include it safely: Vulkan-dependent
// declarations are guarded by VK_VERSION_1_0.
//
// When compiling against SDK 2.4, include this header in place of the SDK's
// vk/ffx_api_vk.h. If vk/ffx_api_vk.h was already included, this header
// detects it through FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED
// and skips its own Vulkan declarations.
#ifndef FSR411_FFX_API_VK_COMPAT_H
#define FSR411_FFX_API_VK_COMPAT_H

#include <stdint.h>

#include "ffx_api.h"
#include "ffx_api_types.h"
#include "ffx_upscale.h"

// SDK 2.4 introduced the backend descriptor IDs (FFX_API_BACKEND_MASK) and the
// constant-buffer allocation callback types. Capture that before synthesizing
// any fallback macros below.
#if defined(FFX_API_BACKEND_MASK)
#define FSR411_FFX_API_VK_COMPAT_SDK24 1
#endif

#ifndef FSR411_FFX_API_VK_COMPAT_SDK24
// SDK 2.0's ffx_api_types.h has no constant-buffer allocation callback types,
// but the SDK 2.4 ffxCreateBackendVKAllocationCallbacksDesc ABI references them.
typedef struct FfxApiConstantBufferAllocation
{
    struct FfxApiResource resource;  // The resource representing the constant buffer resource.
    uint64_t              handle;    // The binding handle for the constant buffer.
} FfxApiConstantBufferAllocation;

typedef FfxApiConstantBufferAllocation (*FfxApiConstantBufferAllocator)(void* data, const uint64_t dataSize);
#endif

// ---- Backend descriptor IDs (SDK 2.4 ffx_api.h) ----
#ifndef FFX_API_BACKEND_MASK
#define FFX_API_BACKEND_MASK 0xff000000u
#endif

#ifndef FFX_API_BACKEND_ID_VK
#define FFX_API_BACKEND_ID_VK 0x01000000u
#endif

#ifndef FFX_API_MAKE_BACKEND_SUB_ID
#define FFX_API_MAKE_BACKEND_SUB_ID(backendId, subversion) ((backendId & FFX_API_BACKEND_MASK) | (subversion & ~FFX_API_BACKEND_MASK))
#endif

// ---- Effect descriptor helpers (SDK 2.4 ffx_api.h) ----
#ifndef FFX_API_EFFECT_MASK
#define FFX_API_EFFECT_MASK 0x00ff0000u
#endif

#ifndef FFX_API_EFFECT_ID_UPSCALE
#define FFX_API_EFFECT_ID_UPSCALE 0x00010000u
#endif

#ifndef FFX_API_MAKE_EFFECT_SUB_ID
#define FFX_API_MAKE_EFFECT_SUB_ID(effectId, subversion) ((effectId & FFX_API_EFFECT_MASK) | (subversion & ~FFX_API_EFFECT_MASK))
#endif

// Resource state/usage constants (FFX_API_RESOURCE_STATE_PRESENT,
// FFX_API_RESOURCE_STATE_RENDER_TARGET, FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT,
// FFX_API_RESOURCE_USAGE_STENCILTARGET, FFX_API_RESOURCE_USAGE_ARRAYVIEW) are
// enumerators of FfxApiResourceState / FfxApiResourceUsage in both SDK 2.0 and
// SDK 2.4 ffx_api_types.h. They are deliberately not redefined as macros here:
// a same-named macro would shadow the enumerator and break typed uses such as
// `FfxApiResourceState s = FFX_API_RESOURCE_STATE_PRESENT;`.

// ---- Upscaler version (SDK 2.4 ffx_upscale.h) ----
#ifndef FFX_UPSCALER_MAKE_VERSION
#define FFX_UPSCALER_MAKE_VERSION(major, minor, patch) (((major) << 22) | ((minor) << 12) | (patch))
#endif

#ifndef FFX_UPSCALER_VERSION_MAJOR
#define FFX_UPSCALER_VERSION_MAJOR 4
#endif

#ifndef FFX_UPSCALER_VERSION_MINOR
#define FFX_UPSCALER_VERSION_MINOR 1
#endif

#ifndef FFX_UPSCALER_VERSION_PATCH
#define FFX_UPSCALER_VERSION_PATCH 2
#endif

#ifndef FFX_UPSCALER_VERSION
#define FFX_UPSCALER_VERSION FFX_UPSCALER_MAKE_VERSION(FFX_UPSCALER_VERSION_MAJOR, FFX_UPSCALER_VERSION_MINOR, FFX_UPSCALER_VERSION_PATCH)
#endif

// ---- Version override descriptor (SDK 2.0 and 2.4 ffx_api.h) ----
#ifndef FFX_API_DESC_TYPE_OVERRIDE_VERSION
#define FFX_API_DESC_TYPE_OVERRIDE_VERSION 0x00000005u
struct ffxOverrideVersion
{
    ffxApiHeader header;
    uint64_t     versionId;
};
#endif

// ---- Upscale context version descriptor (SDK 2.4 ffx_upscale.h) ----
#ifndef FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION FFX_API_MAKE_EFFECT_SUB_ID(FFX_API_EFFECT_ID_UPSCALE, 0x0b)
struct ffxCreateContextDescUpscaleVersion
{
    ffxCreateContextDescHeader header;
    uint32_t                   version;
};
#endif

// ---- Upscale resource requirements query (SDK 2.0 and 2.4 ffx_upscale.h) ----
#ifndef FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS
#define FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS 0x0001000au

enum FfxApiQueryResourceIdentifiers
{
    FFX_API_QUERY_RESOURCE_INPUT_COLOR                   = (1 << 0),
    FFX_API_QUERY_RESOURCE_INPUT_DEPTH                   = (1 << 1),
    FFX_API_QUERY_RESOURCE_INPUT_MV                      = (1 << 2),
    FFX_API_QUERY_RESOURCE_INPUT_EXPOSURE                = (1 << 3),
    FFX_API_QUERY_RESOURCE_INPUT_REACTIVEMASK            = (1 << 4),
    FFX_API_QUERY_RESOURCE_INPUT_TRANSPARENCYCOMPOSITION = (1 << 5),
};

struct ffxQueryDescUpscaleGetResourceRequirements
{
    ffxQueryDescHeader header;
    uint64_t           required_resources;
    uint64_t           optional_resources;
};
#endif

// ---------------------------------------------------------------------------
// Vulkan backend descriptors (SDK 2.4 vk/ffx_api_vk.h)
// ---------------------------------------------------------------------------
// SDK 2.4's ffx_api_vk.h has no include guard and defines
// FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED before its structs.
// If it was included first, reuse its declarations instead of redefining them.
#if !defined(FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED)
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED 0x00000003u
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK FFX_API_MAKE_BACKEND_SUB_ID(FFX_API_BACKEND_ID_VK, 0x03)
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_ALLOCATION_CALLBACKS FFX_API_MAKE_BACKEND_SUB_ID(FFX_API_BACKEND_ID_VK, 0x04)

#if defined(VK_VERSION_1_0)
typedef struct VkDeviceContext
{
    VkDevice                vkDevice;
    VkPhysicalDevice        vkPhysicalDevice;
    PFN_vkGetDeviceProcAddr vkDeviceProcAddr;
} VkDeviceContext;

// Kept for Vulkan FSR 3.1.4 compatibility; prefer ffxCreateBackendVKDesc.
struct ffxCreateBackendVKDesc_DEPRECATED
{
    ffxCreateContextDescHeader header;
    VkDevice                   vkDevice;
    VkPhysicalDevice           vkPhysicalDevice;
    PFN_vkGetDeviceProcAddr    vkDeviceProcAddr;
};

struct ffxCreateBackendVKDesc
{
    ffxCreateContextDescHeader header;
    VkDeviceContext            deviceContext;
};
#endif  // defined(VK_VERSION_1_0)

// Resource allocation callback function.
typedef ffxReturnCode_t (*PfnFfxResourceAllocatorFunc)(uint32_t effectId);

// Resource destruction callback function.
typedef ffxReturnCode_t (*PfnFfxResourceDeallocatorFunc)(uint32_t effectId);

struct ffxCreateBackendVKAllocationCallbacksDesc
{
    ffxCreateContextDescHeader    header;
    PfnFfxResourceAllocatorFunc   pfnFfxResourceAllocator;
    PfnFfxResourceDeallocatorFunc pfnFfxResourceDeallocator;
    FfxApiConstantBufferAllocator pfnFfxConstantBufferAllocator;
};
#endif  // !defined(FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED)

#undef FSR411_FFX_API_VK_COMPAT_SDK24

#endif  // FSR411_FFX_API_VK_COMPAT_H
