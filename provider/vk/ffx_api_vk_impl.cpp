// SPDX-License-Identifier: MIT
// FSR 4.1.x Vulkan FFX API provider.
//
// Exports the five FFX API 2.4 C entry points (ffxCreateContext,
// ffxDestroyContext, ffxConfigure, ffxQuery, ffxDispatch) plus the
// fsr411_weight_slot_* introspection helpers used by optiscaler_plugin.cpp.
// All GPU work is delegated to the per-context fsr411::vk::VkProvider.
//
// Strictly per-context state: no process-global provider pointers. The
// InternalContextHeader (offset 0) points at the SDK 2.4 ffxProvider subclass.
// Fail-closed: malformed or unsupported dispatches return a clean FFX error
// and are recorded in %TEMP%/fsr411_vk_dispatch.log (or /tmp on POSIX).

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "ffx_api_vk_compat.h"
#include "ffx_provider_vk_compat.h"
#include "frame_policy.h"
#include "platform.h"
#include "vk_provider.h"
#include "pass_table.h"
#include "weight_slots.h"
#include "runtime_config.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <new>
#include <string>

#ifndef FSR411_WITH_DRS
#define FSR411_WITH_DRS 0
#endif
#ifndef FSR411_WITH_UP
#define FSR411_WITH_UP 0
#endif
#ifndef FSR411_LITE_1080
#define FSR411_LITE_1080 0
#endif
#ifndef FSR411_VEGA_OPT
#define FSR411_VEGA_OPT 0
#endif
#ifndef FSR411_VEGA_FAST
#define FSR411_VEGA_FAST 0
#endif
#ifndef FSR411_FULL_412
#define FSR411_FULL_412 0
#endif

#include "cbv_blobs.inc"
#include "t18_blob.inc"
#include "t18_slots.inc"
#if FSR411_WITH_DRS
#include "t18_drs_blob.inc"
#else
static const int kT18_DRS_PRESENT = 0;
#endif
#if FSR411_WITH_UP
#include "t18_up_blob.inc"
#else
static const int kT18_UP_PRESENT = 0;
#endif

#if FSR411_VEGA_FAST
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-vega-fast-vk"
#elif FSR411_VEGA_OPT
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-vega-opt-vk"
#elif FSR411_LITE_1080
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-reimpl-vk"
#elif FSR411_FULL_412 && !FSR411_LITE_1080
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-full-int8-reimpl-vk"
#else
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 1
#define FSR411_PROVIDER_NAME "4.1.1-int8-reimpl-vk"
#endif

#define FSR411_SDK_MAKE_VERSION(major, minor, patch) (((major) << 22) | ((minor) << 12) | (patch))
#define FSR411_PROVIDER_ID \
    ((0xF5A5CA1Eull << 32) | (FSR411_SDK_MAKE_VERSION(FSR411_VER_MAJOR, FSR411_VER_MINOR, FSR411_VER_PATCH) & 0xFFFFFFFFull))

extern "C" int fsr411_weight_slot_count(void) { return kT18SlotCount; }

static fsr411::vk::VkProvider* g_lastVkProvider = nullptr;

// ORACLE_DUMPPLANE diagnostic: dump an internal texture to a file as raw bytes
// (0 = reprojTex RGBA16F, 1 = histTex RGBA16F, 2 = recTex RGBA8).
extern "C" __declspec(dllexport) int fsr411_debug_save_plane(int which, const char* path) {
    if (!path || !g_lastVkProvider) return 1;
    if (!g_lastVkProvider->DebugSavePlane(which, path)) return 2;
    return 0;
}

// ORACLE_DUMPSTAGE diagnostic: dump a scratch-arena snapshot from a pass
// boundary (idx 0 = post-PRE, 1..8 = post middle pass, 9 = post POST_A,
// 10 = post POST_B). Requires ORACLE_DUMPSTAGE/ORACLE_STAGES at context create.
extern "C" __declspec(dllexport) int fsr411_debug_save_stage(int idx, const char* path) {
    if (!path || !g_lastVkProvider) return 1;
    if (!g_lastVkProvider->DebugSaveStage(idx, path)) return 2;
    return 0;
}

extern "C" const char* fsr411_weight_slot_name(int slot) {
    if (slot < 0 || slot >= kT18SlotCount) return "";
    return kT18SlotNames[slot];
}

struct Ffx411VkContext {
    InternalContextHeader header;  // MUST be first member (offset 0)
    fsr411::vk::VkProvider provider;
    ffxAllocationCallbacks memCb = {};
    bool useMemCb = false;
    uint32_t maxRenderW = 0, maxRenderH = 0, maxUpscaleW = 0, maxUpscaleH = 0;
    uint32_t createFlags = 0;
    bool isDrs = false;
    bool isUltraPerformance = false;
    uint64_t frameIndex = 0;
    bool needsReset = true;
    ffxApiMessage msgFn = nullptr;
    float prevJitter[2] = {0.0f, 0.0f};
    float prevPreExp = 1.0f;
    float jitterScaleMul = 1.0f;
    float mvScaleMul = 1.0f;
    bool firstMsgDone = false;
    bool refuseWarned = false;
    bool warnedAe = false;
    bool warnedRe = false;
    bool warnedSh = false;
    int lastLoggedWeightSlot = -1;
};

namespace {

// FFX effect masks are 0x00ff0000 in SDK 2.4 (and in the VK backend contract);
// keep the effect id extraction independent of SDK 2.0's 0xffff0000 mask.
constexpr uint64_t kFfxEffectMask = 0x00ff0000ull;
constexpr uint64_t kFfxEffectIdUpscale = 0x00010000ull;

void MsgA(Ffx411VkContext* c, const std::string& m) {
    if (!c || !c->msgFn) return;
    wchar_t w[512];
#ifdef _MSC_VER
    size_t n = 0;
    mbstowcs_s(&n, w, m.c_str(), _TRUNCATE);
#else
    const size_t n = std::mbstowcs(w, m.c_str(), 511);
    if (n == static_cast<size_t>(-1))
        w[0] = L'\0';
    else
        w[n] = L'\0';
#endif
    c->msgFn(0, w);
}

VkImage ToVkImage(void* p) {
    return reinterpret_cast<VkImage>(reinterpret_cast<uintptr_t>(p));
}

VkCommandBuffer ToVkCommandBuffer(void* p) {
    return reinterpret_cast<VkCommandBuffer>(reinterpret_cast<uintptr_t>(p));
}

fsr411::vk::VkExternalImage MakeExternal(const FfxApiResource& r) {
    fsr411::vk::VkExternalImage e;
    e.image = ToVkImage(r.resource);
    e.width = r.description.width;
    e.height = r.description.height;
    e.ffxFormat = r.description.format;
    e.ffxUsage = r.description.usage;
    e.ffxState = r.state;
    return e;
}

void DescribeRes(const FfxApiResource& r, char* out, size_t n) {
    if (!r.resource) {
        std::snprintf(out, n, "null");
        return;
    }
    std::snprintf(out, n, "img=0x%llx %ux%u fmt=%u usage=0x%x state=0x%x",
                  (unsigned long long)reinterpret_cast<uintptr_t>(r.resource),
                  r.description.width, r.description.height,
                  r.description.format, r.description.usage, r.state);
}

const char* ClassName(fsr411::policy::ImgClass cls) {
    switch (cls) {
        case fsr411::policy::ImgClass::C4320: return "4320";
        case fsr411::policy::ImgClass::C2160: return "2160";
        default: return "1080";
    }
}

bool NoAeDisabled() {
    static const bool noAe = fsr411::platform::GetEnvInt("FSR411_NO_AE", 0) != 0;
    return noAe;
}

// Mirrors the D3D12 host's ValidUpscaleDesc with the full Vulkan surface
// format matrix (R11G11B10/RGBA16F/RGB10A2/RGBA8/BGRA8, MV R16G16F/R32G32F,
// depth R32F/R32U/R16UNORM/D32S8/D24S8/D16 via FFX surface formats).
bool ValidUpscaleDesc(const ffxDispatchDescUpscale* d, Ffx411VkContext* c,
                      std::string& why) {
    if (!d->commandList) { why = "null commandList"; return false; }
    if (!d->color.resource || !d->depth.resource || !d->motionVectors.resource ||
        !d->output.resource) {
        why = "null color/depth/motionVectors/output";
        return false;
    }
    const uint32_t rw = d->renderSize.width ? d->renderSize.width : c->maxRenderW;
    const uint32_t rh = d->renderSize.height ? d->renderSize.height : c->maxRenderH;
    const uint32_t uw = d->upscaleSize.width ? d->upscaleSize.width : c->maxUpscaleW;
    const uint32_t uh = d->upscaleSize.height ? d->upscaleSize.height : c->maxUpscaleH;
    if (rw == 0 || rh == 0 || uw == 0 || uh == 0) {
        why = "zero render/upscale dims";
        return false;
    }
    if (rw > c->maxRenderW || rh > c->maxRenderH ||
        uw > c->maxUpscaleW || uh > c->maxUpscaleH) {
        why = "render/upscale exceeds create-time max";
        return false;
    }
    if (uw < rw || uh < rh) {
        why = "upscale smaller than render";
        return false;
    }
    if (d->color.description.width < rw || d->color.description.height < rh) {
        why = "color dims < renderSize";
        return false;
    }
    if (d->depth.description.width < rw || d->depth.description.height < rh) {
        why = "depth dims < renderSize";
        return false;
    }
    if (d->motionVectors.description.width < rw ||
        d->motionVectors.description.height < rh) {
        why = "motionVectors dims < renderSize";
        return false;
    }
    if (d->output.description.width != uw || d->output.description.height != uh) {
        why = "output dims != upscaleSize";
        return false;
    }
    if (!fsr411::policy::IsSupportedColorFormat(d->color.description.format)) {
        why = "unsupported color format";
        return false;
    }
    if (!fsr411::policy::IsSupportedDepthFormat(d->depth.description.format)) {
        why = "unsupported depth format";
        return false;
    }
    if (!fsr411::policy::IsSupportedMvFormat(d->motionVectors.description.format)) {
        why = "unsupported motionVectors format";
        return false;
    }
    if (!fsr411::policy::IsSupportedOutputFormat(d->output.description.format)) {
        why = "unsupported output format";
        return false;
    }
    if (d->exposure.resource &&
        !fsr411::policy::IsFloatSurfaceFormat(d->exposure.description.format)) {
        why = "exposure format not float";
        return false;
    }
    if (!c->warnedAe &&
        (((c->createFlags | d->flags) & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0)) {
        c->warnedAe = true;
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "f%llu AUTO_EXPOSURE: internal AE engaged",
            (unsigned long long)c->frameIndex);
    }
    if ((d->reactive.resource || d->transparencyAndComposition.resource) &&
        !c->warnedRe) {
        c->warnedRe = true;
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "warn reactive/transparency inputs ignored (not in measured graph)");
    }
    if (d->enableSharpening && !(d->sharpness > 0.0f) && !c->warnedSh) {
        c->warnedSh = true;
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "warn sharpening requested with sharpness<=0: skipped (no-CAS path)");
    }
    if (d->flags & FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW) {
        why = "debug view unsupported";
        return false;
    }
    return true;
}

class Ffx411VkProvider final : public ffxProvider {
public:
    Ffx411VkProvider()
        : ffxProvider(FSR411_PROVIDER_ID, FFX_API_EFFECT_ID_UPSCALE,
                      FSR411_PROVIDER_NAME) {}

    static Ffx411VkProvider Instance;

    bool CanProvide(uint64_t descType) const override {
        return (descType & kFfxEffectMask) == kFfxEffectIdUpscale;
    }

    bool IsSupported(void* device) const override {
        (void)device;
        return true;
    }

    ffxReturnCode_t CreateContext(ffxContext* context,
                                  ffxCreateContextDescHeader* desc,
                                  Allocator& alloc) override;
    ffxReturnCode_t DestroyContext(ffxContext* context, Allocator& alloc) override;
    ffxReturnCode_t Configure(ffxContext* context,
                              const ffxConfigureDescHeader* desc) const override;
    ffxReturnCode_t Query(ffxContext* context,
                          ffxQueryDescHeader* desc) const override;
    ffxReturnCode_t Dispatch(ffxContext* context,
                             const ffxDispatchDescHeader* desc) const override;
};

Ffx411VkProvider Ffx411VkProvider::Instance;

Ffx411VkContext* InnerOf(ffxContext* context) {
    return (context && *context) ? reinterpret_cast<Ffx411VkContext*>(*context)
                                 : nullptr;
}

void DeleteContext(Ffx411VkContext* ctx) {
    if (!ctx) return;
    const bool useCb = ctx->useMemCb;
    const ffxAllocationCallbacks cb = ctx->memCb;
    ctx->provider.Destroy();
    ctx->~Ffx411VkContext();
    if (useCb)
        cb.dealloc(cb.pUserData, ctx);
    else
        std::free(ctx);
}

ffxReturnCode_t QueryImpl(ffxContext* context, ffxQueryDescHeader* header) {
    if (!header) {
        fsr411::platform::FileLog("fsr411_vk_dispatch.log",
                                  "query null-header rc=PARAMETER");
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    switch (header->type) {
        case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: {
            auto* desc = reinterpret_cast<ffxQueryDescGetVersions*>(header);
            if (!desc->outputCount) return FFX_API_RETURN_ERROR_PARAMETER;
            // Advertise this provider only for Upscale create descriptors
            // (or wildcard 0); FrameGeneration and other effects have none.
            // Never touch desc->device: it is not an ID3D12Device on VK.
            if (desc->createDescType != 0 &&
                (desc->createDescType & kFfxEffectMask) != kFfxEffectIdUpscale) {
                *desc->outputCount = 0;
                return FFX_API_RETURN_OK;
            }
            const uint64_t cap = *desc->outputCount;
            *desc->outputCount = 1;
            // Capacity 0 is the count query: report the count without
            // touching the arrays, even when pointers are supplied.
            if (cap == 0) return FFX_API_RETURN_OK;
            if (desc->versionIds) desc->versionIds[0] = FSR411_PROVIDER_ID;
            if (desc->versionNames) desc->versionNames[0] = FSR411_PROVIDER_NAME;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION: {
            auto* desc = reinterpret_cast<ffxQueryGetProviderVersion*>(header);
            if (context && *context) {
                desc->versionId = FSR411_PROVIDER_ID;
                desc->versionName = FSR411_PROVIDER_NAME;
                return FFX_API_RETURN_OK;
            }
            desc->versionId = 0;
            desc->versionName = nullptr;
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE: {
            auto* desc = reinterpret_cast<
                ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode*>(header);
            float ratio = 0.0f;
            if (!fsr411::policy::GetUpscaleRatio(desc->qualityMode, &ratio))
                return FFX_API_RETURN_ERROR_PARAMETER;
            if (desc->pOutUpscaleRatio) *desc->pOutUpscaleRatio = ratio;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE: {
            auto* desc = reinterpret_cast<
                ffxQueryDescUpscaleGetRenderResolutionFromQualityMode*>(header);
            uint32_t w = 0, h = 0;
            if (!fsr411::policy::GetRenderResolution(desc->displayWidth,
                                                     desc->displayHeight,
                                                     desc->qualityMode, &w, &h))
                return FFX_API_RETURN_ERROR_PARAMETER;
            if (desc->pOutRenderWidth) *desc->pOutRenderWidth = w;
            if (desc->pOutRenderHeight) *desc->pOutRenderHeight = h;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT: {
            auto* desc = reinterpret_cast<ffxQueryDescUpscaleGetJitterPhaseCount*>(
                header);
            int32_t phaseCount = 0;
            if (!fsr411::policy::GetJitterPhaseCount(desc->renderWidth,
                                                     desc->displayWidth,
                                                     &phaseCount))
                return FFX_API_RETURN_ERROR_PARAMETER;
            if (desc->pOutPhaseCount) *desc->pOutPhaseCount = phaseCount;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET: {
            auto* desc = reinterpret_cast<ffxQueryDescUpscaleGetJitterOffset*>(
                header);
            float x = 0.0f, y = 0.0f;
            if (!fsr411::policy::GetJitterOffset(desc->index, desc->phaseCount,
                                                 &x, &y))
                return FFX_API_RETURN_ERROR_PARAMETER;
            if (desc->pOutX) *desc->pOutX = x;
            if (desc->pOutY) *desc->pOutY = y;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE: {
            auto* desc = reinterpret_cast<ffxQueryDescUpscaleGetGPUMemoryUsage*>(
                header);
            if (!desc->gpuMemoryUsageUpscaler)
                return FFX_API_RETURN_ERROR_PARAMETER;
            uint32_t uw = 1920, uh = 1080;
            if (context && *context) {
                auto* qc = InnerOf(context);
                uw = qc->maxUpscaleW;
                uh = qc->maxUpscaleH;
            }
            desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                fsr411::policy::EstimateGpuMemoryUsage(
                    uw, uh, fsr411::LiteCompiled(), kSizeT18);
            desc->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2: {
            auto* desc =
                reinterpret_cast<ffxQueryDescUpscaleGetGPUMemoryUsageV2*>(header);
            if (!desc->gpuMemoryUsageUpscaler)
                return FFX_API_RETURN_ERROR_PARAMETER;
            uint32_t uw = 0, uh = 0;
            if (context && *context) {
                auto* qc = InnerOf(context);
                uw = qc->maxUpscaleW;
                uh = qc->maxUpscaleH;
            } else {
                uw = desc->maxUpscaleSize.width;
                uh = desc->maxUpscaleSize.height;
            }
            desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                fsr411::policy::EstimateGpuMemoryUsage(
                    uw, uh, fsr411::LiteCompiled(), kSizeT18);
            desc->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS: {
            auto* desc = reinterpret_cast<
                ffxQueryDescUpscaleGetResourceRequirements*>(header);
            desc->required_resources =
                (uint64_t)FFX_API_QUERY_RESOURCE_INPUT_COLOR |
                (uint64_t)FFX_API_QUERY_RESOURCE_INPUT_DEPTH |
                (uint64_t)FFX_API_QUERY_RESOURCE_INPUT_MV;
            desc->optional_resources =
                (uint64_t)FFX_API_QUERY_RESOURCE_INPUT_EXPOSURE;
            return FFX_API_RETURN_OK;
        }
        default:
            return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    }
}

ffxReturnCode_t CreateImpl(ffxContext* context, ffxCreateContextDescHeader* desc,
                           const ffxAllocationCallbacks* memCb) {
    if (!context || !desc) return FFX_API_RETURN_ERROR_PARAMETER;

    const ffxCreateContextDescUpscale* upscale = nullptr;
    VkDevice vkDevice = VK_NULL_HANDLE;
    VkPhysicalDevice vkPhys = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr vkGdpa = nullptr;
    bool hasOverride = false;
    uint64_t overrideVersion = 0;

    for (const ffxApiHeader* h = desc; h; h = h->pNext) {
        switch (h->type) {
            case FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE:
                upscale = reinterpret_cast<const ffxCreateContextDescUpscale*>(h);
                break;
            case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED: {
                const auto* d =
                    reinterpret_cast<const ffxCreateBackendVKDesc_DEPRECATED*>(h);
                vkDevice = d->vkDevice;
                vkPhys = d->vkPhysicalDevice;
                vkGdpa = d->vkDeviceProcAddr;
                break;
            }
            case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK: {
                const auto* d = reinterpret_cast<const ffxCreateBackendVKDesc*>(h);
                vkDevice = d->deviceContext.vkDevice;
                vkPhys = d->deviceContext.vkPhysicalDevice;
                vkGdpa = d->deviceContext.vkDeviceProcAddr;
                break;
            }
            case FFX_API_DESC_TYPE_OVERRIDE_VERSION:
                overrideVersion = reinterpret_cast<const ffxOverrideVersion*>(h)->versionId;
                hasOverride = true;
                break;
            case FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION:
                // Tolerated (API version descriptor).
                break;
            case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_ALLOCATION_CALLBACKS:
                // Tolerated (provider owns its allocations).
                break;
            default:
                break;
        }
    }

    if (hasOverride && overrideVersion != 0 && overrideVersion != FSR411_PROVIDER_ID)
        return FFX_API_RETURN_NO_PROVIDER;
    if (!upscale || vkDevice == VK_NULL_HANDLE || vkPhys == VK_NULL_HANDLE || !vkGdpa)
        return FFX_API_RETURN_ERROR_PARAMETER;
    if (upscale->maxRenderSize.width == 0 || upscale->maxRenderSize.height == 0 ||
        upscale->maxUpscaleSize.width == 0 || upscale->maxUpscaleSize.height == 0)
        return FFX_API_RETURN_ERROR_PARAMETER;
    if (upscale->maxUpscaleSize.width > fsr411::policy::kMaxUpscale4320W ||
        upscale->maxUpscaleSize.height > fsr411::policy::kMaxUpscale4320H) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse create maxUpscale=%ux%u: above 7680x4320 (fail-closed)",
            upscale->maxUpscaleSize.width, upscale->maxUpscaleSize.height);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    const bool useCb = memCb && memCb->alloc && memCb->dealloc;
    Ffx411VkContext* ctx = nullptr;
    if (useCb)
        ctx = static_cast<Ffx411VkContext*>(
            memCb->alloc(memCb->pUserData, sizeof(Ffx411VkContext)));
    else
        ctx = static_cast<Ffx411VkContext*>(std::malloc(sizeof(Ffx411VkContext)));
    if (!ctx) return FFX_API_RETURN_ERROR_MEMORY;
    new (ctx) Ffx411VkContext();
    ctx->header.provider = &Ffx411VkProvider::Instance;
    ctx->msgFn = upscale->fpMessage;
    if (memCb) {
        ctx->memCb = *memCb;
        ctx->useMemCb = useCb;
    }
    ctx->maxRenderW = upscale->maxRenderSize.width;
    ctx->maxRenderH = upscale->maxRenderSize.height;
    ctx->maxUpscaleW = upscale->maxUpscaleSize.width;
    ctx->maxUpscaleH = upscale->maxUpscaleSize.height;
    ctx->createFlags = upscale->flags;

    if (upscale->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) {
        MsgA(ctx, "fsr411 vk: display-resolution motion vectors not in measured contract");
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse create flags=0x%x: display-resolution motion vectors unsupported",
            upscale->flags);
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    ctx->isDrs = (upscale->flags & FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION) != 0;
    ctx->isUltraPerformance =
        !ctx->isDrs &&
        fsr411::policy::IsUltraPerformanceRatio(ctx->maxRenderW, ctx->maxRenderH,
                                                ctx->maxUpscaleW, ctx->maxUpscaleH);
    const bool depthInverted =
        (upscale->flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0;
    const bool enableMvjc =
        (upscale->flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) != 0;

    ctx->jitterScaleMul = fsr411::platform::GetEnvFloat("FSR411_JITTER_SCALE", 1.0f);
    ctx->mvScaleMul = fsr411::platform::GetEnvFloat("FSR411_MV_SCALE_MUL", 1.0f);

    if (ctx->isUltraPerformance && !kT18_UP_PRESENT) {
        fsr411::platform::FileLog("fsr411_vk_dispatch.log",
                                  "refuse create Ultra Performance: t18 UP initializer absent");
        MsgA(ctx, "fsr411 vk: Ultra Performance initializer absent");
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    if (ctx->isDrs && !kT18_DRS_PRESENT) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse create DRS flags=0x%x: t18 DRS initializer absent",
            ctx->createFlags);
        MsgA(ctx, "fsr411 vk: DRS initializer absent");
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    const unsigned char* t18Bytes = kT18;
    size_t t18Size = kSizeT18;
    const unsigned char* const* t18SlotPtrs = kT18Slots;
    int t18SlotCount = kT18SlotCount;
#if FSR411_WITH_UP
    if (ctx->isUltraPerformance) {
        t18Bytes = kT18_UP;
        t18Size = kSizeT18_UP;
        t18SlotPtrs = nullptr;
        t18SlotCount = 0;
    }
#endif
#if FSR411_WITH_DRS
    if (ctx->isDrs) {
        t18Bytes = kT18_DRS;
        t18Size = kSizeT18_DRS;
        t18SlotPtrs = nullptr;
        t18SlotCount = 0;
    }
#endif

    fsr411::vk::VkProviderConfig cfg;
    cfg.maxRenderW = ctx->maxRenderW;
    cfg.maxRenderH = ctx->maxRenderH;
    cfg.maxUpscaleW = ctx->maxUpscaleW;
    cfg.maxUpscaleH = ctx->maxUpscaleH;
    cfg.isDrs = ctx->isDrs;
    cfg.isUltraPerformance = ctx->isUltraPerformance;
    cfg.autoExposure =
        ((ctx->createFlags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0) &&
        !NoAeDisabled();
    cfg.depthInverted = depthInverted;
    cfg.enableMvjc = enableMvjc;

    std::string err;
    if (!ctx->provider.Init(vkDevice, vkPhys, vkGdpa, cfg,
                            reinterpret_cast<const uint8_t*>(t18Bytes), t18Size,
                            reinterpret_cast<const uint8_t* const*>(t18SlotPtrs),
                            t18SlotCount, &err)) {
        fsr411::platform::FileLog("fsr411_vk_dispatch.log",
                                  "create FAILED: %s", err.c_str());
        MsgA(ctx, std::string("fsr411 vk: provider init failed: ") + err);
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }

    *context = reinterpret_cast<ffxContext>(ctx);
    g_lastVkProvider = &ctx->provider;
    fsr411::platform::FileLog(
        "fsr411_vk_dispatch.log",
        "create ok maxRender=%ux%u maxUpscale=%ux%u class=%s scratch=%llu flags=0x%x drs=%d up=%d t18drs=%d t18up=%d wslots=%d cbv=%u/%u jmul=%.3f mvmul=%.3f",
        ctx->maxRenderW, ctx->maxRenderH, ctx->maxUpscaleW, ctx->maxUpscaleH,
        ClassName(ctx->provider.img_class()),
        (unsigned long long)ctx->provider.scratch_size(), ctx->createFlags,
        ctx->isDrs ? 1 : 0, ctx->isUltraPerformance ? 1 : 0,
        kT18_DRS_PRESENT, kT18_UP_PRESENT, ctx->provider.weight_slot_count(),
        kSizePreCbv1, kSizePostCbv1, ctx->jitterScaleMul, ctx->mvScaleMul);
    return FFX_API_RETURN_OK;
}

ffxReturnCode_t DestroyImpl(ffxContext* context,
                            const ffxAllocationCallbacks* memCb) {
    if (!context || !*context) return FFX_API_RETURN_ERROR_PARAMETER;
    auto* ctx = InnerOf(context);
    if (!ctx) return FFX_API_RETURN_ERROR_PARAMETER;
    (void)memCb;
    fsr411::platform::FileLog("fsr411_vk_dispatch.log",
                              "destroy after %llu frames",
                              (unsigned long long)ctx->frameIndex);
    DeleteContext(ctx);
    *context = nullptr;
    return FFX_API_RETURN_OK;
}

ffxReturnCode_t ConfigureImpl(ffxContext* context,
                              const ffxConfigureDescHeader* desc) {
    if (!desc) return FFX_API_RETURN_ERROR_PARAMETER;
    if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1) {
        const auto* d = reinterpret_cast<const ffxConfigureDescGlobalDebug1*>(desc);
        if (auto* ctx = InnerOf(context)) ctx->msgFn = d->fpMessage;
        return FFX_API_RETURN_OK;
    }
    if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE) {
        // Accepted; the Vulkan backend has no separate velocity/reactive knobs.
        return FFX_API_RETURN_OK;
    }
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
}

ffxReturnCode_t DispatchImpl(ffxContext* context,
                             const ffxDispatchDescHeader* header) {
    if (!context || !*context || !header)
        return FFX_API_RETURN_ERROR_PARAMETER;
    if (header->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK)
        return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    if (header->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE)
        return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    auto* ctx = InnerOf(context);
    if (!ctx) return FFX_API_RETURN_ERROR_PARAMETER;
    g_lastVkProvider = &ctx->provider;
    const auto* d = reinterpret_cast<const ffxDispatchDescUpscale*>(header);

    std::string why;
    if (!ValidUpscaleDesc(d, ctx, why)) {
        if (!ctx->refuseWarned) {
            ctx->refuseWarned = true;
            MsgA(ctx, std::string("fsr411 vk ffxDispatch refused (further refusals silent): ") + why);
        }
        char rc[128], rd[128], rm[128], ro[128], re[128];
        DescribeRes(d->color, rc, sizeof rc);
        DescribeRes(d->depth, rd, sizeof rd);
        DescribeRes(d->motionVectors, rm, sizeof rm);
        DescribeRes(d->output, ro, sizeof ro);
        DescribeRes(d->exposure, re, sizeof re);
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse f%llu %s flags=0x%x sharp=%d reactive=%d render=%ux%u upscale=%ux%u | color=%s depth=%s mv=%s out=%s expo=%s",
            (unsigned long long)ctx->frameIndex, why.c_str(), d->flags,
            d->enableSharpening ? 1 : 0,
            (d->reactive.resource || d->transparencyAndComposition.resource) ? 1 : 0,
            d->renderSize.width, d->renderSize.height,
            d->upscaleSize.width, d->upscaleSize.height,
            rc, rd, rm, ro, re);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    // Preset pins (defense in depth against tables/latch mismatches).
    if (ctx->isDrs && !ctx->provider.is_drs()) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse f%llu DRS context on non-DRS tables (fail-closed)",
            (unsigned long long)ctx->frameIndex);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    if (ctx->isUltraPerformance && !ctx->provider.is_ultra_performance()) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "refuse f%llu Ultra Performance context on common tables (fail-closed)",
            (unsigned long long)ctx->frameIndex);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    const uint32_t prw = d->renderSize.width ? d->renderSize.width : ctx->maxRenderW;
    const uint32_t prh = d->renderSize.height ? d->renderSize.height : ctx->maxRenderH;
    const uint32_t puw = d->upscaleSize.width ? d->upscaleSize.width : ctx->maxUpscaleW;
    const uint32_t puh = d->upscaleSize.height ? d->upscaleSize.height : ctx->maxUpscaleH;

    // Live constants: diagnostic multipliers default to 1.0 (shipping).
    const float jx = d->jitterOffset.x * ctx->jitterScaleMul;
    const float jy = d->jitterOffset.y * ctx->jitterScaleMul;
    const float mvx =
        (d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x / (float)prw : 1.0f) *
        ctx->mvScaleMul;
    const float mvy =
        (d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y / (float)prh : 1.0f) *
        ctx->mvScaleMul;

    // MVJC is a CREATE-time flag; check ctx->createFlags (not d->flags).
    float mvjcx = 0.0f, mvjcy = 0.0f;
    if (ctx->createFlags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) {
        mvjcx = (ctx->prevJitter[0] - jx) / (float)prw;
        mvjcy = (ctx->prevJitter[1] - jy) / (float)prh;
        ctx->prevJitter[0] = jx;
        ctx->prevJitter[1] = jy;
    }

    const float pe = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    const float ppe = ctx->prevPreExp;
    ctx->prevPreExp = pe;

    const bool wantAE =
        !NoAeDisabled() &&
        (((ctx->createFlags | d->flags) & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0);
    const int wantCs = fsr411::policy::ResolveColorspace(ctx->createFlags, d->flags);
    const bool runCas = d->enableSharpening && (d->sharpness > 0.0f);
    const bool doReset = d->reset || ctx->needsReset;

    char rc[128], rd[128], rm[128], ro[128], re[128];
    DescribeRes(d->color, rc, sizeof rc);
    DescribeRes(d->depth, rd, sizeof rd);
    DescribeRes(d->motionVectors, rm, sizeof rm);
    DescribeRes(d->output, ro, sizeof ro);
    DescribeRes(d->exposure, re, sizeof re);

    // Bridge-style diagnostics: full resource formats/extents/usage/states for
    // the first three dispatches (real-game debugging).
    if (ctx->frameIndex < 3) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "dispatch f%llu flags=0x%x createFlags=0x%x render=%ux%u upscale=%ux%u jit=(%.4f,%.4f) mvS=(%.3f,%.3f) mv=(%.4f,%.4f) mvjc=(%.4f,%.4f) pe=%.4f ppe=%.4f reset=%d ae=%d cs=%d sharp=%d/%.3f | color=%s depth=%s mv=%s out=%s expo=%s",
            (unsigned long long)ctx->frameIndex, d->flags, ctx->createFlags,
            prw, prh, puw, puh, jx, jy, d->motionVectorScale.x,
            d->motionVectorScale.y, mvx, mvy, mvjcx, mvjcy, pe, ppe,
            doReset ? 1 : 0, wantAE ? 1 : 0, wantCs, runCas ? 1 : 0, d->sharpness,
            rc, rd, rm, ro, re);
    }
    if (!ctx->firstMsgDone) {
        ctx->firstMsgDone = true;
        char m[1024];
        std::snprintf(
            m, sizeof m,
            "fsr411 vk first dispatch: flags=0x%x jitter=(%.4f,%.4f) mvScale=(%.3f,%.3f) preExp=%.4f reset=%d | color=%s depth=%s mv=%s out=%s expo=%s",
            d->flags, jx, jy, d->motionVectorScale.x, d->motionVectorScale.y, pe,
            doReset ? 1 : 0, rc, rd, rm, ro, re);
        MsgA(ctx, m);
    }

    fsr411::vk::VkFrameDispatch fd;
    fd.cmd = ToVkCommandBuffer(d->commandList);
    fd.color = MakeExternal(d->color);
    fd.depth = MakeExternal(d->depth);
    fd.mv = MakeExternal(d->motionVectors);
    fd.output = MakeExternal(d->output);
    if (d->exposure.resource)
        fd.exposure = MakeExternal(d->exposure);
    else
        fd.exposure = fsr411::vk::VkExternalImage{};
    fd.renderW = prw;
    fd.renderH = prh;
    fd.upscaleW = puw;
    fd.upscaleH = puh;
    fd.jx = jx;
    fd.jy = jy;
    fd.mvx = mvx;
    fd.mvy = mvy;
    fd.mvjcx = mvjcx;
    fd.mvjcy = mvjcy;
    fd.reset = doReset;
    fd.preExposure = pe;
    fd.prevPreExposure = ppe;
    fd.autoExposure = wantAE;
    fd.sharpen = runCas;
    fd.sharpness = d->sharpness;
    fd.colorspace = wantCs;

    std::string err;
    if (!ctx->provider.RecordFrameDispatch(fd, &err)) {
        fsr411::platform::FileLog("fsr411_vk_dispatch.log",
                                  "frame %llu record failed: %s",
                                  (unsigned long long)ctx->frameIndex,
                                  err.c_str());
        MsgA(ctx, std::string("fsr411 vk: dispatch failed: ") + err);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    ctx->needsReset = false;

    const uint64_t frameNo = ctx->frameIndex;
    ctx->frameIndex++;

    {
        const int wslot = ctx->provider.active_weight_slot();
        if (wslot != ctx->lastLoggedWeightSlot) {
            ctx->lastLoggedWeightSlot = wslot;
            fsr411::platform::FileLog(
                "fsr411_vk_dispatch.log",
                "frame %llu weights slot -> %d/%d (%s)",
                (unsigned long long)frameNo, wslot,
                ctx->provider.weight_slot_count(),
                fsr411_weight_slot_name(wslot));
        }
    }
    if (frameNo > 0 && (frameNo % 120) == 0) {
        fsr411::platform::FileLog(
            "fsr411_vk_dispatch.log",
            "frame %llu ok render=%ux%u upscale=%ux%u jit=(%.4f,%.4f) pe=%.4f rst=%d sharp=%d/%.3f ae=%d cs=%d flags=0x%x",
            (unsigned long long)frameNo, prw, prh, puw, puh, jx, jy, pe,
            doReset ? 1 : 0, runCas ? 1 : 0, d->sharpness, wantAE ? 1 : 0,
            wantCs, d->flags);
    }
    return FFX_API_RETURN_OK;
}

}  // namespace

ffxReturnCode_t Ffx411VkProvider::CreateContext(ffxContext* context,
                                                ffxCreateContextDescHeader* desc,
                                                Allocator& alloc) {
    return CreateImpl(context, desc, alloc.cb);
}

ffxReturnCode_t Ffx411VkProvider::DestroyContext(ffxContext* context,
                                                 Allocator& alloc) {
    return DestroyImpl(context, alloc.cb);
}

ffxReturnCode_t Ffx411VkProvider::Configure(ffxContext* context,
                                            const ffxConfigureDescHeader* desc) const {
    return ConfigureImpl(context, desc);
}

ffxReturnCode_t Ffx411VkProvider::Query(ffxContext* context,
                                        ffxQueryDescHeader* desc) const {
    return QueryImpl(context, desc);
}

ffxReturnCode_t Ffx411VkProvider::Dispatch(ffxContext* context,
                                           const ffxDispatchDescHeader* desc) const {
    return DispatchImpl(context, desc);
}

extern "C" {

FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext* context,
                                                ffxCreateContextDescHeader* desc,
                                                const ffxAllocationCallbacks* memCb) {
    Allocator alloc{memCb};
    return Ffx411VkProvider::Instance.CreateContext(context, desc, alloc);
}

FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext* context,
                                                 const ffxAllocationCallbacks* memCb) {
    Allocator alloc{memCb};
    return Ffx411VkProvider::Instance.DestroyContext(context, alloc);
}

FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext* context,
                                           const ffxConfigureDescHeader* desc) {
    return Ffx411VkProvider::Instance.Configure(context, desc);
}

FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext* context,
                                       ffxQueryDescHeader* desc) {
    return Ffx411VkProvider::Instance.Query(context, desc);
}

FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext* context,
                                          const ffxDispatchDescHeader* desc) {
    return Ffx411VkProvider::Instance.Dispatch(context, desc);
}

}  // extern "C"
