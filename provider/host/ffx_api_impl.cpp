// 4.1.1 INT8 reimplementation - FFX-compatible provider (P4).
//
// Exports ffxConfigure/ffxCreateContext/ffxDestroyContext/ffxDispatch/ffxQuery
// (ordinals 1-5, see ffx411.def) with FFX API signatures, wired to the measured
// 4.1.1 chain (Provider::RecordFrameDispatch).
//
// Research artifact. Fail-closed: only well-formed dispatches run (render <=
// maxRender, upscale <= maxUpscale, measured formats, no display-MV/debug);
// everything else gets a clean FFX error, never a silent fallback.
// History/recurrent state is internal (zeroed on first frame/reset -
// mid-sequence capture states are NOT reproduced; exactness is claimed for the
// fixture path in chain_validate, see bench/results/411_chain_validation.json).
// CBVs come from embedded measured exports, re-based per frame: live jitter /
// mv-scale / MVJC / reset / exposure (P4.1) plus resolution-derived header
// fields (P4.8, decoded from cbv1.bin). Dispatch semantics follow the AMD
// sample (Samples/Upscalers/FidelityFX_FSR/dx12/fsrapirendermodule.cpp
// Execute): jitterOffset = (-JitterX,-JitterY), motionVectorScale =
// (renderW, renderH) so mv_norm = mvScale/render per axis, null exposure +
// preExposure, renderSize/upscaleSize per preset ratio (Quality 1.5x,
// Balanced ~1.7x, Performance 2x, UltraPerformance 3x).
#include "provider.h"
#include "pass_table.h"
#include "weight_slots.h"

#include <windows.h>
#include "com_ptr.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <fstream>
#include <cstdarg>
#include <string>
#include <vector>
#include <mutex>

#include "ffx_api.h"
#include "ffx_api_types.h"
#include "dx12/ffx_api_dx12.h"
#include "ffx_upscale.h"
#include "ffx_provider_compat.h"

#ifndef FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS
#define FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS 0x0001000aull
struct ffxQueryDescUpscaleGetResourceRequirements
{
    ffxQueryDescHeader header;
    uint64_t required_resources;
    uint64_t optional_resources;
};
#endif

namespace {

constexpr uint64_t kFfxEffectMask = 0x00ff0000ull;
constexpr uint64_t kFfxEffectIdUpscale = 0x00010000ull;

#if FSR411_LITE_1080
#define FSR411_SCRATCH_1080 25027392ull
#define FSR411_SCRATCH_2160 99820992ull
#define FSR411_SCRATCH_4320 398707392ull
#else
#define FSR411_SCRATCH_1080 20880256ull
#define FSR411_SCRATCH_2160 83232256ull
#define FSR411_SCRATCH_4320 332352256ull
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

#ifndef FSR411_FULL_412
#define FSR411_FULL_412 0
#endif

#if FSR411_LITE_1080 && FSR411_VEGA_FAST
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-vega-fast"
#elif FSR411_LITE_1080 && FSR411_VEGA_OPT
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-vega-opt"
#elif FSR411_LITE_1080
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-lite-reimpl"
#elif FSR411_FULL_412 && !FSR411_LITE_1080
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 2
#define FSR411_PROVIDER_NAME "4.1.2-full-int8-reimpl"
#else
#define FSR411_VER_MAJOR 4
#define FSR411_VER_MINOR 1
#define FSR411_VER_PATCH 1
#define FSR411_PROVIDER_NAME "4.1.1-int8-reimpl-tu117"
#endif
#define FSR411_SDK_MAKE_VERSION(major, minor, patch) (((major) << 22) | ((minor) << 12) | (patch))
#define FSR411_PROVIDER_ID \
    (0xF5A5CA1Eull << 32 | (FSR411_SDK_MAKE_VERSION(FSR411_VER_MAJOR, FSR411_VER_MINOR, FSR411_VER_PATCH) & 0xFFFFFFFFull))

extern "C" int fsr411_weight_slot_count(void) { return kT18SlotCount; }

extern "C" const char* fsr411_weight_slot_name(int slot) {
    if (slot < 0 || slot >= kT18SlotCount) return "";
    return kT18SlotNames[slot];
}

struct Ffx411Context {
    InternalContextHeader header;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ffxAllocationCallbacks memCb = {};
    bool useMemCb = false;
    fsr411::Provider provider;
    uint32_t maxRenderW = 0, maxRenderH = 0, maxUpscaleW = 0, maxUpscaleH = 0;
    uint32_t createFlags = 0;
    // Preset latch: DRS is explicit and overrides the ordinary ratio ladder;
    // otherwise a 3x create ratio selects the complete preset-5 transaction.
    // Both are pinned for the context lifetime.
    bool isDrs = false;
    bool isUltraPerformance = false;
    uint64_t frameIndex = 0;
    bool needsReset = true;
    ffxApiMessage msgFn = nullptr;
    // P4.1 live constants: previous-frame jitter (for MV jitter cancellation)
    // and preExposure (previous_preExposure slot), plus one-shot diagnostics.
    float prevJitter[2] = {0.0f, 0.0f};
    float prevPreExp = 1.0f;
    // P4.7 ghosting-bisect diagnostics (env overrides, read once at create):
    // FSR411_JITTER_SCALE multiplies the patched jitter (0 zeroes it,
    // -1 negates -> sign test); FSR411_MV_SCALE_MUL multiplies mv_scale
    // (1.5/0.667 units tests, -1 sign test). Default 1.0 = shipping behavior.
    float jitterScaleMul = 1.0f;
    float mvScaleMul = 1.0f;
    bool firstMsgDone = false;
    bool refuseWarned = false;
    bool devRemovedWarned = false;
    bool warnedAe = false;
    bool warnedRe = false;
    bool warnedSh = false;
    int lastLoggedWeightSlot = -1;  // dispatch-log dedup for the weight slot
};

void Msg(Ffx411Context* c, const wchar_t* m) {
    if (c && c->msgFn) c->msgFn(0, m);
}

void MsgA(Ffx411Context* c, const std::string& m) {
    if (!c || !c->msgFn) return;
    wchar_t w[512];
#ifdef _MSC_VER
    size_t n = 0;
    mbstowcs_s(&n, w, m.c_str(), _TRUNCATE);
#else
    size_t n = std::mbstowcs(w, m.c_str(), 511);
    if (n == static_cast<size_t>(-1)) {
        w[0] = L'\0';
    } else {
        w[n] = L'\0';
    }
#endif
    c->msgFn(0, w);
}

// P4.3: DLL-side file log (%TEMP%\fsr411_dispatch.log). Independent of the
// host's message callback (OptiScaler may never register it): one line per
// dispatch/refusal/create/destroy with inputs + real resource geometry.
void FileLog(const char* fmt, ...) {
    static std::mutex logMutex;
    std::lock_guard<std::mutex> lock(logMutex);
    char path[260];
    DWORD n = GetTempPathA((DWORD)sizeof path, path);
    if (n == 0 || n >= sizeof path) return;
    const size_t plen = std::strlen(path);
    std::snprintf(path + plen, sizeof path - plen, "%s", "fsr411_dispatch.log");
#ifdef _MSC_VER
    FILE* f = nullptr;
    if (fopen_s(&f, path, "a") != 0 || !f) return;
#else
    FILE* f = std::fopen(path, "a");
    if (!f) return;
#endif
    va_list ap; va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fputc('\n', f);
    fclose(f);
}

void RealDesc(ID3D12Resource* r, char* o, size_t n) {
    if (!r) { snprintf(o, n, "null"); return; }
    D3D12_RESOURCE_DESC g = r->GetDesc();
    snprintf(o, n, "%ux%u f%d m%u", (unsigned)g.Width, (unsigned)g.Height,
             (int)g.Format, (unsigned)g.MipLevels);
}

// P4.6: last live provider for the process-local diagnostic readback below
// (game render thread only; cleared on destroy).
static fsr411::Provider* g_lastProvider = nullptr;

float Halton(int index, int base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) { f /= (float)base; r += f * (float)(index % base); index /= base; }
    return r;
}

D3D12_RESOURCE_STATES MapBeforeState(uint32_t ffxState) {
    if (ffxState & FFX_API_RESOURCE_STATE_UNORDERED_ACCESS) return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    if (ffxState & FFX_API_RESOURCE_STATE_COPY_DEST) return D3D12_RESOURCE_STATE_COPY_DEST;
    if (ffxState & FFX_API_RESOURCE_STATE_COPY_SRC) return D3D12_RESOURCE_STATE_COPY_SOURCE;
    if (ffxState & FFX_API_RESOURCE_STATE_COMPUTE_READ) return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (ffxState & FFX_API_RESOURCE_STATE_PIXEL_READ) return D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    return D3D12_RESOURCE_STATE_COMMON;
}

void Transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* res,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (!res || before == after) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cl->ResourceBarrier(1, &b);
}

// Float surface formats the PRE/POST/AE/reuse shaders can read as
// Texture2D<float3>/<float> when the SRV is created with the resource's real
// format. The native FSR4 path uses R32_FLOAT exposure / R11G11B10 color; the
// DLSS/XeSS path through OptiScaler uses RGBA16F color and a float exposure
// texture of its own choosing.
bool IsFloatSurfaceFormat(uint32_t f) {
    return f == FFX_API_SURFACE_FORMAT_R32_FLOAT || f == FFX_API_SURFACE_FORMAT_R16_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R16G16_FLOAT || f == FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R32G32_FLOAT || f == FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT ||
           // UNORM exposures: the DLSS path with the game's own exposure texture
           // hands 1x1 R8_UNORM (a Texture2D<float> SRV reads it normalized).
           f == FFX_API_SURFACE_FORMAT_R8_UNORM || f == FFX_API_SURFACE_FORMAT_R8G8_UNORM ||
           f == FFX_API_SURFACE_FORMAT_R16_UNORM || f == FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM ||
           f == FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM || f == FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
}
bool IsFloatDxgiFormat(DXGI_FORMAT f) {
    return f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R16_FLOAT ||
           f == DXGI_FORMAT_R16G16_FLOAT || f == DXGI_FORMAT_R16G16B16A16_FLOAT ||
           f == DXGI_FORMAT_R32G32_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT ||
           f == DXGI_FORMAT_R8_UNORM || f == DXGI_FORMAT_A8_UNORM || f == DXGI_FORMAT_R8G8_UNORM ||
           f == DXGI_FORMAT_R16_UNORM || f == DXGI_FORMAT_R8G8B8A8_UNORM ||
           f == DXGI_FORMAT_B8G8R8A8_UNORM || f == DXGI_FORMAT_R10G10B10A2_UNORM;
}

bool ValidUpscaleDesc(const ffxDispatchDescUpscale* d, Ffx411Context* c, std::string& why) {
    if (!d->commandList) { why = "null commandList"; return false; }
    if (!d->color.resource || !d->depth.resource || !d->motionVectors.resource || !d->output.resource) {
        why = "null color/depth/motionVectors/output"; return false;
    }
    // P4.8: resolution-parametric contract. The measured Quality instance
    // (1280x720 -> 1920x1080) is one point: any render <= maxRender and
    // upscale <= maxUpscale dispatches, with per-frame CBV re-basing and
    // output-derived PRE/POST thread-group counts.
    // Viewport/max-resource contract:
    // input resource descriptors may be LARGER than the per-frame renderSize
    // (max-sized resources bound once, renderSize driven per frame); only the
    // top-left renderSize region is read. Everything downstream derives from
    // renderSize (CBV resolution header, mv normalization), never from the
    // descriptor/real extents. Output still must equal the upscale size, and
            // input descriptors must cover the active renderSize; pooled resources
        // may be larger than maxRender and are safely windowed to that region.
    const uint32_t rw = d->renderSize.width ? d->renderSize.width : c->maxRenderW;
    const uint32_t rh = d->renderSize.height ? d->renderSize.height : c->maxRenderH;
    const uint32_t uw = d->upscaleSize.width ? d->upscaleSize.width : c->maxUpscaleW;
    const uint32_t uh = d->upscaleSize.height ? d->upscaleSize.height : c->maxUpscaleH;
    if (rw == 0 || rh == 0 || uw == 0 || uh == 0) {
        why = "zero render/upscale dims"; return false;
    }
    if (rw > c->maxRenderW || rh > c->maxRenderH || uw > c->maxUpscaleW || uh > c->maxUpscaleH) {
        why = "render/upscale exceeds create-time max"; return false;
    }
    if (uw < rw || uh < rh) {
        why = "upscale smaller than render"; return false;
    }
    if (d->color.description.width < rw || d->color.description.height < rh) {
        why = "color dims < renderSize"; return false;
    }
    if (d->depth.description.width < rw || d->depth.description.height < rh) {
        why = "depth dims < renderSize"; return false;
    }
    if (d->motionVectors.description.width < rw || d->motionVectors.description.height < rh) {
        why = "motionVectors dims < renderSize"; return false;
    }
    if (d->output.description.width != uw || d->output.description.height != uh) {
        why = "output dims != upscaleSize"; return false;
    }
    // Color input: the native FSR4 path hands us R11G11B10_FLOAT (the measured
    // contract). Games that hand OptiScaler a DLSS/XeSS-style input pass
    // R16G16B16A16_FLOAT (HDR) instead - the PRE/POST/reuse shaders read t3 as
    // Texture2D<float3> and the color SRV is bound with the resource's real
    // format, so both are the same math at different input precision.
    if (d->color.description.format != FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT &&
        d->color.description.format != FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT) {
        why = "color format not R11G11B10_FLOAT/R16G16B16A16_FLOAT"; return false;
    }
    if (d->depth.description.format != FFX_API_SURFACE_FORMAT_R32_FLOAT) {
        why = "depth format != R32_FLOAT"; return false;
    }
    if (d->motionVectors.description.format != FFX_API_SURFACE_FORMAT_R16G16_FLOAT) {
        why = "motionVectors format != R16G16_FLOAT"; return false;
    }
    if (d->output.description.format != FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT) {
        why = "output format != R11G11B10_FLOAT"; return false;
    }
    if (d->exposure.resource && !IsFloatSurfaceFormat(d->exposure.description.format)) {
        why = "exposure format not float"; return false;
    }
    // P4.4: optional inputs downgraded from refuse to accept-and-ignore (loud
    // file log). Refusing = output never written = black/stale viewport, which
    // is strictly worse than a documented quality delta. `reactive` and
    // `transparencyAndComposition` are the two inputs still ignored
    // (reactive=0); auto-exposure and sharpening are implemented, and the AE is
    // the proven stock kernel (ae_ours, DXIL instruction-identical to the
    // official AE-5091 container modulo the toolchain stamp - see
    // bench/results/411_ae_ours_reimpl.json), NOT an approximation.
    // P4.6: one-shot warnings per context (per-dispatch spam drowned the live log).
    if (!c->warnedAe && (((c->createFlags | d->flags) & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0)) {
        c->warnedAe = true;
        FileLog("f%d AUTO_EXPOSURE: internal AE (ae_ours == official AE-5091 DXIL, ebd1c205) engaged",
                (int)c->frameIndex);
    }
    // NOTE: FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS is a CREATE-time
    // flag whose bit (1<<1) collides with the dispatch flag
    // FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB (also 1<<1, ffx_upscale.h). Testing
    // it here refused every sRGB dispatch with a misleading reason; the contract
    // check now lives at create, where the bit means what it says.
    if ((d->reactive.resource || d->transparencyAndComposition.resource) && !c->warnedRe) {
        c->warnedRe = true;
        FileLog("warn reactive/transparency inputs ignored (not in measured graph)");
    }
    // P4.9: the CAS pass runs when enableSharpening is set AND sharpness > 0
    // (stock RCAS semantics: sharpness remaps to exp2 stops; sharpness <= 0
    // takes the bit-identical no-CAS path). Stock would still run RCAS at
    // sharpness 0 (a visible change); we deliberately skip it there.
    if (d->enableSharpening && !(d->sharpness > 0.0f) && !c->warnedSh) {
        c->warnedSh = true;
        FileLog("warn sharpening requested with sharpness<=0: skipped (bit-identical no-CAS path)");
    }
    if (d->flags & (FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW)) { why = "debug view unsupported"; return false; }
    return true;
}

class Ffx411Provider final : public ffxProvider {
public:
    static Ffx411Provider Instance;
    bool CanProvide(uint64_t type) const override {
        return (type & FFX_API_EFFECT_MASK) == FFX_API_EFFECT_ID_UPSCALE;
    }
    uint64_t GetId() const override { return FSR411_PROVIDER_ID; }
    const char* GetVersionName() const override { return FSR411_PROVIDER_NAME; }
    ffxReturnCode_t CreateContext(ffxContext*, ffxCreateContextDescHeader*, Allocator&) const override;
    ffxReturnCode_t DestroyContext(ffxContext*, Allocator&) const override;
    ffxReturnCode_t Configure(ffxContext*, const ffxConfigureDescHeader*) const override;
    ffxReturnCode_t Query(ffxContext*, ffxQueryDescHeader*) const override;
    ffxReturnCode_t Dispatch(ffxContext*, const ffxDispatchDescHeader*) const override;
};

Ffx411Provider Ffx411Provider::Instance;

static Ffx411Context* InnerOf(ffxContext* context) {
    return context && *context ? reinterpret_cast<Ffx411Context*>(*context) : nullptr;
}

static void DeleteContext(Ffx411Context* ctx) {
    const bool useCb = ctx->useMemCb;
    const ffxAllocationCallbacks cb = ctx->memCb;
    ctx->~Ffx411Context();
    if (useCb)
        cb.dealloc(cb.pUserData, ctx);
    else
        free(ctx);
}

}  // namespace

extern "C" {

static ffxReturnCode_t QueryImpl(ffxContext* context, ffxQueryDescHeader* header) {
    if (!header) { FileLog("query null-header rc=PARAMETER"); return FFX_API_RETURN_ERROR_PARAMETER; }
    switch (header->type) {
        case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: {
            auto desc = reinterpret_cast<ffxQueryDescGetVersions*>(header);
            if (!desc->outputCount) return FFX_API_RETURN_ERROR_PARAMETER;
            // Advertise this provider only for Upscale create descriptors
            // (or wildcard 0); FrameGeneration and other effects have 0 versions.
            if (desc->createDescType != 0 &&
                (desc->createDescType & kFfxEffectMask) != kFfxEffectIdUpscale) {
                *desc->outputCount = 0;
                return FFX_API_RETURN_OK;
            }
            const uint64_t need = 1;
            const uint64_t cap = *desc->outputCount;
            *desc->outputCount = need;
            // Capacity 0 is the count query: report the count without
            // touching the arrays, even when pointers are supplied.
            if (cap == 0) return FFX_API_RETURN_OK;
            if (cap < need) return FFX_API_RETURN_ERROR_PARAMETER;
            if (desc->versionIds) desc->versionIds[0] = FSR411_PROVIDER_ID;
            if (desc->versionNames) desc->versionNames[0] = FSR411_PROVIDER_NAME;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION: {
            auto desc = reinterpret_cast<ffxQueryGetProviderVersion*>(header);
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
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode*>(header);
            float ratio = 0.0f;
            switch (desc->qualityMode) {
                case FFX_UPSCALE_QUALITY_MODE_NATIVEAA: ratio = 1.0f; break;
                case FFX_UPSCALE_QUALITY_MODE_QUALITY: ratio = 1.5f; break;
                case FFX_UPSCALE_QUALITY_MODE_BALANCED: ratio = 1.7f; break;
                case FFX_UPSCALE_QUALITY_MODE_PERFORMANCE: ratio = 2.0f; break;
                case FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE: ratio = 3.0f; break;
                default: return FFX_API_RETURN_ERROR_PARAMETER;
            }
            if (desc->pOutUpscaleRatio) *desc->pOutUpscaleRatio = ratio;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetRenderResolutionFromQualityMode*>(header);
            if (desc->qualityMode > FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE)
                return FFX_API_RETURN_ERROR_PARAMETER;
            float ratio = 1.0f;
            switch (desc->qualityMode) {
                case FFX_UPSCALE_QUALITY_MODE_QUALITY: ratio = 1.5f; break;
                case FFX_UPSCALE_QUALITY_MODE_BALANCED: ratio = 1.7f; break;
                case FFX_UPSCALE_QUALITY_MODE_PERFORMANCE: ratio = 2.0f; break;
                case FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE: ratio = 3.0f; break;
                default: break;
            }
            if (desc->pOutRenderWidth) *desc->pOutRenderWidth = (uint32_t)((float)desc->displayWidth / ratio);
            if (desc->pOutRenderHeight) *desc->pOutRenderHeight = (uint32_t)((float)desc->displayHeight / ratio);
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetJitterPhaseCount*>(header);
                    if (!desc->renderWidth || !desc->displayWidth) return FFX_API_RETURN_ERROR_PARAMETER;
            const float k = (float)desc->displayWidth / (float)desc->renderWidth;
            if (desc->pOutPhaseCount) *desc->pOutPhaseCount = (int32_t)(8.0f * k * k);
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetJitterOffset*>(header);
            if (desc->phaseCount <= 0) return FFX_API_RETURN_ERROR_PARAMETER;
            const int idx = (desc->index % desc->phaseCount) + 1;
            if (desc->pOutX) *desc->pOutX = Halton(idx, 2) - 0.5f;
            if (desc->pOutY) *desc->pOutY = Halton(idx, 3) - 0.5f;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetGPUMemoryUsage*>(header);
            if (!desc->gpuMemoryUsageUpscaler) return FFX_API_RETURN_ERROR_PARAMETER;
            // Per-class totals: scratch + t18 + history/reproj (RGBA16F) +
            // recurrent (RGBA8) at max upscale + pre/post CBVs. 1080 figures
            // are the long-published values, unchanged.
            if (context && *context) {
                auto* qc = InnerOf(context);
                if (qc->maxUpscaleW > 3840 || qc->maxUpscaleH > 2160)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_4320 + fsr411::kInitializerSize + 265420800ull + 132710400ull + 265420800ull + 35584ull + 24576ull;
                else if (qc->maxUpscaleW > 1920 || qc->maxUpscaleH > 1080)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_2160 + fsr411::kInitializerSize + 66355200ull + 33177600ull + 66355200ull + 35584ull + 24576ull;
                else
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_1080 + fsr411::kInitializerSize + 16588800ull + 8294400ull + 16588800ull + 35584ull + 24576ull;
            } else {
                desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                    FSR411_SCRATCH_1080 + fsr411::kInitializerSize + 16588800ull + 8294400ull + 16588800ull + 35584ull + 24576ull;
            }
            desc->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetGPUMemoryUsageV2*>(header);
            if (!desc->gpuMemoryUsageUpscaler) return FFX_API_RETURN_ERROR_PARAMETER;
            if (context && *context) {
                auto* qc = InnerOf(context);
                if (qc->maxUpscaleW > 3840 || qc->maxUpscaleH > 2160)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_4320 + fsr411::kInitializerSize + 265420800ull + 132710400ull + 265420800ull + 35584ull + 24576ull;
                else if (qc->maxUpscaleW > 1920 || qc->maxUpscaleH > 1080)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_2160 + fsr411::kInitializerSize + 66355200ull + 33177600ull + 66355200ull + 35584ull + 24576ull;
                else
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_1080 + fsr411::kInitializerSize + 16588800ull + 8294400ull + 16588800ull + 35584ull + 24576ull;
            } else {
                const uint32_t uw = desc->maxUpscaleSize.width;
                const uint32_t uh = desc->maxUpscaleSize.height;
                if (uw > 3840 || uh > 2160)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_4320 + fsr411::kInitializerSize + 265420800ull + 132710400ull + 265420800ull + 35584ull + 24576ull;
                else if (uw > 1920 || uh > 1080)
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_2160 + fsr411::kInitializerSize + 66355200ull + 33177600ull + 66355200ull + 35584ull + 24576ull;
                else
                    desc->gpuMemoryUsageUpscaler->totalUsageInBytes =
                        FSR411_SCRATCH_1080 + fsr411::kInitializerSize + 16588800ull + 8294400ull + 16588800ull + 35584ull + 24576ull;
            }
            desc->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
            return FFX_API_RETURN_OK;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS: {
            auto desc = reinterpret_cast<ffxQueryDescUpscaleGetResourceRequirements*>(header);
            // COLOR | DEPTH | MV required; EXPOSURE optional.
            desc->required_resources = (1ull << 0) | (1ull << 1) | (1ull << 2);
            desc->optional_resources = (1ull << 3);
            return FFX_API_RETURN_OK;
        }
        default:
            return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    }
}

static ffxReturnCode_t CreateImpl(ffxContext* context, ffxCreateContextDescHeader* desc,
                                  const ffxAllocationCallbacks* memCb) {
    if (!context || !desc) return FFX_API_RETURN_ERROR_PARAMETER;
    ID3D12Device* device = nullptr;
    const ffxCreateContextDescUpscale* upscale = nullptr;
    uint64_t overrideVersion = 0;
    bool hasOverride = false;
    for (const ffxApiHeader* h = desc; h; h = h->pNext) {
        if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12)
            device = reinterpret_cast<const ffxCreateBackendDX12Desc*>(h)->device;
        else if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE)
            upscale = reinterpret_cast<const ffxCreateContextDescUpscale*>(h);
        else if (h->type == FFX_API_DESC_TYPE_OVERRIDE_VERSION) {
            overrideVersion = reinterpret_cast<const ffxOverrideVersion*>(h)->versionId;
            hasOverride = true;
        }
    }
    if (!device || !upscale) return FFX_API_RETURN_ERROR_PARAMETER;
    if (hasOverride && overrideVersion != FSR411_PROVIDER_ID)
        return FFX_API_RETURN_PROVIDER_NO_SUPPORT_NEW_DESCTYPE;
    // P4.8: parametric maxima (any non-zero pair; internals allocate at max
    // upscale, dispatches cover the per-frame actual upscale).
    if (upscale->maxRenderSize.width == 0 || upscale->maxRenderSize.height == 0 ||
        upscale->maxUpscaleSize.width == 0 || upscale->maxUpscaleSize.height == 0)
        return FFX_API_RETURN_ERROR_PARAMETER;
    // Multi-class boundary (mirrors AMD ffx_provider_fsr4_dx12.cpp:1424):
    // maxUpscale <= 1920x1080 -> 1080 class (scratch 20880256);
    // <= 3840x2160 -> 2160 class (scratch 83232256);
    // <= 7680x4320 -> 4320 class (scratch 332352256); above -> REFUSE at
    // creation. The refusal is a clean FFX error, never a silent fallback.
    {
        const uint32_t uw = upscale->maxUpscaleSize.width;
        const uint32_t uh = upscale->maxUpscaleSize.height;
        if (uw > fsr411::kMaxUpscale4320W || uh > fsr411::kMaxUpscale4320H) {
            FileLog("refuse create maxUpscale=%ux%u: above 7680x4320 (fail-closed, mirrors stock AMD)", uw, uh);
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
    }

    Ffx411Context* ctx = nullptr;
    if (memCb && memCb->alloc) {
        ctx = (Ffx411Context*)memCb->alloc(memCb->pUserData, sizeof(Ffx411Context));
    } else {
        ctx = (Ffx411Context*)malloc(sizeof(Ffx411Context));
    }
    if (!ctx) return FFX_API_RETURN_ERROR_MEMORY;
    new (ctx) Ffx411Context();
    ctx->header.provider = &Ffx411Provider::Instance;
    if (upscale->fpMessage) ctx->msgFn = upscale->fpMessage;
    if (memCb) {
        ctx->memCb = *memCb;
        ctx->useMemCb = memCb->alloc != nullptr && memCb->dealloc != nullptr;
    }
    ctx->device = device;
    ctx->maxRenderW = upscale->maxRenderSize.width;
    ctx->maxRenderH = upscale->maxRenderSize.height;
    ctx->maxUpscaleW = upscale->maxUpscaleSize.width;
    ctx->maxUpscaleH = upscale->maxUpscaleSize.height;
    ctx->createFlags = upscale->flags;
    // Our PRE/middle payloads are compiled for LOW_RES_MV=1 (the measured
    // contract), so a host asking for display-resolution motion vectors is
    // outside the built payload set - refuse it here, where the create-time
    // DRMV bit (1<<1) actually means DRMV.
    if (upscale->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) {
        MsgA(ctx, "fsr411: display-resolution motion vectors not in measured contract "
                  "(payloads built with LOW_RES_MV=1)");
        FileLog("refuse create flags=0x%x: display-resolution motion vectors unsupported",
                upscale->flags);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    // weights_drs (1024 B) is not embedded in this build (weights_drs.inc removed) but
    // intentionally NOT staged: our PRE path has no pass0_weights/PASS_WEIGHTS
    // concept (zero references across bench/provider411 + bench/src); our
    // kernels read weights from t18 at runtime instead. See drs_wiring.json.
    // CONFIRMED as-is by the DRS capture (bench/results/drs_capture.json):
    // weights_drs bytes are absent from the runtime stream. Direct selector
    // decode later proved shipping INT8 DRS selects an a54e552f initializer
    // copy; 101d91f6 is preset-5 UltraPerformance in the second selector.
    // DRS latch (mirrors stock :1582/:1587-1588: bDynamicRes -> Preset::DRS).
    // FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION = (1<<6) = 0x40 (ffx_upscale.h).
    ctx->isDrs = (upscale->flags & FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION) != 0;
    // Preset-model reality (runtime-proven, 411_sample_preset_resolution_matrix_20260909.json):
    // The common measured chain serves non-UP/non-DRS contexts.
    const bool ratioIsUltraPerformance =
        ctx->maxRenderW && ctx->maxRenderH &&
        (uint64_t)ctx->maxUpscaleW * 100u >= (uint64_t)ctx->maxRenderW * 295u &&
        (uint64_t)ctx->maxUpscaleH * 100u >= (uint64_t)ctx->maxRenderH * 295u;
    ctx->isUltraPerformance = !ctx->isDrs && ratioIsUltraPerformance;
    // Universal-res UP (mirrors provider.cpp Init): the gate is payload
    // availability per class, not a measured-geometry allowlist. Geometry
    // derives per output from the proven laws; all classes through 4320 have
    // proven UP payload sets (bench/results/ultraperformance_4320_build.json).
    // Above 7680x4320 stays fail-closed (class refusal below also covers it).
    const bool upBeyond4320 =
        ctx->maxUpscaleW > fsr411::kMaxUpscale4320W ||
        ctx->maxUpscaleH > fsr411::kMaxUpscale4320H;
    if (ctx->isUltraPerformance && upBeyond4320) {
        FileLog("refuse create Ultra Performance maxRender=%ux%u maxUpscale=%ux%u: above 7680x4320, no payload set (fail-closed)",
                ctx->maxRenderW, ctx->maxRenderH, ctx->maxUpscaleW, ctx->maxUpscaleH);
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    if (ctx->isUltraPerformance && !kT18_UP_PRESENT) {
        FileLog("refuse create Ultra Performance: 3c42fc6e initializer absent");
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    if (ctx->isDrs && !kT18_DRS_PRESENT) {
        // Fail-closed t18 gate (backstop): the DRS runtime t18 is captured
        // (bench/inputs/drs/t18_drs.bin, a54e552f, Quality-identical), so this
        // branch no longer fires; it stays so a future missing blob refuses
        // loudly. Direct switch decoding proves the raw shipping INT8 DRS
        // initializer is a54e552f and therefore exactly equals this runtime t18.
        // DRS and Quality use distinct physical preset slots with common bytes;
        // do not infer flag loss from their matching model content. An older homegrown build
        // artefacted under Cyberpunk DRS, but the cause was never isolated;
        // the later stock capture itself selected Quality containers+t18, so
        // a DRS-weight mismatch cannot be claimed as that artefact's cause.
        // The Quality path below is untouched by this gate.
        FileLog("refuse create DRS flags=0x%x maxRender=%ux%u maxUpscale=%ux%u: runtime t18 absent (bench/inputs/drs/t18_drs.bin missing; fail-closed, Quality path untouched)",
                ctx->createFlags, ctx->maxRenderW, ctx->maxRenderH,
                ctx->maxUpscaleW, ctx->maxUpscaleH);
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&ctx->queue)))) {
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    std::string err;
    fsr411::Config cfg;
    cfg.allow_unvalidated = true;  // full composition P3-validated end to end
    cfg.maxUpscaleW = upscale->maxUpscaleSize.width;
    cfg.maxUpscaleH = upscale->maxUpscaleSize.height;
    cfg.isDrs = ctx->isDrs;
    cfg.isUltraPerformance = ctx->isUltraPerformance;
    // Per-class tensor-CBV pyramid: the 2160 doubled / 4320 quadrupled ladder
    // for the 2160/4320 classes (t18 weights are class-invariant, shared).
    const bool is4320 = (cfg.maxUpscaleW > fsr411::kMaxUpscale2160W ||
                         cfg.maxUpscaleH > fsr411::kMaxUpscale2160H);
    const bool is2160 = !is4320 && (cfg.maxUpscaleW > fsr411::kMaxUpscale1080W ||
                                    cfg.maxUpscaleH > fsr411::kMaxUpscale1080H);
    uint32_t tensorUp[17 * 4] = {};
    const unsigned char* tensorBytes = is4320 ? kTensorSlice4320 : is2160 ? kTensorSlice2160 : kTensorSlice;
    unsigned tensorSize = is4320 ? kSizeTensorSlice4320 : is2160 ? kSizeTensorSlice2160 : kSizeTensorSlice;
    if (ctx->isUltraPerformance) {
        // Captured preset-5 tensor pyramid: output is padded to an 8-pixel
        // boundary (1920x1055 -> 1920x1056), then full/half/quarter/eighth
        // dimensions populate the same 17 uint4 slot map as DRS.
        const uint32_t aw = (ctx->maxUpscaleW + 7u) & ~7u;
        const uint32_t ah = (ctx->maxUpscaleH + 7u) & ~7u;
        static const uint32_t kTierDiv[17] = {2,1,2,2,4,4,4,8,8,8,4,4,2,2,1,1,1};
        for (int s = 0; s < 17; ++s) {
            tensorUp[s * 4 + 0] = aw / kTierDiv[s];
            tensorUp[s * 4 + 1] = ah / kTierDiv[s];
        }
        tensorBytes = reinterpret_cast<const unsigned char*>(tensorUp);
        tensorSize = sizeof tensorUp;
    }
    const unsigned char* t18Bytes = kT18;
    size_t t18Size = kSizeT18;
    // Multi-slot weight tables apply to the standard (non-UP, non-DRS) path;
    // UP/DRS keep their own single table (slot 0 only).
    const unsigned char* const* t18SlotPtrs = kT18Slots;
    int t18SlotCount = kT18SlotCount;
#if FSR411_WITH_UP
    if (ctx->isUltraPerformance) { t18Bytes = kT18_UP; t18Size = kSizeT18_UP; t18SlotPtrs = nullptr; t18SlotCount = 0; }
#endif
#if FSR411_WITH_DRS
    if (ctx->isDrs) { t18Bytes = kT18_DRS; t18Size = kSizeT18_DRS; t18SlotPtrs = nullptr; t18SlotCount = 0; }
#endif
    if (!ctx->provider.Init(device, cfg, &err) ||
        !ctx->provider.CreatePassPSOs(&err) ||
        !ctx->provider.SetQueue(ctx->queue.Get(), &err) ||
        !ctx->provider.CreateFrameShells(kPreCbv1, kSizePreCbv1, kPostCbv1, kSizePostCbv1,
                                         tensorBytes, tensorSize,
                                         t18Bytes, t18Size, t18SlotPtrs, t18SlotCount, &err,
                                         upscale->maxUpscaleSize.width,
                                         upscale->maxUpscaleSize.height) ||
        !ctx->provider.ZeroFrameState(&err)) {
        DeleteContext(ctx);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    *context = reinterpret_cast<ffxContext>(ctx);
    // P4.7: diagnostic overrides (documented, default = shipping behavior).
    {
        char v[64];
        if (GetEnvironmentVariableA("FSR411_JITTER_SCALE", v, (DWORD)sizeof v) > 0)
            ctx->jitterScaleMul = (float)atof(v);
        if (GetEnvironmentVariableA("FSR411_MV_SCALE_MUL", v, (DWORD)sizeof v) > 0)
            ctx->mvScaleMul = (float)atof(v);
    }
    g_lastProvider = &ctx->provider;
    if (getenv("ORACLE_STAGES")) ctx->provider.set_dbg_stages(true);
    {
        const char* dumpStage = getenv("ORACLE_DUMPSTAGE");
        if (dumpStage && *dumpStage) ctx->provider.set_dbg_stage_copies(true);
    }
    FileLog("create ok maxRender=%ux%u maxUpscale=%ux%u class=%s scratch=%llu flags=0x%x drs=%d up=%d t18drs=%d t18up=%d wslots=%d jmul=%.3f mvmul=%.3f",
            ctx->maxRenderW, ctx->maxRenderH, ctx->maxUpscaleW, ctx->maxUpscaleH,
            ctx->provider.img_class() == fsr411::ImgClass::C4320 ? "4320" : ctx->provider.img_class() == fsr411::ImgClass::C2160 ? "2160" : "1080",
            (unsigned long long)ctx->provider.scratch_size(), ctx->createFlags,
            ctx->isDrs ? 1 : 0, ctx->isUltraPerformance ? 1 : 0,
            kT18_DRS_PRESENT, kT18_UP_PRESENT, ctx->provider.weight_slot_count(),
            ctx->jitterScaleMul, ctx->mvScaleMul);
    return FFX_API_RETURN_OK;
}

static ffxReturnCode_t DestroyImpl(ffxContext* context, const ffxAllocationCallbacks* memCb) {
    if (!context || !*context) return FFX_API_RETURN_ERROR_PARAMETER;
    auto* ctx = InnerOf(context);
    if (!ctx) return FFX_API_RETURN_ERROR_PARAMETER;
    FileLog("destroy after %d frames", (int)ctx->frameIndex);
    if (g_lastProvider == &ctx->provider) g_lastProvider = nullptr;
    (void)memCb;
    DeleteContext(ctx);
    *context = nullptr;
    return FFX_API_RETURN_OK;
}

static ffxReturnCode_t ConfigureImpl(ffxContext* context, const ffxConfigureDescHeader* desc) {
    if (!desc) return FFX_API_RETURN_ERROR_PARAMETER;
    if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1) {
        auto d = reinterpret_cast<const ffxConfigureDescGlobalDebug1*>(desc);
        if (auto* ctx = InnerOf(context)) ctx->msgFn = d->fpMessage;
        return FFX_API_RETURN_OK;
    }
    if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE) {
        // Accepted; velocity/reactive keys have no separate effect on the
        // measured 4.1.1 fixed graph (documented limitation).
        return FFX_API_RETURN_OK;
    }
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
}

static ffxReturnCode_t DispatchImpl(ffxContext* context, const ffxDispatchDescHeader* header) {
    if (!context || !*context || !header) return FFX_API_RETURN_ERROR_PARAMETER;
    if (header->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK)
        return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    if (header->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE)
        return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
    auto* ctx = InnerOf(context);
    auto* d = reinterpret_cast<const ffxDispatchDescUpscale*>(header);
    std::string why;
    if (!ValidUpscaleDesc(d, ctx, why)) {
        if (!ctx->refuseWarned) {
            ctx->refuseWarned = true;
            MsgA(ctx, std::string("fsr411 ffxDispatch refused (further refusals silent): ") + why);
        }
        FileLog("refuse f%d %s flags=0x%x sharp=%d reactive=%d render=%ux%u upscale=%ux%u c=%ux%u/f%d d=%ux%u/f%d mv=%ux%u/f%d out=%ux%u/f%d e=%ux%u/f%d",
                (int)ctx->frameIndex, why.c_str(), d->flags, d->enableSharpening ? 1 : 0,
                (d->reactive.resource || d->transparencyAndComposition.resource) ? 1 : 0,
                d->renderSize.width, d->renderSize.height, d->upscaleSize.width, d->upscaleSize.height,
                d->color.description.width, d->color.description.height, (int)d->color.description.format,
                d->depth.description.width, d->depth.description.height, (int)d->depth.description.format,
                d->motionVectors.description.width, d->motionVectors.description.height, (int)d->motionVectors.description.format,
                d->output.description.width, d->output.description.height, (int)d->output.description.format,
                d->exposure.description.width, d->exposure.description.height, (int)d->exposure.description.format);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    // DRS pin (mirrors stock :2037-2039/:2088-2089): a DRS-created context
    // NEVER ratio-ladders to another preset and is never re-created as
    // Quality. The provider tables were fixed at create; this block pins the
    // latch (defense in depth: a tables/latch mismatch refuses loudly instead
    // of dispatching the wrong preset).
    if (ctx->isDrs) {
        if (!ctx->provider.is_drs()) {
            why = "DRS context on non-DRS tables (impossible; fail-closed)";
            FileLog("refuse f%d %s", (int)ctx->frameIndex, why.c_str());
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
        if (ctx->frameIndex <= 3 || (ctx->frameIndex % 120) == 0)
            FileLog("frame %d DRS pinned (render=%ux%u upscale=%ux%u, no ratio ladder)",
                    (int)ctx->frameIndex, d->renderSize.width, d->renderSize.height,
                    d->upscaleSize.width, d->upscaleSize.height);
    }
    if (ctx->isUltraPerformance && !ctx->provider.is_ultra_performance()) {
        why = "Ultra Performance context on common tables (impossible; fail-closed)";
        FileLog("refuse f%d %s", (int)ctx->frameIndex, why.c_str());
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    auto* cl = reinterpret_cast<ID3D12GraphicsCommandList*>(d->commandList);
    auto* color = reinterpret_cast<ID3D12Resource*>(d->color.resource);
    auto* depth = reinterpret_cast<ID3D12Resource*>(d->depth.resource);
    auto* mv = reinterpret_cast<ID3D12Resource*>(d->motionVectors.resource);
    auto* out = reinterpret_cast<ID3D12Resource*>(d->output.resource);
    // P4.5: verify REAL resource geometry (the FFX declaration can't be
    // trusted for view creation: live depth is R32G8X24 declared as R32_FLOAT,
    // and an incompatible view removes the device -> game crash, 2026-09-06).
    // Depth gets an adaptive view (DepthSrvViewFormat); anything else unknown
    // refuses loudly instead of recording a crashing dispatch.
    {
        DXGI_FORMAT dv = DXGI_FORMAT_UNKNOWN;
        const DXGI_FORMAT rd = depth->GetDesc().Format;
        char msg[256];
        if (!fsr411::Provider::DepthSrvViewFormat(rd, &dv)) {
            snprintf(msg, sizeof msg, "unsupported real depth format %d (declared %d)", (int)rd,
                     (int)d->depth.description.format);
            why = msg;
            FileLog("refuse f%d %s", (int)ctx->frameIndex, why.c_str());
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
        // P4.8/viewport: real geometry must COVER the dispatch render/upscale
        // sizes (not Quality constants): color/depth/MV at least render, output
        // exactly upscale. Oversized inputs are the viewport contract; only the
        // top-left renderSize region is read.
        const uint32_t erw = d->renderSize.width ? d->renderSize.width : ctx->maxRenderW;
        const uint32_t erh = d->renderSize.height ? d->renderSize.height : ctx->maxRenderH;
        const uint32_t euw = d->upscaleSize.width ? d->upscaleSize.width : ctx->maxUpscaleW;
        const uint32_t euh = d->upscaleSize.height ? d->upscaleSize.height : ctx->maxUpscaleH;
        const DXGI_FORMAT realColorFmt = color->GetDesc().Format;
        const bool geomOk =
            (realColorFmt == DXGI_FORMAT_R11G11B10_FLOAT || realColorFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) &&
            color->GetDesc().Width >= erw && color->GetDesc().Height >= erh &&
            mv->GetDesc().Format == DXGI_FORMAT_R16G16_FLOAT &&
            mv->GetDesc().Width >= erw && mv->GetDesc().Height >= erh &&
            depth->GetDesc().Width >= erw && depth->GetDesc().Height >= erh &&
            out->GetDesc().Format == DXGI_FORMAT_R11G11B10_FLOAT &&
            out->GetDesc().Width == euw && out->GetDesc().Height == euh;
        if (!geomOk) {
            why = "real resource geometry/format deviates from dispatch render/upscale";
            char rc[64], rd2[64], rm[64], ro[64], rex[64];
            RealDesc(color, rc, sizeof rc); RealDesc(depth, rd2, sizeof rd2);
            RealDesc(mv, rm, sizeof rm); RealDesc(out, ro, sizeof ro);
            RealDesc(reinterpret_cast<ID3D12Resource*>(d->exposure.resource), rex, sizeof rex);
            FileLog("refuse f%d %s | c=%s d=%s mv=%s out=%s e=%s", (int)ctx->frameIndex,
                    why.c_str(), rc, rd2, rm, ro, rex);
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
    }
    // AE-live: with AUTO_EXPOSURE the proven AE kernel fills the internal
    // target ahead of PRE (flag-gated); otherwise the game texture when
    // present (authoritative without the flag) or the neutral ones fallback.
    // FSR411_NO_AE=1 is a diagnostic bisect knob (same pattern as the P4.7
    // env multipliers): it drops the internal AE so the caller-exposure path
    // can be compared against the AE-driven path. Default 0 = shipping.
    static const bool noAe = [] {
        char v[8];
        return GetEnvironmentVariableA("FSR411_NO_AE", v, (DWORD)sizeof v) > 0 && atoi(v) != 0;
    }();
    // AUTO_EXPOSURE is a CREATE-time flag in FSR4: the stock provider reads it
    // from the create desc (ffx_provider_fsr4_dx12.cpp:1581 `bAutoExposure`),
    // while the dispatch desc only carries debug-view/sRGB/PQ. Reading it from
    // d->flags alone left the internal AE permanently disengaged for hosts that
    // set it at create only (the Cauldron sample: create 0x279, dispatch 0x0),
    // so PRE/POST/CAS saw the ones-fallback instead of the AE value. Latch on
    // the create flags; keep the dispatch bit for hosts that also set it there.
    const bool wantAE = !noAe &&
        (((ctx->createFlags | d->flags) & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0);
    auto* expo = wantAE ? ctx->provider.aeExposureTex()
                 : (d->exposure.resource
                    ? reinterpret_cast<ID3D12Resource*>(d->exposure.resource)
                    : ctx->provider.frameExposureOnes());
    if (!expo) expo = ctx->provider.frameExposureOnes();
    // Official 4.1.1 selects PRE, POST, and RCAS as one colorspace permutation.
    // SetColorspace builds all three replacements before committing the switch.
    int wantCs = 0;
    if (d->flags & FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_PQ)        wantCs = 3;
    else if (d->flags & FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB) wantCs = 2;
    else if (ctx->createFlags & FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE) wantCs = 1;
    std::string csErr;
    if (!ctx->provider.SetColorspace(wantCs, wantAE, &csErr)) {
        FileLog("refuse f%d colorspace selection failed: %s", (int)ctx->frameIndex, csErr.c_str());
        MsgA(ctx, std::string("fsr411: ") + csErr);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    // P4.5: same real-format discipline for the exposure texture (only when
    // the game texture is actually consumed; internal targets are R32F by
    // construction). Only transition caller resources we really read.
    const bool useGameExpo = (expo != ctx->provider.frameExposureOnes()) &&
                             (expo != ctx->provider.aeExposureTex());
    if (useGameExpo && !IsFloatDxgiFormat(expo->GetDesc().Format)) {
        why = "real exposure format not float";
        FileLog("refuse f%d %s (fmt=%d)", (int)ctx->frameIndex, why.c_str(),
                (int)expo->GetDesc().Format);
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    std::string err;
    if (getenv("ORACLE_NOZERO")) ctx->needsReset = false;
    const bool didZero = (d->reset || ctx->needsReset);
    if (didZero && !getenv("ORACLE_NOZERO")) {
        if (!ctx->provider.ZeroFrameState(&err)) {
            return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
        }
        ctx->needsReset = false;
    }
    const int ring = (int)(ctx->frameIndex % 3);
    // P4.1 live constants: the embedded CBVs carry the captured frame's
    // jitter/scale/exposure; reusing them verbatim breaks every live frame's
    // temporal feedback (ghosting -> accumulation blowout). Patch this ring's
    // copies from the dispatch descriptor (4.0.2 cbuffer layout, verified
    // byte-identical positions in the 4.1.1 exports: jitter @+24, mv @+32,
    // MVJC @+56, reset @+72, preExposure @+84/88; PRE has two header blocks).
    // P4.7: diagnostic multipliers (default 1.0 = unchanged behavior).
    // P4.8: mv normalization divides by the ACTUAL render size (sample
    // Execute sends motionVectorScale = (renderW, renderH), so the normal
    // case yields 1.0 on every preset; the old kRenderW divisor biased
    // Balanced 1129x635 to ~0.88). Resolution header fields patch alongside.
    const uint32_t prw = d->renderSize.width ? d->renderSize.width : ctx->maxRenderW;
    const uint32_t prh = d->renderSize.height ? d->renderSize.height : ctx->maxRenderH;
    const uint32_t puw = d->upscaleSize.width ? d->upscaleSize.width : ctx->maxUpscaleW;
    const uint32_t puh = d->upscaleSize.height ? d->upscaleSize.height : ctx->maxUpscaleH;
    const float jx = d->jitterOffset.x * ctx->jitterScaleMul;
    const float jy = d->jitterOffset.y * ctx->jitterScaleMul;
    const float mvx = (d->motionVectorScale.x != 0.0f ? d->motionVectorScale.x / (float)prw : 1.0f) * ctx->mvScaleMul;
    const float mvy = (d->motionVectorScale.y != 0.0f ? d->motionVectorScale.y / (float)prh : 1.0f) * ctx->mvScaleMul;
    float mvjcx = 0.0f, mvjcy = 0.0f;
    if (ctx->createFlags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) {
        mvjcx = (ctx->prevJitter[0] - jx) / (float)prw;
        mvjcy = (ctx->prevJitter[1] - jy) / (float)prh;
        ctx->prevJitter[0] = jx; ctx->prevJitter[1] = jy;
    }
    const float pe = d->preExposure > 0.0f ? d->preExposure : 1.0f;  // must be > 0 (divisor)
    const float ppe = ctx->prevPreExp; ctx->prevPreExp = pe;
    // The CAS gate (enableSharpening AND sharpness > 0, owned by
    // RecordFrameDispatch) decides whether this frame's single MuLaw expand
    // happens in POST or in CAS; the POST CB has to agree (see PatchFrameCbvs).
    const bool runCas = d->enableSharpening && (d->sharpness > 0.0f);
    if (!ctx->provider.PatchFrameCbvs(ring, jx, jy, mvx, mvy, mvjcx, mvjcy,
                                      didZero ? 1u : 0u, pe, ppe,
                                      runCas ? 1u : 0u, d->sharpness, &err,
                                      prw, prh, puw, puh)) {
        MsgA(ctx, std::string("fsr411: PatchFrameCbvs failed: ") + err);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    if (!ctx->firstMsgDone) {
        ctx->firstMsgDone = true;
        // P4.2: report the ACTUAL D3D12 resource geometry next to the FFX
        // description. A mismatch (OptiScaler aliasing/row-pitch surprises)
        // reads the scene through the wrong window: stable garbage + noise.
        auto descStr = [](ID3D12Resource* r, char* o, size_t n) {
            if (!r) { snprintf(o, n, "null"); return; }
            D3D12_RESOURCE_DESC g = r->GetDesc();
            snprintf(o, n, "%ux%u fmt=%d mips=%u", (unsigned)g.Width, (unsigned)g.Height,
                     (int)g.Format, (unsigned)g.MipLevels);
        };
        char rc[64], rd[64], rm[64], ro[64], re[64];
        descStr(color, rc, sizeof rc); descStr(depth, rd, sizeof rd);
        descStr(mv, rm, sizeof rm); descStr(out, ro, sizeof ro);
        descStr((ID3D12Resource*)d->exposure.resource, re, sizeof re);
        char m[1024];
        snprintf(m, sizeof m, "fsr411 P4.2 first dispatch: flags=0x%x jitter=(%.4f,%.4f) mvScale=(%.3f,%.3f) preExp=%.4f reset=%d | real color=%s depth=%s mv=%s out=%s expo=%s",
                 d->flags, jx, jy, d->motionVectorScale.x, d->motionVectorScale.y,
                 d->preExposure, d->reset ? 1 : 0, rc, rd, rm, ro, re);
        MsgA(ctx, m);
    }
    // Caller inputs -> compute-read; output -> UAV.
    Transition(cl, color, MapBeforeState(d->color.state), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, depth, MapBeforeState(d->depth.state), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, mv, MapBeforeState(d->motionVectors.state), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (useGameExpo)
        Transition(cl, expo, MapBeforeState(d->exposure.state), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    // The PRE/POST shaders read the exposure as the stock 2x1 [current,
    // previous] pair. A 1x1 caller exposure (OptiScaler AE_Dx12) has no texel
    // [1,0]; the out-of-bounds read returns 0 -> prevExp 0 -> expRatio inf,
    // rescaling history/reproj into garbage. Mirror it into a provider 2x1.
    ID3D12Resource* boundExpo = expo;
    const bool mirroredExpo = useGameExpo && expo->GetDesc().Width < 2 && expo->GetDesc().Height == 1;
    if (mirroredExpo) {
        if (!ctx->provider.MirrorGameExposure(cl, expo, &boundExpo, &err)) {
            FileLog("frame %d exposure mirror failed: %s", (int)ctx->frameIndex, err.c_str());
            MsgA(ctx, std::string("ffxDispatch: exposure mirror failed: ") + err);
            return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
        }
    }
    Transition(cl, out, MapBeforeState(d->output.state), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    fsr411::Provider::FrameBindings b;
    b.histTex = ctx->provider.frameHistory();
    b.velTex = mv;
    b.depthTex = depth;
    b.colorTex = color;
    b.recTex = ctx->provider.frameRecurrent();
    b.expoTex = boundExpo;
    b.reprojTex = ctx->provider.frameReproj();
    b.outTex = out;
    std::vector<fsr411::PassReport> reports;
    g_lastProvider = &ctx->provider;
    // P4.9 CAS gate (mirrored in Provider::RecordFrameDispatch, which owns
    // the final skip): enableSharpening AND sharpness > 0. `pe` is the same
    // preExposure the POST CBVs carry, so CAS undoes exactly our encoding.
    if (!ctx->provider.RecordFrameDispatch(cl, b, ring, &reports, &err, wantAE,
                                           runCas, d->sharpness, pe, pe, prw, prh)) {
        FileLog("frame %d record failed: %s", (int)ctx->frameIndex, err.c_str());
        MsgA(ctx, std::string("ffxDispatch: frame record failed: ") + err);
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    if (getenv("ORACLE_STAGES") && ctx->frameIndex == 0) {
        for (const auto& rp : reports)
            FileLog("  pass %s dispatched=%d note=%s", rp.pix_pass.c_str(),
                    (int)rp.dispatched, rp.note.c_str());
    }
    {
        const int wslot = ctx->provider.active_weight_slot();
        if (wslot != ctx->lastLoggedWeightSlot) {
            ctx->lastLoggedWeightSlot = wslot;
            FileLog("frame %d weights slot -> %d/%d (%s)", (int)ctx->frameIndex, wslot,
                    ctx->provider.weight_slot_count(), fsr411_weight_slot_name(wslot));
        }
    }
    ctx->frameIndex++;
    // P4.1: cheap device-removal poll. If the GPU dropped us (barrier/format
    // hazard), every later frame is a silent no-op: artifact-frozen image +
    // suspiciously HIGH fps. Surface it once via the message callback.
    if (!ctx->devRemovedWarned && ctx->device->GetDeviceRemovedReason() != S_OK) {
        ctx->devRemovedWarned = true;
        Msg(ctx, L"fsr411: DEVICE REMOVED detected - output frozen past this point");
    }
    // P4.3: per-dispatch file line (throttled: frame 0-3 then every 120th).
    if (ctx->frameIndex <= 3 || (ctx->frameIndex % 120) == 0) {
        char rc[64], rd[64], rm[64], ro[64], re[64];
        RealDesc(color, rc, sizeof rc); RealDesc(depth, rd, sizeof rd);
        RealDesc(mv, rm, sizeof rm); RealDesc(out, ro, sizeof ro);
        RealDesc(expo, re, sizeof re);
        FileLog("frame %d ring=%d jit=(%.4f,%.4f) mvS=(%.2f,%.2f) jm=%.2f mm=%.2f pe=%.4f ppe=%.4f rst=%d sharp=%d/%.3f expo=%s flags=0x%x | c=%s d=%s mv=%s out=%s e=%s",
                (int)ctx->frameIndex, ring, jx, jy,
                d->motionVectorScale.x, d->motionVectorScale.y,
                ctx->jitterScaleMul, ctx->mvScaleMul, pe, ppe,
                didZero ? 1 : 0, runCas ? 1 : 0, d->sharpness,
                wantAE ? "AE-internal"
                       : (d->exposure.resource ? (mirroredExpo ? "res->2x1" : "res") : "ones"),
                d->flags, rc, rd, rm, ro, re);
    }
    return FFX_API_RETURN_OK;
}

// Non-FFX diagnostics (extra exports, not part of the 5-API contract).
FFX_API_ENTRY const char* fsr411_provider_status() {
    return "fsr411 " FSR411_PROVIDER_NAME " P4; tri-class 1080 (1280x720->1920x1080) + "
           "2160 (2560x1440->3840x2160) + 4320 (5120x2880->7680x4320); P3 chain-validated end to end per class; "
           "UP universal through 8K (4320 UP payload 9/9 proven); DRS through 8K (quality-aliased); "
           "above-4320 refused at create; fail-closed outside contract; research artifact";
}

FFX_API_ENTRY int fsr411_provider_pass_count() {
    return fsr411_pass_count;
}

// ORACLE_STAGES diagnostic: hash the whole live scratch arena synchronously
// (provider immediate list; call after the caller fence). Distinguishes
// "passes wrote nothing" from "inline copies are broken".
FFX_API_ENTRY int fsr411_debug_scratch_hash(uint64_t* out) {
    if (!out || !g_lastProvider) return 1;
    std::vector<uint8_t> bytes;
    std::string err;
    const uint64_t scSize = g_lastProvider->scratch_size();
    if (!g_lastProvider->ReadbackBuffer(g_lastProvider->scratch(), scSize, &bytes, &err,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) return 2;
    if (bytes.size() != scSize) return 3;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes.size(); ++i) { h ^= bytes[i]; h *= 1099511628211ull; }
    *out = h;
    return 0;
}

// ORACLE_STAGES diagnostic: seed internal state from a capture dump so the
// FFX path can replay a captured frame bit-exactly. kind: 0 = scratch arena
// (20880256 B), 1 = reprojTex (RGBA16F 1920x1080), 2 = histTex (RGBA16F),
// 3 = recTex (RGBA8). Returns 0 on success.
FFX_API_ENTRY int fsr411_debug_seed(int kind, const char* path) {
    if (!path || !g_lastProvider) return 1;
    std::ifstream f(path, std::ios::binary);
    if (!f) return 2;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string err;
    fsr411::Provider* p = g_lastProvider;
    if (kind == 0) {
        if (bytes.size() != p->scratch_size()) return 3;
        if (!p->UploadBuffer(p->scratch(), bytes.data(), bytes.size(),
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &err)) return 4;
        return 0;
    }
    ID3D12Resource* tex = nullptr;
    uint32_t w = 1920, h = 1080, bpp = 8, fmt = 0;
    if (kind == 1) tex = p->frameReproj();
    else if (kind == 2) tex = p->frameHistory();
    else if (kind == 3) { tex = p->frameRecurrent(); bpp = 4; }
    else return 4;
    if (!tex) return 1;
    if (!p->UploadTexture2D(tex, (DXGI_FORMAT)(kind == 3 ? 28 : 10), w, h, bytes.data(),
                            bytes.size(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, &err)) return 5;
    (void)fmt;
    return 0;
}

// ORACLE_STAGES diagnostic: FNV-hash a GPU blob: 0 = t18 initializer
// (131072 B via readback), 1 = framePreCbv_[0] (35584 B upload map),
// 2 = tensorCb_ (512 B upload map).
FFX_API_ENTRY int fsr411_debug_buf_hash(int which, uint64_t* out) {
    if (!out || !g_lastProvider) return 1;
    fsr411::Provider* p = g_lastProvider;
    const uint8_t* b = nullptr;
    size_t n = 0;
    void* mp = nullptr;
    std::vector<uint8_t> rb;
    D3D12_RANGE mr{0, 0};
    if (which == 0) {
        std::string err;
        if (!p->ReadbackBuffer(p->initializer(), fsr411::kInitializerSize, &rb, &err,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)) return 2;
        b = rb.data(); n = rb.size();
    } else if (which == 1 || which == 2) {
        ID3D12Resource* r = (which == 1) ? p->framePreCbv0() : p->tensor_cb();
        if (!r) return 3;
        D3D12_RANGE r0{0, 0};
        if (FAILED(r->Map(0, &r0, &mp))) return 4;
        b = (const uint8_t*)mp; n = (which == 1) ? 35584 : 512;
    } else return 5;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    if (mp) { D3D12_RANGE w{0, 0}; ID3D12Resource* r = (which == 1) ? p->framePreCbv0() : p->tensor_cb(); r->Unmap(0, &w); }
    *out = h;
    return 0;
}

// ORACLE_STAGES diagnostic: dump an internal texture to a file as raw bytes
// (0 = reprojTex RGBA16F, 1 = histTex, 2 = recTex RGBA8; all max-upscale sized).
// P4.10/viewport: planes are allocated at the create-time max upscale (1080,
// 2160, or 4320 class), never hard 1920x1080: a too-small readback footprint
// on a larger texture is an invalid copy (device removal on some drivers),
// which is exactly what killed DRS-2160 ORACLE_STAGES runs (rc=3 downstream).
FFX_API_ENTRY int fsr411_debug_save_plane(int which, const char* path) {
    if (!path || !g_lastProvider) return 1;
    ID3D12Resource* tex = nullptr;
    uint32_t bpp = 8;
    if (which == 0) tex = g_lastProvider->frameReproj();
    else if (which == 1) tex = g_lastProvider->frameHistory();
    else if (which == 2) { tex = g_lastProvider->frameRecurrent(); bpp = 4; }
    else return 4;
    if (!tex) return 1;
    const D3D12_RESOURCE_DESC gd = tex->GetDesc();
    const uint32_t w = (uint32_t)gd.Width, h = gd.Height;
    std::vector<uint8_t> bytes;
    std::string err;
    if (!g_lastProvider->ReadbackTexture2D(tex, w, h, bpp, &bytes, &err,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) return 2;
    std::ofstream f(path, std::ios::binary);
    if (!f) return 3;
    f.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    return f ? 0 : 4;
}

// Save an immutable inline snapshot, not the arena after later passes reused it.
// Stage 0 = post-PRE, 1 = post-MID, 2 = post-POST; call after the caller fence.
FFX_API_ENTRY int fsr411_debug_save_stage(int idx, const char* path) {
    if (!path || !g_lastProvider) return 1;
    std::vector<uint8_t> bytes;
    std::string err;
    if (!g_lastProvider->ReadbackStage(idx, &bytes, &err)) return 2;
    std::ofstream f(path, std::ios::binary);
    if (!f) return 3;
    f.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    return f ? 0 : 4;
}

// ORACLE_STAGES diagnostic: dump the FINAL live scratch arena to a file.
// This is NOT a post-PRE snapshot. Use fsr411_debug_save_stage for stage checks.
// (provider immediate list; call after the caller fence).
FFX_API_ENTRY int fsr411_debug_save_scratch(const char* path) {
    if (!path || !g_lastProvider) return 1;
    std::vector<uint8_t> bytes;
    std::string err;
    if (!g_lastProvider->ReadbackBuffer(g_lastProvider->scratch(), g_lastProvider->scratch_size(), &bytes, &err,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) return 2;
    std::ofstream f(path, std::ios::binary);
    if (!f) return 3;
    f.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    return f ? 0 : 4;
}

// ORACLE_STAGES diagnostic: copy out 64 GPU timestamps (pairs around every
// pass) of the last recorded frame. Caller converts with its queue frequency.
FFX_API_ENTRY int fsr411_debug_ts(uint64_t* out64) {
    if (!out64 || !g_lastProvider) return 1;
    std::string err;
    if (!g_lastProvider->TsRead(out64, &err)) return 2;
    return 0;
}

// ORACLE_STAGES diagnostic: hash an internal plane (0=reprojTex RGBA16F,
// 1=histTex, 2=recTex; all max-upscale sized) synchronously. Shows whether
// PRE wrote u3.
FFX_API_ENTRY int fsr411_debug_plane_hash(int which, uint64_t* out) {
    if (!out || !g_lastProvider) return 1;
    ID3D12Resource* tex = nullptr;
    uint32_t bpp = 8;
    if (which == 0) tex = g_lastProvider->frameReproj();
    else if (which == 1) tex = g_lastProvider->frameHistory();
    else if (which == 2) { tex = g_lastProvider->frameRecurrent(); bpp = 4; }
    else return 4;
    if (!tex) return 1;
    const D3D12_RESOURCE_DESC gd = tex->GetDesc();
    const uint32_t w = (uint32_t)gd.Width, h = gd.Height;
    std::vector<uint8_t> bytes;
    std::string err;
    if (!g_lastProvider->ReadbackTexture2D(tex, w, h, bpp, &bytes, &err,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) return 2;
    uint64_t hh = 1469598103934665603ull;
    for (size_t i = 0; i < bytes.size(); ++i) { hh ^= bytes[i]; hh *= 1099511628211ull; }
    *out = hh;
    return 0;
}

// ORACLE_STAGES diagnostic: hash the idx-th inline scratch snapshot
// (0 = post-PRE, 1 = post-MID, 2 = post-POST) of the last recorded frame.
// Call only after the caller's fence for that frame completes.
FFX_API_ENTRY int fsr411_debug_stage_hash(int idx, uint64_t* out) {
    if (!out || !g_lastProvider) return 1;
    std::string err;
    if (!g_lastProvider->StageHash(idx, out, &err)) return 2;
    return 0;
}

// P4.6 diagnostic: read back the internal AE exposure target (2x1 R32F).
// Returns 0 on success (*e = pixel (0,0)), nonzero otherwise. Test-only;
// the game path never calls this (no per-frame cost).
FFX_API_ENTRY int fsr411_debug_ae_exposure(float* e) {
    if (!e || !g_lastProvider || !g_lastProvider->aeExposureTex()) return 1;
    std::vector<uint8_t> bytes;
    std::string err;
    if (!g_lastProvider->ReadbackTexture2D(g_lastProvider->aeExposureTex(), 2, 1, 4,
                                           &bytes, &err,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) return 2;
    if (bytes.size() < 4) return 3;
    memcpy(e, bytes.data(), 4);
    return 0;
}

}  // extern "C"

ffxReturnCode_t Ffx411Provider::CreateContext(ffxContext* context,
                                                ffxCreateContextDescHeader* desc,
                                                Allocator& alloc) const {
    return CreateImpl(context, desc, alloc.cb);
}
ffxReturnCode_t Ffx411Provider::DestroyContext(ffxContext* context, Allocator& alloc) const {
    return DestroyImpl(context, alloc.cb);
}
ffxReturnCode_t Ffx411Provider::Configure(ffxContext* context,
                                           const ffxConfigureDescHeader* desc) const {
    return ConfigureImpl(context, desc);
}
ffxReturnCode_t Ffx411Provider::Query(ffxContext* context,
                                       ffxQueryDescHeader* desc) const {
    return QueryImpl(context, desc);
}
ffxReturnCode_t Ffx411Provider::Dispatch(ffxContext* context,
                                          const ffxDispatchDescHeader* desc) const {
    return DispatchImpl(context, desc);
}

extern "C" {
FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext* context,
                                                ffxCreateContextDescHeader* desc,
                                                const ffxAllocationCallbacks* memCb) {
    Allocator alloc{memCb};
    return Ffx411Provider::Instance.CreateContext(context, desc, alloc);
}
FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext* context,
                                                 const ffxAllocationCallbacks* memCb) {
    Allocator alloc{memCb};
    return Ffx411Provider::Instance.DestroyContext(context, alloc);
}
FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext* context,
                                           const ffxConfigureDescHeader* desc) {
    return Ffx411Provider::Instance.Configure(context, desc);
}
FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext* context,
                                       ffxQueryDescHeader* desc) {
    return Ffx411Provider::Instance.Query(context, desc);
}
FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext* context,
                                          const ffxDispatchDescHeader* desc) {
    return Ffx411Provider::Instance.Dispatch(context, desc);
}
}
