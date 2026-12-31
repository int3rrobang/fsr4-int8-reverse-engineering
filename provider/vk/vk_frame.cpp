// SPDX-License-Identifier: MIT
// Per-frame dispatch recording for the Vulkan FFX FSR 4.1.1 / 4.1.2 provider:
// caller image state transitions (in and out), inline queue-less first-frame
// init and reset zeroing, 6-slot UBO/descriptor ring staging, exposure
// mirroring, and the full pass graph (AE, PRE, middle, POST, grid, reuse,
// checkerboard, RCAS, checker guard).
#include "vk_provider.h"

#include "../common/frame_policy.h"
#include "../common/runtime_config.h"
#include "pass_table.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>

namespace fsr411::vk {
namespace {

void SetErr(std::string* err, const char* msg)
{
    if (err)
        *err = msg;
}

// Compute-to-compute layout transition/hazard for an internal image, keeping
// the tracked layout in sync.
void TransitionImg(const VkFuncs& vk, VkCommandBuffer cmd, VkImg& img, VkImageLayout newLayout)
{
    if (img.img == VK_NULL_HANDLE)
        return;
    CmdComputeImageBarrier(vk, cmd, img.img, VK_IMAGE_ASPECT_COLOR_BIT, img.layout, newLayout);
    img.layout = newLayout;
}

// Compute-to-compute hazard with unchanged layout (GENERAL -> GENERAL).
void HazardImage(const VkFuncs& vk, VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect)
{
    if (img == VK_NULL_HANDLE)
        return;
    CmdComputeImageBarrier(vk, cmd, img, aspect,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
}

// Inline clear from the image's current layout -> TRANSFER_DST -> clear ->
// finalLayout. Works for UNDEFINED (first use) and GENERAL/SHADER_READ_ONLY.
void ClearImgInline(const VkFuncs& vk, VkCommandBuffer cmd, VkImg& img,
                    const VkClearColorValue& clear, VkImageLayout finalLayout)
{
    if (img.img == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || !vk.CmdClearColorImage)
        return;
    const bool fromUndefined = (img.layout == VK_IMAGE_LAYOUT_UNDEFINED);
    const VkPipelineStageFlags srcStage = fromUndefined ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                                        : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkAccessFlags srcAccess = fromUndefined ? 0
                                                  : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CmdImageBarrier(vk, cmd, img.img, VK_IMAGE_ASPECT_COLOR_BIT, img.layout,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, srcStage, srcAccess,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageSubresourceRange range = {};
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.baseMipLevel = 0;
    range.levelCount = 1;
    range.baseArrayLayer = 0;
    range.layerCount = 1;
    vk.CmdClearColorImage(cmd, img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
    const VkAccessFlags dstAccess = (finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        ? VK_ACCESS_SHADER_READ_BIT
        : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CmdImageBarrier(vk, cmd, img.img, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstAccess);
    img.layout = finalLayout;
}

int ParsePassNumber(const char* pixPass)
{
    if (!pixPass)
        return -1;
    int num = -1;
    if (std::sscanf(pixPass, "FFX_FSR4_PASS_%d", &num) == 1)
        return num;
    return -1;
}

int FindPassIndexByNum(const fsr411_pass_entry* table, int count, int num)
{
    if (!table)
        return -1;
    for (int i = 0; i < count; ++i) {
        if (ParsePassNumber(table[i].pix_pass) == num)
            return i;
    }
    return -1;
}

}  // namespace

#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
bool VkProvider::EnsureGridShells(VkCommandBuffer cmd, std::string* err)
{
    if (gridShellsBuilt_)
        return true;
    const uint32_t steerWMax = 2u * ((cfg_.maxUpscaleW + 3u) / 4u);
    const uint32_t steerHMax = 2u * ((cfg_.maxUpscaleH + 3u) / 4u);
    if (steerWMax == 0u || steerHMax == 0u) {
        SetErr(err, "vk_provider: neural grid zero steer size");
        return false;
    }
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    auto failGrid = [&]() -> bool {
        DestroyImage2D(vk_, &steerTex_);
        DestroyImage2D(vk_, &recGridTex_);
        DestroyImage2D(vk_, &recGrid2Tex_);
        DestroyImage2D(vk_, &gridHistTex_);
        DestroyImage2D(vk_, &gridHist2Tex_);
        gridShellsBuilt_ = false;
        return false;
    };
    if (!CreateImage2D(vk_, steerWMax, steerHMax, VK_FORMAT_R8G8B8A8_UNORM, usage,
                       &steerTex_, err))
        return failGrid();
    if (!CreateImage2D(vk_, steerWMax, steerHMax, VK_FORMAT_R8G8B8A8_UNORM, usage,
                       &recGridTex_, err))
        return failGrid();
    if (!CreateImage2D(vk_, steerWMax, steerHMax, VK_FORMAT_R8G8B8A8_UNORM, usage,
                       &recGrid2Tex_, err))
        return failGrid();
    if (!CreateImage2D(vk_, cfg_.maxUpscaleW, cfg_.maxUpscaleH,
                       VK_FORMAT_A2B10G10R10_UNORM_PACK32, usage, &gridHistTex_, err))
        return failGrid();
    if (!CreateImage2D(vk_, cfg_.maxUpscaleW, cfg_.maxUpscaleH,
                       VK_FORMAT_A2B10G10R10_UNORM_PACK32, usage, &gridHist2Tex_, err))
        return failGrid();

    // Newly created images start UNDEFINED: clear zero inline before first use.
    const VkClearColorValue zero = {};
    ClearImgInline(vk_, cmd, steerTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
    ClearImgInline(vk_, cmd, recGridTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
    ClearImgInline(vk_, cmd, recGrid2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
    ClearImgInline(vk_, cmd, gridHistTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
    ClearImgInline(vk_, cmd, gridHist2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
    gridShellsBuilt_ = true;
    return true;
}
#endif

bool VkProvider::ResolvePassDispatch(int passNum, const fsr411_pass_entry& e,
                                     uint32_t dx[3], std::string* err) const
{
#if FSR411_LITE_1080
    (void)err;
    const uint32_t outW = liteOutW_ ? liteOutW_
                         : (isUltraPerformance_ ? upOutW_ : (isDrs_ ? drsOutW_ : 0u));
    const uint32_t outH = liteOutH_ ? liteOutH_
                         : (isUltraPerformance_ ? upOutH_ : (isDrs_ ? drsOutH_ : 0u));
    if (outW > 0u && outH > 0u) {
        uint32_t ldx[3] = {0, 0, 0};
        if (policy::LiteResolveDispatch(passNum, outW, outH, imgClass_,
                                        (FSR411_VEGA_FAST != 0), ldx) &&
            ldx[0] > 0u) {
            dx[0] = ldx[0];
            dx[1] = ldx[1];
            dx[2] = ldx[2];
            return true;
        }
    }
    dx[0] = e.dispatch[0];
    dx[1] = e.dispatch[1];
    dx[2] = e.dispatch[2];
    return true;
#else
    if (isUltraPerformance_) {
        if (upOutW_ == 0u || upOutH_ == 0u) {
            SetErr(err, "vk_provider: UP dispatch without an output size");
            return false;
        }
        if (passNum == 0) {
            dx[0] = (upOutW_ + 15u) / 16u;
            dx[1] = (upOutH_ + 15u) / 16u;
            dx[2] = 1u;
            return true;
        }
        if (passNum == 26) {
            dx[0] = (upOutW_ + 31u) / 32u;
            dx[1] = (upOutH_ + 31u) / 32u;
            dx[2] = 1u;
            return true;
        }
        uint32_t x = 0, y = 0, z = 0;
        if (!policy::UpDerivedDispatch(static_cast<uint32_t>(passNum), upOutW_, upOutH_,
                                       imgClass_, &x, &y, &z)) {
            if (err)
                *err = std::string("vk_provider: UP frame blocked at ") +
                       (e.pix_pass ? e.pix_pass : "?") + " (no proven per-output rule)";
            return false;
        }
        dx[0] = x;
        dx[1] = y;
        dx[2] = z;
        return true;
    }
    if (isDrs_ && imgClass_ == policy::ImgClass::C2160) {
        if (drsOutW_ == 0u || drsOutH_ == 0u) {
            SetErr(err, "vk_provider: DRS-2160 dispatch without an output size");
            return false;
        }
        if (passNum == 0) {
            dx[0] = (drsOutW_ + 15u) / 16u;
            dx[1] = (drsOutH_ + 15u) / 16u;
            dx[2] = 1u;
            return true;
        }
        if (passNum == 26) {
            dx[0] = (drsOutW_ + 31u) / 32u;
            dx[1] = (drsOutH_ + 31u) / 32u;
            dx[2] = 1u;
            return true;
        }
        uint32_t x = 0, y = 0, z = 0;
        if (!policy::Drs2160Dispatch(static_cast<uint32_t>(passNum), drsOutW_, drsOutH_,
                                     &x, &y, &z)) {
            if (err)
                *err = std::string("vk_provider: DRS-2160 frame blocked at ") +
                       (e.pix_pass ? e.pix_pass : "?") + " (no proven per-output rule)";
            return false;
        }
        dx[0] = x;
        dx[1] = y;
        dx[2] = z;
        return true;
    }
    dx[0] = e.dispatch[0];
    dx[1] = e.dispatch[1];
    dx[2] = e.dispatch[2];
    return true;
#endif
}

bool VkProvider::RecordFrameDispatch(const VkFrameDispatch& d, std::string* err)
{
    if (err)
        err->clear();

    auto Fail = [&](const std::string& msg) -> bool {
        if (err)
            *err = msg;
        return false;
    };

    if (vk_.device == VK_NULL_HANDLE || !activeTable_ || activeCount_ <= 0)
        return Fail("vk_provider: not initialized");
    if (d.cmd == VK_NULL_HANDLE)
        return Fail("vk_provider: null command buffer");
    if (d.color.image == VK_NULL_HANDLE || d.depth.image == VK_NULL_HANDLE ||
        d.mv.image == VK_NULL_HANDLE || d.output.image == VK_NULL_HANDLE)
        return Fail("vk_provider: null caller input/output image");

    // ---- Resolve caller formats ----
    ResolvedFormat colorFmt, depthFmt, mvFmt, outFmt, expoFmt;
    {
        std::string ferr;
        if (!ResolveFfxFormat(d.color.ffxFormat, d.color.ffxUsage, false,
                              vk_.hwSeparateDepthStencil, &colorFmt, &ferr))
            return Fail(ferr);
        if (!ResolveDepthFormat(d.depth.ffxFormat, d.depth.ffxUsage,
                                vk_.hwSeparateDepthStencil, &depthFmt, &ferr))
            return Fail(ferr);
        if (!ResolveFfxFormat(d.mv.ffxFormat, d.mv.ffxUsage, false,
                              vk_.hwSeparateDepthStencil, &mvFmt, &ferr))
            return Fail(ferr);
        if (!ResolveFfxFormat(d.output.ffxFormat, d.output.ffxUsage, true,
                              vk_.hwSeparateDepthStencil, &outFmt, &ferr))
            return Fail(ferr);
    }

    const bool autoExp = cfg_.autoExposure || d.autoExposure;
    const bool callerExpoUsed = (!autoExp && d.exposure.image != VK_NULL_HANDLE);
    if (callerExpoUsed) {
        std::string ferr;
        if (!ResolveFfxFormat(d.exposure.ffxFormat, d.exposure.ffxUsage, false,
                              vk_.hwSeparateDepthStencil, &expoFmt, &ferr))
            return Fail(ferr);
    }

    const uint32_t rw = d.renderW ? d.renderW : cfg_.maxRenderW;
    const uint32_t rh = d.renderH ? d.renderH : cfg_.maxRenderH;
    const uint32_t uw = d.upscaleW ? d.upscaleW : cfg_.maxUpscaleW;
    const uint32_t uh = d.upscaleH ? d.upscaleH : cfg_.maxUpscaleH;
    if (rw == 0u || rh == 0u || uw == 0u || uh == 0u)
        return Fail("vk_provider: zero render/upscale dimensions");
    if (uw > cfg_.maxUpscaleW || uh > cfg_.maxUpscaleH)
        return Fail("vk_provider: dispatch upscale exceeds create-time max");

    // ---- Runtime configuration (same knobs as the D3D12 host) ----
    RuntimeConfig& runtimeCfg = RuntimeConfig::Instance();
    runtimeCfg.Tick();
    const RuntimeValues rv = runtimeCfg.Values();

    colorspace_ = d.colorspace < 0 ? 0 : (d.colorspace > 3 ? 3 : d.colorspace);
    reuseMode_ = false;
    checkerMode_ = false;
    checkerAdapt_ = false;
    checkerAdaptLog_ = false;
    neuralGridMode_ = 0;
    ghostGuardMode_ = 0;
    histFilterMode_ = 0;
    gridActive_ = false;
#if FSR411_LITE_1080
    reuseMode_ = (rv.reuseMode == 1);
    {
        int wslot = rv.weights;
        if (wslot < 0 || wslot >= weightSlotCount_)
            wslot = 0;
        activeWeightSlot_ = wslot;
    }
#if FSR411_CHECKER
    checkerMode_ = (rv.reuseMode == 3);
    checkerAdapt_ = checkerMode_ && rv.checkerAdapt;
    checkerAdaptLog_ = checkerAdapt_ && rv.checkerAdaptLog;
    checkerAdaptThr_ = rv.checkerAdaptThr;
    checkerFeather_ = rv.checkerFeather;
#endif
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    neuralGridMode_ = rv.neuralGrid;
    ghostGuardMode_ = rv.ghostGuard;
    histFilterMode_ = rv.histFilter;
#endif
#endif

    const uint32_t slot = frameSeq_ % kRingSlots;
    ++frameSeq_;
    if (!ring_.BeginSlot(vk_, slot, err))
        return false;
    const UboSlot& us = uboSlots_[slot];

    const bool resetNow = (!stateInitialized_ || d.reset);
    lastReset_ = resetNow;
    const bool runCas = d.sharpen && (d.sharpness > 0.0f);
    const float preExp = d.preExposure > 0.0f ? d.preExposure : 1.0f;
    const float prevPreExp = d.prevPreExposure > 0.0f ? d.prevPreExposure : 1.0f;

    // ---- Inline queue-less first-frame init and reset zeroing (B6) ----
    if (!weightsUploaded_) {
        for (int s = 0; s < weightSlotCount_; ++s) {
            VkBufferCopy copy = {};
            copy.srcOffset = 0;
            copy.dstOffset = 0;
            copy.size = weightBufs_[s].size;
            vk_.CmdCopyBuffer(d.cmd, weightStageBufs_[s].buf, weightBufs_[s].buf, 1, &copy);
            CmdBufferBarrier(vk_, d.cmd, weightBufs_[s].buf, 0, VK_WHOLE_SIZE,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        weightsUploaded_ = true;
    }
    if (resetNow) {
        const VkClearColorValue zero = {};
        VkClearColorValue ones = {};
        ones.float32[0] = 1.0f;
        ones.float32[1] = 1.0f;
        ones.float32[2] = 1.0f;
        ones.float32[3] = 1.0f;
        const VkClearColorValue zeroU = {};
        ClearImgInline(vk_, d.cmd, histTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, hist2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, recTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, rec2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, reprojTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, casTemp_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, aeMip5_, zero, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, aeAtomic_, zeroU, VK_IMAGE_LAYOUT_GENERAL);
        ClearImgInline(vk_, d.cmd, expoOnesTex_, ones, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        ClearImgInline(vk_, d.cmd, aeTex_, ones, VK_IMAGE_LAYOUT_GENERAL);
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
        if (gridShellsBuilt_) {
            ClearImgInline(vk_, d.cmd, steerTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
            ClearImgInline(vk_, d.cmd, recGridTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
            ClearImgInline(vk_, d.cmd, recGrid2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
            ClearImgInline(vk_, d.cmd, gridHistTex_, zero, VK_IMAGE_LAYOUT_GENERAL);
            ClearImgInline(vk_, d.cmd, gridHist2Tex_, zero, VK_IMAGE_LAYOUT_GENERAL);
        }
#endif
        const VkDeviceSize fillSize = static_cast<VkDeviceSize>(scratchSize_) &
                                      ~static_cast<VkDeviceSize>(3);
        if (fillSize > 0) {
            vk_.CmdFillBuffer(d.cmd, scratchBuf_.buf, 0, fillSize, 0);
            CmdBufferBarrier(vk_, d.cmd, scratchBuf_.buf, 0, VK_WHOLE_SIZE,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        stateInitialized_ = true;
    }

    // ---- Caller input state transitions IN (B5) ----
    auto transitionCallerIn = [&](const VkExternalImage& ext, const ResolvedFormat& rf) {
        const VkStateInfo src = FfxStateToVkSrc(ext.ffxState, rf.isDepth);
        const VkImageLayout dstLayout = rf.isDepth
            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        CmdImageBarrier(vk_, d.cmd, ext.image, rf.barrierAspect, src.layout, dstLayout,
                        src.stageMask, src.accessMask,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    };
    transitionCallerIn(d.color, colorFmt);
    transitionCallerIn(d.depth, depthFmt);
    transitionCallerIn(d.mv, mvFmt);
    if (callerExpoUsed)
        transitionCallerIn(d.exposure, expoFmt);
    {
        const VkStateInfo src = FfxStateToVkSrc(d.output.ffxState, false);
        CmdImageBarrier(vk_, d.cmd, d.output.image, outFmt.barrierAspect, src.layout,
                        VK_IMAGE_LAYOUT_GENERAL, src.stageMask, src.accessMask,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    // Restore every caller image to its declared FFX state (mandatory in Vulkan).
    auto restoreCallerOut = [&]() {
        auto transitionInOut = [&](const VkExternalImage& ext, const ResolvedFormat& rf,
                                   VkImageLayout currentLayout, VkAccessFlags srcAccess) {
            const VkStateInfo dst = FfxStateToVk(ext.ffxState, rf.isDepth);
            CmdImageBarrier(vk_, d.cmd, ext.image, rf.barrierAspect, currentLayout, dst.layout,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, srcAccess,
                            dst.stageMask, dst.accessMask);
        };
        transitionInOut(d.color, colorFmt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT);
        transitionInOut(d.depth, depthFmt, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT);
        transitionInOut(d.mv, mvFmt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT);
        if (callerExpoUsed) {
            transitionInOut(d.exposure, expoFmt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_ACCESS_SHADER_READ_BIT);
        }
        {
            const VkStateInfo dst = FfxStateToVk(d.output.ffxState, false);
            CmdImageBarrier(vk_, d.cmd, d.output.image, outFmt.barrierAspect,
                            VK_IMAGE_LAYOUT_GENERAL, dst.layout,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            dst.stageMask, dst.accessMask);
        }
    };

    // ---- Temporal frame skip (still restores caller states) ----
    {
        const int skipN = rv.frameSkip;
        if (skipN > 0) {
            const bool skip = (skipCount_ % static_cast<uint32_t>(skipN + 1)) != 0u;
            ++skipCount_;
            if (skip) {
                restoreCallerOut();
                return true;
            }
        } else {
            ++skipCount_;
        }
    }

    // ---- Checkerboard / adaptive guard latches ----
#if FSR411_LITE_1080 && FSR411_CHECKER
    checkerActive_ = false;
    if (checkerMode_ && !lastReset_ && imgClass_ == policy::ImgClass::C1080 &&
        !isDrs_ && !isUltraPerformance_ && rec2Tex_.img != VK_NULL_HANDLE) {
        uint32_t cdx[3] = {0, 0, 0};
        if (policy::CheckerTileDispatch(2, uw, uh, (FSR411_VEGA_FAST != 0), cdx) &&
            cdx[0] > 0u) {
            checkerActive_ = true;
            checkerParity_ = checkerFrame_ & 1u;
        }
    }
    bool guardFull = false;
    if (checkerAdapt_ && guardHave_ && !lastReset_) {
        const uint32_t prevSlot = (slot + kRingSlots - 1u) % kRingSlots;
        VkBuf& rb = guardRb_[prevSlot];
        if (rb.mapped) {
            if (!rb.coherent && vk_.InvalidateMappedMemoryRanges) {
                VkMappedMemoryRange mr = {};
                mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                mr.memory = rb.mem;
                mr.offset = 0;
                mr.size = VK_WHOLE_SIZE;
                vk_.InvalidateMappedMemoryRanges(vk_.device, 1, &mr);
            }
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::memcpy(v, rb.mapped, sizeof(v));
            const bool bad = !(v[0] == v[0]);
            guardFull = bad || v[0] > checkerAdaptThr_ || v[1] > 0.25f;
            if (checkerAdaptLog_)
                fprintf(stderr, "[checker-guard] f=%u mean=%.5f frac=%.4f max=%.4f full=%d\n",
                        checkerFrame_, v[0], v[1], v[2], guardFull ? 1 : 0);
        }
    }
    if (guardFull)
        checkerActive_ = false;
    if (checkerMode_) {
        ++checkerFrames_;
        if (guardFull)
            ++checkerFullCount_;
    }
    ++checkerFrame_;
#endif

    // ---- Neural grid latch (generic + vega-fast) ----
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    {
        bool checkerNow = false;
#if FSR411_CHECKER
        checkerNow = checkerActive_;
#endif
        if (neuralGridMode_ > 0 && !isDrs_ && !isUltraPerformance_ && !checkerNow &&
            !reuseMode_ && uw >= 64u && uh >= 64u) {
            if (!gridShellsBuilt_) {
                if (!EnsureGridShells(d.cmd, err)) {
                    restoreCallerOut();
                    return false;
                }
            }
            gridW_ = (uw + 3u) / 4u;
            gridH_ = (uh + 3u) / 4u;
            steerW_ = gridW_ * 2u;
            steerH_ = gridH_ * 2u;
            gridActive_ = true;
        }
    }
#endif

#if FSR411_LITE_1080
    liteOutW_ = gridActive_ ? steerW_ : uw;
    liteOutH_ = gridActive_ ? steerH_ : uh;
#else
    liteOutW_ = 0;
    liteOutH_ = 0;
#endif
    drsOutW_ = uw;
    drsOutH_ = uh;
    upOutW_ = uw;
    upOutH_ = uh;

    // ---- Stage 6-slot UBOs ----
    if (!uboRing_.mapped) {
        restoreCallerOut();
        return Fail("vk_provider: UBO ring is not mapped");
    }
    {
        uint8_t* uboBase = static_cast<uint8_t*>(uboRing_.mapped);
        policy::MlsrCbParams p = {};
        p.jx = d.jx;
        p.jy = d.jy;
        p.mvx = d.mvx;
        p.mvy = d.mvy;
        p.mvjcx = d.mvjcx;
        p.mvjcy = d.mvjcy;
        p.reset = resetNow ? 1u : 0u;
        p.preExp = preExp;
        p.prevPreExp = prevPreExp;
        p.rcasEnabled = runCas ? 1u : 0u;
        p.rcasSharpness = d.sharpness;
        p.rw = rw;
        p.rh = rh;
        p.uw = uw;
        p.uh = uh;
        p.hasGrid = gridActive_;
        p.gridW = gridW_;
        p.gridH = gridH_;
        p.steerW = steerW_;
        p.steerH = steerH_;
        p.depthInverted = cfg_.depthInverted;
        policy::FillMlsrConstants(uboBase + us.mlsrPre, p);
        policy::FillMlsrConstants(uboBase + us.mlsrPost, p);
#if FSR411_LITE_1080
        const uint32_t tensorW = liteOutW_ ? liteOutW_ : uw;
        const uint32_t tensorH = liteOutH_ ? liteOutH_ : uh;
#else
        // Full builds mirror the DX tensor-CBV staging: UP and DRS on the
        // 2160/4320 classes re-derive the 17-slot pyramid from the live
        // output (per-frame re-latch, same map as DX PatchDrsTensorCb);
        // Quality and DRS-1080 keep the class-fixed pyramid staged at create.
        uint32_t tensorW = uw;
        uint32_t tensorH = uh;
        if (!isUltraPerformance_ &&
            !(isDrs_ && (imgClass_ == policy::ImgClass::C2160 ||
                         imgClass_ == policy::ImgClass::C4320))) {
            switch (imgClass_) {
                case policy::ImgClass::C1080:
                    tensorW = policy::kMaxUpscale1080W;
                    tensorH = policy::kMaxUpscale1080H;
                    break;
                case policy::ImgClass::C2160:
                    tensorW = policy::kMaxUpscale2160W;
                    tensorH = policy::kMaxUpscale2160H;
                    break;
                case policy::ImgClass::C4320:
                    tensorW = policy::kMaxUpscale4320W;
                    tensorH = policy::kMaxUpscale4320H;
                    break;
            }
        }
#endif
        policy::FillTensorSizesCb(uboBase + us.tensor, tensorW, tensorH);
        policy::FillAeSpdCb(uboBase + us.ae, rw, rh, preExp);
        policy::FillCasCb(uboBase + us.cas, d.sharpness, preExp);
        if (!uboRing_.coherent && vk_.FlushMappedMemoryRanges) {
            VkMappedMemoryRange mr = {};
            mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            mr.memory = uboRing_.mem;
            mr.offset = 0;
            mr.size = VK_WHOLE_SIZE;
            if (vk_.FlushMappedMemoryRanges(vk_.device, 1, &mr) != VK_SUCCESS) {
                restoreCallerOut();
                return Fail("vk_provider: FlushMappedMemoryRanges failed for UBO ring");
            }
        }
    }

    // ---- Transient caller views ----
    auto makeView = [&](VkImage img, VkFormat fmt, VkImageAspectFlags aspect,
                        VkImageView* outView) -> bool {
        *outView = ring_.CreateTransientView(vk_, slot, img, fmt, aspect, err);
        return *outView != VK_NULL_HANDLE;
    };
    VkImageView colorView = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    VkImageView mvView = VK_NULL_HANDLE;
    VkImageView outView = VK_NULL_HANDLE;
    VkImageView callerExpoView = VK_NULL_HANDLE;
    if (!makeView(d.color.image, colorFmt.viewFormat, colorFmt.viewAspect, &colorView)) {
        restoreCallerOut();
        return false;
    }
    if (!makeView(d.depth.image, depthFmt.viewFormat, depthFmt.viewAspect, &depthView)) {
        restoreCallerOut();
        return false;
    }
    if (!makeView(d.mv.image, mvFmt.viewFormat, mvFmt.viewAspect, &mvView)) {
        restoreCallerOut();
        return false;
    }
    if (!makeView(d.output.image, outFmt.viewFormat, outFmt.viewAspect, &outView)) {
        restoreCallerOut();
        return false;
    }
    if (callerExpoUsed) {
        if (!makeView(d.exposure.image, expoFmt.viewFormat, expoFmt.viewAspect,
                      &callerExpoView)) {
            restoreCallerOut();
            return false;
        }
    }

    // ---- Exposure selection / caller 1x1 -> 2x1 mirror ----
    VkImageView expoView = VK_NULL_HANDLE;
    const VkImageLayout expoLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (autoExp) {
        expoView = aeTex_.view;
    } else if (callerExpoUsed) {
        const bool needMirror = (d.exposure.width < 2u && d.exposure.height == 1u);
        if (needMirror) {
            if (expoMirror_[0].img == VK_NULL_HANDLE || expoMirrorFmt_ != expoFmt.imageFormat) {
                for (int i = 0; i < 2; ++i) {
                    if (expoMirror_[i].img != VK_NULL_HANDLE) {
                        ring_.RetireImage(slot, expoMirror_[i]);
                        expoMirror_[i] = VkImg{};
                    }
                }
                const VkImageUsageFlags mirrorUsage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                for (int i = 0; i < 2; ++i) {
                    if (!CreateImage2D(vk_, 2u, 1u, expoFmt.imageFormat, mirrorUsage,
                                       &expoMirror_[i], err)) {
                        restoreCallerOut();
                        return false;
                    }
                }
                expoMirrorFmt_ = expoFmt.imageFormat;
                expoMirrorCur_ = 0;
                expoMirrorValid_ = false;
            }
            const int dstIdx = expoMirrorCur_;
            const int prevIdx = 1 - dstIdx;
            VkImg& dst = expoMirror_[dstIdx];
            VkImg& prev = expoMirror_[prevIdx];

            // Caller exposure (currently SHADER_READ_ONLY) -> TRANSFER_SRC.
            CmdImageBarrier(vk_, d.cmd, d.exposure.image, expoFmt.barrierAspect,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            const bool dstUndef = (dst.layout == VK_IMAGE_LAYOUT_UNDEFINED);
            CmdImageBarrier(vk_, d.cmd, dst.img, VK_IMAGE_ASPECT_COLOR_BIT, dst.layout,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            dstUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                     : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            dstUndef ? 0u : VK_ACCESS_SHADER_READ_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkImageCopy copy = {};
            copy.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copy.srcSubresource.mipLevel = 0;
            copy.srcSubresource.baseArrayLayer = 0;
            copy.srcSubresource.layerCount = 1;
            copy.dstSubresource = copy.srcSubresource;
            copy.extent.width = 1;
            copy.extent.height = 1;
            copy.extent.depth = 1;
            copy.srcOffset.x = 0;
            copy.srcOffset.y = 0;
            copy.srcOffset.z = 0;
            copy.dstOffset.x = 0;
            copy.dstOffset.y = 0;
            copy.dstOffset.z = 0;
            vk_.CmdCopyImage(d.cmd, d.exposure.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            if (expoMirrorValid_) {
                CmdImageBarrier(vk_, d.cmd, prev.img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                VkImageCopy copy1 = copy;
                copy1.dstOffset.x = 1;
                vk_.CmdCopyImage(d.cmd, prev.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy1);
                CmdImageBarrier(vk_, d.cmd, prev.img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                prev.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            } else {
                VkImageCopy copy1 = copy;
                copy1.dstOffset.x = 1;
                vk_.CmdCopyImage(d.cmd, d.exposure.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy1);
                expoMirrorValid_ = true;
            }
            CmdImageBarrier(vk_, d.cmd, d.exposure.image, expoFmt.barrierAspect,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            CmdImageBarrier(vk_, d.cmd, dst.img, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            expoMirrorCur_ = 1 - expoMirrorCur_;
            expoView = dst.view;
        } else {
            expoView = callerExpoView;
        }
    } else {
        expoView = expoOnesTex_.view;
    }

    const VkBuffer weightBuf = weightBufs_[activeWeightSlot_].buf;
    if (weightBuf == VK_NULL_HANDLE) {
        restoreCallerOut();
        return Fail("vk_provider: active weight buffer missing");
    }
    VkImageView outTargetView = runCas ? casTemp_.view : outView;
    VkImage outTargetImage = runCas ? casTemp_.img : d.output.image;
    VkImageAspectFlags outTargetAspect =
        runCas ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT) : outFmt.barrierAspect;

    // ---- Descriptor binding helpers ----
    auto bindPreSet = [&](VkDescriptorSet set, VkImageView hist, VkImageView rec) {
        DescWriter w;
        w.SampledImage(kBindT(0), hist, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(1), mvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(2), depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(3), colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(4), rec, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(6), expoOnesTex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(17), expoView, expoLayout);
        w.StorageBuffer(kBindT(18), weightBuf);
        w.StorageImage(kBindU(3), reprojTex_.view, reprojTex_.layout);
        w.StorageBuffer(kBindU(11), scratchBuf_.buf);
        w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPre, kMlsrUboSize);
        w.Sampler(kBindS(0), sampler_);
        w.Commit(vk_, set);
    };

    VkDescriptorSet middleSet = VK_NULL_HANDLE;
    auto ensureMiddleSet = [&]() -> bool {
        if (middleSet != VK_NULL_HANDLE)
            return true;
        middleSet = ring_.AllocSet(vk_, slot, RoleLayout::Middle, err);
        if (middleSet == VK_NULL_HANDLE)
            return false;
        DescWriter w;
        w.StorageBuffer(kBindT(18), weightBuf);
        w.StorageBuffer(kBindU(11), scratchBuf_.buf);
        w.UniformBuffer(kBindB(0), uboRing_.buf, us.tensor, kTensorUboSize);
        w.Commit(vk_, middleSet);
        return true;
    };

    VkDescriptorSet postSet = VK_NULL_HANDLE;
    VkImageView postHistOut = VK_NULL_HANDLE;
    VkImageView postRecOut = VK_NULL_HANDLE;
    auto bindPostSet = [&](VkImageView histOut, VkImageView recOut) -> VkDescriptorSet {
        if (postSet != VK_NULL_HANDLE && postHistOut == histOut && postRecOut == recOut)
            return postSet;
        postSet = ring_.AllocSet(vk_, slot, RoleLayout::Post, err);
        if (postSet == VK_NULL_HANDLE)
            return VK_NULL_HANDLE;
        postHistOut = histOut;
        postRecOut = recOut;
        DescWriter w;
        w.SampledImage(kBindT(3), colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(9), reprojTex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(17), expoView, expoLayout);
        w.StorageBuffer(kBindT(18), weightBuf);
        w.StorageImage(kBindU(1), histOut, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(2), outTargetView, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(6), recOut, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageBuffer(kBindU(11), scratchBuf_.buf);
        w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPost, kMlsrUboSize);
        w.Commit(vk_, postSet);
        return postSet;
    };

    VkDescriptorSet reuseSet = VK_NULL_HANDLE;
    auto bindReuseSet = [&](VkImageView hist, VkImageView rec, VkImageLayout recLayout) -> VkDescriptorSet {
        reuseSet = ring_.AllocSet(vk_, slot, RoleLayout::Reuse, err);
        if (reuseSet == VK_NULL_HANDLE)
            return VK_NULL_HANDLE;
        DescWriter w;
        w.SampledImage(kBindT(0), hist, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(1), mvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(2), depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(3), colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.SampledImage(kBindT(4), rec, recLayout);
        w.SampledImage(kBindT(17), expoView, expoLayout);
        w.StorageImage(kBindU(0), outTargetView, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(1), hist2Tex_.view, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(6), rec2Tex_.view, VK_IMAGE_LAYOUT_GENERAL);
        w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPost, kMlsrUboSize);
        w.Commit(vk_, reuseSet);
        return reuseSet;
    };

    VkDescriptorSet casSet = VK_NULL_HANDLE;
    auto ensureCasSet = [&]() -> VkDescriptorSet {
        if (casSet != VK_NULL_HANDLE)
            return casSet;
        casSet = ring_.AllocSet(vk_, slot, RoleLayout::Cas, err);
        if (casSet == VK_NULL_HANDLE)
            return VK_NULL_HANDLE;
        DescWriter w;
        w.SampledImage(kBindT(6), expoView, expoLayout);
        w.SampledImage(kBindT(17), expoView, expoLayout);
        w.SampledImage(kBindT(18), casTemp_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.StorageImage(kBindU(11), outView, VK_IMAGE_LAYOUT_GENERAL);
        w.UniformBuffer(kBindB(0), uboRing_.buf, us.cas, kCasUboSize);
        w.Commit(vk_, casSet);
        return casSet;
    };

    auto runCasPass = [&]() -> bool {
        if (casTemp_.img == VK_NULL_HANDLE || outView == VK_NULL_HANDLE)
            return Fail("vk_provider: CAS shells missing");
        TransitionImg(vk_, d.cmd, casTemp_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkDescriptorSet cset = ensureCasSet();
        if (cset == VK_NULL_HANDLE)
            return false;
        VkPipeline cpipe = (colorspace_ > 0)
                               ? EnsureCasPipe(colorspace_, false, err)
                               : EnsureCasPipe(autoExp ? 1 : 0, true, err);
        if (cpipe == VK_NULL_HANDLE)
            return false;
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Cas), 0, 1, &cset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (uw + 15u) / 16u, (uh + 15u) / 16u, 1u);
        TransitionImg(vk_, d.cmd, casTemp_, VK_IMAGE_LAYOUT_GENERAL);
        HazardImage(vk_, d.cmd, casTemp_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        return true;
    };

#if FSR411_LITE_1080
    // ---- Temporal reuse path (odd frames, never reset) ----
    if (reuseMode_ && !lastReset_ && (reuseCount_ & 1u)) {
        if (autoExp)
            TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TransitionImg(vk_, d.cmd, histTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkDescriptorSet rset = bindReuseSet(histTex_.view, recTex_.view, recTex_.layout);
        if (rset == VK_NULL_HANDLE) {
            if (autoExp)
                TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_GENERAL);
            restoreCallerOut();
            return false;
        }
        VkPipeline rpipe = EnsureReusePipe(colorspace_, err);
        if (rpipe == VK_NULL_HANDLE) {
            if (autoExp)
                TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_GENERAL);
            restoreCallerOut();
            return false;
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rpipe);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Reuse), 0, 1, &rset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (uw + 7u) / 8u, (uh + 7u) / 8u, 1u);
        HazardImage(vk_, d.cmd, outTargetImage, outTargetAspect);
        HazardImage(vk_, d.cmd, hist2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        TransitionImg(vk_, d.cmd, histTex_, VK_IMAGE_LAYOUT_GENERAL);
        std::swap(histTex_, hist2Tex_);
        if (runCas) {
            if (!runCasPass()) {
                if (autoExp)
                    TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_GENERAL);
                restoreCallerOut();
                return false;
            }
        }
        HazardImage(vk_, d.cmd, d.output.image, outFmt.barrierAspect);
        HazardImage(vk_, d.cmd, histTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        HazardImage(vk_, d.cmd, recTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
        if (autoExp)
            TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_GENERAL);
        ++reuseCount_;
        restoreCallerOut();
        return true;
    }
    ++reuseCount_;
#endif

    // ---- Auto-exposure (AE ingest ahead of PRE) ----
    VkDescriptorSet aeSet = VK_NULL_HANDLE;
    auto ensureAeSet = [&]() -> VkDescriptorSet {
        if (aeSet != VK_NULL_HANDLE)
            return aeSet;
        aeSet = ring_.AllocSet(vk_, slot, RoleLayout::Ae, err);
        if (aeSet == VK_NULL_HANDLE)
            return VK_NULL_HANDLE;
        DescWriter w;
        w.SampledImage(kBindT(0), colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        w.StorageImage(kBindU(0), aeAtomic_.view, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(1), aeMip5_.view, VK_IMAGE_LAYOUT_GENERAL);
        w.StorageImage(kBindU(2), aeTex_.view, VK_IMAGE_LAYOUT_GENERAL);
        w.UniformBuffer(kBindB(0), uboRing_.buf, us.ae, kAeUboSize);
        w.Commit(vk_, aeSet);
        return aeSet;
    };
    if (autoExp) {
        if (rw > 5120u || rh > 2880u) {
            restoreCallerOut();
            return Fail("vk_provider: AE render exceeds u1 tile capacity");
        }
        VkDescriptorSet aset = ensureAeSet();
        if (aset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        if (aePipe_ == VK_NULL_HANDLE) {
            restoreCallerOut();
            return Fail("vk_provider: AE pipeline missing");
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, aePipe_);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Ae), 0, 1, &aset, 0, nullptr);
        uint32_t gx = 0, gy = 0, numWG = 0, mips = 0;
        policy::AeSpdDispatchDims(rw, rh, &gx, &gy, &numWG, &mips);
        (void)numWG;
        (void)mips;
        if (gx == 0u || gy == 0u) {
            restoreCallerOut();
            return Fail("vk_provider: AE dispatch unresolved");
        }
        vk_.CmdDispatch(d.cmd, gx, gy, 1u);
        HazardImage(vk_, d.cmd, aeAtomic_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        HazardImage(vk_, d.cmd, aeMip5_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // ---- PRE ----
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        TransitionImg(vk_, d.cmd, gridHistTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TransitionImg(vk_, d.cmd, recGridTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkDescriptorSet pset = ring_.AllocSet(vk_, slot, RoleLayout::Pre, err);
        if (pset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        bindPreSet(pset, gridHistTex_.view, recGridTex_.view);
        VkPipeline pp = EnsureGridPrePipe(colorspace_, err);
        if (pp == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Pre), 0, 1, &pset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (steerW_ + 15u) / 16u, (steerH_ + 15u) / 16u, 1u);
        CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
    } else
#endif
    {
        TransitionImg(vk_, d.cmd, histTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TransitionImg(vk_, d.cmd, recTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkDescriptorSet pset = ring_.AllocSet(vk_, slot, RoleLayout::Pre, err);
        if (pset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        bindPreSet(pset, histTex_.view, recTex_.view);
        VkPipeline pp = EnsurePrePipe(colorspace_, err);
        if (pp == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Pre), 0, 1, &pset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (uw + 15u) / 16u, (uh + 15u) / 16u, 1u);
        CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
        HazardImage(vk_, d.cmd, reprojTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    RecordDebugStageCopy(d.cmd, 0);

    // ---- Middle passes (numeric 1..N, common scratch arena) ----
    if (!ensureMiddleSet()) {
        restoreCallerOut();
        return false;
    }
#if FSR411_LITE_1080
#if FSR411_VEGA_FAST
    const int maxMiddle = 8;
#else
    const int maxMiddle = 7;
#endif
#else
    const int maxMiddle = 25;
#endif
    for (int num = 1; num <= maxMiddle; ++num) {
        const int idx = FindPassIndexByNum(activeTable_, activeCount_, num);
        if (idx < 0) {
            restoreCallerOut();
            return Fail("vk_provider: middle pass missing from active table");
        }
        const fsr411_pass_entry& e = activeTable_[idx];
        uint32_t dx[3] = {0, 0, 0};
        VkPipeline pipe = passPipes_[idx];
#if FSR411_LITE_1080 && FSR411_CHECKER
        int checkerIdx = -1;
        if (checkerActive_) {
            if (num == 2)
                checkerIdx = 0;
            else if (num == 4)
                checkerIdx = 1;
            else if (num == 6)
                checkerIdx = 2;
#if FSR411_VEGA_FAST
            else if (num == 7)
                checkerIdx = 3;
#endif
        }
        if (checkerIdx >= 0) {
            pipe = EnsureCheckerPassPipe(checkerIdx,
                                         static_cast<int>(checkerParity_ & 1u), err);
            if (pipe == VK_NULL_HANDLE) {
                restoreCallerOut();
                return false;
            }
            if (!policy::CheckerTileDispatch(num, liteOutW_, liteOutH_,
                                             (FSR411_VEGA_FAST != 0), dx) ||
                dx[0] == 0u) {
                restoreCallerOut();
                return Fail("vk_provider: checker middle dispatch unresolved");
            }
        } else
#endif
        {
            if (!ResolvePassDispatch(num, e, dx, err)) {
                restoreCallerOut();
                return false;
            }
        }
        if (pipe == VK_NULL_HANDLE || dx[0] == 0u || dx[1] == 0u || dx[2] == 0u) {
            restoreCallerOut();
            return Fail("vk_provider: middle pass pipeline/dispatch missing");
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::Middle), 0, 1, &middleSet, 0, nullptr);
        vk_.CmdDispatch(d.cmd, dx[0], dx[1], dx[2]);
        CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
        if (num >= 1 && num <= 8)
            RecordDebugStageCopy(d.cmd, num);
    }
    // DX RecordFrame re-copies stage 1 after the middle loop, so stage1 is the
    // post-middle snapshot (same bytes as stage8). Mirror that here.
    RecordDebugStageCopy(d.cmd, 1);

    // ---- POST ----
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (gridActive_) {
        VkDescriptorSet aset = VK_NULL_HANDLE;
        aset = ring_.AllocSet(vk_, slot, RoleLayout::PostAGrid, err);
        if (aset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        {
            DescWriter w;
            w.StorageBuffer(kBindT(18), weightBuf);
            w.StorageImage(kBindU(4), steerTex_.view, VK_IMAGE_LAYOUT_GENERAL);
            w.StorageImage(kBindU(5), recGrid2Tex_.view, VK_IMAGE_LAYOUT_GENERAL);
            w.StorageBuffer(kBindU(11), scratchBuf_.buf);
            w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPost, kMlsrUboSize);
            w.Commit(vk_, aset);
        }
        VkPipeline gpipeA = EnsureGridPostAPipe(err);
        if (gpipeA == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gpipeA);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::PostAGrid), 0, 1, &aset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (gridW_ + 31u) / 32u, (gridH_ + 7u) / 8u, 1u);
        CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
        RecordDebugStageCopy(d.cmd, 9);
        TransitionImg(vk_, d.cmd, steerTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkDescriptorSet bset = ring_.AllocSet(vk_, slot, RoleLayout::PostBGrid, err);
        if (bset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        {
            DescWriter w;
            w.SampledImage(kBindT(0), gridHistTex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            w.SampledImage(kBindT(1), mvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            w.SampledImage(kBindT(2), depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            w.SampledImage(kBindT(3), colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            w.SampledImage(kBindT(10), steerTex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            w.SampledImage(kBindT(17), expoView, expoLayout);
            w.StorageImage(kBindU(1), gridHist2Tex_.view, VK_IMAGE_LAYOUT_GENERAL);
            w.StorageImage(kBindU(2), outTargetView, VK_IMAGE_LAYOUT_GENERAL);
            w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPost, kMlsrUboSize);
            w.Sampler(kBindS(0), sampler_);
            w.Commit(vk_, bset);
        }
        VkPipeline bpipe = EnsureGridPostBPipe(colorspace_, ghostGuardMode_ > 0,
                                              histFilterMode_ > 0, err);
        if (bpipe == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bpipe);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::PostBGrid), 0, 1, &bset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, (uw + 15u) / 16u, (uh + 15u) / 16u, 1u);
        RecordDebugStageCopy(d.cmd, 10);
        TransitionImg(vk_, d.cmd, steerTex_, VK_IMAGE_LAYOUT_GENERAL);
        HazardImage(vk_, d.cmd, gridHist2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        HazardImage(vk_, d.cmd, recGrid2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        TransitionImg(vk_, d.cmd, gridHistTex_, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImg(vk_, d.cmd, recGridTex_, VK_IMAGE_LAYOUT_GENERAL);
        std::swap(gridHistTex_, gridHist2Tex_);
        std::swap(recGridTex_, recGrid2Tex_);
        HazardImage(vk_, d.cmd, gridHistTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        HazardImage(vk_, d.cmd, recGridTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
    } else
#endif
    {
        TransitionImg(vk_, d.cmd, reprojTex_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
#if FSR411_LITE_1080 && FSR411_CHECKER
        if (checkerActive_) {
            VkDescriptorSet pset = bindPostSet(hist2Tex_.view, rec2Tex_.view);
            if (pset == VK_NULL_HANDLE) {
                restoreCallerOut();
                return false;
            }
            VkPipelineLayout postLayout = ring_.PipeLayout(RoleLayout::Post);
#if FSR411_VEGA_FAST
            {
                VkPipeline pa = EnsureCheckerPassPipe(4, static_cast<int>(checkerParity_ & 1u), err);
                if (pa == VK_NULL_HANDLE) {
                    restoreCallerOut();
                    return false;
                }
                uint32_t dx25[3] = {0, 0, 0};
                if (!policy::CheckerTileDispatch(25, liteOutW_, liteOutH_, true, dx25) ||
                    dx25[0] == 0u) {
                    restoreCallerOut();
                    return Fail("vk_provider: checker POST_A dispatch unresolved");
                }
                vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pa);
                vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          postLayout, 0, 1, &pset, 0, nullptr);
                vk_.CmdDispatch(d.cmd, dx25[0], dx25[1], dx25[2]);
                CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
                RecordDebugStageCopy(d.cmd, 9);
            }
#endif
            {
                VkPipeline pb = EnsureCheckerPostPipe(colorspace_,
                                                      static_cast<int>(checkerParity_ & 1u), err);
                if (pb == VK_NULL_HANDLE) {
                    restoreCallerOut();
                    return false;
                }
                uint32_t dx26[3] = {0, 0, 0};
                if (!policy::CheckerTileDispatch(26, liteOutW_, liteOutH_,
                                                 (FSR411_VEGA_FAST != 0), dx26) ||
                    dx26[0] == 0u) {
                    restoreCallerOut();
                    return Fail("vk_provider: checker POST dispatch unresolved");
                }
                vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pb);
                vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          postLayout, 0, 1, &pset, 0, nullptr);
                vk_.CmdDispatch(d.cmd, dx26[0], dx26[1], dx26[2]);
                RecordDebugStageCopy(d.cmd, 10);
            }
            HazardImage(vk_, d.cmd, hist2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            HazardImage(vk_, d.cmd, rec2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            HazardImage(vk_, d.cmd, outTargetImage, outTargetAspect);

            VkDescriptorSet wset = bindReuseSet(histTex_.view, recTex_.view,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            if (wset == VK_NULL_HANDLE) {
                restoreCallerOut();
                return false;
            }
            const int wpar = static_cast<int>(checkerParity_ & 1u);
            const int wseam = static_cast<int>(checkerFeather_ & 3u);
            VkPipeline wpipe = EnsureCheckerWarpPipe(colorspace_, wpar, wseam, err);
            if (wpipe == VK_NULL_HANDLE && colorspace_ != 0) {
                if (err)
                    err->clear();
                wpipe = EnsureCheckerWarpPipe(0, wpar, wseam, err);
            }
            if (wpipe == VK_NULL_HANDLE) {
                restoreCallerOut();
                return false;
            }
            vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wpipe);
            vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      ring_.PipeLayout(RoleLayout::Reuse), 0, 1, &wset, 0, nullptr);
            vk_.CmdDispatch(d.cmd, (uw + 7u) / 8u, (uh + 7u) / 8u, 1u);
            HazardImage(vk_, d.cmd, outTargetImage, outTargetAspect);
            HazardImage(vk_, d.cmd, hist2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            HazardImage(vk_, d.cmd, rec2Tex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            TransitionImg(vk_, d.cmd, histTex_, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImg(vk_, d.cmd, recTex_, VK_IMAGE_LAYOUT_GENERAL);
            std::swap(histTex_, hist2Tex_);
            std::swap(recTex_, rec2Tex_);
            HazardImage(vk_, d.cmd, histTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            HazardImage(vk_, d.cmd, recTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
        } else
#endif
        {
            TransitionImg(vk_, d.cmd, histTex_, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImg(vk_, d.cmd, recTex_, VK_IMAGE_LAYOUT_GENERAL);
            HazardImage(vk_, d.cmd, histTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
            HazardImage(vk_, d.cmd, recTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);

            VkDescriptorSet pset = bindPostSet(histTex_.view, recTex_.view);
            if (pset == VK_NULL_HANDLE) {
                restoreCallerOut();
                return false;
            }
            VkPipelineLayout postLayout = ring_.PipeLayout(RoleLayout::Post);
#if FSR411_LITE_1080 && FSR411_VEGA_FAST
            {
                const int idx25 = FindPassIndexByNum(activeTable_, activeCount_, 25);
                if (idx25 < 0) {
                    restoreCallerOut();
                    return Fail("vk_provider: PASS_25 missing from active table");
                }
                VkPipeline pa = passPipes_[idx25];
                if (pa == VK_NULL_HANDLE) {
                    restoreCallerOut();
                    return Fail("vk_provider: PASS_25 pipeline missing");
                }
                const uint32_t dxA = ((liteOutW_ / 2u) + 31u) / 32u;
                const uint32_t dyA = ((liteOutH_ / 2u) + 7u) / 8u;
                if (dxA == 0u || dyA == 0u) {
                    restoreCallerOut();
                    return Fail("vk_provider: PASS_25 dispatch unresolved");
                }
                vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pa);
                vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          postLayout, 0, 1, &pset, 0, nullptr);
                vk_.CmdDispatch(d.cmd, dxA, dyA, 1u);
                CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);
                RecordDebugStageCopy(d.cmd, 9);
            }
#endif
            {
                VkPipeline pb = EnsurePostPipe(colorspace_, err);
                if (pb == VK_NULL_HANDLE) {
                    restoreCallerOut();
                    return false;
                }
                const uint32_t dx26 = (uw + 31u) / 32u;
                const uint32_t dy26 = (uh + 31u) / 32u;
                vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pb);
                vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          postLayout, 0, 1, &pset, 0, nullptr);
                vk_.CmdDispatch(d.cmd, dx26, dy26, 1u);
                RecordDebugStageCopy(d.cmd, 10);
            }
        }
    }

    // ---- RCAS (stock order: after POST, temp -> caller output) ----
    if (runCas) {
        if (!runCasPass()) {
            restoreCallerOut();
            return false;
        }
    }

    // ---- Checker adaptive guard ----
#if FSR411_LITE_1080 && FSR411_CHECKER
    if (checkerAdapt_ && guardOut_.buf != VK_NULL_HANDLE) {
        VkPipeline gpipe = EnsureGuardPipe(err);
        if (gpipe == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        VkDescriptorSet gset = ring_.AllocSet(vk_, slot, RoleLayout::CheckerGuard, err);
        if (gset == VK_NULL_HANDLE) {
            restoreCallerOut();
            return false;
        }
        {
            DescWriter w;
            w.SampledImage(kBindT(1), mvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            w.StorageBuffer(kBindU(0), guardOut_.buf, 0, 16u);
            w.UniformBuffer(kBindB(1), uboRing_.buf, us.mlsrPost, kMlsrUboSize);
            w.Commit(vk_, gset);
        }
        vk_.CmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gpipe);
        vk_.CmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  ring_.PipeLayout(RoleLayout::CheckerGuard), 0, 1, &gset, 0, nullptr);
        vk_.CmdDispatch(d.cmd, 1u, 1u, 1u);
        CmdBufferBarrier(vk_, d.cmd, guardOut_.buf, 0, 16u,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy gc = {};
        gc.srcOffset = 0;
        gc.dstOffset = 0;
        gc.size = 16u;
        vk_.CmdCopyBuffer(d.cmd, guardOut_.buf, guardRb_[slot].buf, 1, &gc);
        CmdBufferBarrier(vk_, d.cmd, guardOut_.buf, 0, 16u,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        CmdBufferBarrier(vk_, d.cmd, guardRb_[slot].buf, 0, 16u,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        guardHave_ = true;
    }
#endif

    // ---- Restore internal image invariants ----
#if FSR411_LITE_1080 && FSR411_NEURAL_GRID
    if (!gridActive_)
#endif
    {
        TransitionImg(vk_, d.cmd, reprojTex_, VK_IMAGE_LAYOUT_GENERAL);
    }
    if (autoExp)
        TransitionImg(vk_, d.cmd, aeTex_, VK_IMAGE_LAYOUT_GENERAL);

    // Final UAV barriers (output, history, recurrent, scratch).
    HazardImage(vk_, d.cmd, d.output.image, outFmt.barrierAspect);
    HazardImage(vk_, d.cmd, histTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
    HazardImage(vk_, d.cmd, recTex_.img, VK_IMAGE_ASPECT_COLOR_BIT);
    CmdComputeBufferBarrier(vk_, d.cmd, scratchBuf_.buf);

    // Debug plane copies (ORACLE_DUMPPLANE) for cross-backend bisect.
    if (dbgPlaneEnabled_) {
        VkImg* dbgImgs[3] = {&reprojTex_, &histTex_, &recTex_};
        for (int i = 0; i < 3; ++i) {
            VkImg& img = *dbgImgs[i];
            if (img.img == VK_NULL_HANDLE || dbgPlaneBuf_[i].buf == VK_NULL_HANDLE)
                continue;
            const VkImageLayout old = img.layout;
            CmdImageBarrier(vk_, d.cmd, img.img, VK_IMAGE_ASPECT_COLOR_BIT, old,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel = 0;
            region.imageSubresource.baseArrayLayer = 0;
            region.imageSubresource.layerCount = 1;
            region.imageOffset = {0, 0, 0};
            region.imageExtent = {img.width, img.height, 1};
            vk_.CmdCopyImageToBuffer(d.cmd, img.img,
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     dbgPlaneBuf_[i].buf, 1, &region);
            CmdImageBarrier(vk_, d.cmd, img.img, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, old,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }

    restoreCallerOut();
    return true;
}

bool VkProvider::DebugSavePlane(int which, const char* path)
{
    if (!path || which < 0 || which > 2 || !dbgPlaneEnabled_)
        return false;
    const VkBuf& b = dbgPlaneBuf_[which];
    if (b.buf == VK_NULL_HANDLE || !b.mapped)
        return false;
    if (!b.coherent && vk_.InvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vk_.InvalidateMappedMemoryRanges(vk_.device, 1, &r);
    }
    const uint32_t bpp = (which == 2) ? 4u : 8u;
    const size_t bytes =
        static_cast<size_t>(cfg_.maxUpscaleW) * cfg_.maxUpscaleH * bpp;
    std::ofstream f(path, std::ios::binary);
    if (!f)
        return false;
    f.write(static_cast<const char*>(b.mapped), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

void VkProvider::RecordDebugStageCopy(VkCommandBuffer cmd, int idx)
{
    if (!dbgStageEnabled_ || !cmd || idx < 0 || idx > 15)
        return;
    VkBuf& dst = dbgStageBuf_[idx];
    if (dst.buf == VK_NULL_HANDLE || scratchBuf_.buf == VK_NULL_HANDLE)
        return;
    CmdBufferBarrier(vk_, cmd, scratchBuf_.buf, 0, VK_WHOLE_SIZE,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy c = {};
    c.srcOffset = 0;
    c.dstOffset = 0;
    c.size = static_cast<VkDeviceSize>(scratchSize_);
    vk_.CmdCopyBuffer(cmd, scratchBuf_.buf, dst.buf, 1, &c);
    CmdBufferBarrier(vk_, cmd, dst.buf, 0, VK_WHOLE_SIZE,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

bool VkProvider::DebugSaveStage(int idx, const char* path)
{
    if (!path || idx < 0 || idx > 15 || !dbgStageEnabled_)
        return false;
    const VkBuf& b = dbgStageBuf_[idx];
    if (b.buf == VK_NULL_HANDLE || !b.mapped)
        return false;
    if (!b.coherent && vk_.InvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vk_.InvalidateMappedMemoryRanges(vk_.device, 1, &r);
    }
    std::ofstream f(path, std::ios::binary);
    if (!f)
        return false;
    f.write(static_cast<const char*>(b.mapped), static_cast<std::streamsize>(scratchSize_));
    return static_cast<bool>(f);
}

}  // namespace fsr411::vk
