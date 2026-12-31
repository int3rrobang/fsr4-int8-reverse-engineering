// SPDX-License-Identifier: MIT
// Pure FSR 4.1.1 frame policy shared by the D3D12 host and the Vulkan
// backend: image-class and preset selection, FFX query math, per-pass
// dispatch geometry, and exact CPU constant-buffer byte layouts.
//
// Zero D3D12/Vulkan dependencies: standard C++17 and plain integer constants
// only. Constant-buffer writers emit the verified D3D12 / -fvk-use-dx-layout
// byte offsets directly into caller-owned buffers.
#pragma once

#include <stdint.h>

namespace fsr411 {
namespace policy {

// Create-time class boundary (mirrors AMD ffx_provider_fsr4_dx12.cpp:1424):
// maxUpscale <= 1920x1080 -> 1080 class; <= 3840x2160 -> 2160 class;
// <= 7680x4320 -> 4320 class; above -> REFUSE at creation.
enum class ImgClass { C1080 = 0, C2160 = 1, C4320 = 2 };

constexpr uint32_t kMaxUpscale1080W = 1920, kMaxUpscale1080H = 1080;
constexpr uint32_t kMaxUpscale2160W = 3840, kMaxUpscale2160H = 2160;
constexpr uint32_t kMaxUpscale4320W = 7680, kMaxUpscale4320H = 4320;

// Scratch/initializer geometry per upscale class.
constexpr uint64_t kScratch1080Lite = 25027392ull;
constexpr uint64_t kScratch2160Lite = 99820992ull;
constexpr uint64_t kScratch4320Lite = 398707392ull;
constexpr uint64_t kScratch1080Full = 20880256ull;
constexpr uint64_t kScratch2160Full = 83232256ull;
constexpr uint64_t kScratch4320Full = 332352256ull;

ImgClass SelectImgClass(uint32_t maxUpscaleW, uint32_t maxUpscaleH);
uint64_t ScratchSizeForClass(ImgClass cls, bool isLite);

// Ultra Performance preset detect: both axes at least 2.95x (>= 295/100).
bool IsUltraPerformanceRatio(uint32_t maxRenderW, uint32_t maxRenderH,
                             uint32_t maxUpscaleW, uint32_t maxUpscaleH);

// FFX_MLSR_COLORSPACE for a frame: 0 LINEAR, 1 NON_LINEAR, 2 SRGB, 3 PQ.
// Priority: dispatch PQ > dispatch sRGB > create non-linear > linear.
int ResolveColorspace(uint32_t createFlags, uint32_t dispatchFlags);

// ---- Pure math & FFX query helpers ----
float Halton(int index, int base);
uint16_t FloatToHalfRNE(float f);
void CasConstants(float sharpness, float preExposure, uint32_t outCon[4],
                  float* outPreExp);
bool GetUpscaleRatio(uint32_t qualityMode, float* outRatio);
bool GetRenderResolution(uint32_t displayW, uint32_t displayH, uint32_t qualityMode,
                         uint32_t* outW, uint32_t* outH);
bool GetJitterPhaseCount(uint32_t renderW, uint32_t displayW, int32_t* outPhaseCount);
bool GetJitterOffset(int32_t index, int32_t phaseCount, float* outX, float* outY);
uint64_t EstimateGpuMemoryUsage(uint32_t maxUpscaleW, uint32_t maxUpscaleH,
                                bool isLite, uint64_t initBufSize);

// ---- Dispatch geometry calculators ----
// DRS per-output dispatch geometry (pass 1..25; PRE/POST are ceil(out/16,32)
// and resolved by the caller). Returns false fail-closed when no rule applies.
bool Drs2160Dispatch(uint32_t passNum, uint32_t outW, uint32_t outH,
                     uint32_t* x, uint32_t* y, uint32_t* z);
// Universal-res UP derivation: same laws as Drs2160Dispatch with per-class
// tier maxima (pass 1..25).
bool UpDerivedDispatch(uint32_t passNum, uint32_t outW, uint32_t outH, ImgClass cls,
                       uint32_t* x, uint32_t* y, uint32_t* z);
// Lite dynamic sub-class dispatch (passes 0..8/25/26). Returns false when the
// pass has no derived rule (caller falls back to the manifest table).
bool LiteResolveDispatch(int passNum, uint32_t outW, uint32_t outH, ImgClass cls,
                         bool isVegaFast, uint32_t dx[3]);
// Checkerboard mode-3 active-tile geometry (vega-fast or generic / fp32-exact).
bool CheckerTileDispatch(int passNum, uint32_t outW, uint32_t outH, bool isVegaFast,
                         uint32_t dx[3]);
// Stock ffxSpdSetup: tile grid, work-group count, and mip count from render size.
void AeSpdDispatchDims(uint32_t renderW, uint32_t renderH, uint32_t* gx, uint32_t* gy,
                       uint32_t* numWG, uint32_t* mips);

// ---- Exact CPU constant-buffer byte fillers ----
// MlsrCbParams mirrors the per-frame MLSR constants patched into the PRE/POST
// CBVs (frame.cpp:PatchFrameCbvs). Grid dims occupy the 16 bytes at +100..+115
// when hasGrid is set (zero otherwise).
struct MlsrCbParams {
    float jx, jy, mvx, mvy, mvjcx, mvjcy;
    uint32_t reset;
    float preExp, prevPreExp;
    uint32_t rcasEnabled;
    float rcasSharpness;
    uint32_t rw, rh, uw, uh;
    bool hasGrid = false;
    uint32_t gridW = 0, gridH = 0, steerW = 0, steerH = 0;
    bool depthInverted = true;  // written at +116 for SPIR-V runtime depth mode
};

// Zeroes 256 B then writes the 100-B PRE/POST header at +0..+99 plus optional
// grid dims at +100..+115. Invalid (zero) dimensions leave the buffer zeroed.
void FillMlsrConstants(uint8_t* dst256, const MlsrCbParams& p);
// Zeroes 512 B then writes the 17 uint4 tensor-size tier slots from 8-aligned
// outW/outH using the capture-decoded divisor map.
void FillTensorSizesCb(uint8_t* dst512, uint32_t outW, uint32_t outH);
// Zeroes 64 B then writes the 40-B AutoExposureSPDConstants + viewport rect.
void FillAeSpdCb(uint8_t* dst64, uint32_t renderW, uint32_t renderH, float preExposure);
// Zeroes 64 B then writes the 32-B RCAS constants (con[0..3], preExposure, pad).
void FillCasCb(uint8_t* dst64, float sharpness, float preExposure);

// ---- Surface format predicates (FfxApiSurfaceFormat values) ----
bool IsFloatSurfaceFormat(uint32_t fmt);
bool IsSupportedColorFormat(uint32_t fmt);
bool IsSupportedDepthFormat(uint32_t fmt);
bool IsSupportedMvFormat(uint32_t fmt);
bool IsSupportedOutputFormat(uint32_t fmt);

}  // namespace policy
}  // namespace fsr411
