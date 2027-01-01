// SPDX-License-Identifier: MIT
// Pure FSR 4.1.1 frame policy implementation. Ported from the D3D12 host
// (provider.cpp / frame.cpp / ffx_api_impl.cpp) with no backend dependencies.
#include "frame_policy.h"

#include "ffx_api_types.h"

#include <cmath>
#include <cstring>

namespace fsr411 {
namespace policy {

namespace {

// FFX upscale flag bits (ffx_upscale.h). Kept local so this unit needs only
// the self-contained ffx_api_types.h surface-format enum.
constexpr uint32_t kDispatchFlagNonLinearSrgb = (1u << 1);
constexpr uint32_t kDispatchFlagNonLinearPq = (1u << 2);
constexpr uint32_t kCreateFlagNonLinearColorspace = (1u << 8);

inline void PutU32(uint8_t* dst, size_t off, uint32_t v) {
    std::memcpy(dst + off, &v, sizeof v);
}

inline void PutF32(uint8_t* dst, size_t off, float v) {
    std::memcpy(dst + off, &v, sizeof v);
}

// Source-grounded epilogue kernel group count: a=maxX+1-x, b=maxY+1-y,
// c=min(a,5), d=min(b,1), e=x+1, f=e+c, g=y*c, h=f*d, i=f+y, j=i+g, k=j+h;
// groups = ceil((k + extra)/32).
inline uint32_t EpiGroups(uint32_t mx, uint32_t my, uint32_t tx, uint32_t ty,
                          uint32_t extra) {
    const uint32_t a = mx + 1u - tx;
    const uint32_t b = my + 1u - ty;
    const uint32_t c = a < 5u ? a : 5u;
    const uint32_t d = b < 1u ? b : 1u;
    const uint32_t f = (tx + 1u) + c;
    const uint32_t k = f + ty + ty * c + f * d + extra;
    return (k + 31u) / 32u;
}

}  // namespace

ImgClass SelectImgClass(uint32_t maxUpscaleW, uint32_t maxUpscaleH) {
    if (maxUpscaleW <= kMaxUpscale1080W && maxUpscaleH <= kMaxUpscale1080H)
        return ImgClass::C1080;
    if (maxUpscaleW <= kMaxUpscale2160W && maxUpscaleH <= kMaxUpscale2160H)
        return ImgClass::C2160;
    return ImgClass::C4320;
}

uint64_t ScratchSizeForClass(ImgClass cls, bool isLite) {
    switch (cls) {
        case ImgClass::C1080: return isLite ? kScratch1080Lite : kScratch1080Full;
        case ImgClass::C2160: return isLite ? kScratch2160Lite : kScratch2160Full;
        case ImgClass::C4320: return isLite ? kScratch4320Lite : kScratch4320Full;
    }
    return isLite ? kScratch4320Lite : kScratch4320Full;
}

bool IsUltraPerformanceRatio(uint32_t maxRenderW, uint32_t maxRenderH,
                             uint32_t maxUpscaleW, uint32_t maxUpscaleH) {
    return maxRenderW && maxRenderH &&
           (uint64_t)maxUpscaleW * 100u >= (uint64_t)maxRenderW * 295u &&
           (uint64_t)maxUpscaleH * 100u >= (uint64_t)maxRenderH * 295u;
}

int ResolveColorspace(uint32_t createFlags, uint32_t dispatchFlags) {
    if (dispatchFlags & kDispatchFlagNonLinearPq) return 3;
    if (dispatchFlags & kDispatchFlagNonLinearSrgb) return 2;
    if (createFlags & kCreateFlagNonLinearColorspace) return 1;
    return 0;
}

float Halton(int index, int base) {
    float f = 1.0f, r = 0.0f;
    while (index > 0) {
        f /= (float)base;
        r += f * (float)(index % base);
        index /= base;
    }
    return r;
}

uint16_t FloatToHalfRNE(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu)  // inf/nan
        return (uint16_t)(sign | 0x7c00u |
                          (mant ? (mant >> 13) | ((mant & 0x7fffffu) ? 1u : 0u) : 0u));
    const int32_t e = (int32_t)exp - 112;  // -127 bias +15 half bias
    if (e >= 31)
        return (uint16_t)(sign | 0x7bffu);  // overflow -> max half (finite)
    if (e <= 0) {
        // Subnormal-or-zero: shift mantissa (with hidden 1) RNE.
        if (e < -10)
            return (uint16_t)sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (h & 1u)))
            ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
        ++h;
    return (uint16_t)(sign | h);
}

void CasConstants(float sharpness, float preExposure, uint32_t outCon[4],
                  float* outPreExp) {
    // Stock provider (ffx_provider_fsr4_dx12.cpp:2507) + public FsrRcasCon
    // (ffx_fsr1.h): stops = -2*sharpness + 2, linear = exp2(-stops).
    const float stops = -2.0f * sharpness + 2.0f;
    const float lin = std::exp2(-stops);
    uint32_t u;
    std::memcpy(&u, &lin, sizeof u);
    const uint16_t h = FloatToHalfRNE(lin);
    outCon[0] = u;                                  // live: shader consumes this
    outCon[1] = (uint32_t)h | ((uint32_t)h << 16);  // spec pack, shader-dead
    outCon[2] = 0;
    outCon[3] = 0;
    if (outPreExp) *outPreExp = preExposure;
}

bool GetUpscaleRatio(uint32_t qualityMode, float* outRatio) {
    float ratio = 0.0f;
    switch (qualityMode) {
        case 0: ratio = 1.0f; break;  // NATIVEAA
        case 1: ratio = 1.5f; break;  // QUALITY
        case 2: ratio = 1.7f; break;  // BALANCED
        case 3: ratio = 2.0f; break;  // PERFORMANCE
        case 4: ratio = 3.0f; break;  // ULTRA_PERFORMANCE
        default: return false;
    }
    if (outRatio) *outRatio = ratio;
    return true;
}

bool GetRenderResolution(uint32_t displayW, uint32_t displayH, uint32_t qualityMode,
                         uint32_t* outW, uint32_t* outH) {
    if (qualityMode > 4u) return false;
    float ratio = 1.0f;
    switch (qualityMode) {
        case 1: ratio = 1.5f; break;
        case 2: ratio = 1.7f; break;
        case 3: ratio = 2.0f; break;
        case 4: ratio = 3.0f; break;
        default: break;
    }
    if (outW) *outW = (uint32_t)((float)displayW / ratio);
    if (outH) *outH = (uint32_t)((float)displayH / ratio);
    return true;
}

bool GetJitterPhaseCount(uint32_t renderW, uint32_t displayW, int32_t* outPhaseCount) {
    if (!renderW || !displayW) return false;
    const float k = (float)displayW / (float)renderW;
    if (outPhaseCount) *outPhaseCount = (int32_t)(8.0f * k * k);
    return true;
}

bool GetJitterOffset(int32_t index, int32_t phaseCount, float* outX, float* outY) {
    if (phaseCount <= 0) return false;
    const int idx = (index % phaseCount) + 1;
    if (outX) *outX = Halton(idx, 2) - 0.5f;
    if (outY) *outY = Halton(idx, 3) - 0.5f;
    return true;
}

uint64_t EstimateGpuMemoryUsage(uint32_t maxUpscaleW, uint32_t maxUpscaleH,
                                bool isLite, uint64_t initBufSize) {
    // Per-class totals: scratch + t18 + history/reproj (RGBA16F) + recurrent
    // (RGBA8) at max upscale + pre/post CBVs.
    const bool c4320 = maxUpscaleW > kMaxUpscale2160W || maxUpscaleH > kMaxUpscale2160H;
    const bool c2160 = maxUpscaleW > kMaxUpscale1080W || maxUpscaleH > kMaxUpscale1080H;
    uint64_t scratch = 0, histReproj = 0, recurrent = 0;
    if (c4320) {
        scratch = ScratchSizeForClass(ImgClass::C4320, isLite);
        histReproj = 265420800ull;
        recurrent = 132710400ull;
    } else if (c2160) {
        scratch = ScratchSizeForClass(ImgClass::C2160, isLite);
        histReproj = 66355200ull;
        recurrent = 33177600ull;
    } else {
        scratch = ScratchSizeForClass(ImgClass::C1080, isLite);
        histReproj = 16588800ull;
        recurrent = 8294400ull;
    }
    return scratch + initBufSize + histReproj + recurrent + histReproj + 35584ull +
           24576ull;
}

bool Drs2160Dispatch(uint32_t pass, uint32_t outW, uint32_t outH,
                     uint32_t* x, uint32_t* y, uint32_t* z) {
    if (!x || !y || !z) return false;
    if (outW == 0 || outH == 0) return false;
    // Above 7680x4320: no class served (fail-closed, mirrors stock AMD).
    if (outW > kMaxUpscale4320W || outH > kMaxUpscale4320H) return false;
    if (pass < 1 || pass > 25) return false;
    // The tensor graph operates on 8-aligned extents even when the output
    // surface is odd-sized (the native sample is 1924x1055 -> 1928x1056).
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    switch (pass) {
        // Neural group A: 2560x1440 -> 20x720, 3840x2160 -> 30x1080.
        case 2: case 4: case 24:
            *x = (aw + 127u) / 128u; *y = ah / 2u; *z = 1u;
            return true;
        // Neural group B: 10x360 / 15x540.
        case 6: case 8: case 10: case 20: case 22:
            *x = (aw + 255u) / 256u; *y = ah / 4u; *z = 1u;
            return true;
        // Neural group C: 5x180 / 8x270.
        case 12: case 14: case 16: case 18:
            *x = (aw + 511u) / 512u; *y = ah / 8u; *z = 1u;
            return true;
        default:
            break;
    }
    // Epilogue tiers: tier maxima 1920x1080 / 960x540 / 480x270 for the
    // 2160 class, doubled for the 4320 class.
    const bool is4320 = outW > kMaxUpscale2160W || outH > kMaxUpscale2160H;
    uint32_t mx = 0, my = 0, div = 0;
    switch (pass) {
        case 1: case 3: case 5: case 23: case 25:
            mx = is4320 ? 3840u : 1920u; my = is4320 ? 2160u : 1080u; div = 2u; break;
        case 7: case 9: case 11: case 19: case 21:
            mx = is4320 ? 1920u : 960u; my = is4320 ? 1080u : 540u; div = 4u; break;
        case 13: case 15: case 17:
            mx = is4320 ? 960u : 480u; my = is4320 ? 540u : 270u; div = 8u; break;
        default: return false;
    }
    const uint32_t tx = aw / div, ty = ah / div;
    // In-class outputs keep tx <= mx and ty <= my (bounds checked above), so
    // the maxX+1-tx / maxY+1-ty differences cannot underflow.
    const uint32_t a = mx + 1u - tx;
    const uint32_t b = my + 1u - ty;
    const uint32_t c = a < 5u ? a : 5u;
    const uint32_t d = b < 1u ? b : 1u;
    const uint32_t e = tx + 1u;
    const uint32_t f = e + c;
    const uint32_t g = ty * c;
    const uint32_t h = f * d;
    const uint32_t i = f + ty;
    const uint32_t j = i + g;
    const uint32_t k = j + h;
    *x = (k + 31u) / 32u; *y = 1u; *z = 1u;
    return true;
}

bool UpDerivedDispatch(uint32_t pass, uint32_t outW, uint32_t outH, ImgClass cls,
                       uint32_t* x, uint32_t* y, uint32_t* z) {
    if (!x || !y || !z) return false;
    if (outW == 0 || outH == 0) return false;
    if (pass < 1 || pass > 25) return false;
    // 8-aligned working dims (tensor law; the UP-1055 capture proves groups
    // derive from the ALIGNED height: 1055 -> 1056/2=528, /4=264, /8=132).
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    switch (pass) {
        case 2: case 4: case 24:
            *x = (aw + 127u) / 128u; *y = ah / 2u; *z = 1u;
            return true;
        case 6: case 8: case 10: case 20: case 22:
            *x = (aw + 255u) / 256u; *y = ah / 4u; *z = 1u;
            return true;
        case 12: case 14: case 16: case 18:
            *x = (aw + 511u) / 512u; *y = ah / 8u; *z = 1u;
            return true;
        default: break;
    }
    // Epilogue tier formula with per-class tier maxima.
    uint32_t mx = 0, my = 0, div = 0;
    switch (cls) {
        case ImgClass::C1080:
            mx = 960u;  my = 540u;  div = 2u; break;
        case ImgClass::C2160:
            mx = 1920u; my = 1080u; div = 2u; break;
        case ImgClass::C4320:
            mx = 3840u; my = 2160u; div = 2u; break;
        default: return false;
    }
    switch (pass) {
        case 7: case 9: case 11: case 19: case 21:
            mx /= 2u; my /= 2u; div = 4u; break;
        case 13: case 15: case 17:
            mx /= 4u; my /= 4u; div = 8u; break;
        default: break;
    }
    if ((aw % div) != 0u || (ah % div) != 0u) return false;
    const uint32_t tx = aw / div, ty = ah / div;
    if (tx > mx || ty > my) return false;
    const uint32_t a = mx + 1u - tx;
    const uint32_t b = my + 1u - ty;
    const uint32_t c = a < 5u ? a : 5u;
    const uint32_t d = b < 1u ? b : 1u;
    const uint32_t e = tx + 1u;
    const uint32_t f = e + c;
    const uint32_t g = ty * c;
    const uint32_t h = f * d;
    const uint32_t i = f + ty;
    const uint32_t j = i + g;
    const uint32_t k = j + h;
    *x = (k + 31u) / 32u; *y = 1u; *z = 1u;
    return true;
}

bool LiteResolveDispatch(int passNum, uint32_t outW, uint32_t outH, ImgClass cls,
                         bool isVegaFast, uint32_t dx[3]) {
    if (!dx) return false;
    if (outW == 0u || outH == 0u) return false;
    const uint32_t scale =
        (cls == ImgClass::C4320) ? 4u : (cls == ImgClass::C2160) ? 2u : 1u;
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    const uint32_t workW = aw / 2u;
    const uint32_t workH = ah / 2u;
    const uint32_t halfW = aw / 4u;
    const uint32_t halfH = ah / 4u;
    if (isVegaFast) {
        switch (passNum) {
            case 0:
                dx[0] = (outW + 15u) / 16u; dx[1] = (outH + 15u) / 16u; dx[2] = 1u;
                return true;
            case 1:
                dx[0] = EpiGroups(960u * scale, 540u * scale, workW, workH, 1u);
                dx[1] = 1u; dx[2] = 1u;
                return true;
            case 2:
                dx[0] = (workW + 63u) / 64u; dx[1] = (workH + 7u) / 8u; dx[2] = 1u;
                return true;
            case 3:
            case 5:
                dx[0] = EpiGroups(480u * scale, 270u * scale, halfW, halfH, 0u);
                dx[1] = 1u; dx[2] = 1u;
                return true;
            case 4:
            case 6:
                dx[0] = (halfW + 15u) / 16u; dx[1] = (halfH + 7u) / 8u; dx[2] = 1u;
                return true;
            case 7:
                dx[0] = (halfW + 31u) / 32u; dx[1] = (halfH + 3u) / 4u; dx[2] = 1u;
                return true;
            case 8:
                dx[0] = EpiGroups(960u * scale, 540u * scale, workW, workH, 0u);
                dx[1] = 1u; dx[2] = 1u;
                return true;
            case 25:
                dx[0] = ((outW / 2u) + 31u) / 32u; dx[1] = ((outH / 2u) + 7u) / 8u;
                dx[2] = 1u;
                return true;
            case 26:
                dx[0] = (outW + 31u) / 32u; dx[1] = (outH + 31u) / 32u; dx[2] = 1u;
                return true;
            default:
                return false;
        }
    }
    switch (passNum) {
        case 0:
            dx[0] = (outW + 15u) / 16u; dx[1] = (outH + 15u) / 16u; dx[2] = 1u;
            return true;
        case 1:
            dx[0] = EpiGroups(960u * scale, 540u * scale, workW, workH, 1u);
            dx[1] = 1u; dx[2] = 1u;
            return true;
        case 2:
            dx[0] = (workW + 31u) / 32u; dx[1] = (workH + 3u) / 4u; dx[2] = 1u;
            return true;
        case 3:
        case 5:
            dx[0] = EpiGroups(480u * scale, 270u * scale, halfW, halfH, 0u);
            dx[1] = 1u; dx[2] = 1u;
            return true;
        case 4:
        case 6:
            dx[0] = (halfW + 31u) / 32u; dx[1] = (halfH + 1u) / 2u; dx[2] = 1u;
            return true;
        case 7:
            dx[0] = EpiGroups(960u * scale, 540u * scale, workW, workH, 0u);
            dx[1] = 1u; dx[2] = 1u;
            return true;
        case 26:
            dx[0] = (outW + 31u) / 32u; dx[1] = (outH + 31u) / 32u; dx[2] = 1u;
            return true;
        default:
            return false;
    }
}

bool CheckerTileDispatch(int passNum, uint32_t outW, uint32_t outH, bool isVegaFast,
                         uint32_t dx[3]) {
    if (!dx) return false;
    const uint32_t aw = (outW + 7u) & ~7u, ah = (outH + 7u) & ~7u;
    const uint32_t halfW = aw / 4u, halfH = ah / 4u;
    const uint32_t cols = (halfW + 15u) / 16u, rows = (halfH + 15u) / 16u;
    if (cols == 0u || rows == 0u || (cols & 1u) != 0u) return false;
    if (isVegaFast) {
        uint32_t gpt = 0;
        switch (passNum) {
            case 2: case 4: case 6: case 7: gpt = 2u; break;
            case 25: case 26: gpt = 4u; break;
            default: return false;
        }
        dx[0] = (cols / 2u) * gpt;
        dx[1] = rows;
        dx[2] = 1u;
        return true;
    }
    switch (passNum) {
        case 2: dx[0] = cols / 2u; dx[1] = rows * 8u; dx[2] = 1u; return true;
        case 4: case 6: dx[0] = cols / 2u; dx[1] = rows * 4u; dx[2] = 1u; return true;
        case 26: dx[0] = (cols / 2u) * 2u; dx[1] = rows * 2u; dx[2] = 1u; return true;
        default: return false;
    }
}

void AeSpdDispatchDims(uint32_t renderW, uint32_t renderH, uint32_t* gx, uint32_t* gy,
                       uint32_t* numWG, uint32_t* mips) {
    uint32_t gxv = 0, gyv = 0, wg = 0, m = 0;
    if (renderW > 0u && renderH > 0u) {
        // Stock ffxSpdSetup: tile grid, work-group count, and mip count.
        gxv = (renderW - 1u) / 64u + 1u;
        gyv = (renderH - 1u) / 64u + 1u;
        wg = gxv * gyv;
        const float lg2 = std::log2((float)(renderW > renderH ? renderW : renderH));
        const float floored = std::floor(lg2);
        m = floored > 0.0f ? (uint32_t)floored : 0u;
        if (m > 12u) m = 12u;
    }
    if (gx) *gx = gxv;
    if (gy) *gy = gyv;
    if (numWG) *numWG = wg;
    if (mips) *mips = m;
}

void FillMlsrConstants(uint8_t* dst256, const MlsrCbParams& p) {
    if (!dst256) return;
    std::memset(dst256, 0, 256);
    if (p.rw == 0u || p.rh == 0u || p.uw == 0u || p.uh == 0u) return;
    const float fuw = (float)p.uw, fuh = (float)p.uh;
    const float frw = (float)p.rw, frh = (float)p.rh;
    // Resolution-derived header (rows 0-1 ints), decoded from the Quality
    // cbv1.bin capture.
    PutF32(dst256, 0, 1.0f / fuw);
    PutF32(dst256, 4, 1.0f / fuh);
    PutF32(dst256, 8, fuw / frw);
    PutF32(dst256, 12, fuh / frh);
    PutF32(dst256, 16, frw / fuw);
    PutF32(dst256, 20, frh / fuh);
    // Per-frame live constants.
    PutF32(dst256, 24, p.jx);
    PutF32(dst256, 28, p.jy);
    PutF32(dst256, 32, p.mvx);
    PutF32(dst256, 36, p.mvy);
    PutF32(dst256, 40, fuw);
    PutF32(dst256, 44, fuh);
    PutF32(dst256, 48, frw);
    PutF32(dst256, 52, frh);
    PutF32(dst256, 56, p.mvjcx);
    PutF32(dst256, 60, p.mvjcy);
    PutU32(dst256, 64, p.uw);
    PutU32(dst256, 68, p.uh);
    PutU32(dst256, 72, p.reset);
    PutU32(dst256, 76, p.rw);
    PutU32(dst256, 80, p.rh);
    PutF32(dst256, 84, p.preExp);
    PutF32(dst256, 88, p.prevPreExp);
    PutU32(dst256, 92, p.rcasEnabled);
    PutF32(dst256, 96, p.rcasSharpness);
    if (p.hasGrid) {
        PutU32(dst256, 100, p.gridW);
        PutU32(dst256, 104, p.gridH);
        PutU32(dst256, 108, p.steerW);
        PutU32(dst256, 112, p.steerH);
    }
    PutU32(dst256, 116, p.depthInverted ? 1u : 0u);
}

void FillTensorSizesCb(uint8_t* dst512, uint32_t outW, uint32_t outH) {
    if (!dst512) return;
    std::memset(dst512, 0, 512);
    const uint32_t aw = (outW + 7u) & ~7u;
    const uint32_t ah = (outH + 7u) & ~7u;
    static const uint32_t kTierDiv[17] = {2, 1, 2, 2, 4, 4, 4, 8, 8, 8, 4, 4, 2, 2, 1, 1, 1};
    for (int s = 0; s < 17; ++s) {
        PutU32(dst512, (size_t)s * 16u + 0u, aw / kTierDiv[s]);
        PutU32(dst512, (size_t)s * 16u + 4u, ah / kTierDiv[s]);
    }
}

void FillAeSpdCb(uint8_t* dst64, uint32_t renderW, uint32_t renderH, float preExposure) {
    if (!dst64) return;
    std::memset(dst64, 0, 64);
    if (renderW == 0u || renderH == 0u) return;
    uint32_t gx = 0, gy = 0, numWG = 0, mips = 0;
    AeSpdDispatchDims(renderW, renderH, &gx, &gy, &numWG, &mips);
    PutU32(dst64, 0, mips);
    PutU32(dst64, 4, numWG);
    PutF32(dst64, 16, 1.0f / (float)renderW);
    PutF32(dst64, 20, 1.0f / (float)renderH);
    PutF32(dst64, 24, preExposure);
    PutU32(dst64, 32, renderW);
    PutU32(dst64, 36, renderH);
}

void FillCasCb(uint8_t* dst64, float sharpness, float preExposure) {
    if (!dst64) return;
    std::memset(dst64, 0, 64);
    uint32_t con[4] = {0, 0, 0, 0};
    float pe = 0.0f;
    CasConstants(sharpness, preExposure, con, &pe);
    PutU32(dst64, 0, con[0]);
    PutU32(dst64, 4, con[1]);
    PutU32(dst64, 8, con[2]);
    PutU32(dst64, 12, con[3]);
    PutF32(dst64, 16, pe);
}

bool IsFloatSurfaceFormat(uint32_t f) {
    return f == FFX_API_SURFACE_FORMAT_R32_FLOAT || f == FFX_API_SURFACE_FORMAT_R16_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R16G16_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R32G32_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT ||
           f == FFX_API_SURFACE_FORMAT_R8_UNORM || f == FFX_API_SURFACE_FORMAT_R8G8_UNORM ||
           f == FFX_API_SURFACE_FORMAT_R16_UNORM ||
           f == FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM ||
           f == FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM ||
           f == FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
}

bool IsSupportedColorFormat(uint32_t fmt) {
    switch (fmt) {
        case FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT:
        case FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT:
        case FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM:
        case FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM:
        case FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB:
        case FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM:
        case FFX_API_SURFACE_FORMAT_B8G8R8A8_SRGB:
        case FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT:
            return true;
        default:
            return false;
    }
}

bool IsSupportedDepthFormat(uint32_t fmt) {
    switch (fmt) {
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

bool IsSupportedMvFormat(uint32_t fmt) {
    // Velocity is read as .xy only (Texture2D<float2> r_velocity), so wider
    // float surfaces are equivalent: e.g. Deadlock (Source 2) passes
    // R16G16B16A16_FLOAT motion vectors with the velocity in the first two
    // channels. Stock FSR4 does not gate the MV surface format either.
    return fmt == FFX_API_SURFACE_FORMAT_R16G16_FLOAT ||
           fmt == FFX_API_SURFACE_FORMAT_R32G32_FLOAT ||
           fmt == FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
}

bool IsSupportedOutputFormat(uint32_t fmt) {
    switch (fmt) {
        case FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT:
        case FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT:
        case FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM:
        case FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM:
        case FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB:
        case FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM:
        case FFX_API_SURFACE_FORMAT_B8G8R8A8_SRGB:
            return true;
        default:
            return false;
    }
}

}  // namespace policy
}  // namespace fsr411
