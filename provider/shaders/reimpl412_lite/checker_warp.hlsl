// SPDX-License-Identifier: MIT
// V5 checkerboard mode 3 (FSR411_REUSE_MODE=3, opt-in, default off).
//
// Runs AFTER the tiled neural chain (pass1..POST_B on the active 50% 16x16-cell
// checkerboard tiles) and fills ONLY the inactive tiles of the output:
//   * warps the previous history (r_history_color, mu-law RGBA16F) and the
//     previous recurrent (r_recurrent_0, RGBA8) with the current frame's
//     depth-dilated (3x3 max inverted depth) motion vector,
//   * clamps the warped history to the local 3x3 current low-res colour range
//     (mu-law domain) and blends toward the 4-tap Gaussian upscale of the
//     current colour where they disagree (same logic as reuse_vega_fast.hlsl),
//   * falls back to the PRE 4-tap Gaussian upscale off-screen,
//   * writes the new history (rw_history_color = the ping-pong spare) and the
//     new recurrent (rw_recurrent_0) so the next frame's PRE sees coherent
//     temporal state everywhere,
//   * writes the output (mu-law `res` when rcas_enabled != 0 so RCAS performs
//     the single expand, else expanded linear colour; same gate as POST_B).
//
// Tiles are 16x16 cells of the half-res plane = 64x64 output pixels, so an 8x8
// thread group lies entirely inside one tile: active tiles early-out.
// cbuffer layout == POST_B's MLSR_Optimized_Constants (register b1, rootPost_).

#ifndef FFX_MLSR_COLORSPACE
#define FFX_MLSR_COLORSPACE 0
#endif
// V6 P6 seam experiment (env FSR411_CHECKER_FEATHER, compile-time variants so
// the shipped CHECKER_SEAM=0 blob is untouched): bit 1 = 1-px boundary feather
// toward the 4-tap upscale on the inactive ring touching active tiles; bit 2 =
// disocclusion confidence (own vs dilated MV + 3x3 depth range).
#ifndef CHECKER_SEAM
#define CHECKER_SEAM 0
#endif

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"
#include "reimpl412_lite/checker_tile.hlsli"

cbuffer MLSR_Optimized_Constants : register(b1)
{
    float2 inv_size;
    float2 scale;
    float2 inv_scale;
    float2 jitter;
    float2 mv_scale;
    float2 tex_size;
    float2 max_renderSize;
    float2 fMotionVectorJitterCancellation;

    uint width;
    uint height;
    uint reset;
    uint width_lr;

    uint height_lr;
    float preExposure;
    float previous_preExposure;
    uint rcas_enabled;

    float rcas_sharpness;
#ifdef __spirv__
    uint vk_grid_w;
    uint vk_grid_h;
    uint vk_steer_w;
    uint vk_steer_h;
    uint vk_depth_inverted;
#else
    float pad;
#endif
};

Texture2D<float3> r_history_color : register(t0);
Texture2D<float2> r_velocity : register(t1);
Texture2D<float> r_depth : register(t2);
Texture2D<float3> r_input_color : register(t3);
#ifdef __spirv__
Texture2D<float4> r_recurrent_0 : register(t4);
#else
Texture2D<half4> r_recurrent_0 : register(t4);
#endif
Texture2D<float> r_auto_exposure_texture : register(t17);

RWTexture2D<float3> rw_output_color : register(u0);
#ifdef __spirv__
[[vk::image_format("rgba16f")]] RWTexture2D<float3> rw_history_color : register(u1);
#else
RWTexture2D<float3> rw_history_color : register(u1);
#endif
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_recurrent_0 : register(u6);
#else
RWTexture2D<half4> rw_recurrent_0 : register(u6);
#endif

float3 ApplyMuLawLite(float3 x, float exposure)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x * exposure, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return max(0.1174f * log(1.0f + 150.0f * RemoveSRGB(x * exposure)), 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return max(0.1174f * log(1.0f + 150.0f * RemovePQ(x * exposure)), 0.0f);
#else
    return max(0.1174f * log(1.0f + 150.0f * x * exposure), 0.0f);
#endif
}

float3 RemoveMuLawLite(float3 x)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return ApplySRGB(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return ApplyPQ(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#else
    return max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f);
#endif
}

[numthreads(8, 8, 1)]
void fsr4_reuse_pass(uint3 DTID : SV_DispatchThreadID)
{
    const int x = (int)DTID.x;
    const int y = (int)DTID.y;
    if (x >= (int)width || y >= (int)height)
        return;
    // Inactive tiles only: the active half was written by the tiled chain.
    // Tile = 16 half-res cells = 64 output pixels.
    if (checker_is_active_pixel(x, y))
        return;

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif

    const int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);
    const int2 izero = int2(0, 0);
    const float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter;
    const float2 lr_f = lr_base + inv_scale * float2((float)x, (float)y);
    const int2 lr_i = (int2)round(lr_f);

    // ---- nearest-foreground (max depth, inverted) motion vector, 3x3 ----
    int2 best = clamp(lr_i, izero, lr_max);
    float bestDepth = r_depth[best];
#if (CHECKER_SEAM & 2)
    float dmin = bestDepth, dmax = bestDepth;
#endif
    [unroll] for (int dy = -1; dy <= 1; dy++)
    {
        [unroll] for (int dx = -1; dx <= 1; dx++)
        {
            const int2 p = clamp(lr_i + int2(dx, dy), izero, lr_max);
            const float d = r_depth[p];
#if (CHECKER_SEAM & 2)
            dmin = min(dmin, d);
            dmax = max(dmax, d);
#endif
#ifdef __spirv__
            if ((vk_depth_inverted != 0u) ? (d > bestDepth) : (d < bestDepth))
#else
            if (d > bestDepth)
#endif
            {
                bestDepth = d;
                best = p;
            }
        }
    }
    float2 vel = r_velocity[best] * mv_scale;
#if (CHECKER_SEAM & 2)
    // the pixel's own (undilated) motion vector for the motion-boundary test
    const float2 vOwn = r_velocity[clamp(lr_i, izero, lr_max)] * mv_scale;
#endif
    {
        const bool special = !all(abs(vel) < asfloat(0x7F800000u));
        vel = special ? float2(0.0f, 0.0f) : vel;
        // same sub-1/32-pixel dead zone the PRE applies
        vel.x = abs(vel.x) <= inv_size.x * 0.03125f ? 0.0f : vel.x;
        vel.y = abs(vel.y) <= inv_size.y * 0.03125f ? 0.0f : vel.y;
    }
#if (CHECKER_SEAM & 2)
    // Disocclusion confidence (scalar, kept live instead of vOwn/dmin/dmax):
    // drop the history where the dilated MV disagrees with the pixel's own MV
    // (motion boundary) or where the 3x3 depth range is large (silhouette).
    const float disoccConf =
        saturate(1.0f - length(vOwn - vel) / 0.0030f) *
        saturate(1.0f - (dmax - dmin) / 0.35f);
#endif

    // ---- local 3x3 current-colour range (linear) + 4-tap Gaussian upscale ----
    float3 lo = float3(1e30f, 1e30f, 1e30f);
    float3 hi = float3(-1e30f, -1e30f, -1e30f);
    [unroll] for (int dy = -1; dy <= 1; dy++)
    {
        [unroll] for (int dx = -1; dx <= 1; dx++)
        {
            const float3 c = r_input_color[clamp(lr_i + int2(dx, dy), izero, lr_max)];
            lo = min(lo, c);
            hi = max(hi, c);
        }
    }
    const float3 lo_mu = ApplyMuLawLite(lo, exposure);
    const float3 hi_mu = ApplyMuLawLite(hi, exposure);

    // PRE's optimized_input_upscale_user_f: 4-tap Gaussian in mu-law domain.
    float3 up;
    {
        const float kGauss = -3.2655114f;
        const int2 ip = (int2)floor(lr_f);
        const float dxL = lr_f.x - (float)ip.x;
        const float dyT = lr_f.y - (float)ip.y;
        const float xL = scale.x * dxL;
        const float xR = scale.x * (1.0f - dxL);
        const float yT = scale.y * dyT;
        const float yB = scale.y * (1.0f - dyT);
        const float X1 = exp2(kGauss * xL * xL);
        const float X2 = exp2(kGauss * xR * xR);
        const float Y1 = exp2(kGauss * yT * yT);
        const float Y2 = exp2(kGauss * yB * yB);
        const float wTL = X1 * Y1;
        const float wTR = X2 * Y1;
        const float wBL = X1 * Y2;
        const float wBR = X2 * Y2;
        const float wsum = wTL + wTR + wBL + wBR;
        const float3 cTL = ApplyMuLawLite(r_input_color[clamp(ip, izero, lr_max)], exposure);
        const float3 cTR = ApplyMuLawLite(r_input_color[clamp(ip + int2(1, 0), izero, lr_max)], exposure);
        const float3 cBL = ApplyMuLawLite(r_input_color[clamp(ip + int2(0, 1), izero, lr_max)], exposure);
        const float3 cBR = ApplyMuLawLite(r_input_color[clamp(ip + int2(1, 1), izero, lr_max)], exposure);
        up = (wTL * cTL + wTR * cTR + wBL * cBL + wBR * cBR) * rcp(wsum);
    }

    // ---- warp the previous history (manual bilinear) ----
    const float2 hxy = float2((float)x, (float)y) + vel * float2((float)width, (float)height);
    const bool onscreen = (hxy.x >= 0.0f && hxy.x <= (float)(width - 1) &&
                           hxy.y >= 0.0f && hxy.y <= (float)(height - 1));
    float3 res = up;
#ifdef __spirv__
    half4 rec = (half4)r_recurrent_0[clamp(int2(x, y), izero, int2((int)width - 1, (int)height - 1))];
#else
    half4 rec = r_recurrent_0[clamp(int2(x, y), izero, int2((int)width - 1, (int)height - 1))];
#endif
    if (onscreen)
    {
        const float2 uv = (hxy + 0.5f) / tex_size;
        const float2 fp = uv * tex_size - 0.5f;
        const int2 i0 = (int2)floor(fp);
        const float2 fr = fp - float2(i0);
        const int2 m = int2((int)tex_size.x - 1, (int)tex_size.y - 1);
        const float3 h00 = r_history_color[clamp(i0, izero, m)];
        const float3 h10 = r_history_color[clamp(i0 + int2(1, 0), izero, m)];
        const float3 h01 = r_history_color[clamp(i0 + int2(0, 1), izero, m)];
        const float3 h11 = r_history_color[clamp(i0 + int2(1, 1), izero, m)];
        const float3 h = lerp(lerp(h00, h10, fr.x), lerp(h01, h11, fr.x), fr.y);
        const float3 hc = clamp(h, lo_mu, hi_mu);
        // Temporal consistency: keep the warped history only where it agrees
        // with the current frame's own upscale.
        const float d = max(max(abs(hc.x - up.x), abs(hc.y - up.y)), abs(hc.z - up.z));
        float w = saturate(1.0f - (d - 0.15f) / (0.50f - 0.15f));
#if (CHECKER_SEAM & 2)
        w *= disoccConf;
#endif
        res = lerp(up, hc, w);
        // Recurrent warp (same reprojected position, manual bilinear).
        const float4 r00 = (float4)(half4)r_recurrent_0[clamp(i0, izero, m)];
        const float4 r10 = (float4)(half4)r_recurrent_0[clamp(i0 + int2(1, 0), izero, m)];
        const float4 r01 = (float4)(half4)r_recurrent_0[clamp(i0 + int2(0, 1), izero, m)];
        const float4 r11 = (float4)(half4)r_recurrent_0[clamp(i0 + int2(1, 1), izero, m)];
        const float4 rr = lerp(lerp(r00, r10, fr.x), lerp(r01, r11, fr.x), fr.y);
        rec = (half4)clamp(rr, 0.0f, 1.0f);
    }

#if (CHECKER_SEAM & 1)
    // 1-px boundary feather on the ring of inactive pixels touching an active
    // tile (tile = 64 output px).
    {
        const uint lx = uint(x) & 63u, ly = uint(y) & 63u;
        const uint ex = min(lx, 63u - lx), ey = min(ly, 63u - ly);
        if (ex == 0u || ey == 0u)
            res = lerp(up, res, 0.5f);
    }
#endif
    rw_history_color[int2(x, y)] = res;
#ifdef __spirv__
    rw_recurrent_0[int2(x, y)] = (float4)rec;
#else
    rw_recurrent_0[int2(x, y)] = rec;
#endif
    float3 final_color = res;
    // rcas_enabled != 0: POST_B leaves mu-law for CAS to expand (same gate).
    if (rcas_enabled == 0)
        final_color = RemoveMuLawLite(final_color) / exposure;
    final_color = clamp(final_color, 0.0f, 64000.0f);
    rw_output_color[int2(x, y)] = final_color;
}
