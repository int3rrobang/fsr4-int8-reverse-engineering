// SPDX-License-Identifier: MIT
// V4 temporal-reuse pass (FSR411_REUSE_MODE=1, opt-in, default off).
//
// Runs on reused (odd) frames INSTEAD of the PRE + middle + POST chain:
//   * warps the previous history (r_history_color, mu-law domain, RGBA16F)
//     with the depth-dilated (nearest-foreground, inverted depth) motion
//     vector of the current frame,
//   * clamps the warped history to the local 3x3 neighbourhood of the
//     current low-res input (TAA-style variance clamp, evaluated in the
//     mu-law domain; the range is computed in linear and mapped once),
//   * falls back to the PRE's 4-tap Gaussian upscale of the current colour
//     where the reprojected position is off-screen (disoccluded / border),
//   * writes the new output (linear) and the new history (mu-law) so the
//     next full frame's PRE sees a coherent history.
//
// One pass, no samplers (manual bilinear / manual 4-tap Gaussian), cbuffer
// layout == POST_B's MLSR_Optimized_Constants (register b1, rootPost_).

#ifndef FFX_MLSR_COLORSPACE
#define FFX_MLSR_COLORSPACE 0
#endif

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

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

#ifdef __spirv__
    float rcas_sharpness;
    uint vk_grid_w;
    uint vk_grid_h;
    uint vk_steer_w;
    uint vk_steer_h;
    uint vk_depth_inverted;
#else
    float rcas_sharpness;
    float pad;
#endif
};

Texture2D<float3> r_history_color : register(t0);
Texture2D<float2> r_velocity : register(t1);
Texture2D<float> r_depth : register(t2);
Texture2D<float3> r_input_color : register(t3);
Texture2D<float> r_auto_exposure_texture : register(t17);

RWTexture2D<float3> rw_output_color : register(u0);
#ifdef __spirv__
[[vk::image_format("rgba16f")]] RWTexture2D<float3> rw_history_color : register(u1);
#else
RWTexture2D<float3> rw_history_color : register(u1);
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
    [unroll] for (int dy = -1; dy <= 1; dy++)
    {
        [unroll] for (int dx = -1; dx <= 1; dx++)
        {
            const int2 p = clamp(lr_i + int2(dx, dy), izero, lr_max);
            const float d = r_depth[p];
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
#ifdef __spirv__
    vel -= fMotionVectorJitterCancellation;
#endif
    {
        const bool special = !all(abs(vel) < asfloat(0x7F800000u));
        vel = special ? float2(0.0f, 0.0f) : vel;
        // same sub-1/32-pixel dead zone the PRE applies
        vel.x = abs(vel.x) <= inv_size.x * 0.03125f ? 0.0f : vel.x;
        vel.y = abs(vel.y) <= inv_size.y * 0.03125f ? 0.0f : vel.y;
    }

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
        // with the current frame's own upscale (the neural POST would pick a
        // small bf there); large disagreement (uncompensated motion,
        // disocclusion the 3x3 range does not reject) falls back to `up`.
        const float d = max(max(abs(hc.x - up.x), abs(hc.y - up.y)), abs(hc.z - up.z));
        const float w = saturate(1.0f - (d - 0.15f) / (0.50f - 0.15f));
        res = lerp(up, hc, w);
    }

    rw_history_color[int2(x, y)] = res;
    float3 final_color = RemoveMuLawLite(res) / exposure;
    final_color = clamp(final_color, 0.0f, 64000.0f);
    rw_output_color[int2(x, y)] = final_color;
}
