// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite POST pass B — opt-in 0.5x neural-grid variant
// (generic SM6.6 DP4A target, all four FFX_MLSR_COLORSPACE modes).
//
// Full-resolution composite, 1 pixel per thread (16x16 groups, matching the
// grid POST_B dispatch). Reads the 0.5x steer grid (RGBA8_UNORM, bilinear) and
// the previous full-res history texture (R10G10B10A2_UNORM, written by this
// pass), applies the 5-tap cross directional Gaussian to the MuLaw-exposed
// input colour, resamples + normalises history through the dilated motion
// vector, blends with the steer bias/alpha, and writes history (saturated
// *0.5) + output (RemoveMuLaw unless RCAS is enabled).
//
// Compile-time flags:
//   FSR4_GRID_GHOST_GUARD=1 : opt-in 3x3 temporal-neighbourhood clamp
//                             (default 0 / off; untouched composite)
//   FSR4_GRID_HIST_LAP5=1   : lap5 phase-weighted 5-tap unsharp history sample
//                             (default 1 in the runtime config)
//
// Bindings match the grid POST_B descriptor set: t0 history, t1 velocity,
// t2 depth, t3 input colour, t10 steer grid, t17 exposure, u1 history out,
// u2 output, b1 constants, s0 sampler.

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#ifndef FSR4_GRID_GHOST_GUARD
#define FSR4_GRID_GHOST_GUARD 0
#endif
#ifndef FSR4_GRID_HIST_LAP5
#define FSR4_GRID_HIST_LAP5 0
#endif
#ifndef FFX_MLSR_DEPTH_INVERTED
#define FFX_MLSR_DEPTH_INVERTED 1
#endif
#ifndef FFX_MLSR_LOW_RES_MV
#define FFX_MLSR_LOW_RES_MV 1
#endif
#include "../reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define GAUSS_K0 (-0.5f / (0.47f * 0.47f))

#define OPT_THREADS 256
#define OPT_TILE 16
#define OPT_TILE_STRIDE 17

groupshared float4 g_tile[OPT_TILE * OPT_TILE_STRIDE];
groupshared float sDepth[16 * 16];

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
    uint grid_w;
    uint grid_h;
    uint steer_w;
    uint steer_h;
#ifdef __spirv__
    uint vk_depth_inverted;
#endif
};

Texture2D<float3> r_history_color : register(t0);
Texture2D<float2> r_velocity : register(t1);
Texture2D<float> r_depth : register(t2);
Texture2D<float3> r_input_color : register(t3);
Texture2D<float4> r_steer : register(t10);
Texture2D<float> r_auto_exposure_texture : register(t17);
SamplerState g_history_sampler : register(s0);

#ifdef __spirv__
[[vk::image_format("rgb10a2")]] RWTexture2D<float4> rw_history_color : register(u1);
#else
RWTexture2D<float4> rw_history_color : register(u1);
#endif
RWTexture2D<float3> rw_mlsr_output_color : register(u2);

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

#if FSR4_GRID_HIST_LAP5
// Phase-weighted 5-tap unsharp on the temporal history sample (POST_B
// history resample). k = 4f(1-f) per axis, f = bilinear phase.
float3 HistoryLap5Seq(float2 uv)
{
    const float2 fp = uv * tex_size - 0.5f;
    const float2 fr = fp - floor(fp);
    const float2 d = 1.0f / tex_size;
    const float kx = 1.0f - (2.0f * fr.x - 1.0f) * (2.0f * fr.x - 1.0f);
    const float ky = 1.0f - (2.0f * fr.y - 1.0f) * (2.0f * fr.y - 1.0f);
    const float cx = 0.25f * kx;
    const float cy = 0.25f * ky;
    float3 r = r_history_color.SampleLevel(g_history_sampler, uv, 0.0f) * (1.0f + cx + cy);
    r -= r_history_color.SampleLevel(g_history_sampler, uv - float2(d.x, 0.0f), 0.0f) * (0.5f * cx);
    r -= r_history_color.SampleLevel(g_history_sampler, uv + float2(d.x, 0.0f), 0.0f) * (0.5f * cx);
    r -= r_history_color.SampleLevel(g_history_sampler, uv - float2(0.0f, d.y), 0.0f) * (0.5f * cy);
    r -= r_history_color.SampleLevel(g_history_sampler, uv + float2(0.0f, d.y), 0.0f) * (0.5f * cy);
    return r;
}
#endif

float2 LoadVelPost(int2 pos)
{
    const bool ok = ((uint)pos.x < width_lr) & ((uint)pos.y < height_lr);
    const int2 pc = ok ? pos : int2(0, 0);
    const float2 raw = r_velocity[pc].xy;
    const float2 v = ok ? raw : float2(0.0f, 0.0f);
#ifdef __spirv__
    return v * mv_scale - fMotionVectorJitterCancellation;
#else
    return v * mv_scale;
#endif
}

float LoadDepthPost(int2 p)
{
    const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
    const int2 pc = ok ? p : int2(0, 0);
    return ok ? r_depth[pc] : 0.0f;
}

int2 DilateMvPost(uint2 px, float2 origin_offset, int2 dTileMin, bool useDepthLds)
{
    const float2 fpx = float2(px);
    const int2 center_pos = int2(round(fpx * inv_scale + origin_offset));
    float closest_depth = useDepthLds
        ? sDepth[(uint)(center_pos.y - dTileMin.y) * 16u + (uint)(center_pos.x - dTileMin.x)]
        : LoadDepthPost(center_pos);
    int2 selected_pos = center_pos;

    static const float2 kDepthOffsets[8] =
    {
        float2(-1, -1), float2(-1, 0), float2(-1, 1),
        float2(0, -1),                float2(0, 1),
        float2(1, -1),  float2(1, 0), float2(1, 1)
    };
    [unroll(8)] for (uint i = 0; i < 8; i++)
    {
        const int2 pos = int2(round((fpx + kDepthOffsets[i]) * inv_scale + origin_offset));
        const float d = useDepthLds
            ? sDepth[(uint)(pos.y - dTileMin.y) * 16u + (uint)(pos.x - dTileMin.x)]
            : LoadDepthPost(pos);
#ifdef __spirv__
        if ((vk_depth_inverted != 0u) ? (d > closest_depth) : (d < closest_depth))
#else
#if FFX_MLSR_DEPTH_INVERTED == 1
        if (d > closest_depth)
#else
        if (d < closest_depth)
#endif
#endif
        {
            closest_depth = d;
            selected_pos = pos;
        }
    }
    return selected_pos;
}

[numthreads(OPT_THREADS, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    const uint tid = GTID.x;
    // 2x2 quad Morton mapping inside the 16x16 group for texture locality.
    const uint quadNum = tid >> 2;
    const uint quadIdx = tid & 3u;
    const uint lx = ((quadNum & 7u) << 1) | (quadIdx & 1u);
    const uint ly = ((quadNum >> 3) << 1) | (quadIdx >> 1);
    const uint gx = GID.x, gy = GID.y;
    const int ox = (int)(gx * 16u + lx);
    const int oy = (int)(gy * 16u + ly);
    const bool active = (ox < (int)(width & ~1u) && oy < (int)(height & ~1u));

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif

    const float2 origin_offset = 0.5f * inv_scale - 0.5f;
    precise float2 lr_base = origin_offset + jitter;
    const int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);

    // Depth tile (LDS) for the dilated motion vector lookup.
    const int2 dBase = int2((int)(gx * 16u), (int)(gy * 16u));
    const int2 dTileMin = int2(round(origin_offset + float2(dBase - 1) * inv_scale));
    const int2 dTileMax = int2(round(origin_offset + float2(dBase + 16) * inv_scale));
    const bool useDepthLds = (reset == 0u) &&
                             ((dTileMax.x - dTileMin.x) < 16) &&
                             ((dTileMax.y - dTileMin.y) < 16);
    if (useDepthLds)
    {
        const int2 p = dTileMin + int2((int)(tid & 15u), (int)(tid >> 4));
        sDepth[tid] = LoadDepthPost(p);
    }

    // Input-colour tile (LDS): low-res MuLaw-exposed colour footprint of the
    // 16x16 output group.
    int bx0 = 0, by0 = 0;
    bool useTile = false;
#if !LITE_UP
    const int x0_min = (int)(gx * 16u);
    const int y0_min = (int)(gy * 16u);
    precise float2 fmin = lr_base + inv_scale * float2((float)x0_min, (float)y0_min);
    const int2 i0_min = (int2)round(fmin);
    bx0 = i0_min.x - 1;
    by0 = i0_min.y - 1;
    precise float2 fmax = lr_base + inv_scale * float2((float)(x0_min + 15), (float)(y0_min + 15));
    const int2 i0_max = (int2)round(fmax);
    const int nx = i0_max.x - i0_min.x + 3;
    const int ny = i0_max.y - i0_min.y + 3;
    useTile = (nx <= (int)OPT_TILE && ny <= (int)OPT_TILE);
    if (useTile)
    {
        const uint tx = tid & 15u;
        const uint ty = tid >> 4;
        if ((int)tx < nx && (int)ty < ny)
        {
            const int cx = clamp(bx0 + (int)tx, 0, lr_max.x);
            const int cy = clamp(by0 + (int)ty, 0, lr_max.y);
            g_tile[ty * (uint)OPT_TILE_STRIDE + tx] = float4(ApplyMuLawLite(r_input_color[int2(cx, cy)], exposure), 0.0f);
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    if (!active)
        return;

    const uint2 tid2 = uint2((uint)ox, (uint)oy);

    // Bilinear steer grid sample (steer texture is half output resolution).
    uint stw, sth;
    r_steer.GetDimensions(stw, sth);
    const float2 invSteer2 = float2(0.5f / (float)stw, 0.5f / (float)sth);
    const float2 suv = (float2((float)ox, (float)oy) + 0.5f) * invSteer2;
    const float4 st = r_steer.SampleLevel(g_history_sampler, suv, 0.0f);
    const float corr = st.x * 2.0f - 1.0f;
    const float sfx = st.y * 2.0f;
    const float sfy = st.z * 2.0f;
    const float bf = st.w;

    // History resample (temporal reprojection through dilated MV).
    float3 reproj = 0.0f;
    bool haveReproj = false;
    if (reset == 0u)
    {
        const int2 mvPos = DilateMvPost(tid2, origin_offset, dTileMin, useDepthLds);
        float2 vel = LoadVelPost(mvPos);
        const bool bad = !all(abs(vel) < asfloat(0x7F800000u)) || any(vel > 1000000.0f);
        vel = bad ? float2(0.0f, 0.0f) : vel;
        vel.x = abs(vel.x) <= inv_size.x * 0.03125f ? 0.0f : vel.x;
        vel.y = abs(vel.y) <= inv_size.y * 0.03125f ? 0.0f : vel.y;
        const float2 hxy = float2(tid2) + vel * float2((float)width, (float)height);
        const bool onscreen = !bad &&
            (0.0f <= hxy.x && hxy.x <= (float)(width - 1u) &&
             0.0f <= hxy.y && hxy.y <= (float)(height - 1u));
        haveReproj = true;
        if (onscreen)
        {
            const float2 huv = (hxy + 0.5f) / tex_size;
#if FSR4_GRID_HIST_LAP5
            reproj = max(HistoryLap5Seq(huv) * 2.0f, 0.0f);
#else
            reproj = max(r_history_color.SampleLevel(g_history_sampler, huv, 0.0f) * 2.0f, 0.0f);
#endif
        }
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        const float prevExp = r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure;
        const float expRatio = exposure / max(prevExp, 1e-8f);
        if (abs(expRatio - 1.0f) > 1e-4f)
            reproj = ApplyMuLawLite(RemoveMuLawLite(reproj) * expRatio, 1.0f);
#endif
    }

    // 5-tap cross directional Gaussian on the MuLaw-exposed input colour.
    const float sfx2 = sfx * sfx;
    const float sfy2 = sfy * sfy;
    const float cc = (corr * 2.0f * sfx) * sfy;
    precise float2 lr_f = lr_base + inv_scale * float2((float)ox, (float)oy);
    const int2 lr_i = (int2)round(lr_f);
    float3 up = 0.0f;
    float tw = 0.0f;
#if FSR4_GRID_GHOST_GUARD
    float3 cmin = 1e6f;
    float3 cmax = -1e6f;
#endif
#if !LITE_UP
    [branch] if (useTile)
    {
        const int rx = lr_i.x - 1 - bx0;
        const int ry = lr_i.y - 1 - by0;
        const int2 taps5[5] = { int2(1, 1), int2(0, 1), int2(2, 1), int2(1, 0), int2(1, 2) };
        [unroll] for (uint tk = 0; tk < 5; tk++)
        {
            const int dx = taps5[tk].x;
            const int dy = taps5[tk].y;
            const int2 p = lr_i + int2(dx - 1, dy - 1);
            const float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
            const float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
            const float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
            const float g = exp(GAUSS_K0 * t);
            tw += g;
            const float4 c = g_tile[(uint)(ry + dy) * (uint)OPT_TILE_STRIDE + (uint)(rx + dx)];
            up += c.rgb * g;
#if FSR4_GRID_GHOST_GUARD
            cmin = min(cmin, c.rgb);
            cmax = max(cmax, c.rgb);
#endif
        }
#if FSR4_GRID_GHOST_GUARD
        const int2 diag4[4] = { int2(0, 0), int2(2, 0), int2(0, 2), int2(2, 2) };
        [unroll] for (uint dk = 0; dk < 4; dk++)
        {
            const float4 c = g_tile[(uint)(ry + diag4[dk].y) * (uint)OPT_TILE_STRIDE + (uint)(rx + diag4[dk].x)];
            cmin = min(cmin, c.rgb);
            cmax = max(cmax, c.rgb);
        }
#endif
    }
    else
#endif
    {
        const int2 dt5[5] = { int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll] for (uint tk = 0; tk < 5; tk++)
        {
            const int2 p = lr_i + dt5[tk];
            const float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
            const float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
            const float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
            const float g = exp(GAUSS_K0 * t);
            tw += g;
            const int2 cp = clamp(p, int2(0, 0), lr_max);
            const float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
            up += color * g;
#if FSR4_GRID_GHOST_GUARD
            cmin = min(cmin, color);
            cmax = max(cmax, color);
#endif
        }
#if FSR4_GRID_GHOST_GUARD
        const int2 ddiag4[4] = { int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1) };
        [unroll] for (uint dk = 0; dk < 4; dk++)
        {
            const int2 cp = clamp(lr_i + ddiag4[dk], int2(0, 0), lr_max);
            const float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
            cmin = min(cmin, color);
            cmax = max(cmax, color);
        }
#endif
    }

    up /= tw;
    if (!haveReproj)
        reproj = up;
#if FSR4_GRID_GHOST_GUARD
    else
    {
        const float3 span = cmax - cmin;
        const float3 pad = max(float3(0.03f, 0.03f, 0.03f), span * 0.25f);
        const float3 lo = max(cmin - pad, 0.0f);
        const float3 hi = cmax + pad;
        const float3 clamped = clamp(reproj, lo, hi);
        const float3 excess = max(max(lo - reproj, reproj - hi), 0.0f);
        const float eMax = max(excess.r, max(excess.g, excess.b));
        const float clampAlpha = saturate(eMax * 12.0f);
        reproj = lerp(reproj, clamped, clampAlpha);
    }
#endif

    const float3 res = up * (1.0f - bf) + reproj * bf;
    rw_history_color[tid2] = float4(saturate(res * 0.5f), 0.0f);

    float3 final_color = res;
    if (rcas_enabled == 0u)
        final_color = RemoveMuLawLite(final_color) / exposure;
    final_color = clamp(final_color, 0.0f, 64000.0f);
    rw_mlsr_output_color[tid2] = final_color;
}
