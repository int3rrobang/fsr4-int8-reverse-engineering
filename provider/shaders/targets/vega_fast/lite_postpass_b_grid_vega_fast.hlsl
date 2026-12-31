// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass B — 0.5x neural-grid noreproj
// 1-pixel-per-thread (16x16 = 256 threads/group, 2x2 quad Morton layout).
//
// Zero reprojTex, zero full-res recTex, R11G11B10_FLOAT history ping-pong,
// 1-tap hardware bilinear steer + history, 3.2 KB LDS (max wave occupancy).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#ifndef VEGA_FAST_DILATE_MODE
#define VEGA_FAST_DILATE_MODE 0
#endif
#ifndef VEGA_FAST_POST_KERNEL
#define VEGA_FAST_POST_KERNEL 0
#endif
#ifndef VEGA_FAST_GHOST_GUARD
#define VEGA_FAST_GHOST_GUARD 0
#endif
#ifndef VEGA_FAST_HIST_LAP5
#define VEGA_FAST_HIST_LAP5 0
#endif
#ifndef FFX_MLSR_DEPTH_INVERTED
#define FFX_MLSR_DEPTH_INVERTED 1
#endif
#ifndef FFX_MLSR_LOW_RES_MV
#define FFX_MLSR_LOW_RES_MV 1
#endif
#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define LOG2E 1.4426950408889634f
#define GAUSS_K (-0.5f / (0.47f * 0.47f) * LOG2E)

#define OPT_THREADS 256
#define OPT_TILE 16
#define OPT_TILE_STRIDE 17
groupshared uint2 g_tile[OPT_TILE * OPT_TILE_STRIDE]; // 2,176 B
#if VEGA_FAST_DILATE_MODE < 2
groupshared float sDepth[16 * 16]; // 1,024 B (1 load per thread, 0 loop!)
#endif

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
#ifdef __spirv__
Texture2D<float4> r_steer : register(t10);
#else
Texture2D<half4> r_steer : register(t10);
#endif
Texture2D<float> r_auto_exposure_texture : register(t17);
SamplerState g_history_sampler : register(s0);

#ifdef __spirv__
[[vk::image_format("rgb10a2")]] RWTexture2D<float4> rw_history_color : register(u1);
#else
RWTexture2D<float4> rw_history_color : register(u1);
#endif
RWTexture2D<float3> rw_mlsr_output_color : register(u2);

float16_t hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
uint pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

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

#if VEGA_FAST_HIST_LAP5
// Phase-weighted 5-tap unsharp on the temporal history sample (POST_B
// reproj fetch). k = 4f(1-f) per axis, f = bilinear phase; sequential
// accumulation keeps one float3 live (no register-pressure cliff).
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

#if VEGA_FAST_DILATE_MODE < 2
float LoadDepthPost(int2 p)
{
    const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
    const int2 pc = ok ? p : int2(0, 0);
    return ok ? r_depth[pc] : 0.0f;
}

int2 DilateMvPost(uint2 px, float2 origin_offset, int2 dTileMin, bool useDepthLds)
{
    const float fx = float(px.x);
    const float fy = float(px.y);
    const int xm = int(round(origin_offset.x + (fx - 1.0f) * inv_scale.x));
    const int x0 = int(round(origin_offset.x + fx * inv_scale.x));
    const int xp = int(round(origin_offset.x + (fx + 1.0f) * inv_scale.x));
    const int ym = int(round(origin_offset.y + (fy - 1.0f) * inv_scale.y));
    const int y0 = int(round(origin_offset.y + fy * inv_scale.y));
    const int yp = int(round(origin_offset.y + (fy + 1.0f) * inv_scale.y));

    int2 selected_pos = int2(x0, y0);
    float closest_depth = useDepthLds
        ? sDepth[((uint)(y0 - dTileMin.y) << 4) | (uint)(x0 - dTileMin.x)]
        : LoadDepthPost(int2(x0, y0));
#if VEGA_FAST_DILATE_MODE == 1
    int2 pos[4];
    pos[0] = int2(xm, y0); pos[1] = int2(xp, y0);
    pos[2] = int2(x0, ym); pos[3] = int2(x0, yp);
    [unroll(4)]
    for (uint i = 0; i < 4; i++)
#else
    int2 pos[8];
    pos[0] = int2(xm, ym); pos[1] = int2(xm, y0); pos[2] = int2(xm, yp);
    pos[3] = int2(x0, ym);                        pos[4] = int2(x0, yp);
    pos[5] = int2(xp, ym); pos[6] = int2(xp, y0); pos[7] = int2(xp, yp);
    [unroll(8)]
    for (uint i = 0; i < 8; i++)
#endif
    {
        float d = useDepthLds
            ? sDepth[((uint)(pos[i].y - dTileMin.y) << 4) | (uint)(pos[i].x - dTileMin.x)]
            : LoadDepthPost(pos[i]);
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
            selected_pos = pos[i];
        }
    }
    return selected_pos;
}
#endif

[numthreads(OPT_THREADS, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
    // 2x2 quad Morton mapping inside 16x16 pixel tile for optimal texture cache locality.
    uint quadNum = tid >> 2;
    uint quadIdx = tid & 3u;
    uint lx = ((quadNum & 7u) << 1) | (quadIdx & 1u);
    uint ly = ((quadNum >> 3) << 1) | (quadIdx >> 1);
    uint gx = GID.x, gy = GID.y;
    int ox = (int)(gx * 16u + lx);
    int oy = (int)(gy * 16u + ly);
    // Match active bounds: even output dimensions (width/2 * 2).
    bool active = (ox < (int)(width & ~1u) && oy < (int)(height & ~1u));

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif

    const float2 origin_offset = 0.5f * inv_scale - 0.5f;
    precise float2 lr_base = origin_offset + jitter;
    int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);

#if VEGA_FAST_DILATE_MODE < 2
    const int2 dBase = int2((int)(gx * 16u), (int)(gy * 16u));
    const int2 dTileMin = int2(round(origin_offset + float2(dBase - 1) * inv_scale));
    const int2 dTileMax = int2(round(origin_offset + float2(dBase + 16) * inv_scale));
    const bool useDepthLds = (reset == 0u) && ((dTileMax.x - dTileMin.x) < 16) && ((dTileMax.y - dTileMin.y) < 16);
    if (useDepthLds)
    {
        const int2 p = dTileMin + int2((int)(tid & 15u), (int)(tid >> 4));
        sDepth[tid] = LoadDepthPost(p);
    }
#endif

    bool useTile = false;
    int bx0 = 0, by0 = 0;
#if !LITE_UP
    int x0_min = (int)(gx * 16u);
    int y0_min = (int)(gy * 16u);
    precise float2 fmin = lr_base + inv_scale * float2((float)x0_min, (float)y0_min);
    int2 i0_min = (int2)round(fmin);
    bx0 = i0_min.x - 1;
    by0 = i0_min.y - 1;
    precise float2 fmax = lr_base + inv_scale * float2((float)(x0_min + 15), (float)(y0_min + 15));
    int2 i0_max = (int2)round(fmax);
    int nx = i0_max.x - i0_min.x + 3;
    int ny = i0_max.y - i0_min.y + 3;
    useTile = (nx <= OPT_TILE && ny <= OPT_TILE);
    if (useTile)
    {
        // 16x16 = 256 slots, 256 threads => 1 load per thread, ZERO loop!
        uint tx = tid & 15u;
        uint ty = tid >> 4;
        if ((int)tx < nx && (int)ty < ny)
        {
            int cx = clamp(bx0 + (int)tx, 0, lr_max.x);
            int cy = clamp(by0 + (int)ty, 0, lr_max.y);
            float3 col = ApplyMuLawLite(r_input_color[int2(cx, cy)], exposure);
            g_tile[ty * (uint)OPT_TILE_STRIDE + tx] = uint2(
                pack2h((float16_t)col.r, (float16_t)col.g),
                pack2h((float16_t)col.b, (float16_t)0.0h));
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    if (!active)
        return;

    uint2 tid2 = uint2((uint)ox, (uint)oy);
    uint stw, sth;
    r_steer.GetDimensions(stw, sth);
    float2 invSteer2 = float2(0.5f / (float)stw, 0.5f / (float)sth);

    // Issue steer + history warp fetches early to overlap with Gaussian ALU.
    float2 suv = (float2((float)ox, (float)oy) + 0.5f) * invSteer2;
#ifdef __spirv__
    float4 st = (float4)(half4)r_steer.SampleLevel(g_history_sampler, suv, 0.0f);
#else
    float4 st = (float4)r_steer.SampleLevel(g_history_sampler, suv, 0.0f);
#endif
    float corr = st.x * 2.0f - 1.0f;
    float sfx = st.y * 2.0f;
    float sfy = st.z * 2.0f;
    float bf = st.w;

    float3 reproj = 0.0f;
    bool haveReproj = false;
    if (reset == 0u)
    {
#if VEGA_FAST_DILATE_MODE < 2
        int2 mvPos = DilateMvPost(tid2, origin_offset, dTileMin, useDepthLds);
#elif FFX_MLSR_LOW_RES_MV == 1
        int2 mvPos = int2(round(origin_offset + float2(tid2) * inv_scale));
#else
        int2 mvPos = int2(tid2);
#endif
        float2 vel = LoadVelPost(mvPos);
        bool bad = !all(abs(vel) < asfloat(0x7F800000u)) || any(vel > 1000000.0f);
        vel = bad ? float2(0.0f, 0.0f) : vel;
        vel.x = abs(vel.x) <= inv_size.x * 0.03125f ? 0.0f : vel.x;
        vel.y = abs(vel.y) <= inv_size.y * 0.03125f ? 0.0f : vel.y;
        float2 hxy = float2(tid2) + vel * float2((float)width, (float)height);
        bool onscreen = !bad && (0.0f <= hxy.x && hxy.x <= (float)(width - 1u) &&
                                 0.0f <= hxy.y && hxy.y <= (float)(height - 1u));
        haveReproj = true;
        if (onscreen)
        {
            float2 huv = (hxy + 0.5f) / tex_size;
#if VEGA_FAST_HIST_LAP5
            reproj = max(HistoryLap5Seq(huv) * 2.0f, 0.0f);
#else
            reproj = max(r_history_color.SampleLevel(g_history_sampler, huv, 0.0f) * 2.0f, 0.0f);
#endif
        }
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        float prevExp = r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure;
        float expRatio = exposure / max(prevExp, 1e-8f);
        if (abs(expRatio - 1.0f) > 1e-4f)
            reproj = ApplyMuLawLite(RemoveMuLawLite(reproj) * expRatio, 1.0f);
#endif
    }

    float sfx2 = sfx * sfx;
    float sfy2 = sfy * sfy;
    float cc = (corr * 2.0f * sfx) * sfy;
    precise float2 lr_f = lr_base + inv_scale * float2((float)ox, (float)oy);
    int2 lr_i = (int2)round(lr_f);
    float3 up = 0.0f;
    float tw = 0.0f;
#if VEGA_FAST_GHOST_GUARD
    float3 cmin = 1e6f;
    float3 cmax = -1e6f;
#endif

#if !LITE_UP
    [branch] if (useTile)
    {
        float fx = lr_f.x - (float)lr_i.x;
        float fy = lr_f.y - (float)lr_i.y;
        float xd0 = (-1.0f - fx) * scale.x;
        float xd1 = (-fx) * scale.x;
        float xd2 = (1.0f - fx) * scale.x;
        float yd0 = (-1.0f - fy) * scale.y;
        float yd1 = (-fy) * scale.y;
        float yd2 = (1.0f - fy) * scale.y;
        [branch] if (lr_i.x < 1 || lr_i.y < 1)
        {
            xd0 = (lr_i.x >= 1) ? xd0 : 1e4f;
            xd1 = (lr_i.x >= 0) ? xd1 : 1e4f;
            xd2 = (lr_i.x >= -1) ? xd2 : 1e4f;
            yd0 = (lr_i.y >= 1) ? yd0 : 1e4f;
            yd1 = (lr_i.y >= 0) ? yd1 : 1e4f;
            yd2 = (lr_i.y >= -1) ? yd2 : 1e4f;
        }
        float ax = GAUSS_K * sfx2;
        float ay = GAUSS_K * sfy2;
        float ac = GAUSS_K * cc;
        float av[3] = { xd0 * xd0 * ax, xd1 * xd1 * ax, xd2 * xd2 * ax };
        float bv[3] = { yd0 * yd0 * ay, yd1 * yd1 * ay, yd2 * yd2 * ay };
        float cv[3] = { xd0 * ac, xd1 * ac, xd2 * ac };
        float ydv[3] = { yd0, yd1, yd2 };
        int rx = lr_i.x - 1 - bx0;
        int ry = lr_i.y - 1 - by0;
#if VEGA_FAST_POST_KERNEL == 1
        const int2 taps5[5] = { int2(1, 1), int2(0, 1), int2(2, 1), int2(1, 0), int2(1, 2) };
        [unroll] for (uint tk = 0; tk < 5; tk++)
        {
            int dx = taps5[tk].x;
            int dy = taps5[tk].y;
            float g = exp2(mad(cv[dx], ydv[dy], av[dx] + bv[dy]));
            tw += g;
            uint2 c2 = g_tile[(uint)(ry + dy) * (uint)OPT_TILE_STRIDE + (uint)(rx + dx)];
            float3 color = float3((float)hlo(c2.x), (float)hhi(c2.x), (float)hlo(c2.y));
            up += color * g;
#if VEGA_FAST_GHOST_GUARD
            cmin = min(cmin, color);
            cmax = max(cmax, color);
#endif
        }
#if VEGA_FAST_GHOST_GUARD
        // Full 3x3 neighborhood ghost-guard: 4 LDS diagonal corners (0 extra texture fetches).
        const int2 diag4[4] = { int2(0, 0), int2(2, 0), int2(0, 2), int2(2, 2) };
        [unroll] for (uint dk = 0; dk < 4; dk++)
        {
            uint2 c2 = g_tile[(uint)(ry + diag4[dk].y) * (uint)OPT_TILE_STRIDE + (uint)(rx + diag4[dk].x)];
            float3 color = float3((float)hlo(c2.x), (float)hhi(c2.x), (float)hlo(c2.y));
            cmin = min(cmin, color);
            cmax = max(cmax, color);
        }
#endif
#else
        [unroll] for (int dy = 0; dy < 3; dy++)
        {
            [unroll] for (int dx = 0; dx < 3; dx++)
            {
                float g = exp2(mad(cv[dx], ydv[dy], av[dx] + bv[dy]));
                tw += g;
                uint2 c2 = g_tile[(uint)(ry + dy) * (uint)OPT_TILE_STRIDE + (uint)(rx + dx)];
                float3 color = float3((float)hlo(c2.x), (float)hhi(c2.x), (float)hlo(c2.y));
                up += color * g;
#if VEGA_FAST_GHOST_GUARD
                cmin = min(cmin, color);
                cmax = max(cmax, color);
#endif
            }
        }
#endif
    }
    else
#endif
    {
#if VEGA_FAST_POST_KERNEL == 1
        const int2 dt5[5] = { int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll] for (uint tk = 0; tk < 5; tk++)
        {
            int2 p = lr_i + dt5[tk];
            float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
            float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
            float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
            float g = exp2(GAUSS_K * t);
            tw += g;
            int2 cp = clamp(p, int2(0, 0), lr_max);
            float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
            up += color * g;
#if VEGA_FAST_GHOST_GUARD
            cmin = min(cmin, color);
            cmax = max(cmax, color);
#endif
        }
#else
        [loop] for (uint dy = 0; dy < 3; dy++)
        {
            [loop] for (uint dx = 0; dx < 3; dx++)
            {
                int2 p = lr_i + int2((int)dx - 1, (int)dy - 1);
                float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
                float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
                float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
                float g = exp2(GAUSS_K * t);
                tw += g;
                int2 cp = clamp(p, int2(0, 0), lr_max);
                float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
                up += color * g;
#if VEGA_FAST_GHOST_GUARD
                cmin = min(cmin, color);
                cmax = max(cmax, color);
#endif
            }
        }
#endif
    }

    up /= tw;
    if (!haveReproj)
        reproj = up;
#if VEGA_FAST_GHOST_GUARD
    else
    {
        float3 span = cmax - cmin;
        float3 pad = max(float3(0.03f, 0.03f, 0.03f), span * 0.25f);
        float3 lo = max(cmin - pad, 0.0f);
        float3 hi = cmax + pad;
        float3 clamped = clamp(reproj, lo, hi);
        float3 excess = max(max(lo - reproj, reproj - hi), 0.0f);
        float eMax = max(excess.r, max(excess.g, excess.b));
        float clampAlpha = saturate(eMax * 12.0f);
        reproj = lerp(reproj, clamped, clampAlpha);
    }
#endif
    float3 res = up * (1.0f - bf) + reproj * bf;
    rw_history_color[tid2] = float4(saturate(res * 0.5f), 0.0f);
    float3 final_color = res;
    if (rcas_enabled == 0u)
        final_color = RemoveMuLawLite(final_color) / exposure;
    final_color = clamp(final_color, 0.0f, 64000.0f);
    rw_mlsr_output_color[tid2] = final_color;
}
