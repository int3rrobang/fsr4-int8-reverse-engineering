// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass B — opt-in 0.5x neural-grid
// variant A (FSR411_NEURAL_GRID).
//
// Runs at full output resolution (1920x1080) with the same 16x16-cell (32x32
// pixel) group mapping, g_rep/g_tile LDS staging, 9-tap directional Gaussian,
// reprojTex blend and rcas_enabled / MuLaw colorspace handling as
// lite_postpass_b_ct32.hlsl, but removes CT2D entirely:
//   * bilinearly interpolates the 0.5x steering grid r_steer (t10: corr, sfx,
//     sfy, bf) and recurrent grid r_rec_grid (t11: rec[0..3]) written by
//     POST_A_GRID at steerW x steerH = 2*workW x 2*workH,
//   * writes rw_recurrent_0 (u6) at full output res,
//   * runs the 9-tap Gaussian + reproj blend and writes rw_history_color (u1)
//     and rw_mlsr_output_color (u2) at full output res.
//
// Active cell bounds match lite_postpass_b_ct32.hlsl and the official
// reference (ix < width/2 && iy < height/2) so odd output dimensions leave
// the trailing odd row/column untouched just like the reference.

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define LOG2E 1.4426950408889634f
#define GAUSS_K (-0.5f / (0.47f * 0.47f) * LOG2E)

#define OPT_THREADS 256
#define OPT_TILE 24
#define OPT_TILE_STRIDE 25
groupshared uint2 g_tile[OPT_TILE * OPT_TILE_STRIDE]; // 4,800 B
groupshared uint2 g_rep[32 * 34]; // 8,704 B coalesced t9 staging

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
};

Texture2D<float3> r_input_color : register(t3);
Texture2D<half3> r_reprojected_color : register(t9);
Texture2D<float4> r_steer : register(t10);
Texture2D<half4> r_rec_grid : register(t11);
Texture2D<float> r_auto_exposure_texture : register(t17);

RWTexture2D<float3> rw_history_color : register(u1);
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
RWTexture2D<half4> rw_recurrent_0 : register(u6);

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

[numthreads(OPT_THREADS, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
    uint lx = tid & 15u;
    uint ly = tid >> 4;
    uint gx = GID.x, gy = GID.y;
    int ix = (int)(gx * 16u + lx);
    int iy = (int)(gy * 16u + ly);
    int w2 = (int)width / 2, h2 = (int)height / 2;
    bool active = (ix < w2 && iy < h2);

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif

    precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter;
    int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);
    precise float2 lr_f0 = lr_base + inv_scale * float2((float)(uint)(ix * 2), (float)(uint)(iy * 2));
    int2 lr_i0 = (int2)round(lr_f0);

    // Coalesced 32x32-pixel group tile of the full-res reprojected color (t9).
    {
        int ox = (int)(gx * 32u) + (int)(tid & 31u);
        int ry = (int)(tid >> 5);
        [unroll] for (uint rr = 0; rr < 4; rr++)
        {
            int oy = (int)(gy * 32u) + ry + (int)(rr * 8u);
            uint2 r2 = uint2(0, 0);
            if (ox < (int)width && oy < (int)height)
            {
                half3 rc = r_reprojected_color[uint2(ox, oy)];
                r2 = uint2(pack2h(rc.x, rc.y), pack2h(rc.z, (half)0.0h));
            }
            g_rep[(uint)(ry + rr * 8u) * 34u + (uint)(tid & 31u)] = r2;
        }
    }

    bool useTile = false;
#if !LITE_UP
    int ix_min = (int)(gx * 16u);
    int iy_min = (int)(gy * 16u);
    precise float2 fmin = lr_base + inv_scale * float2((float)(uint)(ix_min * 2), (float)(uint)(iy_min * 2));
    int2 i0_min = (int2)round(fmin);
    int bx0 = i0_min.x - 1, by0 = i0_min.y - 1;
    precise float2 fmax = lr_base + inv_scale * float2((float)(uint)((ix_min + 15) * 2), (float)(uint)((iy_min + 15) * 2));
    int2 i0_max = (int2)round(fmax);
    int nx = i0_max.x - i0_min.x + 4;
    int ny = i0_max.y - i0_min.y + 4;
    useTile = (nx <= OPT_TILE && ny <= OPT_TILE);
    if (useTile)
    {
        const uint kTileCount = OPT_TILE * OPT_TILE;
        const uint kTileIters = (kTileCount + OPT_THREADS - 1u) / OPT_THREADS;
        [unroll] for (uint k = 0; k < kTileIters; k++)
        {
            uint i = tid + k * OPT_THREADS;
            if (i < kTileCount)
            {
                uint tx = i % OPT_TILE;
                uint ty = i / OPT_TILE;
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
        }
    }
    GroupMemoryBarrierWithGroupSync();
    int rel_x = lr_i0.x - i0_min.x;
    int rel_y = lr_i0.y - i0_min.y;
#endif
    if (!active)
        return;

    bool convert = (rcas_enabled == 0);
    const int sw = (int)steer_w;
    const int sh = (int)steer_h;
    const int2 steer_max = int2(sw - 1, sh - 1);
    const float2 steer_scale = float2((float)sw, (float)sh) / float2((float)width, (float)height);

    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));
        int ox = ix * 2 + off.x;
        int oy = iy * 2 + off.y;
        if (ox < (int)width && oy < (int)height)
        {
            uint2 tid2 = uint2((uint)ox, (uint)oy);

            // ---- Manual 4-tap bilinear of the 0.5x steer + rec grids ----
            float2 f = (float2((float)ox, (float)oy) + 0.5f) * steer_scale - 0.5f;
            float2 pf = floor(f);
            float2 fr = f - pf;
            int2 i0 = int2((int)pf.x, (int)pf.y);
            int2 i1 = i0 + int2(1, 1);
            int2 c00 = clamp(int2(i0.x, i0.y), int2(0, 0), steer_max);
            int2 c10 = clamp(int2(i1.x, i0.y), int2(0, 0), steer_max);
            int2 c01 = clamp(int2(i0.x, i1.y), int2(0, 0), steer_max);
            int2 c11 = clamp(int2(i1.x, i1.y), int2(0, 0), steer_max);
            float w00 = (1.0f - fr.x) * (1.0f - fr.y);
            float w10 = fr.x * (1.0f - fr.y);
            float w01 = (1.0f - fr.x) * fr.y;
            float w11 = fr.x * fr.y;
            float4 st = r_steer[c00] * w00 + r_steer[c10] * w10
                      + r_steer[c01] * w01 + r_steer[c11] * w11;
            float4 rc = (float4)r_rec_grid[c00] * w00 + (float4)r_rec_grid[c10] * w10
                      + (float4)r_rec_grid[c01] * w01 + (float4)r_rec_grid[c11] * w11;
            rw_recurrent_0[tid2] = (half4)rc;

            float corr = st.x;
            float sfx = st.y;
            float sfy = st.z;
            float bf = st.w;
            float sfx2 = sfx * sfx;
            float sfy2 = sfy * sfy;
            float cc = (corr * 2.0f * sfx) * sfy;

            precise float2 lr_f = lr_base + inv_scale * float2((float)ox, (float)oy);
            int2 lr_i = (int2)round(lr_f);
            float3 up = 0.0f;
            float tw = 0.0f;
#if !LITE_UP
            [branch] if (useTile)
            {
                int2 base_d = lr_i - lr_i0;
                float fx = lr_f.x - (float)lr_i.x;
                float fy = lr_f.y - (float)lr_i.y;
                // Exact POST evaluates xd/yd through (float)(uint)p: a tap whose
                // low-res coordinate is negative (top row / left column, p = -1)
                // casts to ~4e9 and its Gaussian weight underflows to 0. Give such
                // taps a large finite distance (1e4) so exp2(GAUSS_K * t) is 0
                // there without the reference's uint overflow, keeping the tile
                // path consistent with the fallback path at the top/left edge.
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
                float gks = GAUSS_K;
                float ax = gks * sfx2;
                float ay = gks * sfy2;
                float ac = gks * cc;
                float av[3] = { xd0 * xd0 * ax, xd1 * xd1 * ax, xd2 * xd2 * ax };
                float bv[3] = { yd0 * yd0 * ay, yd1 * yd1 * ay, yd2 * yd2 * ay };
                float cv[3] = { xd0 * ac, xd1 * ac, xd2 * ac };
                float ydv[3] = { yd0, yd1, yd2 };
                [unroll] for (int dy = 0; dy < 3; dy++)
                {
                    [unroll] for (int dx = 0; dx < 3; dx++)
                    {
                        float g = exp2(mad(cv[dx], ydv[dy], av[dx] + bv[dy]));
                        tw += g;
                        uint tx = (uint)clamp(base_d.x + dx, 0, 3);
                        uint ty = (uint)clamp(base_d.y + dy, 0, 3);
                        uint2 c2 = g_tile[(uint)(rel_y + (int)ty) * (uint)OPT_TILE_STRIDE + (uint)(rel_x + (int)tx)];
                        float3 color = float3((float)hlo(c2.x), (float)hhi(c2.x), (float)hlo(c2.y));
                        up += color * g;
                    }
                }
            }
            else
#endif
            {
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
                    }
                }
            }
            up /= tw;
            uint2 r2 = g_rep[(uint)(ly * 2 + off.y) * 34u + (uint)(lx * 2 + off.x)];
            float3 reproj = float3((float)hlo(r2.x), (float)hhi(r2.x), (float)hlo(r2.y));
            float3 res = up * (1.0f - bf) + reproj * bf;
            rw_history_color[tid2] = res;
            float3 final_color = res;
            if (convert)
                final_color = RemoveMuLawLite(final_color) / exposure;
            final_color = clamp(final_color, 0.0f, 64000.0f);
            rw_mlsr_output_color[tid2] = final_color;
        }
    }
}
