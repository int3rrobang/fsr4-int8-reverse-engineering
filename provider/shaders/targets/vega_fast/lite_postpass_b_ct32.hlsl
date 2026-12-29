// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass B: CT2D + coalesced epilogue.
//
// One low-res cell per thread (256 threads = 16x16 cells per group). Each
// thread produces a 2x2 output block; the reprojected-color (t9) reads are
// staged through LDS in fully coalesced 32x32-pixel group tiles (g_rep, 8,704 B)
// and the u1/u2/u6 writes merge in L2. Reads the 16 int8 pv channels written by
// pass A from the u11[0] plane.
//
// CT2D uses exact FP32 raw-int8 weights expanded into the free t18 region
// W_CT_F32 = 81920 (layout pk*512 + row*64 + in*4, row 0..3 filter, 4..7
// recurrent; raw int32 biases at the original t18 offsets 27264/27280).
// The MuLaw LDS tile stores packed half4 (uint2 = 8 B/texel, 24x25 = 4,800 B);
// total LDS is 13,824 B. The pk loop is unrolled 4x so the uniform CT weight
// loads use constant offsets and stay on the scalar (s_buffer_load) path.
// The 9-tap Gaussian hoists the 3 xd and 3 yd values per output pixel and
// folds GAUSS_K into the quadratic coefficients (1 add + 1 fma + exp2/tap).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#include "reimpl412_lite/checker_tile.hlsli"
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define W_CT_F32 118048u
#define B_CT_RAW 27264u

#define LOG2E 1.4426950408889634f
#define K_LOG (LOG2E / 1024.0f)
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
    float pad;
};

Texture2D<float3> r_input_color : register(t3);
#ifdef __spirv__
Texture2D<float3> r_reprojected_color : register(t9);
#else
Texture2D<half3> r_reprojected_color : register(t9);
#endif
Texture2D<float> r_auto_exposure_texture : register(t17);
ByteAddressBuffer InitializerBuffer : register(t18);

#ifdef __spirv__
[[vk::image_format("rgba16f")]] RWTexture2D<float3> rw_history_color : register(u1);
#else
RWTexture2D<float3> rw_history_color : register(u1);
#endif
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_recurrent_0 : register(u6);
#else
RWTexture2D<half4> rw_recurrent_0 : register(u6);
#endif
RWByteAddressBuffer ScratchBuffer : register(u11);

float16_t hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
uint pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

float4 ldF4(uint off) { return asfloat(InitializerBuffer.Load4(off)); }

float sigmoid_f(float x) { return 1.0f / (1.0f + exp2(-x)); }
float tanh_f(float x) { return 2.0f / (1.0f + exp2(-2.0f * x)) - 1.0f; }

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
#ifdef CHECKER_TILE
    // Checkerboard tile mapping: GID.y = tile row, GID.x = k*4 + sub (2x2).
    uint crow = GID.y;
    uint ck = GID.x >> 2;
    uint csub = GID.x & 3u;
    uint ctilex = checker_tile_x(ck, crow);
    uint ix_min_u = (ctilex << 5) + ((csub & 1u) << 4);
    uint iy_min_u = (crow << 5) + (((csub >> 1) & 1u) << 4);
    int ix = (int)(ix_min_u + lx);
    int iy = (int)(iy_min_u + ly);
#else
    uint gx = GID.x, gy = GID.y;
    int ix = (int)(gx * 16u + lx);
    int iy = (int)(gy * 16u + ly);
#endif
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

    {
#ifdef CHECKER_TILE
        int ox = (int)(ix_min_u * 2u) + (int)(tid & 31u);
#else
        int ox = (int)(gx * 32u) + (int)(tid & 31u);
#endif
        int ry = (int)(tid >> 5);
        [unroll] for (uint rr = 0; rr < 4; rr++)
        {
#ifdef CHECKER_TILE
            int oy = (int)(iy_min_u * 2u) + ry + (int)(rr * 8u);
#else
            int oy = (int)(gy * 32u) + ry + (int)(rr * 8u);
#endif
            uint2 r2 = uint2(0, 0);
            if (ox < (int)width && oy < (int)height)
            {
#ifdef __spirv__
                half3 rc = (half3)r_reprojected_color[uint2(ox, oy)];
#else
                half3 rc = r_reprojected_color[uint2(ox, oy)];
#endif
                r2 = uint2(pack2h(rc.x, rc.y), pack2h(rc.z, (half)0.0h));
            }
            g_rep[(uint)(ry + rr * 8u) * 34u + (uint)(tid & 31u)] = r2;
        }
    }

    bool useTile = false;
#if !LITE_UP
#ifdef CHECKER_TILE
    int ix_min = (int)ix_min_u;
    int iy_min = (int)iy_min_u;
#else
    int ix_min = (int)(gx * 16u);
    int iy_min = (int)(gy * 16u);
#endif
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

    // ---- pv from pass A (16 int8 = uint4), coalesced across lanes ----
    uint pvOff = (uint)(iy + 1) * LITE_STRIDE_16 + (uint)(ix + 1) * 16u;
    uint4 pvr = ScratchBuffer.Load4(pvOff);

    bool convert = (rcas_enabled == 0);

    // ---- CT2D (4 subpixels x 8 outputs) + epilogue, one subpixel per iter ----
    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        float4 pv[4];
        pv[0] = (float4)unpack_s8s32(pvr.x);
        pv[1] = (float4)unpack_s8s32(pvr.y);
        pv[2] = (float4)unpack_s8s32(pvr.z);
        pv[3] = (float4)unpack_s8s32(pvr.w);

        uint4 bf4 = InitializerBuffer.Load4(B_CT_RAW + 0u);
        uint4 br4 = InitializerBuffer.Load4(B_CT_RAW + 16u);
        float biasF[4] = { (float)(int)bf4.x, (float)(int)bf4.y, (float)(int)bf4.z, (float)(int)bf4.w };
        float biasR[4] = { (float)(int)br4.x, (float)(int)br4.y, (float)(int)br4.z, (float)(int)br4.w };

        float cf[4], cr[4];
        [unroll] for (uint ch = 0; ch < 4; ch++)
        {
            float af = biasF[ch], ar = biasR[ch];
            [unroll] for (uint k = 0; k < 4; k++)
            {
                float4 wf = ldF4(W_CT_F32 + pk * 512u + ch * 64u + k * 16u);
                float4 wr = ldF4(W_CT_F32 + pk * 512u + (4u + ch) * 64u + k * 16u);
                af += dot(pv[k], wf);
                ar += dot(pv[k], wr);
            }
            cf[ch] = af * K_LOG;
            cr[ch] = ar * K_LOG;
        }

        int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));
        uint2 tid2 = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

#ifdef __spirv__
        rw_recurrent_0[tid2] = (float4)(half4)float4(
#else
        rw_recurrent_0[tid2] = (half4)float4(
#endif
            sigmoid_f(cr[0]),
            sigmoid_f(cr[1]),
            sigmoid_f(cr[2]),
            sigmoid_f(cr[3]));
        float corr = tanh_f(cf[0]);
        float sfx = 2.0f * sigmoid_f(cf[1]);
        float sfy = 2.0f * sigmoid_f(cf[2]);
        float bf = sigmoid_f(cf[3]);
        float sfx2 = sfx * sfx;
        float sfy2 = sfy * sfy;
        float cc = (corr * 2.0f * sfx) * sfy;
        precise float2 lr_f = lr_base + inv_scale * float2((float)tid2.x, (float)tid2.y);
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
