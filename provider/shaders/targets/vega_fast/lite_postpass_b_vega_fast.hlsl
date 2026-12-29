// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass B: FP16 packed CT2D +
// algebraic 9->5 Gaussian factorization + packed FP16 polynomial sigmoid/tanh.
//
// One low-res cell per thread (256 threads = 16x16 cells per group). Each
// thread produces a 2x2 output block; the reprojected-color (t9) reads are
// staged through LDS in fully coalesced 32x32-pixel group tiles (g_rep, 8,704 B)
// and the u1/u2/u6 writes merge in L2. Reads the 16 int8 pv channels written by
// pass A from the u11[0] plane.
//
// Compile-time flags:
//   VEGA_FAST_POST_CROSS_GAUSS (default 0):
//     0 = exact 9-tap Gaussian via algebraic 9->5 factorization (146.94 dB vs
//         naive 9-tap, cuts 36 -> 20 v_exp_f32 per thread at zero quality loss)
//     1 = 5-tap cross Gaussian (drops 4 corner taps: 5 LDS reads, 4 exp2/pixel)
//   VEGA_FAST_POST_POLY_SIGMOID (default 1):
//     1 = packed float16_t2 2-piece cubic minimax for sigmoid_2 / tanh_2
//         (63.28 dB, 0 v_exp_f32 / 0 v_rcp_f32 for all 8 activations/pixel)
//     0 = exact FP32 exp2 + rcp sigmoid_f / tanh_f
//
// CT2D uses packed FP16 weights pre-scaled by (1/64) at W_CT_F16 = 30720
// (layout pk*256 + pair*64 + k*4, 2 output channels per uint -> 256 v_pk_fma_f16
// instead of 512 FP32 FMAs, 76.11 dB sigmoid PSNR vs FP32 exact) and biases at
// B_CT_F16 = 31744 (4 uints = 8 f16 biases pre-scaled by 1/64).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#ifndef VEGA_FAST_POST_CROSS_GAUSS
#define VEGA_FAST_POST_CROSS_GAUSS 0
#endif
#ifndef VEGA_FAST_POST_POLY_SIGMOID
#define VEGA_FAST_POST_POLY_SIGMOID 1
#endif

#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define W_CT_F16 30720u
#define B_CT_F16 31744u

#define LOG2E 1.4426950408889634f
// Weights/biases are pre-scaled by 1/64, so multiply by (LOG2E * 64 / 1024) = LOG2E / 16
#define K_LOG_F16 ((float16_t)(LOG2E / 16.0f))
#define GAUSS_K (-0.5f / (0.47f * 0.47f) * LOG2E)
#define MULAW_LOG2_K (0.1174f * 0.6931471805599453f)
#define RMULAW_EXP2_K (8.51788f * LOG2E)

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
float16_t2 u_to_h2(uint u) { return float16_t2(hlo(u), hhi(u)); }
uint pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

float sigmoid_f(float x) { return 1.0f / (1.0f + exp2(-x)); }
float tanh_f(float x) { return 2.0f / (1.0f + exp2(-2.0f * x)) - 1.0f; }

// Packed 2-piece FP16 cubic minimax for sigmoid_2(x) = 1 / (1 + 2^(-x)).
// Uses only v_pk_fma_f16 (0 v_exp_f32, 0 v_rcp_f32), 63.28 dB PSNR, max_abs 0.00247.
float16_t2 sigmoid2_pk(float16_t2 x)
{
    float16_t2 u = min(abs(x), (float16_t2)9.5h);
    float16_t2 v1 = mad(u, (float16_t2)(-0.0007896h), (float16_t2)(-0.01619h));
    v1 = mad(v1, u, (float16_t2)0.1864h);
    v1 = mad(v1, u, (float16_t2)0.4978h);
    float16_t2 v2 = mad(u, (float16_t2)0.0006342h, (float16_t2)(-0.01559h));
    v2 = mad(v2, u, (float16_t2)0.1296h);
    v2 = mad(v2, u, (float16_t2)0.6313h);
    float16_t2 pos = select(u < (float16_t2)3.6h, v1, v2);
    pos = select(abs(x) >= (float16_t2)9.5h, (float16_t2)1.0h, pos);
    return select(x >= (float16_t2)0.0h, pos, (float16_t2)1.0h - pos);
}

float3 ApplyMuLawLite(float3 x, float exposure)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x * exposure, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return max(MULAW_LOG2_K * log2(1.0f + 150.0f * RemoveSRGB(x * exposure)), 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return max(MULAW_LOG2_K * log2(1.0f + 150.0f * RemovePQ(x * exposure)), 0.0f);
#else
    return max(MULAW_LOG2_K * log2(1.0f + 150.0f * x * exposure), 0.0f);
#endif
}

float3 RemoveMuLawLite(float3 x)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return ApplySRGB(max((exp2(RMULAW_EXP2_K * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return ApplyPQ(max((exp2(RMULAW_EXP2_K * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#else
    return max((exp2(RMULAW_EXP2_K * x) - 1.0f) * 0.006666666828095913f, 0.0f);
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

    {
        int ox = (int)(gx * 32u) + (int)(tid & 31u);
        int ry = (int)(tid >> 5);
        [unroll] for (uint rr = 0; rr < 4; rr++)
        {
            int oy = (int)(gy * 32u) + ry + (int)(rr * 8u);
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

    // ---- Hoisted pv unpack (16 int8 -> 16 float16_t) and CT2D biases ----
    uint pvOff = (uint)(iy + 1) * LITE_STRIDE_16 + (uint)(ix + 1) * 16u;
    uint4 pvr = ScratchBuffer.Load4(pvOff);
    float16_t pvh[16];
    [unroll] for (uint iw = 0; iw < 4; iw++)
    {
        int4 s = unpack_s8s32(pvr[iw]);
        pvh[iw * 4u + 0u] = (float16_t)s.x;
        pvh[iw * 4u + 1u] = (float16_t)s.y;
        pvh[iw * 4u + 2u] = (float16_t)s.z;
        pvh[iw * 4u + 3u] = (float16_t)s.w;
    }

    uint4 bct_u = InitializerBuffer.Load4(B_CT_F16);
    float16_t2 bct[4];
    bct[0] = u_to_h2(bct_u.x);
    bct[1] = u_to_h2(bct_u.y);
    bct[2] = u_to_h2(bct_u.z);
    bct[3] = u_to_h2(bct_u.w);

    bool convert = (rcas_enabled == 0);
    float sx2 = scale.x * scale.x;
    float sy2 = scale.y * scale.y;
    float sxsy = scale.x * scale.y;

    // ---- FP16 packed CT2D (4 subpixels x 4 pairs = 8 outputs) + epilogue ----
    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        float16_t2 acc[4];
        acc[0] = bct[0];
        acc[1] = bct[1];
        acc[2] = bct[2];
        acc[3] = bct[3];

        // 4 pairs x 16 inputs = 64 v_pk_fma_f16 per subpixel (256 total vs 512 FP32)
        [unroll] for (uint p = 0; p < 4; p++)
        {
            uint base = W_CT_F16 + pk * 256u + p * 64u;
            [unroll] for (uint g4 = 0; g4 < 4; g4++)
            {
                uint4 w4 = InitializerBuffer.Load4(base + g4 * 16u);
                acc[p] = mad((float16_t2)pvh[g4 * 4u + 0u], u_to_h2(w4.x), acc[p]);
                acc[p] = mad((float16_t2)pvh[g4 * 4u + 1u], u_to_h2(w4.y), acc[p]);
                acc[p] = mad((float16_t2)pvh[g4 * 4u + 2u], u_to_h2(w4.z), acc[p]);
                acc[p] = mad((float16_t2)pvh[g4 * 4u + 3u], u_to_h2(w4.w), acc[p]);
            }
            acc[p] *= K_LOG_F16;
        }

        int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));
        uint2 tid2 = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

#if VEGA_FAST_POST_POLY_SIGMOID
        float16_t2 r01 = sigmoid2_pk(acc[2]);
        float16_t2 r23 = sigmoid2_pk(acc[3]);
#ifdef __spirv__
        rw_recurrent_0[tid2] = float4(r01.x, r01.y, r23.x, r23.y);
#else
        rw_recurrent_0[tid2] = half4(r01.x, r01.y, r23.x, r23.y);
#endif

        // acc[0].x = cf[0] (tanh uses 2*cf[0]), acc[0].y = cf[1], acc[1] = (cf[2], cf[3])
        float16_t2 f01 = sigmoid2_pk(float16_t2(acc[0].x * (float16_t)2.0h, acc[0].y));
        float16_t2 f23 = sigmoid2_pk(acc[1]);
        float corr = (float)(f01.x * (float16_t)2.0h - (float16_t)1.0h);
        float sfx = (float)(f01.y * (float16_t)2.0h);
        float sfy = (float)(f23.x * (float16_t)2.0h);
        float bf  = (float)f23.y;
#else
#ifdef __spirv__
        rw_recurrent_0[tid2] = (float4)(half4)float4(
#else
        rw_recurrent_0[tid2] = (half4)float4(
#endif
            sigmoid_f((float)acc[2].x),
            sigmoid_f((float)acc[2].y),
            sigmoid_f((float)acc[3].x),
            sigmoid_f((float)acc[3].y));
        float corr = tanh_f((float)acc[0].x);
        float sfx = 2.0f * sigmoid_f((float)acc[0].y);
        float sfy = 2.0f * sigmoid_f((float)acc[1].x);
        float bf  = sigmoid_f((float)acc[1].y);
#endif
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
            float xd1 = -fx * scale.x;
            float yd1 = -fy * scale.y;
            float ax = GAUSS_K * sfx2;
            float ay = GAUSS_K * sfy2;
            float ac = GAUSS_K * cc;

            // Exact algebraic factorization normalized by center tap g(1,1) = 1.0:
            //   g(0,1) = exp2(ax*sx^2 - sx*(2*ax*xd1 + ac*yd1))
            //   g(2,1) = exp2(ax*sx^2 + sx*(2*ax*xd1 + ac*yd1))
            //   g(1,0) = exp2(ay*sy^2 - sy*(2*ay*yd1 + ac*xd1))
            //   g(1,2) = exp2(ay*sy^2 + sy*(2*ay*yd1 + ac*xd1))
            float ax_s2 = ax * sx2;
            float ay_s2 = ay * sy2;
            float dx_lin = scale.x * mad(2.0f * ax, xd1, ac * yd1);
            float dy_lin = scale.y * mad(2.0f * ay, yd1, ac * xd1);
            float g01 = exp2(ax_s2 - dx_lin);
            float g21 = exp2(ax_s2 + dx_lin);
            float g10 = exp2(ay_s2 - dy_lin);
            float g12 = exp2(ay_s2 + dy_lin);

            uint tx0 = (uint)clamp(base_d.x + 0, 0, 3);
            uint tx1 = (uint)clamp(base_d.x + 1, 0, 3);
            uint tx2 = (uint)clamp(base_d.x + 2, 0, 3);
            uint ty0 = (uint)clamp(base_d.y + 0, 0, 3);
            uint ty1 = (uint)clamp(base_d.y + 1, 0, 3);
            uint ty2 = (uint)clamp(base_d.y + 2, 0, 3);
            uint ry0 = (uint)(rel_y + (int)ty0) * (uint)OPT_TILE_STRIDE;
            uint ry1 = (uint)(rel_y + (int)ty1) * (uint)OPT_TILE_STRIDE;
            uint ry2 = (uint)(rel_y + (int)ty2) * (uint)OPT_TILE_STRIDE;
            uint rx0 = (uint)(rel_x + (int)tx0);
            uint rx1 = (uint)(rel_x + (int)tx1);
            uint rx2 = (uint)(rel_x + (int)tx2);

            // Center + 4 cardinal taps (5 LDS reads, 4 exp2)
            {
                uint2 c11 = g_tile[ry1 + rx1];
                uint2 c01 = g_tile[ry1 + rx0];
                uint2 c21 = g_tile[ry1 + rx2];
                uint2 c10 = g_tile[ry0 + rx1];
                uint2 c12 = g_tile[ry2 + rx1];
                up = float3((float)hlo(c11.x), (float)hhi(c11.x), (float)hlo(c11.y));
                up += float3((float)hlo(c01.x), (float)hhi(c01.x), (float)hlo(c01.y)) * g01;
                up += float3((float)hlo(c21.x), (float)hhi(c21.x), (float)hlo(c21.y)) * g21;
                up += float3((float)hlo(c10.x), (float)hhi(c10.x), (float)hlo(c10.y)) * g10;
                up += float3((float)hlo(c12.x), (float)hhi(c12.x), (float)hlo(c12.y)) * g12;
                tw = 1.0f + g01 + g21 + g10 + g12;
            }
#if !VEGA_FAST_POST_CROSS_GAUSS
            // 4 corner taps via exact cross factor D = exp2(ac*sx*sy) (1 exp2 + 1 rcp)
            {
                float D = exp2(clamp(ac * sxsy, -80.0f, 80.0f));
                float D_inv = rcp(D);
                float g00 = g01 * g10 * D;
                float g22 = g21 * g12 * D;
                float g20 = g21 * g10 * D_inv;
                float g02 = g01 * g12 * D_inv;
                uint2 c00 = g_tile[ry0 + rx0];
                uint2 c20 = g_tile[ry0 + rx2];
                uint2 c02 = g_tile[ry2 + rx0];
                uint2 c22 = g_tile[ry2 + rx2];
                up += float3((float)hlo(c00.x), (float)hhi(c00.x), (float)hlo(c00.y)) * g00;
                up += float3((float)hlo(c20.x), (float)hhi(c20.x), (float)hlo(c20.y)) * g20;
                up += float3((float)hlo(c02.x), (float)hhi(c02.x), (float)hlo(c02.y)) * g02;
                up += float3((float)hlo(c22.x), (float)hhi(c22.x), (float)hlo(c22.y)) * g22;
                tw += g00 + g20 + g02 + g22;
            }
#endif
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
        up *= rcp(tw);
        uint2 r2 = g_rep[(uint)(ly * 2 + off.y) * 34u + (uint)(lx * 2 + off.x)];
        float3 reproj = float3((float)hlo(r2.x), (float)hhi(r2.x), (float)hlo(r2.y));
        float3 res = lerp(up, reproj, bf);
        rw_history_color[tid2] = res;
        float3 final_color = res;
        if (convert)
            final_color = RemoveMuLawLite(final_color) / exposure;
        final_color = clamp(final_color, 0.0f, 64000.0f);
        rw_mlsr_output_color[tid2] = final_color;
    }
}
