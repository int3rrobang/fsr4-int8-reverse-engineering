// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) packed-FP16 FSR 4.1.2 Lite postpass kernel.
//
// Architecture:
//   - 128 threads = 16x8, each thread processes 2 vertically separated low-res
//     cells (iy and iy+8) packed into float16_t2 (v_pk_fma_f16, 2x rate).
//     Splitting the two cells by 8 rows keeps 16 lanes along x and 4 rows per
//     wave64 at stride-2 in both x and y (the fast Vega 8 texture pattern).
//   - All neural stages (DW 3x3, PW1 16->32, PW2 32->16, CT2D 16->4x8) run as
//     packed half FMAs against uniform FP16 weights from t18_vega_fast.bin
//     ([tap][k][oc] layout, scalar-broadcast weights so the driver emits
//     v_pk_fma_f16).
//   - Cooperative LDS MuLaw tile stores packed half4 (uint2 = 8 B/texel).
//   - DW ky loop and PW hidden-chunk loop are kept as [loop] to keep the
//     instruction footprint small (I-cache), and the epilogue processes the two
//     cells through a single [loop] code path (one copy of the 9-tap Gaussian).
//   - Gaussian hoists the 3 xd and 3 yd values per output pixel and folds
//     GAUSS_K into the quadratic coefficients (1 add + 1 fma + exp2 per tap).
//
// t18_vega_fast.bin layout is produced by gen_t18_vega_fast.py.

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif

#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_32 ((480u * LITE_K + 2u) * 32u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

// t18_vega_fast.bin POST regions
#define W_DW_FAST  73216u
#define W_PW1_FAST 77824u
#define W_PW2_FAST 78848u
#define W_CT_FAST  79872u
#define B_DW_FAST  81568u
#define B_PW1_FAST 81600u
#define B_PW2_FAST 81664u
#define B_CT_FAST  81696u
#define W_DW_WINO  122880u

#define LOG2E 1.4426950408889634f
#define GAUSS_K (-0.5f / (0.47f * 0.47f) * LOG2E)

#define OPT_THREADS 128
#define OPT_TILE 24
#define OPT_TILE_STRIDE 25
groupshared uint2 g_tile[OPT_TILE * OPT_TILE_STRIDE]; // 4,800 B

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
Texture2D<half3> r_reprojected_color : register(t9);
Texture2D<float> r_auto_exposure_texture : register(t17);
ByteAddressBuffer InitializerBuffer : register(t18);

RWTexture2D<float3> rw_history_color : register(u1);
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
RWTexture2D<half4> rw_recurrent_0 : register(u6);
RWByteAddressBuffer ScratchBuffer : register(u11);

float16_t hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
float16_t2 bcast2(float16_t v) { return float16_t2(v, v); }
uint pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

float sigmoid_f(float x) { return 1.0f / (1.0f + exp2(-x * LOG2E)); }
float tanh_f(float x) { return 2.0f / (1.0f + exp2(-2.0f * LOG2E * x)) - 1.0f; }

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
    int iy1 = iy + 8;
    int w2 = (int)width / 2, h2 = (int)height / 2;
    bool active0 = (ix < w2 && iy < h2);
    bool active1 = (ix < w2 && iy1 < h2);

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif

    precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter;
    int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);
    precise float2 lr_f0a = lr_base + inv_scale * float2((float)(uint)(ix * 2), (float)(uint)(iy * 2));
    int2 lr_i0a = (int2)round(lr_f0a);
    precise float2 lr_f0b = lr_base + inv_scale * float2((float)(uint)(ix * 2), (float)(uint)(iy1 * 2));
    int2 lr_i0b = (int2)round(lr_f0b);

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
        GroupMemoryBarrierWithGroupSync();
    }
    int rel_xa = lr_i0a.x - i0_min.x;
    int rel_ya = lr_i0a.y - i0_min.y;
    int rel_xb = lr_i0b.x - i0_min.x;
    int rel_yb = lr_i0b.y - i0_min.y;
#else
    int rel_xa = 0, rel_ya = 0, rel_xb = 0, rel_yb = 0;
#endif
    if (!active0)
        return;

    // ---- DW 3x3 (16ch -> 16ch), 2 vertical cells packed ----
    float16_t2 acc[16];
    {
        uint4 b0 = InitializerBuffer.Load4(B_DW_FAST + 0u);
        uint4 b1 = InitializerBuffer.Load4(B_DW_FAST + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t l0 = hlo(b0[c]), h0 = hhi(b0[c]);
            acc[c * 2 + 0] = bcast2(l0);
            acc[c * 2 + 1] = bcast2(h0);
            float16_t l1 = hlo(b1[c]), h1 = hhi(b1[c]);
            acc[8 + c * 2 + 0] = bcast2(l1);
            acc[8 + c * 2 + 1] = bcast2(h1);
        }
    }
    [loop] for (uint ky = 0; ky < 3; ky++)
    {
        int cyA = iy - 1 + (int)ky;
        int cyB = iy1 - 1 + (int)ky;
        bool rowA = (cyA >= 0 && cyA < h2);
        bool rowB = (cyB >= 0 && cyB < h2);
        uint baseA = LITE_OFF_S2 + (uint)(iy + ky) * LITE_STRIDE_16;
        uint baseB = LITE_OFF_S2 + (uint)(iy1 + ky) * LITE_STRIDE_16;
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            int cx = ix - 1 + (int)kx;
            bool col = (cx >= 0 && cx < w2);
            uint col_off = (uint)(ix + kx) * 16u;
            uint4 dA = (rowA && col) ? ScratchBuffer.Load4(baseA + col_off) : uint4(0, 0, 0, 0);
            uint4 dB = (rowB && col) ? ScratchBuffer.Load4(baseB + col_off) : uint4(0, 0, 0, 0);
            float16_t2 act[16];
            [unroll] for (uint i = 0; i < 4; i++)
            {
                int4 sa = unpack_s8s32(dA[i]);
                int4 sb = unpack_s8s32(dB[i]);
                act[i * 4 + 0] = float16_t2((float16_t)sa.x, (float16_t)sb.x);
                act[i * 4 + 1] = float16_t2((float16_t)sa.y, (float16_t)sb.y);
                act[i * 4 + 2] = float16_t2((float16_t)sa.z, (float16_t)sb.z);
                act[i * 4 + 3] = float16_t2((float16_t)sa.w, (float16_t)sb.w);
            }
            uint tap_base = W_DW_FAST + (ky * 3u + kx) * 512u;
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float16_t2 ak = act[k];
                uint4 w0 = InitializerBuffer.Load4(tap_base + k * 32u + 0u);
                uint4 w1 = InitializerBuffer.Load4(tap_base + k * 32u + 16u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    float16_t wl = hlo(w0[c]);
                    float16_t wh = hhi(w0[c]);
                    acc[c * 2 + 0] = mad(ak, bcast2(wl), acc[c * 2 + 0]);
                    acc[c * 2 + 1] = mad(ak, bcast2(wh), acc[c * 2 + 1]);
                }
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    float16_t wl = hlo(w1[c]);
                    float16_t wh = hhi(w1[c]);
                    acc[8 + c * 2 + 0] = mad(ak, bcast2(wl), acc[8 + c * 2 + 0]);
                    acc[8 + c * 2 + 1] = mad(ak, bcast2(wh), acc[8 + c * 2 + 1]);
                }
            }
        }
    }

    float16_t2 conv[16];
#if LITE_UP
    const float16_t2 qscale = (float16_t2)0.5h;
#else
    const float16_t2 qscale = (float16_t2)0.25h;
#endif
    [unroll] for (uint i = 0; i < 16; i++)
    {
        float2 f = (float2)(acc[i] * qscale);
        f = round(f);
        f = clamp(f, float2(-128.0f, -128.0f), float2(127.0f, 127.0f));
        conv[i] = (float16_t2)f;
    }

    // ---- PW1 (16->32) fused with PW2 (32->16) in 2 hidden chunks ----
    float16_t2 pw2acc[16];
    {
        uint4 b0 = InitializerBuffer.Load4(B_PW2_FAST + 0u);
        uint4 b1 = InitializerBuffer.Load4(B_PW2_FAST + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t l0 = hlo(b0[c]), h0 = hhi(b0[c]);
            pw2acc[c * 2 + 0] = bcast2(l0);
            pw2acc[c * 2 + 1] = bcast2(h0);
            float16_t l1 = hlo(b1[c]), h1 = hhi(b1[c]);
            pw2acc[8 + c * 2 + 0] = bcast2(l1);
            pw2acc[8 + c * 2 + 1] = bcast2(h1);
        }
    }
    const float16_t2 rq_pw1 = (float16_t2)0.125h;
    [loop] for (uint chunk = 0; chunk < 2; chunk++)
    {
        float16_t2 tmp[16];
        {
            uint4 b0 = InitializerBuffer.Load4(B_PW1_FAST + chunk * 32u + 0u);
            uint4 b1 = InitializerBuffer.Load4(B_PW1_FAST + chunk * 32u + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t l0 = hlo(b0[c]), h0 = hhi(b0[c]);
                tmp[c * 2 + 0] = bcast2(l0);
                tmp[c * 2 + 1] = bcast2(h0);
                float16_t l1 = hlo(b1[c]), h1 = hhi(b1[c]);
                tmp[8 + c * 2 + 0] = bcast2(l1);
                tmp[8 + c * 2 + 1] = bcast2(h1);
            }
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t2 ak = conv[k];
            uint wb = W_PW1_FAST + k * 64u + chunk * 32u;
            uint4 w0 = InitializerBuffer.Load4(wb + 0u);
            uint4 w1 = InitializerBuffer.Load4(wb + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(w0[c]);
                float16_t wh = hhi(w0[c]);
                tmp[c * 2 + 0] = mad(ak, bcast2(wl), tmp[c * 2 + 0]);
                tmp[c * 2 + 1] = mad(ak, bcast2(wh), tmp[c * 2 + 1]);
            }
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(w1[c]);
                float16_t wh = hhi(w1[c]);
                tmp[8 + c * 2 + 0] = mad(ak, bcast2(wl), tmp[8 + c * 2 + 0]);
                tmp[8 + c * 2 + 1] = mad(ak, bcast2(wh), tmp[8 + c * 2 + 1]);
            }
        }
        [unroll] for (uint i = 0; i < 16; i++)
        {
            float2 f = (float2)(tmp[i] * rq_pw1);
            f = round(f);
            f = clamp(f, float2(0.0f, 0.0f), float2(127.0f, 127.0f));
            tmp[i] = (float16_t2)f;
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t2 ak = tmp[k];
            uint wb = W_PW2_FAST + (chunk * 16u + k) * 32u;
            uint4 w0 = InitializerBuffer.Load4(wb + 0u);
            uint4 w1 = InitializerBuffer.Load4(wb + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(w0[c]);
                float16_t wh = hhi(w0[c]);
                pw2acc[c * 2 + 0] = mad(ak, bcast2(wl), pw2acc[c * 2 + 0]);
                pw2acc[c * 2 + 1] = mad(ak, bcast2(wh), pw2acc[c * 2 + 1]);
            }
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(w1[c]);
                float16_t wh = hhi(w1[c]);
                pw2acc[8 + c * 2 + 0] = mad(ak, bcast2(wl), pw2acc[8 + c * 2 + 0]);
                pw2acc[8 + c * 2 + 1] = mad(ak, bcast2(wh), pw2acc[8 + c * 2 + 1]);
            }
        }
    }

    // ---- residual + requantize -> pv ----
    uint4 rd0 = ScratchBuffer.Load4(LITE_OFF_S2 + (uint)(iy + 1) * LITE_STRIDE_16 + (uint)(ix + 1) * 16u);
    uint4 rd1 = active1
        ? ScratchBuffer.Load4(LITE_OFF_S2 + (uint)(iy1 + 1) * LITE_STRIDE_16 + (uint)(ix + 1) * 16u)
        : uint4(0, 0, 0, 0);
    const float16_t2 rscale = (float16_t2)0.5h;
#if LITE_UP
    const float16_t2 ascale = (float16_t2)0.25h;
#else
    const float16_t2 ascale = (float16_t2)0.5h;
#endif
    float16_t2 pv[16];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 ra = unpack_s8s32(rd0[i]);
        int4 rb = unpack_s8s32(rd1[i]);
        float16_t2 r[4];
        r[0] = float16_t2((float16_t)ra.x, (float16_t)rb.x);
        r[1] = float16_t2((float16_t)ra.y, (float16_t)rb.y);
        r[2] = float16_t2((float16_t)ra.z, (float16_t)rb.z);
        r[3] = float16_t2((float16_t)ra.w, (float16_t)rb.w);
        [unroll] for (uint j = 0; j < 4; j++)
        {
            float16_t2 v = mad(r[j], rscale, pw2acc[i * 4 + j] * ascale);
            float2 f = (float2)v;
            f = round(f);
            f = clamp(f, float2(-128.0f, -128.0f), float2(127.0f, 127.0f));
            pv[i * 4 + j] = (float16_t2)f;
        }
    }

    bool convert = (rcas_enabled == 0);

    // ---- CT2D 2x2 + epilogue ----
    [loop] for (uint pk = 0; pk < 4; pk++)
    {
        float16_t2 ct_acc[8];
        {
            uint4 wb = InitializerBuffer.Load4(B_CT_FAST);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(wb[c]);
                float16_t wh = hhi(wb[c]);
                ct_acc[c * 2 + 0] = bcast2(wl);
                ct_acc[c * 2 + 1] = bcast2(wh);
            }
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t2 ak = pv[k];
            uint4 w = InitializerBuffer.Load4(W_CT_FAST + pk * 256u + k * 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = hlo(w[c]);
                float16_t wh = hhi(w[c]);
                ct_acc[c * 2 + 0] = mad(ak, bcast2(wl), ct_acc[c * 2 + 0]);
                ct_acc[c * 2 + 1] = mad(ak, bcast2(wh), ct_acc[c * 2 + 1]);
            }
        }


        int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));

        [loop] for (uint cell = 0; cell < 2; cell++)
        {
            if (cell == 1 && !active1) break;
            int iyc = (cell == 0) ? iy : iy1;
            int2 lr_i0c = (cell == 0) ? lr_i0a : lr_i0b;
            int relxc = (cell == 0) ? rel_xa : rel_xb;
            int relyc = (cell == 0) ? rel_ya : rel_yb;
            float2 fv0 = (float2)ct_acc[0] * 0.03125f;
            float2 fv1 = (float2)ct_acc[1] * 0.03125f;
            float2 fv2 = (float2)ct_acc[2] * 0.03125f;
            float2 fv3 = (float2)ct_acc[3] * 0.03125f;
            float2 rv0 = (float2)ct_acc[4] * -0.03125f;
            float2 rv1 = (float2)ct_acc[5] * -0.03125f;
            float2 rv2 = (float2)ct_acc[6] * -0.03125f;
            float2 rv3 = (float2)ct_acc[7] * -0.03125f;
            float f0 = (cell == 0) ? fv0.x : fv0.y;
            float f1 = (cell == 0) ? fv1.x : fv1.y;
            float f2 = (cell == 0) ? fv2.x : fv2.y;
            float f3 = (cell == 0) ? fv3.x : fv3.y;
            float r0 = (cell == 0) ? rv0.x : rv0.y;
            float r1 = (cell == 0) ? rv1.x : rv1.y;
            float r2 = (cell == 0) ? rv2.x : rv2.y;
            float r3 = (cell == 0) ? rv3.x : rv3.y;
            uint2 tid2 = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iyc * 2) + (uint)off.y);
            rw_recurrent_0[tid2] = (half4)float4(
                1.0f / (1.0f + exp2(r0 * LOG2E)),
                1.0f / (1.0f + exp2(r1 * LOG2E)),
                1.0f / (1.0f + exp2(r2 * LOG2E)),
                1.0f / (1.0f + exp2(r3 * LOG2E)));
            float corr = tanh_f(f0);
            float sfx = 2.0f * sigmoid_f(f1);
            float sfy = 2.0f * sigmoid_f(f2);
            float bf = sigmoid_f(f3);
            float sfx2 = sfx * sfx;
            float sfy2 = sfy * sfy;
            float cc = (corr * 2.0f * sfx) * sfy;
            precise float2 lr_f = lr_base + inv_scale * float2((float)tid2.x, (float)tid2.y);
            int2 lr_i = (int2)round(lr_f);
            float3 up = 0.0f;
            float tw = 0.0f;
            [branch] if (useTile)
            {
                int2 base_d = lr_i - lr_i0c;
                float fx = lr_f.x - (float)lr_i.x;
                float fy = lr_f.y - (float)lr_i.y;
                float xd0 = (-1.0f - fx) * scale.x;
                float xd1 = (-fx) * scale.x;
                float xd2 = (1.0f - fx) * scale.x;
                float yd0 = (-1.0f - fy) * scale.y;
                float yd1 = (-fy) * scale.y;
                float yd2 = (1.0f - fy) * scale.y;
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
                        uint2 c2 = g_tile[(uint)(relyc + (int)ty) * (uint)OPT_TILE_STRIDE + (uint)(relxc + (int)tx)];
                        float3 color = float3((float)hlo(c2.x), (float)hhi(c2.x), (float)hlo(c2.y));
                        up += color * g;
                    }
                }
            }
            else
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
            float3 reproj = (float3)r_reprojected_color[tid2];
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

