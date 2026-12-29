// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass A — opt-in 0.5x neural-grid
// variant A (FSR411_NEURAL_GRID).
//
// Runs at the reduced grid (workW x workH cells = 480x270 for 1080p) with the
// same DW 3x3 -> requant -> PW1 (16->32, ReLU) -> PW2 (32->16) -> residual +
// requant as lite_postpass_a_vega_fast.hlsl, but instead of writing the 16
// int8 pv channels to u11[0] it runs CT2D inline (exact FP32 weights at
// W_CT_F32 / raw int32 biases at B_CT_RAW, same math as lite_postpass_b_ct32)
// for all 4 subpixels of each cell and writes:
//   u4 rw_steer    (RGBA8_UNORM, steerW x steerH = 2*workW x 2*workH): (corr, sfx, sfy, bf)
//   u5 rw_rec_grid (RGBA8_UNORM, steerW x steerH): sigmoid(rec[0..3])
// POST_B_GRID then bilinearly upsamples both grids to full output resolution.
//
// Grid dims come from b1 words u[26..27] (+104 grid_w, +108 grid_h); the plane
// bounds (w2, h2) are the reduced grid, not width/2, height/2.

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#include "reimpl412_lite/checker_tile.hlsli"
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)

#include "reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define W_DW_BC  104448u
#define W_PW1_BC 113664u
#define W_PW2_BC 115712u
#define B_DW_BC  117760u
#define B_PW1_BC 117824u
#define B_PW2_BC 117952u
#define C_CONSTS 118016u

#define W_CT_F32 118048u
#define B_CT_RAW 27264u
#define LOG2E 1.4426950408889634f
#define K_LOG (LOG2E / 1024.0f)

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

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_steer : register(u4);
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_rec_grid : register(u5);
#else
RWTexture2D<float4> rw_steer : register(u4);
RWTexture2D<half4> rw_rec_grid : register(u5);
#endif

float16_t hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
float16_t2 bcast2(float16_t v) { return float16_t2(v, v); }

float4 ldF4(uint off) { return asfloat(InitializerBuffer.Load4(off)); }
float sigmoid_f(float x) { return 1.0f / (1.0f + exp2(-x)); }
float tanh_f(float x) { return 2.0f / (1.0f + exp2(-2.0f * x)) - 1.0f; }

uint4 LoadS2Col(uint rowbase, bool rowValid, int col1, int w2)
{
    bool ok = rowValid && (col1 >= 1) && (col1 <= w2);
    return ok ? ScratchBuffer.Load4(rowbase + (uint)col1 * 16u) : uint4(0, 0, 0, 0);
}

// Fused CT2D for one reduced-grid cell: 4 subpixels -> steer (u4) + rec (u5).
void EmitCT2D(uint4 pvr, int cix, int ciy)
{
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
        uint2 tid2 = uint2((uint)(cix * 2) + (uint)off.x, (uint)(ciy * 2) + (uint)off.y);

        float4 rec = float4(
            sigmoid_f(cr[0]),
            sigmoid_f(cr[1]),
            sigmoid_f(cr[2]),
            sigmoid_f(cr[3]));
        float corr = tanh_f(cf[0]);
        float sfx = 2.0f * sigmoid_f(cf[1]);
        float sfy = 2.0f * sigmoid_f(cf[2]);
        float bf = sigmoid_f(cf[3]);
        // RGBA8_UNORM packing: corr in [-1,1], sfx/sfy in [0,2], bf in [0,1].
        rw_steer[tid2] = float4(corr * 0.5f + 0.5f, sfx * 0.5f, sfy * 0.5f, bf);
#ifdef __spirv__
        rw_rec_grid[tid2] = rec;
#else
        rw_rec_grid[tid2] = (half4)rec;
#endif
    }
}

[numthreads(128, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
    uint lx = tid & 15u;
    uint ly = tid >> 4;
#ifdef CHECKER_TILE
    uint crow = GID.y;
    uint ck = GID.x >> 2;
    uint csub = GID.x & 3u;
    uint ctilex = checker_tile_x(ck, crow);
    int ix0 = (int)((ctilex << 5) + (lx << 1));
    int iy = (int)((crow << 5) + (csub << 3) + ly);
#else
    int ix0 = (int)(GID.x * 32u + lx * 2u);
    int iy = (int)(GID.y * 8u + ly);
#endif
    int w2 = (int)grid_w, h2 = (int)grid_h;
    if (!(ix0 < w2 && iy < h2))
        return;
    bool activeB = (ix0 + 1 < w2);

    // ---- DW 3x3 (16ch -> 16ch), two horizontally adjacent cells packed ----
    float16_t2 acc[16];
    {
        uint4 b0 = InitializerBuffer.Load4(B_DW_BC + 0u);
        uint4 b1 = InitializerBuffer.Load4(B_DW_BC + 16u);
        uint4 b2 = InitializerBuffer.Load4(B_DW_BC + 32u);
        uint4 b3 = InitializerBuffer.Load4(B_DW_BC + 48u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            acc[c] = bcast2(hlo(b0[c]));
            acc[4 + c] = bcast2(hlo(b1[c]));
            acc[8 + c] = bcast2(hlo(b2[c]));
            acc[12 + c] = bcast2(hlo(b3[c]));
        }
    }
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        int rowIdx = iy + (int)ky;
        bool rowValid = (rowIdx >= 1 && rowIdx <= h2);
        uint rowbase = LITE_OFF_S2 + (uint)rowIdx * LITE_STRIDE_16;
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint4 cA = LoadS2Col(rowbase, rowValid, ix0 + (int)kx + 0, w2);
            uint4 cB = LoadS2Col(rowbase, rowValid, ix0 + (int)kx + 1, w2);
            uint tap_base = W_DW_BC + (ky * 3u + kx) * 1024u;
            float16_t2 act[16];
            [unroll] for (uint i = 0; i < 4; i++)
            {
                int4 sa = unpack_s8s32(cA[i]);
                int4 sb = unpack_s8s32(cB[i]);
                act[i * 4 + 0] = float16_t2((float16_t)sa.x, (float16_t)sb.x);
                act[i * 4 + 1] = float16_t2((float16_t)sa.y, (float16_t)sb.y);
                act[i * 4 + 2] = float16_t2((float16_t)sa.z, (float16_t)sb.z);
                act[i * 4 + 3] = float16_t2((float16_t)sa.w, (float16_t)sb.w);
            }
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float16_t2 ak = act[k];
                uint wb = tap_base + k * 64u;
                uint4 w0 = InitializerBuffer.Load4(wb + 0u);
                uint4 w1 = InitializerBuffer.Load4(wb + 16u);
                uint4 w2l = InitializerBuffer.Load4(wb + 32u);
                uint4 w3 = InitializerBuffer.Load4(wb + 48u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    acc[c] = mad(ak, bcast2(hlo(w0[c])), acc[c]);
                    acc[4 + c] = mad(ak, bcast2(hlo(w1[c])), acc[4 + c]);
                    acc[8 + c] = mad(ak, bcast2(hlo(w2l[c])), acc[8 + c]);
                    acc[12 + c] = mad(ak, bcast2(hlo(w3[c])), acc[12 + c]);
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
    uint4 cst = InitializerBuffer.Load4(C_CONSTS);
    const float16_t2 rmagic = bcast2(hlo(cst.x));
    const float16_t2 loNeg = bcast2(hlo(cst.y));
    const float16_t2 hiPos = bcast2(hlo(cst.z));
    const float16_t2 zeroH = bcast2(hlo(cst.w));
    [unroll] for (uint i = 0; i < 16; i++)
    {
        float16_t2 q = mad(acc[i], qscale, rmagic) - rmagic;
        conv[i] = min(max(q, loNeg), hiPos);
    }

    // ---- PW1 (16->32) + ReLU fused with PW2 (32->16) in 4 hidden chunks of 8 ----
    float16_t2 pw2acc[16];
    {
        uint4 b0 = InitializerBuffer.Load4(B_PW2_BC + 0u);
        uint4 b1 = InitializerBuffer.Load4(B_PW2_BC + 16u);
        uint4 b2 = InitializerBuffer.Load4(B_PW2_BC + 32u);
        uint4 b3 = InitializerBuffer.Load4(B_PW2_BC + 48u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            pw2acc[c] = bcast2(hlo(b0[c]));
            pw2acc[4 + c] = bcast2(hlo(b1[c]));
            pw2acc[8 + c] = bcast2(hlo(b2[c]));
            pw2acc[12 + c] = bcast2(hlo(b3[c]));
        }
    }
    const float16_t2 rq_pw1 = (float16_t2)0.125h;
    [unroll] for (uint chunk = 0; chunk < 4; chunk++)
    {
        float16_t2 tmp[8];
        {
            uint4 b0 = InitializerBuffer.Load4(B_PW1_BC + chunk * 32u + 0u);
            uint4 b1 = InitializerBuffer.Load4(B_PW1_BC + chunk * 32u + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                tmp[c] = bcast2(hlo(b0[c]));
                tmp[4 + c] = bcast2(hlo(b1[c]));
            }
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t2 ak = conv[k];
            uint wb = W_PW1_BC + k * 128u + chunk * 32u;
            uint4 w0 = InitializerBuffer.Load4(wb + 0u);
            uint4 w1 = InitializerBuffer.Load4(wb + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                tmp[c] = mad(ak, bcast2(hlo(w0[c])), tmp[c]);
                tmp[4 + c] = mad(ak, bcast2(hlo(w1[c])), tmp[4 + c]);
            }
        }
        [unroll] for (uint i = 0; i < 8; i++)
        {
            float16_t2 q = mad(tmp[i], rq_pw1, rmagic) - rmagic;
            tmp[i] = min(max(q, zeroH), hiPos);
        }
        [unroll] for (uint k = 0; k < 8; k++)
        {
            float16_t2 ak = tmp[k];
            uint wb = W_PW2_BC + (chunk * 8u + k) * 64u;
            uint4 w0 = InitializerBuffer.Load4(wb + 0u);
            uint4 w1 = InitializerBuffer.Load4(wb + 16u);
            uint4 w2l = InitializerBuffer.Load4(wb + 32u);
            uint4 w3 = InitializerBuffer.Load4(wb + 48u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                pw2acc[c] = mad(ak, bcast2(hlo(w0[c])), pw2acc[c]);
                pw2acc[4 + c] = mad(ak, bcast2(hlo(w1[c])), pw2acc[4 + c]);
                pw2acc[8 + c] = mad(ak, bcast2(hlo(w2l[c])), pw2acc[8 + c]);
                pw2acc[12 + c] = mad(ak, bcast2(hlo(w3[c])), pw2acc[12 + c]);
            }
        }
    }

    // ---- residual add + requant -> int8 pv (in registers, no u11[0] store) ----
    uint outOff = (uint)(iy + 1) * LITE_STRIDE_16 + (uint)(ix0 + 1) * 16u;
    uint4 rdA = ScratchBuffer.Load4(LITE_OFF_S2 + outOff);
    uint4 rdB = activeB ? ScratchBuffer.Load4(LITE_OFF_S2 + outOff + 16u) : uint4(0, 0, 0, 0);
    const float16_t2 rscale = (float16_t2)0.5h;
#if LITE_UP
    const float16_t2 ascale = (float16_t2)0.25h;
#else
    const float16_t2 ascale = (float16_t2)0.5h;
#endif
    uint4 pvA, pvB;
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 ra = unpack_s8s32(rdA[i]);
        int4 rb = unpack_s8s32(rdB[i]);
        int qa[4], qb[4];
        [unroll] for (uint j = 0; j < 4; j++)
        {
            float16_t2 rj = float16_t2((float16_t)ra[j], (float16_t)rb[j]);
            float16_t2 v = mad(rj, rscale, pw2acc[i * 4 + j] * ascale);
            float2 f = (float2)v;
            f = round(f);
            f = clamp(f, float2(-128.0f, -128.0f), float2(127.0f, 127.0f));
            qa[j] = (int)f.x;
            qb[j] = (int)f.y;
        }
        pvA[i] = (uint)pack_clamp_s8(int4(qa[0], qa[1], qa[2], qa[3]));
        pvB[i] = (uint)pack_clamp_s8(int4(qb[0], qb[1], qb[2], qb[3]));
    }

    // ---- fused CT2D -> steer / rec grids (u4 / u5) ----
    EmitCT2D(pvA, ix0, iy);
    if (activeB)
        EmitCT2D(pvB, ix0 + 1, iy);
}
