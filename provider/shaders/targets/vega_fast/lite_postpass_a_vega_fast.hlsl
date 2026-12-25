// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite POST pass A: neural front-end.
//
// Computes DW 3x3 -> requant -> PW1 (16->32, ReLU) -> PW2 (32->16) ->
// residual add + requant, and writes the 16 int8 channels (pv) of each low-res
// cell into the dead u11[0] plane using the same 16-byte-per-cell layout as
// the u11[S2] input plane (1-pixel border included). Pass B then reads pv and
// runs CT2D + the coalesced epilogue.
//
// Thread mapping: 128 threads (16x8), each thread owns two horizontally
// adjacent low-res cells packed into float16_t2 (v_pk_fma_f16, 2x rate).
// The two cells share the middle two DW columns, so each 3x3 row only needs
// 4 uint4 column loads (12 per thread instead of 18), and both the u11[S2]
// reads and the u11[0] writes are fully coalesced (32 B per lane, contiguous
// across lanes).
//
// Weights come from t18_vega_fast.bin (see gen_t18_vega_fast.py): duplicated
// half (f16x2 broadcast) copies of the POST weights/biases at
//   W_DW_BC 83968 (tap*1024 + k*64 + oc*4), W_PW1_BC 93184 (k*128 + oc*4),
//   W_PW2_BC 95232 (k*64 + oc*4), B_DW_BC 97280, B_PW1_BC 97344,
//   B_PW2_BC 97472, plus f16x2 clamp/magic constants at C_CONSTS 97536.
// A duplicated dword feeds v_pk_fma_f16 directly as a broadcast scalar with
// no s_bfe weight extraction. The DW and PW loops are fully unrolled so the
// scalar weight loads use constant offsets and merge into dwordx8; the PW1/PW2
// chunk of 8 uses the clamp/magic half requant (mad +1024, sub -1024, packed
// v_pk_min/max) to avoid quarter-rate v_rndne_f32 and scalarized clamps.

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

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

float16_t hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
float16_t2 bcast2(float16_t v) { return float16_t2(v, v); }

uint4 LoadS2Col(uint rowbase, bool rowValid, int col1, int w2)
{
    bool ok = rowValid && (col1 >= 1) && (col1 <= w2);
    return ok ? ScratchBuffer.Load4(rowbase + (uint)col1 * 16u) : uint4(0, 0, 0, 0);
}

[numthreads(128, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
    uint lx = tid & 15u;
    uint ly = tid >> 4;
#ifdef CHECKER_TILE
    // Checkerboard tile mapping: GID.y = tile row, GID.x = k*4 + sub.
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
    int w2 = (int)width / 2, h2 = (int)height / 2;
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
                uint4 w2 = InitializerBuffer.Load4(wb + 32u);
                uint4 w3 = InitializerBuffer.Load4(wb + 48u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    acc[c] = mad(ak, bcast2(hlo(w0[c])), acc[c]);
                    acc[4 + c] = mad(ak, bcast2(hlo(w1[c])), acc[4 + c]);
                    acc[8 + c] = mad(ak, bcast2(hlo(w2[c])), acc[8 + c]);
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
            uint4 w2 = InitializerBuffer.Load4(wb + 32u);
            uint4 w3 = InitializerBuffer.Load4(wb + 48u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                pw2acc[c] = mad(ak, bcast2(hlo(w0[c])), pw2acc[c]);
                pw2acc[4 + c] = mad(ak, bcast2(hlo(w1[c])), pw2acc[4 + c]);
                pw2acc[8 + c] = mad(ak, bcast2(hlo(w2[c])), pw2acc[8 + c]);
                pw2acc[12 + c] = mad(ak, bcast2(hlo(w3[c])), pw2acc[12 + c]);
            }
        }
    }

    // ---- residual add + requant -> int8 pv, store to u11[0] plane ----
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
    ScratchBuffer.Store4(outOff, pvA);
    if (activeB)
        ScratchBuffer.Store4(outOff + 16u, pvB);
}
