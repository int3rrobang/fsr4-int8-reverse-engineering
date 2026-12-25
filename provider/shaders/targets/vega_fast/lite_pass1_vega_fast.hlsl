// SPDX-License-Identifier: MIT
// Vega 8 (gfx902) Rapid Packed Math broadcast-weight single-pass lite_pass1.
// FSR 4.1.2 Lite: direct 3x3 16->16 (Stage 1) + PW1/ReLU + PW2/residual
// (Stages 2-3) + 2x2 downsample 16->32 (Stage 4), all in float16_t2 with
// scalar-weight broadcast (2 horizontally adjacent pixels per thread).
//
// Dispatch: [15*LITE_K, (270*LITE_K+3)>>2, 1], numthreads(256,1,1).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#include "reimpl412_lite/checker_tile.hlsli"

#define IMG_W (960u * LITE_K)
#define IMG_H (540u * LITE_K)
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_32 ((480u * LITE_K + 2u) * 32u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

#define T18_DW    32768u
#define T18_PW1   37376u
#define T18_PW2   38400u
#define T18_DS    39424u
#define T18_DW_B  43520u
#define T18_PW1_B 43552u
#define T18_PW2_B 43616u
#define T18_DS_B  43648u
#define T18_POST_CONSTS 118016u
#define T18_P1_DW_DUP 120096u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

#ifdef CHECKER_TILE
groupshared uint sLds[4096];
#else
groupshared uint sLds[2048];
#endif

float16_t h_lo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t h_hi(uint u) { return asfloat16((uint16_t)(u >> 16)); }

float16_t2 vf_w1(uint wd) { float16_t w = asfloat16((uint16_t)(wd & 0xFFFFu)); return float16_t2(w, w); }
float16_t2 vf_dupw(uint u) { float16_t w = h_lo(u); return float16_t2(w, w); }

// Runtime-loaded clamp + magic-add (+/- 1024h) prevents scalar v_med3_f16 and v_rndne_f16!
float16_t2 round_clamp_i8_x2(float16_t2 v, float16_t2 rmagic, float16_t2 cmin, float16_t2 cmax)
{
    return clamp(round(v), (float16_t2)-128.0h, (float16_t2)127.0h);
}

float16_t2 round_relu_i8_x2(float16_t2 v, float16_t2 rmagic, float16_t2 czero, float16_t2 cmax)
{
    return clamp(round(v), (float16_t2)0.0h, (float16_t2)127.0h);
}

uint lds_idx(uint x, uint y, uint g)
{
    return (x >> 2) | (((y >> 1) & 1u) << 4) | (g << 5) |
           ((x & 3u) << 7) | ((y & 1u) << 9) | ((y >> 2) << 10);
}

void unpack_pair(uint4 da, uint4 db, out float16_t2 a[16])
{
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 sa = unpack_s8s32(da[i]);
        int4 sb = unpack_s8s32(db[i]);
        a[i * 4 + 0] = float16_t2((float16_t)sa.x, (float16_t)sb.x);
        a[i * 4 + 1] = float16_t2((float16_t)sa.y, (float16_t)sb.y);
        a[i * 4 + 2] = float16_t2((float16_t)sa.z, (float16_t)sb.z);
        a[i * 4 + 3] = float16_t2((float16_t)sa.w, (float16_t)sb.w);
    }
}

[numthreads(256, 1, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
#ifdef CHECKER_TILE
    uint tx = tid & 15u;
    uint ty = tid >> 4;

    // Checkerboard tile mapping: GID.y = tile row, GID.x = k*2 + sub.
    uint crow = GID.y;
    uint ck = GID.x >> 1;
    uint csub = GID.x & 1u;
    uint ctilex = checker_tile_x(ck, crow);
    uint x = (ctilex << 5) + (tx << 1);
    uint y_raw = (crow << 5) + (csub << 4) + ty;
#else
    uint tx = tid & 31u;
    uint ty = tid >> 5;

    uint x = (GID.x << 6) + (tx << 1);
    uint y_raw = (GID.y << 3) + ty;
#endif
    bool valid_y = y_raw < IMG_H;
    uint y = min(y_raw, IMG_H - 1u);
    uint4 c4 = InitializerBuffer.Load4(T18_POST_CONSTS);
    float16_t2 rmagic = vf_w1(c4.x);
    float16_t2 cmin   = vf_w1(c4.y);
    float16_t2 cmax   = vf_w1(c4.z);
    float16_t2 czero  = vf_w1(c4.w);

    // ---- Stage 1: direct 3x3 16->16, 2 horizontal pixels per thread ----
    float16_t2 acc[16];
    [unroll] for (uint i = 0; i < 16; i++) acc[i] = (float16_t2)0.0h;
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        uint gy = min(y + ky, IMG_H + 1u);
        uint row_off = gy * LITE_STRIDE_16 + x * 16u;
        uint4 d_prev = ScratchBuffer.Load4(row_off);
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint4 d_next = ScratchBuffer.Load4(row_off + (kx + 1u) * 16u);
            float16_t2 act[16];
            unpack_pair(d_prev, d_next, act);
            d_prev = d_next;
            uint tap_dup = T18_P1_DW_DUP + (ky * 3u + kx) * 1024u;
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float16_t2 ak = act[k];
                uint base = tap_dup + k * 64u;
                uint4 w0 = InitializerBuffer.Load4(base);
                uint4 w1 = InitializerBuffer.Load4(base + 16u);
                uint4 w2 = InitializerBuffer.Load4(base + 32u);
                uint4 w3 = InitializerBuffer.Load4(base + 48u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    acc[c]      = mad(ak, vf_dupw(w0[c]), acc[c]);
                    acc[4 + c]  = mad(ak, vf_dupw(w1[c]), acc[4 + c]);
                    acc[8 + c]  = mad(ak, vf_dupw(w2[c]), acc[8 + c]);
                    acc[12 + c] = mad(ak, vf_dupw(w3[c]), acc[12 + c]);
                }
            }
        }
    }
    {
        float16_t2 sc = (LITE_UP ? (float16_t2)0.25h : (float16_t2)0.5h);
        uint4 b0 = InitializerBuffer.Load4(T18_DW_B);
        uint4 b1 = InitializerBuffer.Load4(T18_DW_B + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t bl0 = h_lo(b0[c]);
            float16_t bh0 = h_hi(b0[c]);
            acc[c * 2 + 0] = round_clamp_i8_x2((acc[c * 2 + 0] + float16_t2(bl0, bl0)) * sc, rmagic, cmin, cmax);
            acc[c * 2 + 1] = round_clamp_i8_x2((acc[c * 2 + 1] + float16_t2(bh0, bh0)) * sc, rmagic, cmin, cmax);
            float16_t bl1 = h_lo(b1[c]);
            float16_t bh1 = h_hi(b1[c]);
            acc[8 + c * 2 + 0] = round_clamp_i8_x2((acc[8 + c * 2 + 0] + float16_t2(bl1, bl1)) * sc, rmagic, cmin, cmax);
            acc[8 + c * 2 + 1] = round_clamp_i8_x2((acc[8 + c * 2 + 1] + float16_t2(bh1, bh1)) * sc, rmagic, cmin, cmax);
        }
    }
    float16_t2 act[16];
    [unroll] for (uint i = 0; i < 16; i++) act[i] = acc[i];

    // ---- Stage 2 (PW1 16->32 + ReLU) fused with Stage 3 (PW2 32->16) ----
    float16_t2 pw2[16];
    {
        uint4 pb0 = InitializerBuffer.Load4(T18_PW2_B);
        uint4 pb1 = InitializerBuffer.Load4(T18_PW2_B + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t bl0 = h_lo(pb0[c]);
            float16_t bh0 = h_hi(pb0[c]);
            pw2[c * 2 + 0] = float16_t2(bl0, bl0);
            pw2[c * 2 + 1] = float16_t2(bh0, bh0);
            float16_t bl1 = h_lo(pb1[c]);
            float16_t bh1 = h_hi(pb1[c]);
            pw2[8 + c * 2 + 0] = float16_t2(bl1, bl1);
            pw2[8 + c * 2 + 1] = float16_t2(bh1, bh1);
        }
    }
    float16_t2 pw1_sc = (LITE_UP ? (float16_t2)0.125h : (float16_t2)0.0625h);
    [unroll] for (uint ch = 0; ch < 4; ch++)
    {
        uint oc_base = ch * 8u;
        float16_t2 h_acc[8];
        {
            uint4 hb = InitializerBuffer.Load4(T18_PW1_B + oc_base * 2u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t bl = h_lo(hb[c]);
                float16_t bh = h_hi(hb[c]);
                h_acc[c * 2 + 0] = float16_t2(bl, bl);
                h_acc[c * 2 + 1] = float16_t2(bh, bh);
            }
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t2 ak = act[k];
            uint4 w = InitializerBuffer.Load4(T18_PW1 + k * 64u + oc_base * 2u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = h_lo(w[c]);
                float16_t wh = h_hi(w[c]);
                h_acc[c * 2 + 0] = mad(ak, float16_t2(wl, wl), h_acc[c * 2 + 0]);
                h_acc[c * 2 + 1] = mad(ak, float16_t2(wh, wh), h_acc[c * 2 + 1]);
            }
        }
        [unroll] for (uint j = 0; j < 8; j++)
            h_acc[j] = round_relu_i8_x2(h_acc[j] * pw1_sc, rmagic, czero, cmax);
        [unroll] for (uint j = 0; j < 8; j++)
        {
            uint kk = oc_base + j;
            float16_t2 hj = h_acc[j];
            uint4 w0 = InitializerBuffer.Load4(T18_PW2 + kk * 32u);
            uint4 w1 = InitializerBuffer.Load4(T18_PW2 + kk * 32u + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t wl = h_lo(w0[c]);
                float16_t wh = h_hi(w0[c]);
                pw2[c * 2 + 0] = mad(hj, float16_t2(wl, wl), pw2[c * 2 + 0]);
                pw2[c * 2 + 1] = mad(hj, float16_t2(wh, wh), pw2[c * 2 + 1]);
                wl = h_lo(w1[c]);
                wh = h_hi(w1[c]);
                pw2[8 + c * 2 + 0] = mad(hj, float16_t2(wl, wl), pw2[8 + c * 2 + 0]);
                pw2[8 + c * 2 + 1] = mad(hj, float16_t2(wh, wh), pw2[8 + c * 2 + 1]);
            }
        }
    }

    // ---- Residual + Stage-3 requant -> int8 skip ----
    uint addr_res = (y + 1u) * LITE_STRIDE_16 + (x + 1u) * 16u;
    uint4 r0 = ScratchBuffer.Load4(addr_res);
    uint4 r1 = ScratchBuffer.Load4(addr_res + 16u);
    float16_t2 half2 = (float16_t2)0.5h;
    float16_t2 q[16];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        int4 a = unpack_s8s32(r0[g]);
        int4 b = unpack_s8s32(r1[g]);
        q[g * 4 + 0] = round_clamp_i8_x2(mad(pw2[g * 4 + 0], half2, float16_t2((float16_t)a.x, (float16_t)b.x) * half2), rmagic, cmin, cmax);
        q[g * 4 + 1] = round_clamp_i8_x2(mad(pw2[g * 4 + 1], half2, float16_t2((float16_t)a.y, (float16_t)b.y) * half2), rmagic, cmin, cmax);
        q[g * 4 + 2] = round_clamp_i8_x2(mad(pw2[g * 4 + 2], half2, float16_t2((float16_t)a.z, (float16_t)b.z) * half2), rmagic, cmin, cmax);
        q[g * 4 + 3] = round_clamp_i8_x2(mad(pw2[g * 4 + 3], half2, float16_t2((float16_t)a.w, (float16_t)b.w) * half2), rmagic, cmin, cmax);
    }
    uint4 o0, o1;
    [unroll] for (uint g = 0; g < 4; g++)
    {
        o0[g] = (uint)pack_clamp_s8(int4((int)q[g * 4 + 0].x, (int)q[g * 4 + 1].x,
                                         (int)q[g * 4 + 2].x, (int)q[g * 4 + 3].x));
        o1[g] = (uint)pack_clamp_s8(int4((int)q[g * 4 + 0].y, (int)q[g * 4 + 1].y,
                                         (int)q[g * 4 + 2].y, (int)q[g * 4 + 3].y));
    }
    if (valid_y)
    {
        ScratchBuffer.Store4(LITE_OFF_S1 + addr_res, o0);
        ScratchBuffer.Store4(LITE_OFF_S1 + addr_res + 16u, o1);
    }

    // Stage-3 output -> bank-swizzled LDS.
    uint lx0 = tx << 1;
    [unroll] for (uint g = 0; g < 4; g++)
    {
        sLds[lds_idx(lx0, ty, g)] = o0[g];
        sLds[lds_idx(lx0 + 1u, ty, g)] = o1[g];
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Stage 4: 2x2 downsample (16->32) ----
    uint h = WaveReadLaneFirst(tid >> 6);
    uint lane = tid & 63u;
#ifdef CHECKER_TILE
    uint pair_x = lane & 7u;
    uint pair_y = lane >> 3;
#else
    uint pair_x = lane & 15u;
    uint pair_y = lane >> 4;
#endif

    float16_t2 acc4[8];
    {
        uint4 db = InitializerBuffer.Load4(T18_DS_B + h * 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t bl = h_lo(db[c]);
            float16_t bh = h_hi(db[c]);
            acc4[c * 2 + 0] = float16_t2(bl, bl);
            acc4[c * 2 + 1] = float16_t2(bh, bh);
        }
    }
    [unroll] for (uint tap = 0; tap < 4; tap++)
    {
        uint ax = tap & 1u;
        uint ay = tap >> 1;
        uint lxA = (pair_x << 2) + ax;
        uint lyA = (pair_y << 1) + ay;
        [unroll] for (uint g = 0; g < 4; g++)
        {
            int4 vA = unpack_s8s32(sLds[lds_idx(lxA, lyA, g)]);
            int4 vB = unpack_s8s32(sLds[lds_idx(lxA + 2u, lyA, g)]);
            [unroll] for (uint j = 0; j < 4; j++)
            {
                uint k = g * 4u + j;
                float16_t2 ak = float16_t2((float16_t)vA[j], (float16_t)vB[j]);
                uint4 w = InitializerBuffer.Load4(T18_DS + tap * 1024u + k * 64u + h * 16u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    float16_t wl = h_lo(w[c]);
                    float16_t wh = h_hi(w[c]);
                    acc4[c * 2 + 0] = mad(ak, float16_t2(wl, wl), acc4[c * 2 + 0]);
                    acc4[c * 2 + 1] = mad(ak, float16_t2(wh, wh), acc4[c * 2 + 1]);
                }
            }
        }
    }
    float16_t scl = (h < 2u)
        ? (LITE_UP ? (float16_t)0.25h : (float16_t)0.5h)
        : (LITE_UP ? (float16_t)0.125h : (float16_t)0.25h);
    float16_t2 scl2 = float16_t2(scl, scl);
#ifdef CHECKER_TILE
    uint dy_g = (crow << 4) + (csub << 3) + pair_y;
    uint dx_g = (ctilex << 4) + (pair_x << 1);
#else
    uint dy_g = (GID.y << 2) + pair_y;
    uint dx_g = (GID.x << 5) + (pair_x << 1);
#endif
    if (dy_g < 270u * LITE_K)
    {
        uint2 oA, oB;
        float16_t2 a0 = round_clamp_i8_x2(acc4[0] * scl2, rmagic, cmin, cmax);
        float16_t2 a1 = round_clamp_i8_x2(acc4[1] * scl2, rmagic, cmin, cmax);
        float16_t2 a2 = round_clamp_i8_x2(acc4[2] * scl2, rmagic, cmin, cmax);
        float16_t2 a3 = round_clamp_i8_x2(acc4[3] * scl2, rmagic, cmin, cmax);
        float16_t2 a4 = round_clamp_i8_x2(acc4[4] * scl2, rmagic, cmin, cmax);
        float16_t2 a5 = round_clamp_i8_x2(acc4[5] * scl2, rmagic, cmin, cmax);
        float16_t2 a6 = round_clamp_i8_x2(acc4[6] * scl2, rmagic, cmin, cmax);
        float16_t2 a7 = round_clamp_i8_x2(acc4[7] * scl2, rmagic, cmin, cmax);
        oA.x = (uint)pack_clamp_s8(int4((int)a0.x, (int)a1.x, (int)a2.x, (int)a3.x));
        oA.y = (uint)pack_clamp_s8(int4((int)a4.x, (int)a5.x, (int)a6.x, (int)a7.x));
        oB.x = (uint)pack_clamp_s8(int4((int)a0.y, (int)a1.y, (int)a2.y, (int)a3.y));
        oB.y = (uint)pack_clamp_s8(int4((int)a4.y, (int)a5.y, (int)a6.y, (int)a7.y));
        uint base = (h < 2u) ? LITE_OFF_S2 : LITE_OFF_S3;
        uint addr = base + (dy_g + 1u) * LITE_STRIDE_16H + (dx_g + 1u) * 16u + (h & 1u) * 8u;
        ScratchBuffer.Store2(addr, oA);
        ScratchBuffer.Store2(addr + 16u, oB);
    }
}
