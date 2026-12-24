// SPDX-License-Identifier: MIT
// Vega 8 (gfx902) Rapid Packed Math single-pass lite_pass1.
// FSR 4.1.2 Lite: 2D Winograd F(2x2,3x3) 16->16 (Stage 1) + PW1/ReLU +
// PW2/residual (Stages 2-3) + 2x2 downsample 16->32 (Stage 4) in packed
// float16_t2 (Stage 1 packs two output channels per thread; Stages 2-4 use
// scalar-weight broadcast for 2 horizontally adjacent pixels per thread).
//
// Dispatch: [15*LITE_K, (270*LITE_K+3)>>2, 1], numthreads(256,1,1).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif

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
#define T18_P1_WINO 120096u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// 2048 words for the 64x8 Stage-3 tile + 1024 words for the Stage-1
// Winograd oc-half exchange (disjoint regions, so no extra barrier).
groupshared uint sLds[3072];

float16_t h_lo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t h_hi(uint u) { return asfloat16((uint16_t)(u >> 16)); }

float16_t2 vf_w1(uint wd) { float16_t w = asfloat16((uint16_t)(wd & 0xFFFFu)); return float16_t2(w, w); }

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
    // Thread mapping (group tile 64x8, 256 threads = 4 waves):
    //   oh = tid>>7 selects output channels 0..7 (waves 0-1) or 8..15
    //   (waves 2-3); WaveReadLaneFirst makes the uniform weight address
    //   explicit so the U4 loads stay s_buffer_load.
    //   tile_idx = tid&127 -> tile_x = 0..31, tile_y = 0..3; each thread
    //   owns one 2x2 output tile (x,x+1) x (y_tile,y_tile+1) for 8 channels.
    //   oh=0 threads finish row y_tile, oh=1 threads finish row y_tile+1.
    uint oh = WaveReadLaneFirst(tid >> 7);
    uint tile_idx = tid & 127u;
    uint tile_x = tile_idx & 31u;
    uint tile_y = tile_idx >> 5;
    uint x = (GID.x << 6) + (tile_x << 1);
    uint ly = (tile_y << 1) + oh;
    uint y_row = (GID.y << 3) + ly;
    uint y_tile = (GID.y << 3) + (tile_y << 1);
    bool valid_row = y_row < IMG_H;
    uint y_safe = min(y_row, IMG_H - 1u);
    uint4 c4 = InitializerBuffer.Load4(T18_POST_CONSTS);
    float16_t2 rmagic = vf_w1(c4.x);
    float16_t2 cmin   = vf_w1(c4.y);
    float16_t2 cmax   = vf_w1(c4.z);
    float16_t2 czero  = vf_w1(c4.w);

    // ---- Stage 1: 2D Winograd F(2x2,3x3) 16->16 in packed FP16 ----
    // U4 = G2*w*G2^T/64 at T18_P1_WINO, layout f16 [u][v][k][oc].
    // V = B^T d B is exact int (|V|<=512) converted to f16; M = V*U4 in
    // f16; Y4 = A^T M A = 4*conv/64; Y = Y4/4 = conv/64.
    float16_t2 Y4_00[4], Y4_01[4], Y4_10[4], Y4_11[4];
    [unroll] for (uint j = 0; j < 4; j++)
    {
        Y4_00[j] = (float16_t2)0.0h;
        Y4_01[j] = (float16_t2)0.0h;
        Y4_10[j] = (float16_t2)0.0h;
        Y4_11[j] = (float16_t2)0.0h;
    }
    uint4 dA[4], dB[4];
    #define WINO_LOAD_ROW(DST, ROW) \
    { \
        uint _gy = min(y_tile + (ROW), IMG_H + 1u); \
        uint _rb = _gy * LITE_STRIDE_16 + x * 16u; \
        (DST)[0] = ScratchBuffer.Load4(_rb); \
        (DST)[1] = ScratchBuffer.Load4(_rb + 16u); \
        (DST)[2] = ScratchBuffer.Load4(_rb + 32u); \
        (DST)[3] = ScratchBuffer.Load4(_rb + 48u); \
    }
    #define WINO_U(U, COMB) \
    { \
        float16_t2 M[16]; \
        [unroll] for (uint _i = 0; _i < 16; _i++) M[_i] = (float16_t2)0.0h; \
        [unroll] for (uint _w = 0; _w < 4; _w++) \
        { \
            int4 R[4]; \
            [unroll] for (uint _col = 0; _col < 4; _col++) \
            { \
                int4 a = unpack_s8s32(dA[_col][_w]); \
                int4 b = unpack_s8s32(dB[_col][_w]); \
                R[_col] = COMB; \
            } \
            [unroll] for (uint _v = 0; _v < 4; _v++) \
            { \
                int4 V; \
                if (_v == 0u) V = R[0] - R[2]; \
                else if (_v == 1u) V = R[1] + R[2]; \
                else if (_v == 2u) V = R[2] - R[1]; \
                else V = R[1] - R[3]; \
                uint _uv = (U) * 4u + _v; \
                [unroll] for (uint _c = 0; _c < 4; _c++) \
                { \
                    uint _k = _w * 4u + _c; \
                    uint4 ww = InitializerBuffer.Load4(T18_P1_WINO + ((_uv * 16u + _k) * 32u) + oh * 16u); \
                    float16_t2 vb = float16_t2((float16_t)V[_c], (float16_t)V[_c]); \
                    M[_v * 4u + 0u] = mad(vb, float16_t2(h_lo(ww.x), h_hi(ww.x)), M[_v * 4u + 0u]); \
                    M[_v * 4u + 1u] = mad(vb, float16_t2(h_lo(ww.y), h_hi(ww.y)), M[_v * 4u + 1u]); \
                    M[_v * 4u + 2u] = mad(vb, float16_t2(h_lo(ww.z), h_hi(ww.z)), M[_v * 4u + 2u]); \
                    M[_v * 4u + 3u] = mad(vb, float16_t2(h_lo(ww.w), h_hi(ww.w)), M[_v * 4u + 3u]); \
                } \
            } \
        } \
        float16_t2 N0[4], N1[4]; \
        [unroll] for (uint _j = 0; _j < 4; _j++) \
        { \
            N0[_j] = M[_j] + M[4u + _j] + M[8u + _j]; \
            N1[_j] = M[4u + _j] - M[8u + _j] - M[12u + _j]; \
        } \
        if ((U) == 0u) \
        { \
            [unroll] for (uint _j = 0; _j < 4; _j++) { Y4_00[_j] += N0[_j]; Y4_01[_j] += N1[_j]; } \
        } \
        else if ((U) == 1u) \
        { \
            [unroll] for (uint _j = 0; _j < 4; _j++) { Y4_00[_j] += N0[_j]; Y4_01[_j] += N1[_j]; Y4_10[_j] += N0[_j]; Y4_11[_j] += N1[_j]; } \
        } \
        else if ((U) == 2u) \
        { \
            [unroll] for (uint _j = 0; _j < 4; _j++) { Y4_00[_j] += N0[_j]; Y4_01[_j] += N1[_j]; Y4_10[_j] -= N0[_j]; Y4_11[_j] -= N1[_j]; } \
        } \
        else \
        { \
            [unroll] for (uint _j = 0; _j < 4; _j++) { Y4_10[_j] -= N0[_j]; Y4_11[_j] -= N1[_j]; } \
        } \
    }
    // u=0: rows 0,2 -> dA-dB; u=1: rows 1,2 -> dA+dB;
    // u=2: rows 1,2 -> dB-dA; u=3: rows 1,3 -> dA-dB.
    WINO_LOAD_ROW(dA, 0u)
    WINO_LOAD_ROW(dB, 2u)
    WINO_U(0u, a - b)
    WINO_LOAD_ROW(dA, 1u)
    WINO_U(1u, a + b)
    WINO_U(2u, b - a)
    WINO_LOAD_ROW(dB, 3u)
    WINO_U(3u, a - b)
    #undef WINO_U
    #undef WINO_LOAD_ROW

    // Stage-1 epilogue: (Y4/4 + bias/64) * sc, round/clamp to int8.
    uint4 bw = InitializerBuffer.Load4(T18_DW_B + oh * 16u);
    float16_t2 qtr = (float16_t2)0.25h;
    float16_t2 sc = (LITE_UP ? (float16_t2)0.25h : (float16_t2)0.5h);
    uint2 p00, p01, p10, p11;
    #define WINO_PACK(Y, OUT) \
    { \
        float16_t2 _q[4]; \
        [unroll] for (uint _j = 0; _j < 4; _j++) \
        { \
            float16_t2 _bj = float16_t2(h_lo(bw[_j]), h_hi(bw[_j])); \
            _q[_j] = round_clamp_i8_x2(mad((Y)[_j], qtr, _bj) * sc, rmagic, cmin, cmax); \
        } \
        (OUT).x = (uint)pack_clamp_s8(int4((int)_q[0].x, (int)_q[0].y, (int)_q[1].x, (int)_q[1].y)); \
        (OUT).y = (uint)pack_clamp_s8(int4((int)_q[2].x, (int)_q[2].y, (int)_q[3].x, (int)_q[3].y)); \
    }
    WINO_PACK(Y4_00, p00)
    WINO_PACK(Y4_01, p01)
    WINO_PACK(Y4_10, p10)
    WINO_PACK(Y4_11, p11)
    #undef WINO_PACK

    // Exchange 8 channels with the partner thread of the same tile
    // (partner tid = tid ^ 128). oh=0 sends row 1 to oh=1; oh=1 sends row 0.
    uint s0 = oh ? p00.x : p10.x;
    uint s1 = oh ? p00.y : p10.y;
    uint s2 = oh ? p01.x : p11.x;
    uint s3 = oh ? p01.y : p11.y;
    sLds[2048u +   0u + tid] = s0;
    sLds[2048u + 256u + tid] = s1;
    sLds[2048u + 512u + tid] = s2;
    sLds[2048u + 768u + tid] = s3;
    GroupMemoryBarrierWithGroupSync();
    uint ptid = tid ^ 128u;
    uint e0 = sLds[2048u +   0u + ptid];
    uint e1 = sLds[2048u + 256u + ptid];
    uint e2 = sLds[2048u + 512u + ptid];
    uint e3 = sLds[2048u + 768u + ptid];

    uint4 wA, wB;
    if (oh == 0u)
    {
        wA = uint4(p00.x, p00.y, e0, e1);
        wB = uint4(p01.x, p01.y, e2, e3);
    }
    else
    {
        wA = uint4(e0, e1, p10.x, p10.y);
        wB = uint4(e2, e3, p11.x, p11.y);
    }
    float16_t2 act[16];
    unpack_pair(wA, wB, act);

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
    uint addr_res = (y_safe + 1u) * LITE_STRIDE_16 + (x + 1u) * 16u;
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
    if (valid_row)
    {
        ScratchBuffer.Store4(LITE_OFF_S1 + addr_res, o0);
        ScratchBuffer.Store4(LITE_OFF_S1 + addr_res + 16u, o1);
    }

    // Stage-3 output -> bank-swizzled LDS.
    uint lx0 = tile_x << 1;
    [unroll] for (uint g = 0; g < 4; g++)
    {
        sLds[lds_idx(lx0, ly, g)] = o0[g];
        sLds[lds_idx(lx0 + 1u, ly, g)] = o1[g];
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Stage 4: 2x2 downsample (16->32) ----
    uint h = WaveReadLaneFirst(tid >> 6);
    uint lane = tid & 63u;
    uint pair_x = lane & 15u;
    uint pair_y = lane >> 4;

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
    uint dy_g = (GID.y << 2) + pair_y;
    uint dx_g = (GID.x << 5) + (pair_x << 1);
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
