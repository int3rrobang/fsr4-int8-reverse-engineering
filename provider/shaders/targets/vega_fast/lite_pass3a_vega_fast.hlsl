// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite pass3a: FasterNetBlock 32ch @ 480k x 270k (stages 1-3) for
// AMD Vega 8 (gfx902), Rapid Packed Math 2 vertically adjacent pixels per
// thread in float16_t2.
//
// Uses runtime-loaded T18_POST_CONSTS [1024h, -128h, 127h, 0h] to keep all
// round+clamp ops in packed v_pk_min/max/add_f16 (eliminates scalar v_med3_f16
// + v_rndne_f16 and drops VGPRs from 90 -> <=80 = 2->3 waves/SIMD), and
// supports rdrop hidden-channel pruning via LITE_P3_HIDDEN_G (8=64, 7=56, 6=48).

#include "vega_fast_common.hlsli"
#include "reimpl412_lite/checker_tile.hlsli"

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);
groupshared uint4 s_res[64u * 4u];

[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass3a(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
#ifdef CHECKER_TILE
    // Checkerboard tile mapping: GID.y = tile row, GID.x = k*2 + sub.
    uint crow = gid.y;
    uint ck = gid.x >> 1;
    uint csub = gid.x & 1u;
    uint ctilex = checker_tile_x(ck, crow);
    uint x = (ctilex << 4) + gtid.x;
    uint y2 = (crow << 4) + (csub << 3) + (gtid.y << 1);
#else
    uint x = dtid.x;
    uint y2 = dtid.y * 2u;
#endif
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y2 >= 270u * LITE_K || x >= sx || y2 >= sy)
        return;

    uint stid = gtid.y * 16u + gtid.x;

    uint4 c4 = InitializerBuffer.Load4(T18_POST_CONSTS);
    float16_t2 rmagic = vf_w(c4.x);
    float16_t2 cmin   = vf_w(c4.y);
    float16_t2 cmax   = vf_w(c4.z);
    float16_t2 czero  = vf_w(c4.w);

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[0] ----
    float16_t2 s1[16];
    VF_STAGE1_3X3(ScratchBuffer, InitializerBuffer, 0u, LITE_STRIDE_16H,
                  T18_P3_S1_W, T18_P3_S1_B, x, y2, s1, s_res, stid);

    float16_t2 feat[32];
    [unroll] for (uint i = 0; i < 16; i++)
        feat[i] = VF_ROUND_CLAMP_I8(s1[i] * (float16_t)(LITE_UP ? 0.5h : 1.0h), rmagic, cmin, cmax);

    // Passthrough ch 16..31 from u11[LITE_HALF_16] (also stage-3 residual half1)
    uint center_off = (y2 + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 hi0 = ScratchBuffer.Load4(LITE_HALF_16 + center_off);
    uint4 hi1 = ScratchBuffer.Load4(LITE_HALF_16 + center_off + LITE_STRIDE_16H);
    s_res[stid * 4u + 2u] = hi0;
    s_res[stid * 4u + 3u] = hi1;
    [unroll] for (uint w = 0; w < 4; w++)
    {
        uint f0 = hi0[w] ^ 0x80808080u;
        uint f1 = hi1[w] ^ 0x80808080u;
        [unroll] for (uint j = 0; j < 4; j++)
            feat[16u + w * 4u + j] = vf_magic_pair(f0, f1, j);
    }

    // ---- Stages 2+3: fused PW1 (32 -> H + ReLU) -> PW2 (H -> 32) ----
    float16_t2 pw2[32];
    VF_PW12_FUSED(InitializerBuffer, T18_P3_PW1_W, T18_P3_PW1_B,
                  T18_P3_PW2_W, T18_P3_PW2_B, feat, pw2,
                  LITE_P3_HIDDEN_G, rmagic, czero, cmax);

    uint gtid2 = (y2 >> 1) * (480u * LITE_K) + x;
    uint nthreads = 64800u * LITE_K * LITE_K;
    uint gap = 2u * LITE_HALF_16 + gtid2 * 64u;
    if (gtid2 == nthreads - 1u)
        gap = LITE_OFF_S2;
    uint offA = gap;
    uint offB = gap + 32u;

    uint ow0[4];
    uint ow1[4];
    {
        uint4 ra = s_res[stid * 4u + 0u];
        uint4 rb = s_res[stid * 4u + 1u];
        VF_EPILOGUE16(pw2, 0u, ra, rb,
                      (float16_t)(LITE_UP ? 0.25h : 0.5h),
                      (float16_t)(LITE_UP ? 0.5h : 1.0h), true, ow0, ow1);
        ScratchBuffer.Store4(offA, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(offB, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
    {
        uint4 ra = s_res[stid * 4u + 2u];
        uint4 rb = s_res[stid * 4u + 3u];
        VF_EPILOGUE16(pw2, 16u, ra, rb,
                      (float16_t)(LITE_UP ? 0.25h : 0.5h),
                      (float16_t)(LITE_UP ? 1.0h : 2.0h), true, ow0, ow1);
        ScratchBuffer.Store4(offA + 16u, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(offB + 16u, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
}
