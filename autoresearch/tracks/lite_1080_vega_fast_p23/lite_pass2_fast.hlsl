// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite pass2 (FasterNetBlock 32ch @ 480k x 270k) for AMD Vega 8
// (gfx902) using Rapid Packed Math: 2 vertically adjacent pixels per thread
// in float16_t2, scalar uniform FP16 weights broadcast to both halves ->
// 2x-rate v_pk_fma_f16. APPROXIMATE track (FP16 accumulators + intermediates).
//
// Stage 1 stays in float16_t2 and feeds the fused PW1->PW2 directly: the
// hidden activation never round-trips through int8, and weights are stored as
// duplicated (w, w) dwords so no s_bfe weight extraction is emitted.
// The stage-1 center column (ch 0..15) and the ch 16..31 passthrough are the
// stage-3 residual, so they are stashed in groupshared memory (4 KB/workgroup)
// instead of being re-read from global memory in the epilogue.

#include "vega_fast_common.hlsli"

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);
groupshared uint4 s_res[64u * 4u];

[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint x = dtid.x;
    uint y2 = dtid.y * 2u;
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y2 >= 270u * LITE_K || x >= sx || y2 >= sy)
        return;

    uint stid = gtid.y * 16u + gtid.x;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[LITE_OFF_S2] ----
    // Weights/bias carry the >>8 requant (scale 1/256); clamp to int8 range.
    float16_t2 s1[16];
    VF_STAGE1_3X3(ScratchBuffer, InitializerBuffer, LITE_OFF_S2, LITE_STRIDE_16H,
                  T18_P2_S1_W, T18_P2_S1_B, x, y2, s1, s_res, stid);

    float16_t2 feat[32];
    [unroll] for (uint i = 0; i < 16; i++)
        feat[i] = min(max(round(s1[i]), (float16_t2)(-128.0h)), (float16_t2)127.0h);

    // Passthrough ch 16..31 from u11[LITE_OFF_S3] (also stage-3 residual half1)
    uint center_off = (y2 + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 hi0 = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    uint4 hi1 = ScratchBuffer.Load4(LITE_OFF_S3 + center_off + LITE_STRIDE_16H);
    s_res[stid * 4u + 2u] = hi0;
    s_res[stid * 4u + 3u] = hi1;
    [unroll] for (uint w = 0; w < 4; w++)
    {
        uint f0 = hi0[w] ^ 0x80808080u;
        uint f1 = hi1[w] ^ 0x80808080u;
        [unroll] for (uint j = 0; j < 4; j++)
            feat[16u + w * 4u + j] = vf_magic_pair(f0, f1, j);
    }

    // ---- Stages 2+3: fused PW1 (32->64 + ReLU) -> PW2 (64->32) ----
    float16_t2 pw2[32];
    VF_PW12_FUSED(InitializerBuffer, T18_P2_PW1_W, T18_P2_PW1_B,
                  T18_P2_PW2_W, T18_P2_PW2_B, feat, pw2);

    // ---- Residual + requant, two halves of 16 oc ----
    uint ow0[4];
    uint ow1[4];
    {
        // half0 (ch 0..15): out = 0.5*acc + 0.5*r
        uint4 ra = s_res[stid * 4u + 0u];
        uint4 rb = s_res[stid * 4u + 1u];
        VF_EPILOGUE16(pw2, 0u, ra, rb, (float16_t)0.5h, (float16_t)0.5h, true, ow0, ow1);
        ScratchBuffer.Store4(center_off, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(center_off + LITE_STRIDE_16H, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
    {
        // half1 (ch 16..31): out = 0.25*acc + 0.5*r
        uint4 ra = s_res[stid * 4u + 2u];
        uint4 rb = s_res[stid * 4u + 3u];
        VF_EPILOGUE16(pw2, 16u, ra, rb, (float16_t)0.25h, (float16_t)0.5h, true, ow0, ow1);
        ScratchBuffer.Store4(LITE_HALF_16 + center_off, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(LITE_HALF_16 + center_off + LITE_STRIDE_16H, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
}
