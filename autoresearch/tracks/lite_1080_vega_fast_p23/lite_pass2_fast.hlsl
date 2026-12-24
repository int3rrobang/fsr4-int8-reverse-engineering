// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite pass2 (FasterNetBlock 32ch @ 480k x 270k) for AMD Vega 8
// (gfx902) using Rapid Packed Math: 2 horizontally adjacent pixels per thread
// in float16_t2, scalar uniform FP16 weights broadcast to both halves ->
// 2x-rate v_pk_fma_f16. APPROXIMATE track (FP16 accumulators + intermediates).

#include "vega_fast_common.hlsli"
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

// t18_vega_fast.bin direct FP16 regions
#define P2_S1_W   43520u
#define P2_PW1_W  48128u
#define P2_PW2_W  52224u
#define P2_S1_B   81088u
#define P2_PW1_B  81120u
#define P2_PW2_B  81248u

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint x2 = dtid.x * 2u;
    uint y = dtid.y;
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x2 >= 480u * LITE_K || y >= 270u * LITE_K || x2 >= sx || y >= sy)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[LITE_OFF_S2] ----
    float16_t2 s1[16];
    VF_STAGE1_3X3(ScratchBuffer, InitializerBuffer, LITE_OFF_S2, LITE_STRIDE_16H,
                  P2_S1_W, P2_S1_B, x2, y, s1);

    // Requant >> 8: scaled acc (1/64) * 0.25 -> int8; pack 16 ch x 2 px.
    uint4 p0, p1;
    VF_PACK16(s1, (float16_t)0.25h, false, p0, p1);
    uint feat0[8] = { p0.x, p0.y, p0.z, p0.w, 0u, 0u, 0u, 0u };
    uint feat1[8] = { p1.x, p1.y, p1.z, p1.w, 0u, 0u, 0u, 0u };

    // Passthrough ch 16..31 from u11[LITE_OFF_S3]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x2 + 1u) * 16u;
    uint4 hi0 = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    uint4 hi1 = ScratchBuffer.Load4(LITE_OFF_S3 + center_off + 16u);
    feat0[4] = hi0.x; feat0[5] = hi0.y; feat0[6] = hi0.z; feat0[7] = hi0.w;
    feat1[4] = hi1.x; feat1[5] = hi1.y; feat1[6] = hi1.z; feat1[7] = hi1.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, 4 chunks of 16 oc ----
    uint h0[16];
    uint h1[16];
    [unroll] for (uint ch = 0; ch < 4; ch++)
    {
        float16_t2 acc[16];
        VF_LOAD_BIAS16(InitializerBuffer, P2_PW1_B + ch * 32u, acc);
        [unroll] for (uint k = 0; k < 32; k++)
        {
            uint w0 = feat0[k >> 2];
            uint w1 = feat1[k >> 2];
            float16_t2 ak = vf_magic_pair(w0 ^ 0x80808080u, w1 ^ 0x80808080u, k & 3u);
            VF_FMA16(ak, InitializerBuffer, P2_PW1_W + k * 128u + ch * 32u, acc);
        }
        // ReLU + requant >> 8: scaled acc (1/32) * 0.125 -> int8
        uint4 q0, q1;
        VF_PACK16(acc, (float16_t)0.125h, true, q0, q1);
        h0[ch * 4u + 0u] = q0.x; h0[ch * 4u + 1u] = q0.y; h0[ch * 4u + 2u] = q0.z; h0[ch * 4u + 3u] = q0.w;
        h1[ch * 4u + 0u] = q1.x; h1[ch * 4u + 1u] = q1.y; h1[ch * 4u + 2u] = q1.z; h1[ch * 4u + 3u] = q1.w;
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, 2 halves of 16 oc ----
    [loop] for (uint half = 0; half < 2; half++)
    {
        // Load the residual before the FMA loop so its latency hides behind it.
        uint res_base = (half == 0u) ? LITE_OFF_S2 : LITE_OFF_S3;
        uint4 ra = ScratchBuffer.Load4(res_base + center_off);
        uint4 rb = ScratchBuffer.Load4(res_base + center_off + 16u);
        float16_t2 acc[16];
        VF_LOAD_BIAS16(InitializerBuffer, P2_PW2_B + half * 32u, acc);
        [unroll] for (uint k = 0; k < 64; k++)
        {
            uint w0 = h0[k >> 2];
            uint w1 = h1[k >> 2];
            float16_t2 ak = vf_magic_pair(w0 ^ 0x80808080u, w1 ^ 0x80808080u, k & 3u);
            VF_FMA16(ak, InitializerBuffer, P2_PW2_W + k * 64u + half * 32u, acc);
        }

        // Residual: half0 (ch 0..15): out = 0.5*acc + 0.5*r; half1: 0.25*acc + 0.5*r
        // Keep acc[] accesses in one loop so DXC keeps the two pixels paired
        // (constant-index acc accesses break it).
        float16_t am = (half == 0u) ? (float16_t)0.5h : (float16_t)0.25h;
        float16_t2 am2 = float16_t2(am, am);
        float16_t2 rm2 = float16_t2((float16_t)0.5, (float16_t)0.5);
        int4 q0, q1;
        uint ow0[4];
        uint ow1[4];
        [unroll] for (uint i = 0; i < 16; i++)
        {
            uint w0 = (i < 8u) ? ((i < 4u) ? ra.x : ra.y) : ((i < 12u) ? ra.z : ra.w);
            uint w1 = (i < 8u) ? ((i < 4u) ? rb.x : rb.y) : ((i < 12u) ? rb.z : rb.w);
            float16_t2 r = vf_magic_pair(w0 ^ 0x80808080u, w1 ^ 0x80808080u, i & 3u);
            float16_t2 v = mad(acc[i], am2, r * rm2);
            int ix = (int)round(v.x);
            int iy = (int)round(v.y);
            uint j = i & 3u;
            if (j == 0u) { q0.x = ix; q1.x = iy; }
            else if (j == 1u) { q0.y = ix; q1.y = iy; }
            else if (j == 2u) { q0.z = ix; q1.z = iy; }
            else
            {
                q0.w = ix; q1.w = iy;
                ow0[i >> 2] = (uint)pack_clamp_s8(q0);
                ow1[i >> 2] = (uint)pack_clamp_s8(q1);
            }
        }
        uint out_off = center_off + (half == 0u ? 0u : LITE_HALF_16);
        ScratchBuffer.Store4(out_off, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(out_off + 16u, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
}
