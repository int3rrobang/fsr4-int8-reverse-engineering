// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite pass3 (FasterNetBlock 32ch @ 480k x 270k + 2x2 CT2D upsample
// to 960k x 540k x 16ch + skip) for AMD Vega 8 (gfx902), Rapid Packed Math:
// 2 horizontally adjacent pixels per thread in float16_t2, scalar uniform FP16
// weights broadcast to both halves -> 2x-rate v_pk_fma_f16.
//
// APPROXIMATE track (FP16 accumulators + FP16 intermediates, int8 requant).
// PW2 output is staged in the otherwise-unused scratch gap [2*HALF_16, S1)
// (64 B/thread) so CT2D streams it from L2 instead of holding 16 extra VGPRs
// across the stage-3 -> stage-4 boundary.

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

#define P3_S1_W   56320u
#define P3_PW1_W  60928u
#define P3_PW2_W  65024u
#define P3_CT_W   69120u
#define P3_S1_B   81312u
#define P3_PW1_B  81344u
#define P3_PW2_B  81472u
#define P3_CT_B   81536u

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass3(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint x2 = dtid.x * 2u;
    uint y = dtid.y;
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x2 >= 480u * LITE_K || y >= 270u * LITE_K || x2 >= sx || y >= sy)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[0] ----
    float16_t2 s1[16];
    VF_STAGE1_3X3(ScratchBuffer, InitializerBuffer, 0u, LITE_STRIDE_16H,
                  P3_S1_W, P3_S1_B, x2, y, s1);

    // Requant: acc (1/64) * (LITE_UP ? 0.125 : 0.25)
    uint4 p0, p1;
    VF_PACK16(s1, (float16_t)(LITE_UP ? 0.125 : 0.25), false, p0, p1);
    uint feat0[8] = { p0.x, p0.y, p0.z, p0.w, 0u, 0u, 0u, 0u };
    uint feat1[8] = { p1.x, p1.y, p1.z, p1.w, 0u, 0u, 0u, 0u };

    // Passthrough ch 16..31 from u11[LITE_HALF_16]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x2 + 1u) * 16u;
    uint4 hi0 = ScratchBuffer.Load4(LITE_HALF_16 + center_off);
    uint4 hi1 = ScratchBuffer.Load4(LITE_HALF_16 + center_off + 16u);
    feat0[4] = hi0.x; feat0[5] = hi0.y; feat0[6] = hi0.z; feat0[7] = hi0.w;
    feat1[4] = hi1.x; feat1[5] = hi1.y; feat1[6] = hi1.z; feat1[7] = hi1.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, 4 chunks of 16 oc ----
    uint h0[16];
    uint h1[16];
    [unroll] for (uint ch = 0; ch < 4; ch++)
    {
        float16_t2 acc[16];
        VF_LOAD_BIAS16(InitializerBuffer, P3_PW1_B + ch * 32u, acc);
        [unroll] for (uint k = 0; k < 32; k++)
        {
            uint w0 = feat0[k >> 2];
            uint w1 = feat1[k >> 2];
            float16_t2 ak = vf_pair_cvt(w0, w1, k & 3u);
            VF_FMA16(ak, InitializerBuffer, P3_PW1_W + k * 128u + ch * 32u, acc);
        }
        // ReLU + requant >> 7: scaled acc (1/32) * 0.25 -> int8
        uint4 q0, q1;
        VF_PACK16(acc, (float16_t)0.25h, true, q0, q1);
        h0[ch * 4u + 0u] = q0.x; h0[ch * 4u + 1u] = q0.y; h0[ch * 4u + 2u] = q0.z; h0[ch * 4u + 3u] = q0.w;
        h1[ch * 4u + 0u] = q1.x; h1[ch * 4u + 1u] = q1.y; h1[ch * 4u + 2u] = q1.z; h1[ch * 4u + 3u] = q1.w;
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, 2 halves of 16 oc ----
    // Stage 32 int8 channels (64 B/thread) into the unused scratch gap between
    // HALF_16 and S1. The gap holds exactly (N-1)*64 bytes for N active pixel
    // pairs, so the last pair uses row 0 of the S2 plane (cleared by pass3_post).
    uint gtid = y * (240u * LITE_K) + (x2 >> 1);
    uint nthreads = 64800u * LITE_K * LITE_K;
    uint gap = 2u * LITE_HALF_16 + gtid * 64u;
    if (gtid == nthreads - 1u)
        gap = LITE_OFF_S2;
    [loop] for (uint half = 0; half < 2; half++)
    {
        float16_t2 acc[16];
        VF_LOAD_BIAS16(InitializerBuffer, P3_PW2_B + half * 32u, acc);
        [unroll] for (uint k = 0; k < 64; k++)
        {
            uint w0 = h0[k >> 2];
            uint w1 = h1[k >> 2];
            float16_t2 ak = vf_pair_cvt(w0, w1, k & 3u);
            VF_FMA16(ak, InitializerBuffer, P3_PW2_W + k * 64u + half * 32u, acc);
        }
        uint res_base = (half == 0u) ? 0u : LITE_HALF_16;
        uint4 ra = ScratchBuffer.Load4(res_base + center_off);
        uint4 rb = ScratchBuffer.Load4(res_base + center_off + 16u);
        float16_t am = (float16_t)(LITE_UP ? 0.25 : 0.5);
        float16_t rm = (float16_t)((half == 0u) ? (LITE_UP ? 0.5 : 1.0) : (LITE_UP ? 1.0 : 2.0));
        float16_t2 am2 = float16_t2(am, am);
        float16_t2 rm2 = float16_t2(rm, rm);
        int4 q0, q1;
        uint ow0[4];
        uint ow1[4];
        [unroll] for (uint i = 0; i < 16; i++)
        {
            uint w0 = (i < 8u) ? ((i < 4u) ? ra.x : ra.y) : ((i < 12u) ? ra.z : ra.w);
            uint w1 = (i < 8u) ? ((i < 4u) ? rb.x : rb.y) : ((i < 12u) ? rb.z : rb.w);
            float16_t2 r = vf_pair_cvt(w0, w1, i & 3u);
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
        {
            uint gb = gap + half * 32u;
            ScratchBuffer.Store2(gb +  0u, uint2(ow0[0], ow1[0]));
            ScratchBuffer.Store2(gb +  8u, uint2(ow0[1], ow1[1]));
            ScratchBuffer.Store2(gb + 16u, uint2(ow0[2], ow1[2]));
            ScratchBuffer.Store2(gb + 24u, uint2(ow0[3], ow1[3]));
        }
    }

    // ---- Stage 4: 2x2 CT2D upsample (32 -> 4x16) + skip from u11[LITE_OFF_S1] ----
    float16_t sk_m = (float16_t)(LITE_UP ? 0.5 : 1.0);
    [loop] for (uint sub = 0; sub < 4; sub++)
    {
        {
            uint uy = sub >> 1;
            uint ux = sub & 1u;
            float16_t2 acc[16];
            VF_LOAD_BIAS16(InitializerBuffer, P3_CT_B, acc);
            // Double-buffer the 8-byte pw2 group loads so the L2 latency of
            // group g+1 hides behind the 64 FMAs of group g.
            uint2 pp = ScratchBuffer.Load2(gap);
            [unroll] for (uint g = 0; g < 8; g++)
            {
                uint2 pp_next = (g < 7u) ? ScratchBuffer.Load2(gap + (g + 1u) * 8u) : pp;
                uint w0 = pp.x, w1 = pp.y;
                [unroll] for (uint j = 0; j < 4; j++)
                {
                    float16_t2 ak = vf_pair_cvt(w0, w1, j);
                    uint k = g * 4u + j;
                    VF_FMA16(ak, InitializerBuffer, P3_CT_W + sub * 1024u + k * 32u, acc);
                }
                pp = pp_next;
            }
            uint ox0 = (x2 << 1) + ux;
            uint ox1 = ox0 + 2u;
            uint oy = (y << 1) + uy;
            uint row = (oy + 1u) * LITE_STRIDE_16;
            uint4 sk0 = ScratchBuffer.Load4(LITE_OFF_S1 + row + (ox0 + 1u) * 16u);
            uint4 sk1 = ScratchBuffer.Load4(LITE_OFF_S1 + row + (ox1 + 1u) * 16u);
            float16_t2 am2 = float16_t2((float16_t)0.125, (float16_t)0.125);
            float16_t2 rm2 = float16_t2(sk_m, sk_m);
            int4 q0, q1;
            uint ow0[4];
            uint ow1[4];
            [unroll] for (uint i = 0; i < 16; i++)
            {
                uint w0 = (i < 8u) ? ((i < 4u) ? sk0.x : sk0.y) : ((i < 12u) ? sk0.z : sk0.w);
                uint w1 = (i < 8u) ? ((i < 4u) ? sk1.x : sk1.y) : ((i < 12u) ? sk1.z : sk1.w);
                float16_t2 sk = vf_pair_cvt(w0, w1, i & 3u);
                float16_t2 v = mad(acc[i], am2, sk * rm2);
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
            uint out_off = LITE_OFF_S2 + row + (ox0 + 1u) * 16u;
            ScratchBuffer.Store4(out_off, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
            ScratchBuffer.Store4(LITE_OFF_S2 + row + (ox1 + 1u) * 16u, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
        }
    }
}
