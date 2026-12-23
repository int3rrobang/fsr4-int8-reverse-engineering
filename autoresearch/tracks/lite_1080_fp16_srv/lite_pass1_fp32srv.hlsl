// SPDX-License-Identifier: MIT
// Lite 1080p pass1 (ConvNeXtBlock 16ch + 2x2 downsample -> 32ch) with
// pre-expanded FP32 weights from the t18 SRV (offset 171520+), read through
// Load4 (uniform scalar s_buffer_load_dwordx4 path).
//
// int8 x int8 products and their sums stay exact in binary32 for every stage
// (max |sum| = 144 * 128 * 127 = 2.36M < 2^24), so this path is bit-exact
// against the int8 dot4 reference.
#include "fp32_helpers.hlsli"
#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)

#define FP32_BASE 171520u
#define P1_DW_OFF  (FP32_BASE + 0u)       // 9 taps * 16k * 16o * 4B = 9216
#define P1_PW1_OFF (FP32_BASE + 9216u)    // 16k * 32o * 4B = 2048
#define P1_PW2_OFF (FP32_BASE + 11264u)   // 32k * 16o * 4B = 2048
#define P1_DS_OFF  (FP32_BASE + 13312u)   // 4 taps * 16k * 32o * 4B = 8192

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// LDS tile: [pixel 0..127][4 x float4 = 16 channels]
groupshared float4 cnbOut[128][4];

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    return (v + half_m1 + ((v >> s) & 1)) >> s;
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    return max(g >> s, 0);
}

[numthreads(64, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint quad_x = GTID.x >> 2;
    uint sub_x  = GTID.x & 1u;
    uint sub_y  = (GTID.x >> 1) & 1u;

    uint x = (GID.x << 5) + (quad_x << 1) + sub_x;
    uint y = (GID.y << 2) + (GTID.y << 1) + sub_y;
    int ix = (int)x;
    int iy = (int)y;

    // ---- Stage 1: DW 3x3 (16ch -> 16ch), FP32 weights [tap][k][oc] ----
    float acc[16];
    [unroll] for (uint i = 0; i < 16; i++)
        acc[i] = 0.0f;

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint in_addr = (uint)((iy + (int)ky) * int(LITE_STRIDE_16) + (ix + (int)kx) * 16);
            uint4 d = ScratchBuffer.Load4(in_addr);
            float a[16];
            unpack_s8x16_f32(d, a);

            uint tap_base = P1_DW_OFF + (ky * 3u + kx) * 1024u;
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float ak = a[k];
                uint kb = tap_base + k * 64u;
                float4 w0 = asfloat(InitializerBuffer.Load4(kb + 0u));
                float4 w1 = asfloat(InitializerBuffer.Load4(kb + 16u));
                float4 w2 = asfloat(InitializerBuffer.Load4(kb + 32u));
                float4 w3 = asfloat(InitializerBuffer.Load4(kb + 48u));
                acc[0] = mad(ak, w0.x, acc[0]);
                acc[1] = mad(ak, w0.y, acc[1]);
                acc[2] = mad(ak, w0.z, acc[2]);
                acc[3] = mad(ak, w0.w, acc[3]);
                acc[4] = mad(ak, w1.x, acc[4]);
                acc[5] = mad(ak, w1.y, acc[5]);
                acc[6] = mad(ak, w1.z, acc[6]);
                acc[7] = mad(ak, w1.w, acc[7]);
                acc[8] = mad(ak, w2.x, acc[8]);
                acc[9] = mad(ak, w2.y, acc[9]);
                acc[10] = mad(ak, w2.z, acc[10]);
                acc[11] = mad(ak, w2.w, acc[11]);
                acc[12] = mad(ak, w3.x, acc[12]);
                acc[13] = mad(ak, w3.y, acc[13]);
                acc[14] = mad(ak, w3.z, acc[14]);
                acc[15] = mad(ak, w3.w, acc[15]);
            }
        }
    }

    uint dw_out[4];
    [unroll] for (uint o4 = 0; o4 < 4; o4++)
    {
        uint4 bv = InitializerBuffer.Load4(3456u + o4 * 16u);
        uint sh = LITE_UP ? 8u : 7u;
        int q0 = rq_even_s((int)acc[o4 * 4u + 0u] + (int)bv.x, sh);
        int q1 = rq_even_s((int)acc[o4 * 4u + 1u] + (int)bv.y, sh);
        int q2 = rq_even_s((int)acc[o4 * 4u + 2u] + (int)bv.z, sh);
        int q3 = rq_even_s((int)acc[o4 * 4u + 3u] + (int)bv.w, sh);
        dw_out[o4] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
    }

    // ---- Stage 2: PW1 (16ch -> 32ch) + ReLU, FP32 weights [k][oc] ----
    float a2[16];
    unpack_s8x16_f32(uint4(dw_out[0], dw_out[1], dw_out[2], dw_out[3]), a2);

    uint pw1_out[8];
    [unroll] for (uint g = 0; g < 4; g++)  // 8 output channels per group
    {
        float c[8];
        [unroll] for (uint i = 0; i < 8; i++)
            c[i] = 0.0f;
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float ak = a2[k];
            float4 w0, w1;
            load_f8(InitializerBuffer, P1_PW1_OFF + k * 128u + g * 32u, w0, w1);
            c[0] = mad(ak, w0.x, c[0]);
            c[1] = mad(ak, w0.y, c[1]);
            c[2] = mad(ak, w0.z, c[2]);
            c[3] = mad(ak, w0.w, c[3]);
            c[4] = mad(ak, w1.x, c[4]);
            c[5] = mad(ak, w1.y, c[5]);
            c[6] = mad(ak, w1.z, c[6]);
            c[7] = mad(ak, w1.w, c[7]);
        }
        uint4 bv0 = InitializerBuffer.Load4(4096u + g * 32u);
        uint4 bv1 = InitializerBuffer.Load4(4096u + g * 32u + 16u);
        uint sh = LITE_UP ? 8u : 9u;
        int q0 = rq_relu_even_s((int)c[0] + (int)bv0.x, sh);
        int q1 = rq_relu_even_s((int)c[1] + (int)bv0.y, sh);
        int q2 = rq_relu_even_s((int)c[2] + (int)bv0.z, sh);
        int q3 = rq_relu_even_s((int)c[3] + (int)bv0.w, sh);
        int q4 = rq_relu_even_s((int)c[4] + (int)bv1.x, sh);
        int q5 = rq_relu_even_s((int)c[5] + (int)bv1.y, sh);
        int q6 = rq_relu_even_s((int)c[6] + (int)bv1.z, sh);
        int q7 = rq_relu_even_s((int)c[7] + (int)bv1.w, sh);
        pw1_out[g * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
        pw1_out[g * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
    }

    // ---- Stage 3: PW2 (32ch -> 16ch) + residual, FP32 weights [k][oc] ----
    float a3[32];
    {
        float t0[16];
        float t1[16];
        unpack_s8x16_f32(uint4(pw1_out[0], pw1_out[1], pw1_out[2], pw1_out[3]), t0);
        unpack_s8x16_f32(uint4(pw1_out[4], pw1_out[5], pw1_out[6], pw1_out[7]), t1);
        [unroll] for (uint i = 0; i < 16; i++)
        {
            a3[i] = t0[i];
            a3[i + 16u] = t1[i];
        }
    }

    uint center_addr = (uint)((iy + 1) * int(LITE_STRIDE_16) + (ix + 1) * 16);
    uint4 res_d = ScratchBuffer.Load4(center_addr);
    uint res_w[4] = { res_d.x, res_d.y, res_d.z, res_d.w };

    uint pw2_out[4];
    float pw2_h[16];
    [unroll] for (uint g = 0; g < 2; g++)  // 8 output channels per group
    {
        float c[8];
        [unroll] for (uint i = 0; i < 8; i++)
            c[i] = 0.0f;
        [unroll] for (uint k = 0; k < 32; k++)
        {
            float ak = a3[k];
            float4 w0, w1;
            load_f8(InitializerBuffer, P1_PW2_OFF + k * 64u + g * 32u, w0, w1);
            c[0] = mad(ak, w0.x, c[0]);
            c[1] = mad(ak, w0.y, c[1]);
            c[2] = mad(ak, w0.z, c[2]);
            c[3] = mad(ak, w0.w, c[3]);
            c[4] = mad(ak, w1.x, c[4]);
            c[5] = mad(ak, w1.y, c[5]);
            c[6] = mad(ak, w1.z, c[6]);
            c[7] = mad(ak, w1.w, c[7]);
        }
        uint4 bv0 = InitializerBuffer.Load4(4736u + g * 32u);
        uint4 bv1 = InitializerBuffer.Load4(4736u + g * 32u + 16u);
        int4 r4a = unpack_s8s32(res_w[g * 2u + 0u]);
        int4 r4b = unpack_s8s32(res_w[g * 2u + 1u]);
        int c0 = (int)c[0] + (int)bv0.x;
        int c1 = (int)c[1] + (int)bv0.y;
        int c2 = (int)c[2] + (int)bv0.z;
        int c3 = (int)c[3] + (int)bv0.w;
        int c4 = (int)c[4] + (int)bv1.x;
        int c5 = (int)c[5] + (int)bv1.y;
        int c6 = (int)c[6] + (int)bv1.z;
        int c7 = (int)c[7] + (int)bv1.w;
        int q0 = clamp(rq_even_s((r4a.x << 5) + c0, 6u), -128, 127);
        int q1 = clamp(rq_even_s((r4a.y << 5) + c1, 6u), -128, 127);
        int q2 = clamp(rq_even_s((r4a.z << 5) + c2, 6u), -128, 127);
        int q3 = clamp(rq_even_s((r4a.w << 5) + c3, 6u), -128, 127);
        int q4 = clamp(rq_even_s((r4b.x << 5) + c4, 6u), -128, 127);
        int q5 = clamp(rq_even_s((r4b.y << 5) + c5, 6u), -128, 127);
        int q6 = clamp(rq_even_s((r4b.z << 5) + c6, 6u), -128, 127);
        int q7 = clamp(rq_even_s((r4b.w << 5) + c7, 6u), -128, 127);
        pw2_out[g * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
        pw2_out[g * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        pw2_h[g * 8u + 0u] = (float)q0;
        pw2_h[g * 8u + 1u] = (float)q1;
        pw2_h[g * 8u + 2u] = (float)q2;
        pw2_h[g * 8u + 3u] = (float)q3;
        pw2_h[g * 8u + 4u] = (float)q4;
        pw2_h[g * 8u + 5u] = (float)q5;
        pw2_h[g * 8u + 6u] = (float)q6;
        pw2_h[g * 8u + 7u] = (float)q7;
    }

    uint lds_pix = GTID.y * 64u + quad_x * 4u + sub_x * 2u + sub_y;
    cnbOut[lds_pix][0] = float4(pw2_h[0], pw2_h[1], pw2_h[2], pw2_h[3]);
    cnbOut[lds_pix][1] = float4(pw2_h[4], pw2_h[5], pw2_h[6], pw2_h[7]);
    cnbOut[lds_pix][2] = float4(pw2_h[8], pw2_h[9], pw2_h[10], pw2_h[11]);
    cnbOut[lds_pix][3] = float4(pw2_h[12], pw2_h[13], pw2_h[14], pw2_h[15]);

    GroupMemoryBarrierWithGroupSync();

    ScratchBuffer.Store4(LITE_OFF_S1 + center_addr, uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]));

    // ---- Stage 4: 2x2 downsample (960x540x16 -> 480x270x32) ----
    uint dx = x >> 1;
    uint dy = y >> 1;
    {
        uint quad_lane = (sub_y << 1) + sub_x;
        uint ch_base   = quad_lane << 3;
        uint wg = ch_base >> 3;  // group of 8 output channels

        float c4[8];
        [unroll] for (uint i = 0; i < 8; i++)
            c4[i] = 0.0f;

        [unroll] for (uint ty = 0; ty < 2; ty++)
        {
            [unroll] for (uint tx = 0; tx < 2; tx++)
            {
                uint tap_idx = ty * 2u + tx;
                uint pix = GTID.y * 64u + quad_x * 4u + tx * 2u + ty;
                float4 v0 = cnbOut[pix][0];
                float4 v1 = cnbOut[pix][1];
                float4 v2 = cnbOut[pix][2];
                float4 v3 = cnbOut[pix][3];
                float a4[16] = {
                    v0.x, v0.y, v0.z, v0.w,
                    v1.x, v1.y, v1.z, v1.w,
                    v2.x, v2.y, v2.z, v2.w,
                    v3.x, v3.y, v3.z, v3.w
                };
                uint wbase = P1_DS_OFF + tap_idx * 2048u + wg * 32u;
                [unroll] for (uint k = 0; k < 16; k++)
                {
                    float ak = a4[k];
                    float4 w0, w1;
                    load_f8(InitializerBuffer, wbase + k * 128u, w0, w1);
                    c4[0] = mad(ak, w0.x, c4[0]);
                    c4[1] = mad(ak, w0.y, c4[1]);
                    c4[2] = mad(ak, w0.z, c4[2]);
                    c4[3] = mad(ak, w0.w, c4[3]);
                    c4[4] = mad(ak, w1.x, c4[4]);
                    c4[5] = mad(ak, w1.y, c4[5]);
                    c4[6] = mad(ak, w1.z, c4[6]);
                    c4[7] = mad(ak, w1.w, c4[7]);
                }
            }
        }

        uint4 b0 = InitializerBuffer.Load4(6912u + ch_base * 4u);
        uint4 b1 = InitializerBuffer.Load4(6912u + ch_base * 4u + 16u);
        int s0 = (int)c4[0] + (int)b0.x;
        int s1 = (int)c4[1] + (int)b0.y;
        int s2 = (int)c4[2] + (int)b0.z;
        int s3 = (int)c4[3] + (int)b0.w;
        int s4 = (int)c4[4] + (int)b1.x;
        int s5 = (int)c4[5] + (int)b1.y;
        int s6 = (int)c4[6] + (int)b1.z;
        int s7 = (int)c4[7] + (int)b1.w;

        uint lsh = (ch_base < 16u) ? 1u : 0u;
        uint ds_sh = LITE_UP ? 8u : 7u;
        int4 q0 = int4(
            rq_even_s(s0 << lsh, ds_sh),
            rq_even_s(s1 << lsh, ds_sh),
            rq_even_s(s2 << lsh, ds_sh),
            rq_even_s(s3 << lsh, ds_sh)
        );
        int4 q1 = int4(
            rq_even_s(s4 << lsh, ds_sh),
            rq_even_s(s5 << lsh, ds_sh),
            rq_even_s(s6 << lsh, ds_sh),
            rq_even_s(s7 << lsh, ds_sh)
        );
        uint p0 = (uint)pack_clamp_s8(q0);
        uint p1 = (uint)pack_clamp_s8(q1);

        uint plane = (quad_lane >> 1) * LITE_HALF_16;
        uint out_addr = LITE_OFF_S2 + plane + (dy + 1u) * LITE_STRIDE_16H + (dx + 1u) * 16u + (ch_base & 8u);
        ScratchBuffer.Store2(out_addr, uint2(p0, p1));
    }
}
