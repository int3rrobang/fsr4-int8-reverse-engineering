// SPDX-License-Identifier: MIT
// Lite 1080p pass2 (FasterNetBlock 32ch @ 480x270) with pre-expanded FP32
// weights from the t18 SRV (offset 171520+). Bit-exact against the int8 dot4
// reference: every int8 x int8 product and partial sum is exact in binary32.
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
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

#define FP32_BASE 171520u
#define P2_DW_OFF  (FP32_BASE + 21504u)   // 9 taps * 16k * 16o * 4B = 9216
#define P2_PW1_OFF (FP32_BASE + 30720u)   // 32k * 64o * 4B = 8192
#define P2_PW2_OFF (FP32_BASE + 38912u)   // 64k * 32o * 4B = 8192

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    return clamp((v + half_m1 + ((v >> s) & 1)) >> s, -128, 127);
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    return clamp(g >> s, 0, 127);
}

[numthreads(32, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint x = dtid.x;
    uint y = dtid.y;
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y >= 270u * LITE_K || x >= sx || y >= sy)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[LITE_OFF_S2], FP32 weights ----
    float acc[16];
    [unroll] for (uint i = 0; i < 16; i++)
        acc[i] = 0.0f;

    uint4 center_lo = uint4(0, 0, 0, 0);
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint tap = ky * 3u + kx;
            uint addr = LITE_OFF_S2 + (y + ky) * LITE_STRIDE_16H + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(addr);
            if (ky == 1u && kx == 1u)
                center_lo = d;

            float a[16];
            unpack_s8x16_f32(d, a);
            uint tap_base = P2_DW_OFF + tap * 1024u;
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

    uint feat[8];
    [unroll] for (uint o4 = 0; o4 < 4; o4++)
    {
        uint4 bv = InitializerBuffer.Load4(9344u + o4 * 16u);
        int q0 = rq_even_s((int)acc[o4 * 4u + 0u] + (int)bv.x, 8u);
        int q1 = rq_even_s((int)acc[o4 * 4u + 1u] + (int)bv.y, 8u);
        int q2 = rq_even_s((int)acc[o4 * 4u + 2u] + (int)bv.z, 8u);
        int q3 = rq_even_s((int)acc[o4 * 4u + 3u] + (int)bv.w, 8u);
        feat[o4] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
    }

    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_hi = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    feat[4] = center_hi.x;
    feat[5] = center_hi.y;
    feat[6] = center_hi.z;
    feat[7] = center_hi.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, FP32 weights [k][oc], 16 oc quarters ----
    float a2[32];
    {
        float t0[16];
        float t1[16];
        unpack_s8x16_f32(uint4(feat[0], feat[1], feat[2], feat[3]), t0);
        unpack_s8x16_f32(uint4(feat[4], feat[5], feat[6], feat[7]), t1);
        [unroll] for (uint i = 0; i < 16; i++)
        {
            a2[i] = t0[i];
            a2[i + 16u] = t1[i];
        }
    }

    uint pw1_out[16];
    [unroll] for (uint q = 0; q < 4; q++)  // 16 output channels per quarter
    {
        float c[16];
        [unroll] for (uint i = 0; i < 16; i++)
            c[i] = 0.0f;
        [unroll] for (uint k = 0; k < 32; k++)
        {
            float ak = a2[k];
            uint kb = P2_PW1_OFF + k * 256u + q * 64u;
            float4 w0 = asfloat(InitializerBuffer.Load4(kb + 0u));
            float4 w1 = asfloat(InitializerBuffer.Load4(kb + 16u));
            float4 w2 = asfloat(InitializerBuffer.Load4(kb + 32u));
            float4 w3 = asfloat(InitializerBuffer.Load4(kb + 48u));
            c[0] = mad(ak, w0.x, c[0]);
            c[1] = mad(ak, w0.y, c[1]);
            c[2] = mad(ak, w0.z, c[2]);
            c[3] = mad(ak, w0.w, c[3]);
            c[4] = mad(ak, w1.x, c[4]);
            c[5] = mad(ak, w1.y, c[5]);
            c[6] = mad(ak, w1.z, c[6]);
            c[7] = mad(ak, w1.w, c[7]);
            c[8] = mad(ak, w2.x, c[8]);
            c[9] = mad(ak, w2.y, c[9]);
            c[10] = mad(ak, w2.z, c[10]);
            c[11] = mad(ak, w2.w, c[11]);
            c[12] = mad(ak, w3.x, c[12]);
            c[13] = mad(ak, w3.y, c[13]);
            c[14] = mad(ak, w3.z, c[14]);
            c[15] = mad(ak, w3.w, c[15]);
        }
        [unroll] for (uint g = 0; g < 2; g++)  // 8 oc per group
        {
            uint ocg = q * 2u + g;
            uint4 bv0 = InitializerBuffer.Load4(11520u + ocg * 32u);
            uint4 bv1 = InitializerBuffer.Load4(11520u + ocg * 32u + 16u);
            int q0 = rq_relu_even_s((int)c[g * 8u + 0u] + (int)bv0.x, 8u);
            int q1 = rq_relu_even_s((int)c[g * 8u + 1u] + (int)bv0.y, 8u);
            int q2 = rq_relu_even_s((int)c[g * 8u + 2u] + (int)bv0.z, 8u);
            int q3 = rq_relu_even_s((int)c[g * 8u + 3u] + (int)bv0.w, 8u);
            int q4 = rq_relu_even_s((int)c[g * 8u + 4u] + (int)bv1.x, 8u);
            int q5 = rq_relu_even_s((int)c[g * 8u + 5u] + (int)bv1.y, 8u);
            int q6 = rq_relu_even_s((int)c[g * 8u + 6u] + (int)bv1.z, 8u);
            int q7 = rq_relu_even_s((int)c[g * 8u + 7u] + (int)bv1.w, 8u);
            pw1_out[ocg * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
            pw1_out[ocg * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        }
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, FP32 weights [k][oc], 16 oc halves ----
    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint out_lo[4];
    uint out_hi[4];
    [unroll] for (uint h = 0; h < 2; h++)  // 16 output channels per half
    {
        float c[16];
        [unroll] for (uint i = 0; i < 16; i++)
            c[i] = 0.0f;
        [unroll] for (uint kg = 0; kg < 16; kg++)
        {
            float4 av = unpack_s8x4_f32(pw1_out[kg]);
            float ak4[4] = { av.x, av.y, av.z, av.w };
            [unroll] for (uint kk = 0; kk < 4; kk++)
            {
                uint k = kg * 4u + kk;
                float ak = ak4[kk];
                uint kb = P2_PW2_OFF + k * 128u + h * 64u;
                float4 w0 = asfloat(InitializerBuffer.Load4(kb + 0u));
                float4 w1 = asfloat(InitializerBuffer.Load4(kb + 16u));
                float4 w2 = asfloat(InitializerBuffer.Load4(kb + 32u));
                float4 w3 = asfloat(InitializerBuffer.Load4(kb + 48u));
                c[0] = mad(ak, w0.x, c[0]);
                c[1] = mad(ak, w0.y, c[1]);
                c[2] = mad(ak, w0.z, c[2]);
                c[3] = mad(ak, w0.w, c[3]);
                c[4] = mad(ak, w1.x, c[4]);
                c[5] = mad(ak, w1.y, c[5]);
                c[6] = mad(ak, w1.z, c[6]);
                c[7] = mad(ak, w1.w, c[7]);
                c[8] = mad(ak, w2.x, c[8]);
                c[9] = mad(ak, w2.y, c[9]);
                c[10] = mad(ak, w2.z, c[10]);
                c[11] = mad(ak, w2.w, c[11]);
                c[12] = mad(ak, w3.x, c[12]);
                c[13] = mad(ak, w3.y, c[13]);
                c[14] = mad(ak, w3.z, c[14]);
                c[15] = mad(ak, w3.w, c[15]);
            }
        }
        uint acc_sh = (h == 0u) ? 1u : 0u;
        [unroll] for (uint g = 0; g < 2; g++)
        {
            uint gidx = h * 2u + g;
            uint4 bv0 = InitializerBuffer.Load4(13824u + gidx * 32u);
            uint4 bv1 = InitializerBuffer.Load4(13824u + gidx * 32u + 16u);
            int c0 = (int)c[g * 8u + 0u] + (int)bv0.x;
            int c1 = (int)c[g * 8u + 1u] + (int)bv0.y;
            int c2 = (int)c[g * 8u + 2u] + (int)bv0.z;
            int c3 = (int)c[g * 8u + 3u] + (int)bv0.w;
            int c4 = (int)c[g * 8u + 4u] + (int)bv1.x;
            int c5 = (int)c[g * 8u + 5u] + (int)bv1.y;
            int c6 = (int)c[g * 8u + 6u] + (int)bv1.z;
            int c7 = (int)c[g * 8u + 7u] + (int)bv1.w;
            int4 r4a = unpack_s8s32(res_arr[gidx * 2u + 0u]);
            int4 r4b = unpack_s8s32(res_arr[gidx * 2u + 1u]);
            int q0 = rq_even_s((c0 << acc_sh) + (r4a.x << 6), 7u);
            int q1 = rq_even_s((c1 << acc_sh) + (r4a.y << 6), 7u);
            int q2 = rq_even_s((c2 << acc_sh) + (r4a.z << 6), 7u);
            int q3 = rq_even_s((c3 << acc_sh) + (r4a.w << 6), 7u);
            int q4 = rq_even_s((c4 << acc_sh) + (r4b.x << 6), 7u);
            int q5 = rq_even_s((c5 << acc_sh) + (r4b.y << 6), 7u);
            int q6 = rq_even_s((c6 << acc_sh) + (r4b.z << 6), 7u);
            int q7 = rq_even_s((c7 << acc_sh) + (r4b.w << 6), 7u);
            uint p0 = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
            uint p1 = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
            if (h == 0u)
            {
                out_lo[g * 2u + 0u] = p0;
                out_lo[g * 2u + 1u] = p1;
            }
            else
            {
                out_hi[g * 2u + 0u] = p0;
                out_hi[g * 2u + 1u] = p1;
            }
        }
    }

    ScratchBuffer.Store4(center_off, uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]));
    ScratchBuffer.Store4(LITE_HALF_16 + center_off, uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]));
}
