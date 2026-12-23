// SPDX-License-Identifier: MIT
// Lite 1080p pass3 (FasterNetBlock 32ch @ 480x270 + 2x2 CT2D upsample) with
// pre-expanded FP32 weights from the t18 SRV (offset 171520+). Bit-exact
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
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

#define FP32_BASE 171520u
#define P3_DW_OFF  (FP32_BASE + 47104u)   // 9 taps * 16k * 16o * 4B = 9216
#define P3_PW1_OFF (FP32_BASE + 56320u)   // 32k * 64o * 4B = 8192
#define P3_PW2_OFF (FP32_BASE + 64512u)   // 64k * 32o * 4B = 8192
#define P3_CT_OFF  (FP32_BASE + 72704u)   // 4 subpix * 32k * 16o * 4B = 8192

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
void fsr4_model_v07_fp8_no_scale_pass3(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint x = dtid.x;
    uint y = dtid.y;
    if (x >= 480u * LITE_K || y >= 270u * LITE_K)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[0], FP32 weights ----
    float acc[16];
    [unroll] for (uint i = 0; i < 16; i++)
        acc[i] = 0.0f;

    uint4 center_lo = uint4(0, 0, 0, 0);
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint tap = ky * 3u + kx;
            uint addr = (y + ky) * LITE_STRIDE_16H + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(addr);
            if (ky == 1u && kx == 1u)
                center_lo = d;

            float a[16];
            unpack_s8x16_f32(d, a);
            uint tap_base = P3_DW_OFF + tap * 1024u;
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
        uint4 bv = InitializerBuffer.Load4(16256u + o4 * 16u);
        uint sh = LITE_UP ? 9u : 8u;
        int q0 = rq_even_s((int)acc[o4 * 4u + 0u] + (int)bv.x, sh);
        int q1 = rq_even_s((int)acc[o4 * 4u + 1u] + (int)bv.y, sh);
        int q2 = rq_even_s((int)acc[o4 * 4u + 2u] + (int)bv.z, sh);
        int q3 = rq_even_s((int)acc[o4 * 4u + 3u] + (int)bv.w, sh);
        feat[o4] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
    }

    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_hi = ScratchBuffer.Load4(LITE_HALF_16 + center_off);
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
    [unroll] for (uint q = 0; q < 4; q++)
    {
        float c[16];
        [unroll] for (uint i = 0; i < 16; i++)
            c[i] = 0.0f;
        [unroll] for (uint k = 0; k < 32; k++)
        {
            float ak = a2[k];
            uint kb = P3_PW1_OFF + k * 256u + q * 64u;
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
        [unroll] for (uint g = 0; g < 2; g++)
        {
            uint ocg = q * 2u + g;
            uint4 bv0 = InitializerBuffer.Load4(18432u + ocg * 32u);
            uint4 bv1 = InitializerBuffer.Load4(18432u + ocg * 32u + 16u);
            int q0 = rq_relu_even_s((int)c[g * 8u + 0u] + (int)bv0.x, 7u);
            int q1 = rq_relu_even_s((int)c[g * 8u + 1u] + (int)bv0.y, 7u);
            int q2 = rq_relu_even_s((int)c[g * 8u + 2u] + (int)bv0.z, 7u);
            int q3 = rq_relu_even_s((int)c[g * 8u + 3u] + (int)bv0.w, 7u);
            int q4 = rq_relu_even_s((int)c[g * 8u + 4u] + (int)bv1.x, 7u);
            int q5 = rq_relu_even_s((int)c[g * 8u + 5u] + (int)bv1.y, 7u);
            int q6 = rq_relu_even_s((int)c[g * 8u + 6u] + (int)bv1.z, 7u);
            int q7 = rq_relu_even_s((int)c[g * 8u + 7u] + (int)bv1.w, 7u);
            pw1_out[ocg * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
            pw1_out[ocg * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        }
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, FP32 weights [k][oc], 16 oc halves ----
    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint pw2_out[8];
    [unroll] for (uint h = 0; h < 2; h++)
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
                uint kb = P3_PW2_OFF + k * 128u + h * 64u;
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
        uint rsh = (h == 0u) ? 6u : 7u;
        uint pw2_sh = LITE_UP ? 7u : 6u;
        [unroll] for (uint g = 0; g < 2; g++)
        {
            uint gidx = h * 2u + g;
            uint4 bv0 = InitializerBuffer.Load4(20736u + gidx * 32u);
            uint4 bv1 = InitializerBuffer.Load4(20736u + gidx * 32u + 16u);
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
            int q0 = rq_even_s((r4a.x << rsh) + c0, pw2_sh);
            int q1 = rq_even_s((r4a.y << rsh) + c1, pw2_sh);
            int q2 = rq_even_s((r4a.z << rsh) + c2, pw2_sh);
            int q3 = rq_even_s((r4a.w << rsh) + c3, pw2_sh);
            int q4 = rq_even_s((r4b.x << rsh) + c4, pw2_sh);
            int q5 = rq_even_s((r4b.y << rsh) + c5, pw2_sh);
            int q6 = rq_even_s((r4b.z << rsh) + c6, pw2_sh);
            int q7 = rq_even_s((r4b.w << rsh) + c7, pw2_sh);
            pw2_out[gidx * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
            pw2_out[gidx * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        }
    }

    // ---- Stage 4: 2x2 CT2D upsample (480x270x32 -> 960x540x16) + skip ----
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= sx || y >= sy)
        return;

    uint4 ct_b0 = InitializerBuffer.Load4(22912u +  0u);
    uint4 ct_b1 = InitializerBuffer.Load4(22912u + 16u);
    uint4 ct_b2 = InitializerBuffer.Load4(22912u + 32u);
    uint4 ct_b3 = InitializerBuffer.Load4(22912u + 48u);
    int ct_bias[16] = {
        (int)ct_b0.x, (int)ct_b0.y, (int)ct_b0.z, (int)ct_b0.w,
        (int)ct_b1.x, (int)ct_b1.y, (int)ct_b1.z, (int)ct_b1.w,
        (int)ct_b2.x, (int)ct_b2.y, (int)ct_b2.z, (int)ct_b2.w,
        (int)ct_b3.x, (int)ct_b3.y, (int)ct_b3.z, (int)ct_b3.w
    };

    float a4p[32];
    {
        float t0[16];
        float t1[16];
        unpack_s8x16_f32(uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]), t0);
        unpack_s8x16_f32(uint4(pw2_out[4], pw2_out[5], pw2_out[6], pw2_out[7]), t1);
        [unroll] for (uint i = 0; i < 16; i++)
        {
            a4p[i] = t0[i];
            a4p[i + 16u] = t1[i];
        }
    }

    [unroll] for (uint uy = 0; uy < 2; uy++)
    {
        [unroll] for (uint ux = 0; ux < 2; ux++)
        {
            uint ox = (x << 1) + ux;
            uint oy = (y << 1) + uy;
            uint plane_off = (oy + 1u) * LITE_STRIDE_16 + (ox + 1u) * 16u;
            uint4 skip_d = ScratchBuffer.Load4(LITE_OFF_S1 + plane_off);
            uint skip_arr[4] = { skip_d.x, skip_d.y, skip_d.z, skip_d.w };

            float c4[16];
            [unroll] for (uint i = 0; i < 16; i++)
                c4[i] = 0.0f;
            uint sub_base = P3_CT_OFF + (uy * 2u + ux) * 2048u;
            [unroll] for (uint k = 0; k < 32; k++)
            {
                float ak = a4p[k];
                uint kb = sub_base + k * 64u;
                float4 w0 = asfloat(InitializerBuffer.Load4(kb + 0u));
                float4 w1 = asfloat(InitializerBuffer.Load4(kb + 16u));
                float4 w2 = asfloat(InitializerBuffer.Load4(kb + 32u));
                float4 w3 = asfloat(InitializerBuffer.Load4(kb + 48u));
                c4[0] = mad(ak, w0.x, c4[0]);
                c4[1] = mad(ak, w0.y, c4[1]);
                c4[2] = mad(ak, w0.z, c4[2]);
                c4[3] = mad(ak, w0.w, c4[3]);
                c4[4] = mad(ak, w1.x, c4[4]);
                c4[5] = mad(ak, w1.y, c4[5]);
                c4[6] = mad(ak, w1.z, c4[6]);
                c4[7] = mad(ak, w1.w, c4[7]);
                c4[8] = mad(ak, w2.x, c4[8]);
                c4[9] = mad(ak, w2.y, c4[9]);
                c4[10] = mad(ak, w2.z, c4[10]);
                c4[11] = mad(ak, w2.w, c4[11]);
                c4[12] = mad(ak, w3.x, c4[12]);
                c4[13] = mad(ak, w3.y, c4[13]);
                c4[14] = mad(ak, w3.z, c4[14]);
                c4[15] = mad(ak, w3.w, c4[15]);
            }

            uint out_w[4];
            [unroll] for (uint g = 0; g < 4; g++)
            {
                int c0 = (int)c4[g * 4u + 0u] + ct_bias[g * 4u + 0u];
                int c1 = (int)c4[g * 4u + 1u] + ct_bias[g * 4u + 1u];
                int c2 = (int)c4[g * 4u + 2u] + ct_bias[g * 4u + 2u];
                int c3v = (int)c4[g * 4u + 3u] + ct_bias[g * 4u + 3u];
                int4 s4 = unpack_s8s32(skip_arr[g]);
                uint sk_sh = LITE_UP ? 7u : 8u;
                int4 q = int4(
                    rq_even_s((s4.x << sk_sh) + c0, 8u),
                    rq_even_s((s4.y << sk_sh) + c1, 8u),
                    rq_even_s((s4.z << sk_sh) + c2, 8u),
                    rq_even_s((s4.w << sk_sh) + c3v, 8u)
                );
                out_w[g] = (uint)pack_clamp_s8(q);
            }
            ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
        }
    }
}
