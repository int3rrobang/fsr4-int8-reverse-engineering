// SPDX-License-Identifier: MIT
// Lite 1080p pass2 (FasterNetBlock 32ch @ 480x270) with pre-expanded FP16
// weights from the t18 SRV (offset 131072+), read through Load4 and paired
// into float16_t2 accumulators. Activations remain int8 in scratch and are
// unpacked with the magic-number binary16 trick.
#include "fp16_helpers.hlsli"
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

#define FP16_BASE 131072u
#define P2_DW_OFF  (FP16_BASE + 10752u)   // 9 taps * 16k * 16o * 2B = 4608
#define P2_PW1_OFF (FP16_BASE + 15360u)   // 32k * 64o * 2B = 4096
#define P2_PW2_OFF (FP16_BASE + 19456u)   // 64k * 32o * 2B = 4096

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

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[LITE_OFF_S2], FP16 weights ----
    float16_t2 acc[8];
    [unroll] for (uint i = 0; i < 8; i++)
        acc[i] = float16_t2((float16_t)0.0, (float16_t)0.0);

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

            float16_t a[16];
            unpack_s8x16(d, a);
            uint tap_base = P2_DW_OFF + tap * 512u;
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float16_t2 ak = float16_t2(a[k], a[k]);
                float16_t4 w0, w1, w2, w3;
                load_h8(InitializerBuffer, tap_base + k * 32u, w0, w1);
                load_h8(InitializerBuffer, tap_base + k * 32u + 16u, w2, w3);
                acc[0] = mad(ak, float16_t2(w0.x, w0.y), acc[0]);
                acc[1] = mad(ak, float16_t2(w0.z, w0.w), acc[1]);
                acc[2] = mad(ak, float16_t2(w1.x, w1.y), acc[2]);
                acc[3] = mad(ak, float16_t2(w1.z, w1.w), acc[3]);
                acc[4] = mad(ak, float16_t2(w2.x, w2.y), acc[4]);
                acc[5] = mad(ak, float16_t2(w2.z, w2.w), acc[5]);
                acc[6] = mad(ak, float16_t2(w3.x, w3.y), acc[6]);
                acc[7] = mad(ak, float16_t2(w3.z, w3.w), acc[7]);
            }
        }
    }

    uint feat[8];
    [unroll] for (uint o4 = 0; o4 < 4; o4++)
    {
        uint4 bv = InitializerBuffer.Load4(9344u + o4 * 16u);
        int q0 = rq_even_s(round_i32(acc[o4 * 2u + 0u].x) + (int)bv.x, 8u);
        int q1 = rq_even_s(round_i32(acc[o4 * 2u + 0u].y) + (int)bv.y, 8u);
        int q2 = rq_even_s(round_i32(acc[o4 * 2u + 1u].x) + (int)bv.z, 8u);
        int q3 = rq_even_s(round_i32(acc[o4 * 2u + 1u].y) + (int)bv.w, 8u);
        feat[o4] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
    }

    // Passthrough ch 16..31 from u11[LITE_OFF_S3]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_hi = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    feat[4] = center_hi.x;
    feat[5] = center_hi.y;
    feat[6] = center_hi.z;
    feat[7] = center_hi.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, FP16 weights [k][oc], bias t18[11520..11775] ----
    uint pw1_out[16];
    [unroll] for (uint h = 0; h < 2; h++)  // 32 output channels per half
    {
        float16_t2 c[16];
        [unroll] for (uint i = 0; i < 16; i++)
            c[i] = float16_t2((float16_t)0.0, (float16_t)0.0);
        [unroll] for (uint kg = 0; kg < 8; kg++)
        {
            float16_t4 av = unpack_s8x4(feat[kg]);
            float16_t ak4[4] = { av.x, av.y, av.z, av.w };
            [unroll] for (uint kk = 0; kk < 4; kk++)
            {
                uint k = kg * 4u + kk;
                float16_t2 ak = float16_t2(ak4[kk], ak4[kk]);
                [unroll] for (uint g = 0; g < 4; g++)
                {
                    uint ocg = h * 4u + g;
                    float16_t4 w0, w1;
                    load_h8(InitializerBuffer, P2_PW1_OFF + k * 128u + ocg * 16u, w0, w1);
                    c[g * 4u + 0u] = mad(ak, float16_t2(w0.x, w0.y), c[g * 4u + 0u]);
                    c[g * 4u + 1u] = mad(ak, float16_t2(w0.z, w0.w), c[g * 4u + 1u]);
                    c[g * 4u + 2u] = mad(ak, float16_t2(w1.x, w1.y), c[g * 4u + 2u]);
                    c[g * 4u + 3u] = mad(ak, float16_t2(w1.z, w1.w), c[g * 4u + 3u]);
                }
            }
        }
        [unroll] for (uint g = 0; g < 4; g++)
        {
            uint ocg = h * 4u + g;
            uint4 bv0 = InitializerBuffer.Load4(11520u + ocg * 32u);
            uint4 bv1 = InitializerBuffer.Load4(11520u + ocg * 32u + 16u);
            int q0 = rq_relu_even_s(round_i32(c[g * 4u + 0u].x) + (int)bv0.x, 8u);
            int q1 = rq_relu_even_s(round_i32(c[g * 4u + 0u].y) + (int)bv0.y, 8u);
            int q2 = rq_relu_even_s(round_i32(c[g * 4u + 1u].x) + (int)bv0.z, 8u);
            int q3 = rq_relu_even_s(round_i32(c[g * 4u + 1u].y) + (int)bv0.w, 8u);
            int q4 = rq_relu_even_s(round_i32(c[g * 4u + 2u].x) + (int)bv1.x, 8u);
            int q5 = rq_relu_even_s(round_i32(c[g * 4u + 2u].y) + (int)bv1.y, 8u);
            int q6 = rq_relu_even_s(round_i32(c[g * 4u + 3u].x) + (int)bv1.z, 8u);
            int q7 = rq_relu_even_s(round_i32(c[g * 4u + 3u].y) + (int)bv1.w, 8u);
            pw1_out[ocg * 2u + 0u] = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
            pw1_out[ocg * 2u + 1u] = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        }
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, FP16 weights [k][oc], bias t18[13824..13951] ----
    float16_t2 c3[16];
    [unroll] for (uint i = 0; i < 16; i++)
        c3[i] = float16_t2((float16_t)0.0, (float16_t)0.0);
    [unroll] for (uint kg = 0; kg < 16; kg++)
    {
        float16_t4 av = unpack_s8x4(pw1_out[kg]);
        float16_t ak4[4] = { av.x, av.y, av.z, av.w };
        [unroll] for (uint kk = 0; kk < 4; kk++)
        {
            uint k = kg * 4u + kk;
            float16_t2 ak = float16_t2(ak4[kk], ak4[kk]);
            [unroll] for (uint g = 0; g < 4; g++)
            {
                float16_t4 w0, w1;
                load_h8(InitializerBuffer, P2_PW2_OFF + k * 64u + g * 16u, w0, w1);
                c3[g * 4u + 0u] = mad(ak, float16_t2(w0.x, w0.y), c3[g * 4u + 0u]);
                c3[g * 4u + 1u] = mad(ak, float16_t2(w0.z, w0.w), c3[g * 4u + 1u]);
                c3[g * 4u + 2u] = mad(ak, float16_t2(w1.x, w1.y), c3[g * 4u + 2u]);
                c3[g * 4u + 3u] = mad(ak, float16_t2(w1.z, w1.w), c3[g * 4u + 3u]);
            }
        }
    }

    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint out_lo[4];
    uint out_hi[4];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        uint4 bv0 = InitializerBuffer.Load4(13824u + g * 32u);
        uint4 bv1 = InitializerBuffer.Load4(13824u + g * 32u + 16u);
        int c0 = round_i32(c3[g * 4u + 0u].x) + (int)bv0.x;
        int c1 = round_i32(c3[g * 4u + 0u].y) + (int)bv0.y;
        int c2 = round_i32(c3[g * 4u + 1u].x) + (int)bv0.z;
        int c3v = round_i32(c3[g * 4u + 1u].y) + (int)bv0.w;
        int c4 = round_i32(c3[g * 4u + 2u].x) + (int)bv1.x;
        int c5 = round_i32(c3[g * 4u + 2u].y) + (int)bv1.y;
        int c6 = round_i32(c3[g * 4u + 3u].x) + (int)bv1.z;
        int c7 = round_i32(c3[g * 4u + 3u].y) + (int)bv1.w;
        int4 r4a = unpack_s8s32(res_arr[g * 2u + 0u]);
        int4 r4b = unpack_s8s32(res_arr[g * 2u + 1u]);
        uint acc_sh = (g < 2u) ? 1u : 0u;
        int q0 = rq_even_s((c0 << acc_sh) + (r4a.x << 6), 7u);
        int q1 = rq_even_s((c1 << acc_sh) + (r4a.y << 6), 7u);
        int q2 = rq_even_s((c2 << acc_sh) + (r4a.z << 6), 7u);
        int q3 = rq_even_s((c3v << acc_sh) + (r4a.w << 6), 7u);
        int q4 = rq_even_s((c4 << acc_sh) + (r4b.x << 6), 7u);
        int q5 = rq_even_s((c5 << acc_sh) + (r4b.y << 6), 7u);
        int q6 = rq_even_s((c6 << acc_sh) + (r4b.z << 6), 7u);
        int q7 = rq_even_s((c7 << acc_sh) + (r4b.w << 6), 7u);
        uint p0 = (uint)pack_clamp_s8(int4(q0, q1, q2, q3));
        uint p1 = (uint)pack_clamp_s8(int4(q4, q5, q6, q7));
        if (g < 2u)
        {
            out_lo[g * 2u + 0u] = p0;
            out_lo[g * 2u + 1u] = p1;
        }
        else
        {
            out_hi[(g - 2u) * 2u + 0u] = p0;
            out_hi[(g - 2u) * 2u + 1u] = p1;
        }
    }

    ScratchBuffer.Store4(center_off, uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]));
    ScratchBuffer.Store4(LITE_HALF_16 + center_off, uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]));
}
