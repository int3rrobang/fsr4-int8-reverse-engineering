// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite POST pass A — opt-in 0.5x neural-grid variant
// (generic SM6.6 DP4A target, standard 27,392-byte t18 layout).
//
// Runs the generic DP4A POST neural stages (DW 3x3 -> requant -> PW1 16->32
// ReLU -> PW2 32->16 + integer residual -> 4x CT2D) on the reduced grid
// (grid_w x grid_h cells = 480x270 for 1080p) and writes, per cell, 2x2
// steer texels (steer_w x steer_h = 960x540) to:
//   u4 rw_steer    (RGBA8_UNORM): (corr*0.5+0.5, sfx*0.5, sfy*0.5, bf)
//   u5 rw_rec_grid (RGBA8_UNORM): sigmoid(rec[0..3])
// POST_B_GRID bilinearly upsamples both grids to full output resolution.
//
// All weights/biases come from the standard int8 t18 POST tables at the same
// offsets as reimpl412_lite/lite_postpass.hlsl (DW 23040.., PW1 25472..,
// PW2 26112.., CT2D 26752.., biases 27264/27280). Reads the CT2D output plane
// from u11[LITE_OFF_S2] at the full class stride.

#include "../vega_dot4_fix.hlsli"
#ifndef LITE_K
#define LITE_K 1
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)

cbuffer MLSR_Optimized_Constants : register(b1)
{
    float2 inv_size;
    float2 scale;
    float2 inv_scale;
    float2 jitter;
    float2 mv_scale;
    float2 tex_size;
    float2 max_renderSize;
    float2 fMotionVectorJitterCancellation;

    uint width;
    uint height;
    uint reset;
    uint width_lr;

    uint height_lr;
    float preExposure;
    float previous_preExposure;
    uint rcas_enabled;

    float rcas_sharpness;
    uint grid_w;
    uint grid_h;
    uint steer_w;
    uint steer_h;
#ifdef __spirv__
    uint vk_depth_inverted;
#endif
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_steer : register(u4);
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_rec_grid : register(u5);
#else
RWTexture2D<float4> rw_steer : register(u4);
RWTexture2D<float4> rw_rec_grid : register(u5);
#endif

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    return (v + half_m1 + ((v >> s) & 1)) >> s;
}

int rq_relu_even_s(int v, uint s)
{
    v = max(v, 0);
    int half_m1 = int(1u << (s - 1u)) - 1;
    return (v + half_m1 + ((v >> s) & 1)) >> s;
}

[numthreads(128, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    FSR4_VEGA_ZERO_INIT(GID);

    const int w2 = (int)grid_w;
    const int h2 = (int)grid_h;
    const uint lane = GTID.x;
    const uint lx = lane & 15u;
    const uint ly = lane >> 4;
    const int ix0 = (int)(GID.x * 32u + lx * 2u);
    const int iy = (int)(GID.y * 8u + ly);
    if (!(ix0 < w2 && iy < h2))
        return;

    // CT2D shared biases: t18[27264..27279] = filter (4..7), t18[27280..27295] = recurrent (0..3)
    const uint4 ct_bf = InitializerBuffer.Load4(27264u);
    const uint4 ct_br = InitializerBuffer.Load4(27280u);
    const int ct_bias_r[4] = { (int)ct_br.x, (int)ct_br.y, (int)ct_br.z, (int)ct_br.w };
    const int ct_bias_f[4] = { (int)ct_bf.x, (int)ct_bf.y, (int)ct_bf.z, (int)ct_bf.w };

    // Two horizontally adjacent grid cells per thread (32x8 cells per group).
    [loop] for (uint ci = 0; ci < 2u; ci++)
    {
        const int ix = ix0 + (int)ci;
        if (ix >= w2)
            continue;

        // ---- DW 3x3 (16ch -> 16ch), weights t18[23040..25343], bias t18[25344..25407], rq >> 8 ----
        int acc[16];
        [unroll] for (uint b = 0; b < 4; b++)
        {
            uint4 bv = InitializerBuffer.Load4(25344u + b * 16u);
            acc[b * 4 + 0] = (int)bv.x;
            acc[b * 4 + 1] = (int)bv.y;
            acc[b * 4 + 2] = (int)bv.z;
            acc[b * 4 + 3] = (int)bv.w;
        }

        [unroll] for (uint ky = 0; ky < 3; ky++)
        {
            [unroll] for (uint kx = 0; kx < 3; kx++)
            {
                int lx2 = ix - 1 + (int)kx, ly2 = iy - 1 + (int)ky;
                if (lx2 < 0 || ly2 < 0 || lx2 >= w2 || ly2 >= h2)
                    continue;
                uint addr = LITE_OFF_S2 + (uint)((iy + (int)ky) * (int)LITE_STRIDE_16 + (ix + (int)kx) * 16);
                uint4 d = ScratchBuffer.Load4(addr);
                uint tap_base = 23040u + (ky * 3u + kx) * 256u;
                [unroll] for (uint ff = 0; ff < 16; ff++)
                {
                    uint4 w = InitializerBuffer.Load4(tap_base + ff * 16u);
                    int a = acc[ff];
                    a = FSR4_DOT4_I8_BOTH(d.x, w.x, a);
                    a = FSR4_DOT4_I8_BOTH(d.y, w.y, a);
                    a = FSR4_DOT4_I8_BOTH(d.z, w.z, a);
                    a = FSR4_DOT4_I8_BOTH(d.w, w.w, a);
                    acc[ff] = a;
                }
            }
        }

        uint conv_result[4];
        [unroll] for (uint f2 = 0; f2 < 4; f2++)
        {
            int4 q = int4(
                rq_even_s(acc[f2 * 4 + 0], 8u),
                rq_even_s(acc[f2 * 4 + 1], 8u),
                rq_even_s(acc[f2 * 4 + 2], 8u),
                rq_even_s(acc[f2 * 4 + 3], 8u)
            );
            conv_result[f2] = (uint)pack_clamp_s8(q);
        }

        // ---- PW1 (16ch -> 32ch) + ReLU, weights t18[25472..25983], bias t18[25984..26111], rq >> 8 ----
        uint relu_result[8];
        [unroll] for (uint og = 0; og < 8; og++)
        {
            uint4 bv = InitializerBuffer.Load4(25984u + og * 16u);
            int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
            [unroll] for (uint oc = 0; oc < 4; oc++)
            {
                uint4 w = InitializerBuffer.Load4(25472u + (og * 4u + oc) * 16u);
                int a = c[oc];
                a = FSR4_DOT4_I8_BOTH(conv_result[0], w.x, a);
                a = FSR4_DOT4_I8_BOTH(conv_result[1], w.y, a);
                a = FSR4_DOT4_I8_BOTH(conv_result[2], w.z, a);
                a = FSR4_DOT4_I8_BOTH(conv_result[3], w.w, a);
                c[oc] = a;
            }
            int4 q = int4(
                rq_relu_even_s(c[0], 8u),
                rq_relu_even_s(c[1], 8u),
                rq_relu_even_s(c[2], 8u),
                rq_relu_even_s(c[3], 8u)
            );
            relu_result[og] = (uint)pack_clamp_s8(q);
        }

        // ---- PW2 (32ch -> 16ch) + integer residual, weights t18[26112..26623], bias t18[26624..26687] ----
        uint4 rd = ScratchBuffer.Load4(LITE_OFF_S2 + (uint)((iy + 1) * (int)LITE_STRIDE_16 + (ix + 1) * 16));
        uint rd_arr[4] = { rd.x, rd.y, rd.z, rd.w };
        uint packedVss[4];
        [unroll] for (uint g = 0; g < 4; g++)
        {
            uint4 bv = InitializerBuffer.Load4(26624u + g * 16u);
            int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
            [unroll] for (uint oc = 0; oc < 4; oc++)
            {
                uint wb = 26112u + (g * 4u + oc) * 32u;
                uint4 wa = InitializerBuffer.Load4(wb + 0u);
                uint4 wb4 = InitializerBuffer.Load4(wb + 16u);
                int a = c[oc];
                a = FSR4_DOT4_I8_BOTH(relu_result[0], wa.x, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[1], wa.y, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[2], wa.z, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[3], wa.w, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[4], wb4.x, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[5], wb4.y, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[6], wb4.z, a);
                a = FSR4_DOT4_I8_BOTH(relu_result[7], wb4.w, a);
                c[oc] = a;
            }
            int4 r4 = unpack_s8s32(rd_arr[g]);
            int4 q = int4(
                rq_even_s((r4.x << 5) + c[0], 6u),
                rq_even_s((r4.y << 5) + c[1], 6u),
                rq_even_s((r4.z << 5) + c[2], 6u),
                rq_even_s((r4.w << 5) + c[3], 6u)
            );
            packedVss[g] = (uint)pack_clamp_s8(q);
        }

        // ---- CT2D 2x2 -> steer (u4) + rec grid (u5) per subpixel ----
        [unroll] for (uint pk = 0; pk < 4; pk++)
        {
            int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));
            uint2 tid2 = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

            uint pk_base = 26752u + pk * 128u;
            int cr[4], cf[4];
            [unroll] for (uint ch = 0; ch < 4; ch++)
            {
                uint4 wr = InitializerBuffer.Load4(pk_base + 64u + ch * 16u);
                int ar = ct_bias_r[ch];
                ar = FSR4_DOT4_I8_BOTH(packedVss[0], wr.x, ar);
                ar = FSR4_DOT4_I8_BOTH(packedVss[1], wr.y, ar);
                ar = FSR4_DOT4_I8_BOTH(packedVss[2], wr.z, ar);
                ar = FSR4_DOT4_I8_BOTH(packedVss[3], wr.w, ar);
                cr[ch] = ar;

                uint4 wf = InitializerBuffer.Load4(pk_base + ch * 16u);
                int af = ct_bias_f[ch];
                af = FSR4_DOT4_I8_BOTH(packedVss[0], wf.x, af);
                af = FSR4_DOT4_I8_BOTH(packedVss[1], wf.y, af);
                af = FSR4_DOT4_I8_BOTH(packedVss[2], wf.z, af);
                af = FSR4_DOT4_I8_BOTH(packedVss[3], wf.w, af);
                cf[ch] = af;
            }

            float4 rec = float4((float)cr[0], (float)cr[1], (float)cr[2], (float)cr[3]) * -9.765625e-04f;
            rec = 1.0f / (1.0f + exp(rec));

            float4 filt = float4((float)cf[0], (float)cf[1], (float)cf[2], (float)cf[3]) * 9.765625e-04f;
            float corr = (exp(filt.x) - exp(-filt.x)) / (exp(filt.x) + exp(-filt.x));
            float sfx = 2.0f / (1.0f + exp(-filt.y));
            float sfy = 2.0f / (1.0f + exp(-filt.z));
            float bf = 1.0f / (1.0f + exp(-filt.w));

            rw_steer[tid2] = float4(corr * 0.5f + 0.5f, sfx * 0.5f, sfy * 0.5f, bf);
            rw_rec_grid[tid2] = rec;
        }
    }
}
