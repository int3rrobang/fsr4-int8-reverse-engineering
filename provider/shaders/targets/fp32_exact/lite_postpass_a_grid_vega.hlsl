// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) exact FP32-matmul FSR 4.1.2 Lite POST pass A — opt-in
// 0.5x neural-grid variant (FSR411_NEURAL_GRID).
//
// Runs the FP32-matmul POST neural stages (DW 3x3 -> requant -> PW1 16->32
// ReLU -> PW2 32->16 + integer residual -> 4x CT2D) on the reduced grid
// (grid_w x grid_h cells = 480x270 for 1080p) with the host-expanded FP32
// weights in the unified 294,912 B t18 layout (W_DW_F32=32768, W_PW1_F32=41984,
// W_PW2_F32=44032, W_CT_F32=46080; int32 biases at 25344/25984/26624/27264)
// and writes, per cell, 2x2 steer texels to:
//   u4 rw_steer    (RGBA8_UNORM): (corr*0.5+0.5, sfx*0.5, sfy*0.5, bf)
//   u5 rw_rec_grid (RGBA8_UNORM): sigmoid(rec[0..3])
// POST_B_GRID bilinearly upsamples both grids to full output resolution.
//
// Same math as lite_postpass_vega.hlsl (zero dot4AddPacked calls). The DW
// 3x3 input comes from u11[LITE_OFF_S2] at the full class stride; the PW2
// residual from the same plane at the 1-cell border (same layout as the full
// POST pass).

#include "reimpl412_lite/checker_tile.hlsli"

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)

// FP32 expanded POST weight offsets inside the unified 294,912 B t18 buffer
#define W_DW_F32  32768u
#define W_PW1_F32 41984u
#define W_PW2_F32 44032u
#define W_CT_F32  46080u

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

float4 ldF4(uint off)
{
    return asfloat(InitializerBuffer.Load4(off));
}

float4 unpackAct4(uint u)
{
    return (float4)unpack_s8s32(u);
}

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

        // ---- DW 3x3 (16ch -> 16ch), bias t18[25344..25407], rq >> 8 (UP: >> 7) ----
        float acc[16];
        [unroll] for (uint b = 0; b < 4; b++)
        {
            uint4 bv = InitializerBuffer.Load4(25344u + b * 16u);
            acc[b * 4 + 0] = (float)(int)bv.x;
            acc[b * 4 + 1] = (float)(int)bv.y;
            acc[b * 4 + 2] = (float)(int)bv.z;
            acc[b * 4 + 3] = (float)(int)bv.w;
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
                float4 a0 = unpackAct4(d.x);
                float4 a1 = unpackAct4(d.y);
                float4 a2 = unpackAct4(d.z);
                float4 a3 = unpackAct4(d.w);
                uint tap = W_DW_F32 + (ky * 3u + kx) * 1024u;
                [unroll] for (uint ff = 0; ff < 16; ff++)
                {
                    uint wb = tap + ff * 64u;
                    float4 w0 = ldF4(wb + 0u);
                    float4 w1 = ldF4(wb + 16u);
                    float4 w2 = ldF4(wb + 32u);
                    float4 w3 = ldF4(wb + 48u);
                    float a = acc[ff];
                    a = a0.x * w0.x + a;
                    a = a0.y * w0.y + a;
                    a = a0.z * w0.z + a;
                    a = a0.w * w0.w + a;
                    a = a1.x * w1.x + a;
                    a = a1.y * w1.y + a;
                    a = a1.z * w1.z + a;
                    a = a1.w * w1.w + a;
                    a = a2.x * w2.x + a;
                    a = a2.y * w2.y + a;
                    a = a2.z * w2.z + a;
                    a = a2.w * w2.w + a;
                    a = a3.x * w3.x + a;
                    a = a3.y * w3.y + a;
                    a = a3.z * w3.z + a;
                    a = a3.w * w3.w + a;
                    acc[ff] = a;
                }
            }
        }

        uint conv_result[4];
        [unroll] for (uint f2 = 0; f2 < 4; f2++)
        {
            int4 q = int4(
                rq_even_s((int)acc[f2 * 4 + 0], LITE_UP ? 7u : 8u),
                rq_even_s((int)acc[f2 * 4 + 1], LITE_UP ? 7u : 8u),
                rq_even_s((int)acc[f2 * 4 + 2], LITE_UP ? 7u : 8u),
                rq_even_s((int)acc[f2 * 4 + 3], LITE_UP ? 7u : 8u)
            );
            conv_result[f2] = (uint)pack_clamp_s8(q);
        }

        // ---- PW1 (16ch -> 32ch) + ReLU, bias t18[25984..26111], rq >> 8 ----
        float4 cf[4];
        cf[0] = unpackAct4(conv_result[0]);
        cf[1] = unpackAct4(conv_result[1]);
        cf[2] = unpackAct4(conv_result[2]);
        cf[3] = unpackAct4(conv_result[3]);

        uint relu_result[8];
        [unroll] for (uint og = 0; og < 8; og++)
        {
            uint4 bv = InitializerBuffer.Load4(25984u + og * 16u);
            float c[4] = { (float)(int)bv.x, (float)(int)bv.y, (float)(int)bv.z, (float)(int)bv.w };
            [unroll] for (uint oc = 0; oc < 4; oc++)
            {
                uint wb = W_PW1_F32 + (og * 4u + oc) * 64u;
                float4 w0 = ldF4(wb + 0u);
                float4 w1 = ldF4(wb + 16u);
                float4 w2 = ldF4(wb + 32u);
                float4 w3 = ldF4(wb + 48u);
                float a = c[oc];
                a = cf[0].x * w0.x + a;
                a = cf[0].y * w0.y + a;
                a = cf[0].z * w0.z + a;
                a = cf[0].w * w0.w + a;
                a = cf[1].x * w1.x + a;
                a = cf[1].y * w1.y + a;
                a = cf[1].z * w1.z + a;
                a = cf[1].w * w1.w + a;
                a = cf[2].x * w2.x + a;
                a = cf[2].y * w2.y + a;
                a = cf[2].z * w2.z + a;
                a = cf[2].w * w2.w + a;
                a = cf[3].x * w3.x + a;
                a = cf[3].y * w3.y + a;
                a = cf[3].z * w3.z + a;
                a = cf[3].w * w3.w + a;
                c[oc] = a;
            }
            int4 q = int4(
                rq_relu_even_s((int)c[0], 8u),
                rq_relu_even_s((int)c[1], 8u),
                rq_relu_even_s((int)c[2], 8u),
                rq_relu_even_s((int)c[3], 8u)
            );
            relu_result[og] = (uint)pack_clamp_s8(q);
        }

        // ---- PW2 (32ch -> 16ch) + integer residual, bias t18[26624..26687] ----
        float4 rf[8];
        [unroll] for (uint k = 0; k < 8; k++)
            rf[k] = unpackAct4(relu_result[k]);

        uint4 rd = ScratchBuffer.Load4(LITE_OFF_S2 + (uint)((iy + 1) * (int)LITE_STRIDE_16 + (ix + 1) * 16));
        uint rd_arr[4] = { rd.x, rd.y, rd.z, rd.w };
        uint packedVss[4];
        [unroll] for (uint g = 0; g < 4; g++)
        {
            uint4 bv = InitializerBuffer.Load4(26624u + g * 16u);
            float c[4] = { (float)(int)bv.x, (float)(int)bv.y, (float)(int)bv.z, (float)(int)bv.w };
            [unroll] for (uint oc = 0; oc < 4; oc++)
            {
                uint wb = W_PW2_F32 + (g * 4u + oc) * 128u;
                float a = c[oc];
                [unroll] for (uint k = 0; k < 8; k++)
                {
                    float4 w = ldF4(wb + k * 16u);
                    a = rf[k].x * w.x + a;
                    a = rf[k].y * w.y + a;
                    a = rf[k].z * w.z + a;
                    a = rf[k].w * w.w + a;
                }
                c[oc] = a;
            }
            int4 r4 = unpack_s8s32(rd_arr[g]);
            #if LITE_UP
            float4 a = float4(c[0], c[1], c[2], c[3]) * 9.765625e-04f;
            float4 b4 = float4(unpack_s8s32(rd_arr[g])) * 6.25e-02f;
            int4 q = int4(round((b4 + a) * 8.0f));
            #else
            int4 q = int4(
                rq_even_s((r4.x << 5) + (int)c[0], 6u),
                rq_even_s((r4.y << 5) + (int)c[1], 6u),
                rq_even_s((r4.z << 5) + (int)c[2], 6u),
                rq_even_s((r4.w << 5) + (int)c[3], 6u)
            );
            #endif
            packedVss[g] = (uint)pack_clamp_s8(q);
        }

        float4 pv[4];
        pv[0] = unpackAct4(packedVss[0]);
        pv[1] = unpackAct4(packedVss[1]);
        pv[2] = unpackAct4(packedVss[2]);
        pv[3] = unpackAct4(packedVss[3]);

        // ---- CT2D 2x2 -> steer (u4) + rec grid (u5) per subpixel ----
        [unroll] for (uint pk = 0; pk < 4; pk++)
        {
            int2 off = int2((int)(pk & 1u), (int)((pk >> 1) & 1u));
            uint2 tid2 = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

            uint pk_w = W_CT_F32 + pk * 512u;
            float cr[4], cf2[4];
            [unroll] for (uint ch = 0; ch < 4; ch++)
            {
                uint wrb = pk_w + 256u + ch * 64u;
                float ar = (float)ct_bias_r[ch];
                [unroll] for (uint k = 0; k < 4; k++)
                {
                    float4 w = ldF4(wrb + k * 16u);
                    ar = pv[k].x * w.x + ar;
                    ar = pv[k].y * w.y + ar;
                    ar = pv[k].z * w.z + ar;
                    ar = pv[k].w * w.w + ar;
                }
                cr[ch] = ar;

                uint wfb = pk_w + ch * 64u;
                float af = (float)ct_bias_f[ch];
                [unroll] for (uint k = 0; k < 4; k++)
                {
                    float4 w = ldF4(wfb + k * 16u);
                    af = pv[k].x * w.x + af;
                    af = pv[k].y * w.y + af;
                    af = pv[k].z * w.z + af;
                    af = pv[k].w * w.w + af;
                }
                cf2[ch] = af;
            }

            float4 rec = float4(cr[0], cr[1], cr[2], cr[3]) * -9.765625e-04f;
            rec = 1.0f / (1.0f + exp(rec));

            float4 filt = float4(cf2[0], cf2[1], cf2[2], cf2[3]) * 9.765625e-04f;
            float corr = (exp(filt.x) - exp(-filt.x)) / (exp(filt.x) + exp(-filt.x));
            float sfx = 2.0f / (1.0f + exp(-filt.y));
            float sfy = 2.0f / (1.0f + exp(-filt.z));
            float bf = 1.0f / (1.0f + exp(-filt.w));

            rw_steer[tid2] = float4(corr * 0.5f + 0.5f, sfx * 0.5f, sfy * 0.5f, bf);
            rw_rec_grid[tid2] = rec;
        }
    }
}
