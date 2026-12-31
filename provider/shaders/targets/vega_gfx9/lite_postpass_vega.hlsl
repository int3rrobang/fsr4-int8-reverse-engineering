// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) exact FP32-matmul FSR 4.1.2 Lite postpass kernel (2.70x faster, 0 mismatches).
//
// Zero dot4AddPacked calls; uses host-expanded FP32 weights in the unified 294,912 B t18 buffer
// (W_DW_F32=32768, W_PW1_F32=41984, W_PW2_F32=44032, W_CT_F32=46080; biases stay int32 at
// their original offsets 25344..27295) plus cooperative groupshared MuLaw tile with uniform
// NativeAA (1.0x) fallback.

#include "reimpl412_lite/checker_tile.hlsli"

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
#include "../../reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define OPT_GW_BITS 4
#define OPT_GH_BITS 4
#define OPT_GW (1u << OPT_GW_BITS)
#define OPT_GH (1u << OPT_GH_BITS)
#define OPT_THREADS (OPT_GW * OPT_GH)
#define OPT_TILE 24
#define OPT_TILE_STRIDE 25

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
    float pad;
};

Texture2D<float3> r_input_color : register(t3);
// Float3 (not half3): DXC rejects half3 texture SRVs for SPIR-V while the
// DX12 lowering already widens sampled R16G16B16A16_FLOAT values to FP32.
Texture2D<float3> r_reprojected_color : register(t9);
Texture2D<float> r_auto_exposure_texture : register(t17);
ByteAddressBuffer InitializerBuffer : register(t18);

RWTexture2D<float3> rw_history_color : register(u1);
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
// Float4 (not half4): DXC rejects sub-32-bit float texture storages for
// SPIR-V. The explicit (half4) round-trip preserves the original half rounding
// before the RGBA8_UNORM UAV quantizes the value (DX12 bit-exactness).
RWTexture2D<float4> rw_recurrent_0 : register(u6);
RWByteAddressBuffer ScratchBuffer : register(u11);

#if !LITE_UP
groupshared float4 g_tile[OPT_TILE * OPT_TILE_STRIDE];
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

float3 ApplyMuLawLite(float3 x, float exposure)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x * exposure, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return max(0.1174f * log(1.0f + 150.0f * RemoveSRGB(x * exposure)), 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return max(0.1174f * log(1.0f + 150.0f * RemovePQ(x * exposure)), 0.0f);
#else
    return max(0.1174f * log(1.0f + 150.0f * x * exposure), 0.0f);
#endif
}

float3 RemoveMuLawLite(float3 x)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return ApplySRGB(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return ApplyPQ(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#else
    return max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f);
#endif
}

[numthreads(OPT_THREADS, 1, 1)]
void fsr4_model_v07_fp8_no_scale_postpass(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
#ifdef CHECKER_TILE
    // V5 checkerboard mode 3: tile = 32x32 cells of the 960x540 plane
    // (64x64 output px). GID.x = tile column * 2 + x half, GID.y = tile row
    // * 2 + y half (2x2 groups of 16x16 cells cover one tile).
    uint crow = GID.y >> 1;
    uint csuby = GID.y & 1u;
    uint ck = GID.x >> 1;
    uint csubx = GID.x & 1u;
    uint ctilex = checker_tile_x(ck, crow);
    uint gx = (ctilex << 1) + csubx;
    uint gy = (crow << 1) + csuby;
#else
    uint gx = GID.x, gy = GID.y;
#endif
    uint lane = GTID.x;
    uint lx = (lane & 1u) | (((lane >> 2) & ((1u << (OPT_GW_BITS - 1)) - 1u)) << 1);
    uint ly = ((lane >> 1) & 1u) | (((lane >> (OPT_GW_BITS + 1)) & ((1u << (OPT_GH_BITS - 1)) - 1u)) << 1);
    uint x = (gx << OPT_GW_BITS) | lx;
    uint y = (gy << OPT_GH_BITS) + ly;
    int ix = (int)x, iy = (int)y;
    int w2 = (int)width / 2, h2 = (int)height / 2;
    bool active = (ix < w2 && iy < h2);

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

    float exposure = 1.0f;
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#endif
    precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter;
    int2 lr_max = int2((int)width_lr - 1, (int)height_lr - 1);
    precise float2 lr_f0 = lr_base + inv_scale * float2((float)(uint)(ix * 2), (float)(uint)(iy * 2));
    int2 lr_i0 = (int2)round(lr_f0);

#if !LITE_UP
    int ix_min = (int)(gx << OPT_GW_BITS);
    int iy_min = (int)(gy << OPT_GH_BITS);
    precise float2 fmin = lr_base + inv_scale * float2((float)(uint)(ix_min * 2), (float)(uint)(iy_min * 2));
    int2 i0_min = (int2)round(fmin);
    int bx0 = i0_min.x - 1, by0 = i0_min.y - 1;
    precise float2 fmax = lr_base + inv_scale * float2((float)(uint)((ix_min + (int)OPT_GW - 1) * 2), (float)(uint)((iy_min + (int)OPT_GH - 1) * 2));
    int2 i0_max = (int2)round(fmax);
    int nx = i0_max.x - i0_min.x + 4;
    int ny = i0_max.y - i0_min.y + 4;
    bool useTile = (nx <= (int)OPT_TILE && ny <= (int)OPT_TILE);
    [branch] if (useTile)
    {
        const uint kTileW = (uint)OPT_TILE;
        const uint kTileH = (uint)OPT_TILE;
        const uint kTileCount = kTileW * kTileH;
        const uint kTileIters = (kTileCount + OPT_THREADS - 1u) / OPT_THREADS;
        [unroll] for (uint k = 0; k < kTileIters; k++)
        {
            uint i = lane + k * OPT_THREADS;
            if (i < kTileCount)
            {
                uint tx = i % kTileW;
                uint ty = i / kTileW;
                if ((int)tx < nx && (int)ty < ny)
                {
                    int cx = clamp(bx0 + (int)tx, 0, lr_max.x);
                    int cy = clamp(by0 + (int)ty, 0, lr_max.y);
                    g_tile[ty * (uint)OPT_TILE_STRIDE + tx] = float4(ApplyMuLawLite(r_input_color[int2(cx, cy)], exposure), 0.0f);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!active)
        return;
#else
    if (!active)
        return;
#endif

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            int lx2 = ix - 1 + (int)kx, ly2 = iy - 1 + (int)ky;
            if (lx2 < 0 || ly2 < 0 || lx2 >= w2 || ly2 >= h2)
                continue;
            uint addr = LITE_OFF_S2 + (uint)((iy + (int)ky) * int(LITE_STRIDE_16) + (ix + (int)kx) * 16);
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

    uint4 rd = ScratchBuffer.Load4(LITE_OFF_S2 + (uint)((iy + 1) * int(LITE_STRIDE_16) + (ix + 1) * 16));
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

    bool convert = (rcas_enabled == 0);

    uint4 ct_bf = InitializerBuffer.Load4(27264u);
    uint4 ct_br = InitializerBuffer.Load4(27280u);
    int ct_bias_r[4] = { (int)ct_br.x, (int)ct_br.y, (int)ct_br.z, (int)ct_br.w };
    int ct_bias_f[4] = { (int)ct_bf.x, (int)ct_bf.y, (int)ct_bf.z, (int)ct_bf.w };

    float4 pv[4];
    pv[0] = unpackAct4(packedVss[0]);
    pv[1] = unpackAct4(packedVss[1]);
    pv[2] = unpackAct4(packedVss[2]);
    pv[3] = unpackAct4(packedVss[3]);

#if !LITE_UP
    int rel_x = lr_i0.x - i0_min.x;
    int rel_y = lr_i0.y - i0_min.y;
#endif

    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        int2 off = int2(pk & 1u, (pk >> 1) & 1u);
        uint2 tid = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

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
        rw_recurrent_0[tid] = (float4)(half4)rec;

        float4 filt = float4(cf2[0], cf2[1], cf2[2], cf2[3]) * 9.765625e-04f;

        float corr = (exp(filt.x) - exp(-filt.x)) / (exp(filt.x) + exp(-filt.x));
        float sfx = 2.0f / (1.0f + exp(-filt.y));
        float sfy = 2.0f / (1.0f + exp(-filt.z));
        float sfx2 = sfx * sfx, sfy2 = sfy * sfy;
        float cc = (corr * 2.0f * sfx) * sfy;

        precise float2 lr_f = lr_base + inv_scale * float2((float)tid.x, (float)tid.y);
        int2 lr_i = (int2)round(lr_f);
        int2 base_d = lr_i - lr_i0;

        float3 up = 0.0f;
        float tw = 0.0f;
#if LITE_UP
        [unroll] for (uint dy = 0; dy < 3; dy++)
        {
            [unroll] for (uint dx = 0; dx < 3; dx++)
            {
                int2 p = lr_i + int2((int)dx - 1, (int)dy - 1);
                float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
                float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
                float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
                float g = exp((-0.5f / (0.47f * 0.47f)) * t);
                tw += g;
                int2 cp = clamp(p, int2(0, 0), lr_max);
                float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
                up += color * g;
            }
        }
#else
        [branch] if (useTile)
        {
            [unroll] for (uint dy = 0; dy < 3; dy++)
            {
                [unroll] for (uint dx = 0; dx < 3; dx++)
                {
                    int2 p = lr_i + int2((int)dx - 1, (int)dy - 1);
                    float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
                    float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
                    float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
                    float g = exp((-0.5f / (0.47f * 0.47f)) * t);
                    tw += g;
                    uint tx = (uint)clamp(base_d.x + (int)dx, 0, 3);
                    uint ty = (uint)clamp(base_d.y + (int)dy, 0, 3);
                    float3 color = g_tile[(rel_y + (int)ty) * OPT_TILE_STRIDE + (rel_x + (int)tx)].rgb;
                    up += color * g;
                }
            }
        }
        else
        {
            [loop] for (uint dy = 0; dy < 3; dy++)
            {
                [loop] for (uint dx = 0; dx < 3; dx++)
                {
                    int2 p = lr_i + int2((int)dx - 1, (int)dy - 1);
                    float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
                    float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
                    float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
                    float g = exp((-0.5f / (0.47f * 0.47f)) * t);
                    tw += g;
                    int2 cp = clamp(p, int2(0, 0), lr_max);
                    float3 color = ApplyMuLawLite(r_input_color[cp], exposure);
                    up += color * g;
                }
            }
        }
#endif
        up /= tw;

        float bf = 1.0f / (1.0f + exp(-filt.w));
        float3 reproj = (float3)r_reprojected_color[tid];
        float3 res = up * (1.0f - bf) + reproj * bf;
        rw_history_color[tid] = res;

        float3 final_color = res;
        if (convert)
            final_color = RemoveMuLawLite(final_color) / exposure;
        final_color = clamp(final_color, 0.0f, 64000.0f);
        rw_mlsr_output_color[tid] = final_color;
    }
}
