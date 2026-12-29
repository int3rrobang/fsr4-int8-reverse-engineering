// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite postpass kernel (ConvNeXtBlock 16ch + 2x2 CT2D + Gaussian/MuLaw blend).
// Semantics reconstructed from the AMD 4.1.2 Lite provider (0x1ff8de0 LINEAR+AE).
// All weights and biases are read dynamically from InitializerBuffer (t18); zero embedded weights.
// Structural wins folded in (bit-exact, hardware-agnostic DP4A):
//   - Cooperative groupshared MuLaw tile (24x25 float4 = 9.6 KB) replaces thread-private
//     dynamically-indexed `float3 tile[4][4]`, eliminating VGPR scratch spilling and
//     redundant per-thread log() evaluations across every GPU architecture.
//   - Uniform `useTile = (nx <= 24 && ny <= 24)` guard falls back cleanly to direct loads
//     for NativeAA (1.0x) / sub-1.43x DRS ratios where the low-res footprint exceeds 24x24.
//   - Drops redundant clamp() in rq_*_s (pack_clamp_s8 already saturates).

#include "../vega_dot4_fix.hlsli"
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
#include "../reimpl411/ffx_fsr4_gpu_colorspace_common.h"

#define OPT_GW_BITS 4
#define OPT_GH_BITS 4
#define OPT_GW (1u << OPT_GW_BITS)
#define OPT_GH (1u << OPT_GH_BITS)
#define OPT_THREADS (OPT_GW * OPT_GH)
#define OPT_TILE 24
#define OPT_TILE_STRIDE 25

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
#ifdef __spirv__
    uint vk_grid_w;
    uint vk_grid_h;
    uint vk_steer_w;
    uint vk_steer_h;
    uint vk_depth_inverted;
#else
    float pad;
#endif
};

Texture2D<float3> r_input_color : register(t3);
#ifdef __spirv__
Texture2D<float3> r_reprojected_color : register(t9);
#else
Texture2D<half3> r_reprojected_color : register(t9);
#endif
Texture2D<float> r_auto_exposure_texture : register(t17);
ByteAddressBuffer InitializerBuffer : register(t18);

#ifdef __spirv__
[[vk::image_format("rgba16f")]] RWTexture2D<float3> rw_history_color : register(u1);
#else
RWTexture2D<float3> rw_history_color : register(u1);
#endif
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_recurrent_0 : register(u6);
#else
RWTexture2D<half4> rw_recurrent_0 : register(u6);
#endif
RWByteAddressBuffer ScratchBuffer : register(u11);

#if !LITE_UP
groupshared float4 g_tile[OPT_TILE * OPT_TILE_STRIDE];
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
    FSR4_VEGA_ZERO_INIT(GID);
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
    // Uniform across the workgroup: true for all >=1.43x upscaling presets,
    // false for NativeAA (1.0x) which falls back to direct input reads.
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
            rq_even_s(acc[f2 * 4 + 0], LITE_UP ? 7u : 8u),
            rq_even_s(acc[f2 * 4 + 1], LITE_UP ? 7u : 8u),
            rq_even_s(acc[f2 * 4 + 2], LITE_UP ? 7u : 8u),
            rq_even_s(acc[f2 * 4 + 3], LITE_UP ? 7u : 8u)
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
    uint4 rd = ScratchBuffer.Load4(LITE_OFF_S2 + (uint)((iy + 1) * int(LITE_STRIDE_16) + (ix + 1) * 16));
    uint rd_arr[4] = { rd.x, rd.y, rd.z, rd.w };
    uint packedVss[4];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        uint4 bv = InitializerBuffer.Load4(26624u + g * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 26112u + (g * 4u + oc) * 32u;
            uint4 wa = InitializerBuffer.Load4(wb +  0u);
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
        #if LITE_UP
        float4 a = float4((float)c[0], (float)c[1], (float)c[2], (float)c[3]) * 9.765625e-04f;
        float4 b4 = float4(unpack_s8s32(rd_arr[g])) * 6.25e-02f;
        int4 q = int4(round((b4 + a) * 8.0f));
        #else
        int4 q = int4(
            rq_even_s((r4.x << 5) + c[0], 6u),
            rq_even_s((r4.y << 5) + c[1], 6u),
            rq_even_s((r4.z << 5) + c[2], 6u),
            rq_even_s((r4.w << 5) + c[3], 6u)
        );
        #endif
        packedVss[g] = (uint)pack_clamp_s8(q);
    }

    bool convert = (rcas_enabled == 0);

    // CT2D shared biases: t18[27264..27279] = filter (4..7), t18[27280..27295] = recurrent (0..3)
    uint4 ct_bf = InitializerBuffer.Load4(27264u);
    uint4 ct_br = InitializerBuffer.Load4(27280u);
    int ct_bias_r[4] = { (int)ct_br.x, (int)ct_br.y, (int)ct_br.z, (int)ct_br.w };
    int ct_bias_f[4] = { (int)ct_bf.x, (int)ct_bf.y, (int)ct_bf.z, (int)ct_bf.w };

#if !LITE_UP
    int rel_x = lr_i0.x - i0_min.x;
    int rel_y = lr_i0.y - i0_min.y;
#endif

    // ---- CT2D 2x2 + epilogue per output px (scale = 1/1024 = 9.765625e-04f) ----
    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        int2 off = int2(pk & 1u, (pk >> 1) & 1u);
        uint2 tid = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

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
#ifdef __spirv__
        rw_recurrent_0[tid] = (float4)(half4)rec;
#else
        rw_recurrent_0[tid] = (half4)rec;
#endif

        float4 filt = float4((float)cf[0], (float)cf[1], (float)cf[2], (float)cf[3]) * 9.765625e-04f;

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
