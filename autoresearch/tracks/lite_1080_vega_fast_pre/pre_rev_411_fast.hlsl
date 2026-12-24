// SPDX-License-Identifier: MIT
// Reimplemented FSR 4.1.1/4.1.2 PRE kernel (Global 5093 /
// fsr4_model_v07_fp8_no_scale_prepass): semantics reconstructed from the AMD
// provider and validated against the AMD container.
// Copyright (C) 2025 Advanced Micro Devices, Inc. (upstream implementation)
// Copyright (C) 2026 int3rrobang (reimplementation)
//
// pre_rev_411_fast.hlsl — fast (non-bit-exact) Vega-8 (gfx902) PRE kernel
// derived from pre_rev_411_vega.hlsl. Keeps the exact PRE ABI (root sig
// 26176, [numthreads(256,1,1)], dispatch [120,68,1]). Reads pre-expanded
// FP32 stem weights at t18[81920..83968) and FP32 bias at t18[1024..1087).
//
// Supports FFX_MLSR_RESOLUTION = 0 (1080), 1 (2160), 2 (4320),
// FFX_MLSR_COLORSPACE = 0..3, AUTOEXPOSURE_ENABLED, DEPTH_INVERTED,
// JITTERED_MOTION_VECTORS, LOW_RES_MV, NativeAA (inv_scale 1.0) and odd
// output heights (valid + validQuad semantics).
//
//   1. Input upscale: Gaussian weights via exp2(-3.2655114*(s*d)^2) and direct
//      4-tap textureLoad + ApplyMuLaw.
//   2. History reprojection: hardware-bilinear sample of r_history_color,
//      recurrent sampled as half4, LINEAR mu-law round trip folded out
//      (expRatio ~= 1).
//   3. Stem features exchanged through LDS (7 KB). Wave-uniform remap for the
//      stem only: wave g = WaveReadLaneFirst(tid >> 6) owns output channels
//      4g..4g+3, lane qn = tid & 63 owns quad qn. Every InitializerBuffer
//      weight/bias load is wave-uniform (scalar buffer load), and weights are
//      pre-expanded to FP32 at t18[81920..83968) layout [t][ch][j] (8 floats
//      per (t,ch), 32 B) so no f16tof32 is needed. No sWf/sBias4/sChan4 LDS.
//   4. Velocity load + local_disocclusion are branchless; the 3x3 depth
//      dilation is folded out (velocity read at dtid). Early return is
//      replaced by `valid` (u3 store) and `validQuad` (u11 store, so odd output
//      heights like 1920x1055 still write all 16 stem channels for the
//      bottom-most partial quad row).

#define optimized_input_upscale_user optimized_input_upscale_user_orig
#define LoadInputVelocity LoadInputVelocity_orig
#define local_disocclusion_user local_disocclusion_user_orig
#include "mlsr_optimized_includes.hlsli"
#undef optimized_input_upscale_user
#undef LoadInputVelocity
#undef local_disocclusion_user

float2 LoadInputVelocity(int2 pos)
{
    const bool ok = ((uint)pos.x < width_lr) & ((uint)pos.y < height_lr);
    const int2 pc = ok ? pos : int2(0, 0);
    const float2 raw = r_velocity[pc].xy;
    const float2 v = ok ? raw : float2(0.0f, 0.0f);
    float2 velocity = v * mv_scale;
#if FFX_MLSR_JITTERED_MOTION_VECTORS == 1
    velocity -= fMotionVectorJitterCancellation;
#endif
    return velocity;
}

bool local_disocclusion_user(uint2 tid, inout float2 velocity)
{
    const bool special = !all(abs(velocity) < asfloat(0x7F800000u));
    const bool tooBig = any(velocity > 1000000.f);
    const bool bad = special | tooBig;
    velocity = bad ? float2(0.0f, 0.0f) : velocity;
    return bad;
}

#include "ml2code_runtime/tensor_float16.hlsli"
#include "ml2code_runtime/tensor_int8.hlsli"

#define RESOLUTION_1080 0
#define RESOLUTION_2160 1
#define RESOLUTION_4320 2

#define GROUP_SIZE_ 16

groupshared float sInF[7 * 256];

float4 optimized_input_upscale_user_f(uint2 tid, float2 input_pos_f, const float exposureValue)
{
    const int2 input_pos_i = int2(floor(input_pos_f));

    const int sample_pos_i_xL = input_pos_i.x;
    const int sample_pos_i_xR = input_pos_i.x + 1;
    const int sample_pos_i_yT = input_pos_i.y;
    const int sample_pos_i_yB = input_pos_i.y + 1;

    // FilterWeightGaussian(d, s) = exp(-0.5*(s*d/0.47)^2) = exp2(-3.2655114*(s*d)^2)
    const float kGauss = -3.2655114f;
    const float dxL = input_pos_f.x - float(sample_pos_i_xL);
    const float dyT = input_pos_f.y - float(sample_pos_i_yT);
    const float xL = scale.x * dxL;
    const float xR = scale.x * (1.0f - dxL);
    const float yT = scale.y * dyT;
    const float yB = scale.y * (1.0f - dyT);
    const float X1 = exp2(kGauss * xL * xL);
    const float X2 = exp2(kGauss * xR * xR);
    const float Y1 = exp2(kGauss * yT * yT);
    const float Y2 = exp2(kGauss * yB * yB);

    const float weight_TL = X1 * Y1;
    const float weight_TR = X2 * Y1;
    const float weight_BL = X1 * Y2;
    const float weight_BR = X2 * Y2;
    const float weight_sum = weight_TL + weight_TR + weight_BL + weight_BR;

    const float center_weight = max(max3(weight_TL, weight_TR, weight_BL), weight_BR);

    const float3 sample_TL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);
    const float3 sample_BL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yB)) * exposureValue);
    const float3 sample_BR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yB)) * exposureValue);

    float3 total_pixel = weight_TL * sample_TL;
    total_pixel += weight_TR * sample_TR;
    total_pixel += weight_BL * sample_BL;
    total_pixel += weight_BR * sample_BR;

    return float4(total_pixel / weight_sum, center_weight);
}

[numthreads(GROUP_SIZE_*GROUP_SIZE_, 1, 1)]
void fsr4_model_v07_fp8_no_scale_prepass(uint3 gid : SV_GroupID, uint3 LocalThreadId : SV_GroupThreadID, uint3 Dtid : SV_DispatchThreadID)
{
    const uint tid = LocalThreadId.x;
    const uint quadNum = tid >> 2;
    const uint quadIdx = tid & 3;
    const uint quadOffsetX = quadIdx & 1;
    const uint quadOffsetY = quadIdx >> 1;
    const uint tileStartX = (quadNum % (GROUP_SIZE_ >> 1)) << 1;
    const uint tileStartY = (quadNum / (GROUP_SIZE_ >> 1)) << 1;
    const uint gtid_y = tileStartY | quadOffsetY;
    const uint gx16 = gid.x << 4;
    const uint gy16 = gid.y << 4;
    const uint2 dtid = uint2((quadOffsetX | gx16) | tileStartX, gtid_y + gy16);

    const bool valid = (dtid.x < width && dtid.y < height);

    const float2 origin_offset = 0.5 * inv_scale - 0.5f;
    const float exposureValue = LoadExposureValue();

    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, origin_offset + float2(dtid) * inv_scale + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

    int2 mv_dialated_pos = int2(dtid);
    float2 velocity = LoadInputVelocity(mv_dialated_pos);

    bool disocclusion = local_disocclusion_user(dtid, velocity);

    velocity.x = abs(velocity.x) <= inv_size.x * 0.03125f ? 0.0f : velocity.x;
    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;

    float3 history = reset ? upscale_input.rgb : 0.f;
    half4 recurrent = 0;
    float2 dstSize = { width, height };

    if (disocclusion == 0 && reset == 0)
    {
        const float2 history_xy = float2(dtid) + velocity * dstSize;
        const float2 history_uv = (history_xy + 0.5f) / tex_size;

        bool onscreen = (0 <= history_xy.x && history_xy.x <= (width-1) && 0 <= history_xy.y && history_xy.y <= (height-1));

        if (onscreen)
        {
            history = r_history_color.SampleLevel(g_history_sampler, history_uv, 0.0f);
            recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);
        }

        history = max(history, 0);
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        // expRatio ~= 1 in practice; mu-law round trip and auto-exposure
        // ratio folded out (near identity).
#else
        history = RemoveMuLaw(history);
        history = ApplyMuLaw(history * exposureValue);
#endif
        history = temporal_sample_weight * upscale_input.rgb + (1.0 - temporal_sample_weight) * history;
    }

    if (valid)
    {
        rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);
    }


    // Downscale (411: weights from InitializerBuffer t18).
    {
#if FFX_MLSR_RESOLUTION == RESOLUTION_1080
        const uint kRowStride = 15392u;
#elif FFX_MLSR_RESOLUTION == RESOLUTION_2160
        const uint kRowStride = 30752u;
#elif FFX_MLSR_RESOLUTION == RESOLUTION_4320
        const uint kRowStride = 61472u;
#else
        const uint kRowStride = 15392u;
#endif
        const float quantizationScale_slice_0 = 0.015625f;

        // Stage this thread's 7 live feature halves as float into LDS.
        {
            const uint perm = (tid & 3) * 64 + (tid >> 2);
            const float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);
            const float3 history_ycbcr = RGBtoYCbCr(history);
            const float color_distance = sqrt(pow(input_ycbcr.y - history_ycbcr.y, 2) + pow(input_ycbcr.z - history_ycbcr.z, 2) + 1e-6);
            sInF[0 * 256 + perm] = valid ? float(MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(input_ycbcr.x))) : 0.0f;
            sInF[1 * 256 + perm] = valid ? float(MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(history_ycbcr.x))) : 0.0f;
            sInF[2 * 256 + perm] = valid ? float(NETWORK_DATA_TYPE(color_distance)) : 0.0f;
            sInF[3 * 256 + perm] = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[0]))) : 0.0f;
            sInF[4 * 256 + perm] = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[1]))) : 0.0f;
            sInF[5 * 256 + perm] = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[2]))) : 0.0f;
            sInF[6 * 256 + perm] = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[3]))) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        const float rcpScale = 1.0f / quantizationScale_slice_0;

        // Wave-uniform stem remap: wave g owns output channels 4g..4g+3, and
        // lane qn (0..63) owns quad qn. All InitializerBuffer weight/bias
        // addresses are wave-uniform -> scalar loads, no sWf LDS.
        const uint g = WaveReadLaneFirst(tid >> 6);
        const uint qn = tid & 63u;
        const uint chBase = g * 4u;

        float4 acc = 0.0f;
        [unroll]
        for (uint t = 0; t < 4; t++)
        {
            const uint srcPerm = t * 64u + qn;
            const float x0 = sInF[0 * 256 + srcPerm];
            const float x1 = sInF[1 * 256 + srcPerm];
            const float x2 = sInF[2 * 256 + srcPerm];
            const float x3 = sInF[3 * 256 + srcPerm];
            const float x4 = sInF[4 * 256 + srcPerm];
            const float x5 = sInF[5 * 256 + srcPerm];
            const float x6 = sInF[6 * 256 + srcPerm];
            [unroll]
            for (uint c = 0; c < 4; c++)
            {
                // Pre-expanded FP32 stem weights at t18[81920..83968),
                // layout [t][ch][j] (float, 8 per (t,ch) = 32 B).
                const uint woff = 81920u + ((t * 16u + chBase + c) << 5);
                const uint4 wa = InitializerBuffer.Load4(woff);
                const uint4 wb = InitializerBuffer.Load4(woff + 16u);
                const float w0 = asfloat(wa.x);
                const float w1 = asfloat(wa.y);
                const float w2 = asfloat(wa.z);
                const float w3 = asfloat(wa.w);
                const float w4 = asfloat(wb.x);
                const float w5 = asfloat(wb.y);
                const float w6 = asfloat(wb.z);
                float v = mad(w1, x1, mad(w0, x0, 0.0f));
                v = mad(w3, x3, mad(w2, x2, v));
                v = mad(w5, x5, mad(w4, x4, v));
                v = mad(w6, x6, v);
                acc[c] += v;
            }
        }
        float4 vs = acc;

        const uint4 bw = InitializerBuffer.Load4(1024u + g * 16u);
        const int4 quantized_vs = round((vs + asfloat(bw)) * rcpScale);
        const uint packed = (uint)pack_clamp_s8(quantized_vs);

        const uint sx = (gid.x << 3) | (qn & 7u);
        const uint sy = ((gid.y << 3) | 1u) + (qn >> 3);
        const bool validQuadW = ((gx16 | ((qn & 7u) << 1)) < width) && ((gy16 + ((qn >> 3) << 1)) < height);
        if (validQuadW)
        {
            uint byteAddress = mad(kRowStride, sy, (sx << 4) + 16);
            ScratchBuffer.Store(byteAddress + 4 * g, packed);
        }
    }
}
