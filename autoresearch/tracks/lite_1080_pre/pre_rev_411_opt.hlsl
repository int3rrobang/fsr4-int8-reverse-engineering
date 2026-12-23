// SPDX-LICENSE-IDENTIFIER: MIT
// Reimplemented FSR 4.1.1 kernel: semantics reconstructed from the AMD 4.1.1
// provider (Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll,
// SHA-256 d0dcccc74a43c44ba435b7a369b456e0970d8a4464e4bd683119b374f2c9fb46,
// MIT-licensed per FidelityFX-SDK docs/license.md) and validated byte-exact
// against the AMD container. See README.md and docs/evidence411/.
// Copyright (C) 2025 Advanced Micro Devices, Inc. (upstream implementation)
// Copyright (C) 2026 int3rrobang (reimplementation)
//
// pre_rev_411_opt.hlsl — bit-exact Vega-8 (gfx902) optimization of
// pre_rev_411.hlsl (2.13x faster on the captured 1080p PRE fixture, 0
// mismatches on both the u11 active plane and the u3 reprojected history).
//
//   1. dilate_mv: the 3x3 low-res depth neighborhood is staged once per group
//      in an LDS tile (16x16 fast path / 18x18 fallback for inv_scale <= 1.0),
//      replacing 9 textureLoads + 9 InValidRegion tests per thread with one
//      branchless cooperative load per texel. The 9 tap positions are factored
//      into 3 x and 3 y rounds with the baseline's exact association.
//   2. Stem weights (t18[0..1023]) are staged once per group in LDS as float
//      in [tap][j][channel] order (1 rawBufferLoad per thread instead of 16;
//      no Unpack2h f16->f32->f16 round trip) and read conflict-free with an
//      opaque per-lane channel base (LDS load) so DXC does not emit `or`
//      address ops. Bias (t18[1024..1087]) is staged in LDS too.
//   3. Stem feature vectors are exchanged through LDS (7 KB) instead of 32
//      QuadReadAcross ops + a 16 KB partial-sum transpose. Each quad lane
//      finalizes 4 channels for all 4 taps with the same nested-mad expansion
//      the driver gives dot2add (the 8th half multiplies the constant 0 and is
//      dropped). Taps are processed in pairs so only 8 accumulators are live
//      at a time (DXC keeps runtime pair/tap loops); the final
//      (S0+S1)+(S2+S3) association is pinned with a runtime-opaque 1.0f FMad
//      so DXC fast-math cannot linearize it.
//   4. Velocity load + local_disocclusion are branchless (unsigned range test
//      + clamp/select; NaN/Inf test as !(abs(v) < +inf)).
//   5. Early return replaced by a `valid` predicate so all group threads reach
//      the group barriers (validity is quad-uniform).

#define dilate_mv dilate_mv_orig
#define optimized_input_upscale_user optimized_input_upscale_user_orig
#define LoadInputVelocity LoadInputVelocity_orig
#define local_disocclusion_user local_disocclusion_user_orig
#include "mlsr_optimized_includes.hlsli"
#undef dilate_mv
#undef optimized_input_upscale_user
#undef LoadInputVelocity
#undef local_disocclusion_user

// Branchless velocity load + NaN/Inf/>1e6 disocclusion (same semantics as the
// include helpers, no short-circuit branches).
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
    // abs(v) < +inf is false for NaN and +-Inf, true for every finite value.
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

// Samples a texture with Catmull-Rom filtering, using 9 texture fetches instead of 16.
bool SampleTextureCatmullRom(in float2 reprojectedPos, in float2 texSize, out float3 history_color)
{
    float2 samplePos = reprojectedPos * texSize;
    float2 texPos1 = floor(samplePos - 0.5f) + 0.5f;

    float2 f = samplePos - texPos1;

    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / (w1 + w2);

    float2 texPos0 = texPos1 - 1;
    float2 texPos3 = texPos1 + 2;
    float2 texPos12 = texPos1 + offset12;

    texPos0 /= texSize;
    texPos3 /= texSize;
    texPos12 /= texSize;

    float3 result = 0.0f;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x, texPos0.y), 0.0f) * w0.x * w0.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos0.y), 0.0f) * w12.x * w0.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x, texPos0.y), 0.0f) * w3.x * w0.y;

    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x, texPos12.y), 0.0f) * w0.x * w12.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos12.y), 0.0f) * w12.x * w12.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x, texPos12.y), 0.0f) * w3.x * w12.y;

    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x, texPos3.y), 0.0f) * w0.x * w3.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos3.y), 0.0f) * w12.x * w3.y;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x, texPos3.y), 0.0f) * w3.x * w3.y;

    history_color = result;
    return true;
}

// ---- LDS staging (10.4 KB / group) -----------------------------------------
// sWf    : t18[0..1023] weights as float, layout [tap 0..3][j 0..7][channel 0..15]
// sInF   : per-thread feature vector as float, layout [j 0..6][perm(tid)]
// sBias4 : t18[1024..1087] bias (4 uint4s)
// sDepth : 18x18 low-res depth tile (dtid range [gx16-1, gx16+16] x [gy16-1,
//          gy16+16] maps to at most 18 distinct LR texels per axis for
//          inv_scale <= 1.0)
// sOne   : runtime-opaque 1.0f; FMad(x, one, y) is bit-identical to x + y and
//          keeps DXC fast-math from reassociating float add trees.
groupshared float sWf[4 * 8 * 16];
groupshared float sInF[7 * 256];
groupshared uint4 sBias4[4];
groupshared float sDepth[18 * 18];
groupshared float sOne;
groupshared uint sChan4[4];

int2 dilate_mv(uint2 tid, float2 origin_offset, Texture2D<float> depth_tex, int2 tileMin, uint dStride, float one)
{
    static const uint kNumNeighboursDepth = 8;
    static const float2 kDepthOffsets[kNumNeighboursDepth] =
    {
        {-1, -1}, {-1, 0}, {-1, 1},
        {0,  -1}, /*{0,  0},*/ {0,  1},
        {1,  -1}, {1,  0}, {1,  1}
    };

    // Baseline computes round((tid + off) * inv_scale + origin) per component;
    // the 9 taps only need 3 distinct x and 3 distinct y values.
    const float fx = float(tid.x);
    const float fy = float(tid.y);
    const int xm = int(round(mad(origin_offset.x, one, (fx - 1.0f) * inv_scale.x)));
    const int x0 = int(round(mad(origin_offset.x, one, fx * inv_scale.x)));
    const int xp = int(round(mad(origin_offset.x, one, (fx + 1.0f) * inv_scale.x)));
    const int ym = int(round(mad(origin_offset.y, one, (fy - 1.0f) * inv_scale.y)));
    const int y0 = int(round(mad(origin_offset.y, one, fy * inv_scale.y)));
    const int yp = int(round(mad(origin_offset.y, one, (fy + 1.0f) * inv_scale.y)));
    const int rxm = xm - tileMin.x;
    const int rx0 = x0 - tileMin.x;
    const int rxp = xp - tileMin.x;
    const int rym = ym - tileMin.y;
    const int ry0 = y0 - tileMin.y;
    const int ryp = yp - tileMin.y;

    int2 selected_pos = int2(x0, y0);
    float closest_depth = sDepth[mad(ry0, dStride, rx0)];
    int2 rel[9];
    rel[0] = int2(rxm, rym); rel[1] = int2(rxm, ry0); rel[2] = int2(rxm, ryp);
    rel[3] = int2(rx0, rym); /*{0, 0}*/               rel[4] = int2(rx0, ryp);
    rel[5] = int2(rxp, rym); rel[6] = int2(rxp, ry0); rel[7] = int2(rxp, ryp);
    int2 pos[9];
    pos[0] = int2(xm, ym); pos[1] = int2(xm, y0); pos[2] = int2(xm, yp);
    pos[3] = int2(x0, ym); /*{0, 0}*/             pos[4] = int2(x0, yp);
    pos[5] = int2(xp, ym); pos[6] = int2(xp, y0); pos[7] = int2(xp, yp);
    [unroll(kNumNeighboursDepth)]
    for (uint i = 0; i < kNumNeighboursDepth; i++)
    {
        float depth_neighbour = sDepth[mad(rel[i].y, dStride, rel[i].x)];
        if (depth_neighbour > closest_depth)
        {
            closest_depth = depth_neighbour;
            selected_pos = pos[i];
        }
    }
    return selected_pos;
}

// Same as the include's optimized_input_upscale_user, with input_pos_f passed
// in so the baseline association is preserved.
float4 optimized_input_upscale_user_f(uint2 tid, float2 input_pos_f, const float exposureValue)
{
    const int2 input_pos_i = int2(floor(input_pos_f));

    const int sample_pos_i_xL = input_pos_i.x;
    const int sample_pos_i_xR = input_pos_i.x + 1;
    const int sample_pos_i_yT = input_pos_i.y;
    const int sample_pos_i_yB = input_pos_i.y + 1;

    const float3 sample_TL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);
    const float3 sample_BL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yB)) * exposureValue);
    const float3 sample_BR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yB)) * exposureValue);

    const float X1 = FilterWeightGaussian(abs(float(sample_pos_i_xL) - input_pos_f.x), scale.x);
    const float X2 = FilterWeightGaussian(abs(float(sample_pos_i_xR) - input_pos_f.x), scale.x);
    const float Y1 = FilterWeightGaussian(abs(float(sample_pos_i_yT) - input_pos_f.y), scale.y);
    const float Y2 = FilterWeightGaussian(abs(float(sample_pos_i_yB) - input_pos_f.y), scale.y);

    float weight_TL = X1 * Y1;
    float weight_TR = X2 * Y1;
    float weight_BL = X1 * Y2;
    float weight_BR = X2 * Y2;
    float weight_sum = weight_TL + weight_TR + weight_BL + weight_BR;

    float center_weight = max(max3(
        weight_TL,
        weight_TR,
        weight_BL),
        weight_BR);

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

    // ---- Stage the LDS tiles once per group --------------------------------
    const int2 gbase = int2(gx16, gy16);
    const int2 tileMin = int2(round(mad(origin_offset, 1.0f, float2(gbase - 1) * inv_scale)));
    const int2 tileMax = int2(round(mad(origin_offset, 1.0f, float2(gbase + 16) * inv_scale)));
    const bool tile16 = (tileMax.x - tileMin.x) < 16 && (tileMax.y - tileMin.y) < 16;
    const uint dStride = tile16 ? 16u : 18u;
    if (tile16)
    {
        const int2 p = tileMin + int2(int(tid & 15), int(tid >> 4));
        const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
        const int2 pc = ok ? p : int2(0, 0);
        sDepth[tid] = ok ? r_depth[pc] : 0.0f;
    }
    else
    {
        [loop]
        for (uint i = tid; i < 18 * 18; i += 256)
        {
            const int2 p = tileMin + int2(int(i % 18), int(i / 18));
            const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
            const int2 pc = ok ? p : int2(0, 0);
            sDepth[i] = ok ? r_depth[pc] : 0.0f;
        }
    }
    {
        // t18 weights: half index h = 16*f + 256*y + 8*x + j, tap t = x + 2*y.
        const uint u = InitializerBuffer.Load(tid * 4);
        const float f0 = f16tof32(u & 0xFFFF);
        const float f1 = f16tof32(u >> 16);
        const uint h0 = 2 * tid;
        const uint h1 = 2 * tid + 1;
        const uint j0 = h0 & 7;
        const uint j1 = h1 & 7;
        const uint t0 = ((h0 >> 3) & 1) + (((h0 >> 8) & 1) << 1);
        const uint t1 = ((h1 >> 3) & 1) + (((h1 >> 8) & 1) << 1);
        sWf[(t0 * 8 + j0) * 16 + ((h0 >> 4) & 15)] = f0;
        sWf[(t1 * 8 + j1) * 16 + ((h1 >> 4) & 15)] = f1;
    }
    if (tid < 4)
        sBias4[tid] = InitializerBuffer.Load4(1024 + tid * 16);
    if (tid == 0)
        sOne = 1.0f;
    if (tid < 4)
        sChan4[tid] = tid * 4;
    GroupMemoryBarrierWithGroupSync();

    const float one = sOne;

    const float exposureValue = LoadExposureValue();
    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, mad(origin_offset, one, float2(dtid) * inv_scale) + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

    int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, tileMin, dStride, one);
    float2 velocity = LoadInputVelocity(mv_dialated_pos);

    bool disocclusion = local_disocclusion_user(dtid, velocity);

    // 411: near-zero velocity deadzone (kill sub-1/32-texel motion).
    velocity.x = abs(velocity.x) <= inv_size.x * 0.03125f ? 0.0f : velocity.x;
    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;

    // on reset frames, model is trained to the current frame as both input and history
    // Otherwise (offscreen reprojection) the default is 0.0f
    float3 history = reset ? upscale_input.rgb : 0.f;

    float4 recurrent;
    // Init recurrent to 0
    recurrent = 0;

    float2 dstSize = { width, height };

    if (disocclusion == 0 && reset == 0)
    {
        ///-----------------------------------------
        /// Reprojection
        ///-----------------------------------------
        const float2 history_xy = float2(dtid)+velocity * dstSize;
        const float2 history_uv = (history_xy + 0.5f) / tex_size;

        bool onscreen = (0 <= history_xy.x && history_xy.x <= (width-1) && 0 <= history_xy.y && history_xy.y <= (height-1));

        if (onscreen)
        {
            //onscreen = Reproject(history_xy, dstSize, history);
            onscreen = SampleTextureCatmullRom(history_uv, tex_size, history);
            {
                recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);
            }
        }

        // 411: history color-domain round-trip. Only LINEAR history needs
        // previous/current exposure normalization; perceptual modes compile
        // exposure to 1.0 and do not declare an exposure SRV.
        history = max(history, 0);
        history = RemoveMuLaw(history);
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        history = history / (r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure);
#endif
        history = ApplyMuLaw(history * exposureValue);
        history = temporal_sample_weight * upscale_input.rgb + (1.0 - temporal_sample_weight) * history;
    }

    if (valid)
    {
        rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);
    }

    half4 downscaleInputs[2];

    // Y + Y + Color Distance (cbcr/euclidean)
    {
        float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);
        float3 history_ycbcr = RGBtoYCbCr(history);
        const float color_distance = sqrt(pow(input_ycbcr.y - history_ycbcr.y, 2) + pow(input_ycbcr.z - history_ycbcr.z, 2) + 1e-6);

        downscaleInputs[0].x = MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(input_ycbcr.x));
        downscaleInputs[0].y = MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(history_ycbcr.x));
        downscaleInputs[0].z = NETWORK_DATA_TYPE(color_distance);
    }

    // RFM / Recurrent data
    {
        downscaleInputs[0].w = MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[0]));
        downscaleInputs[1].x = MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[1]));
        downscaleInputs[1].y = MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[2]));
        downscaleInputs[1].z = MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[3]));
        downscaleInputs[1].w = 0;
    }

    // Downscale (411: weights from InitializerBuffer t18, base byte 512).
    {
#if FFX_MLSR_RESOLUTION == RESOLUTION_1080
        const uint3 logicalSize_slice_0 = uint3(960, 540, 16);
        const int3 groupStart_slice_0 = int3(0, 0, 0) + int3(gid.xy, 1) * int3(8, 8, 16);
        const uint3 groupSize_slice_0 = uint3(8, 8, 16);
        const uint3 storageSize_slice_0 = uint3(962, 542, 16);
        const uint3 tensorByteStrides_slice_0 = uint3(16, 15392, 1);
#elif FFX_MLSR_RESOLUTION == RESOLUTION_2160
        const uint3 logicalSize_slice_0 = uint3(1920, 1080, 16);
        const int3 groupStart_slice_0 = int3(0, 0, 0) + int3(gid.xy, 1) * int3(8, 8, 16);
        const uint3 groupSize_slice_0 = uint3(8, 8, 16);
        const uint3 storageSize_slice_0 = uint3(1922, 1082, 16);
        const uint3 tensorByteStrides_slice_0 = uint3(16, 30752, 1);
#elif FFX_MLSR_RESOLUTION == RESOLUTION_4320
        const uint3 logicalSize_slice_0 = uint3(3840, 2160, 16);
        const int3 groupStart_slice_0 = int3(0, 0, 0) + int3(gid.xy, 1) * int3(8, 8, 16);
        const uint3 groupSize_slice_0 = uint3(8, 8, 16);
        const uint3 storageSize_slice_0 = uint3(3842, 2162, 16);
        const uint3 tensorByteStrides_slice_0 = uint3(16, 61472, 1);
#endif
        const int threadGroupByteOffsetInTensor_slice_0 = dot(groupStart_slice_0, tensorByteStrides_slice_0);
        const float quantizationScale_slice_0 = 0.015625f;
        const RWBufferStorage storage_slice_0 = { ScratchBuffer };
        const uint3 paddingBegin_slice_0 = uint3(1, 1, 0);
        const uint3 paddingEnd_slice_0 = uint3(1, 1, 0);
        const QuantizedTensor3i8_NHWC<RWBufferStorage> output = { logicalSize_slice_0, groupStart_slice_0, groupSize_slice_0, storageSize_slice_0, tensorByteStrides_slice_0, paddingBegin_slice_0, paddingEnd_slice_0, threadGroupByteOffsetInTensor_slice_0 + 0, quantizationScale_slice_0, storage_slice_0 };

        // Stage this thread's 7 live feature halves as float into LDS.
        {
            const uint perm = (tid & 3) * 64 + (tid >> 2);
            sInF[0 * 256 + perm] = float(downscaleInputs[0].x);
            sInF[1 * 256 + perm] = float(downscaleInputs[0].y);
            sInF[2 * 256 + perm] = float(downscaleInputs[0].z);
            sInF[3 * 256 + perm] = float(downscaleInputs[0].w);
            sInF[4 * 256 + perm] = float(downscaleInputs[1].x);
            sInF[5 * 256 + perm] = float(downscaleInputs[1].y);
            sInF[6 * 256 + perm] = float(downscaleInputs[1].z);
        }
        GroupMemoryBarrierWithGroupSync();

        const float rcpScale = 1.0f / quantizationScale_slice_0;
        const uint g = quadIdx;
        // Opaque base (LDS load) keeps DXC from emitting `or` address ops.
        const uint chBase = sChan4[g];

        // Each quad lane finalizes 4 channels for all 4 taps. Per-tap dot
        // products use the same nested-mad expansion the driver gives dot2add;
        // the 8th half multiplies downscaleInputs[1].w == 0 and is dropped.
        float4 t0;
        float4 t1;
        [unroll]
        for (uint pair = 0; pair < 2; pair++)
        {
            float4 lo;
            float4 hi;
            [unroll]
            for (uint u = 0; u < 2; u++)
            {
                const uint t = pair * 2 + u;
                const uint srcPerm = t * 64 + quadNum;
                const float x0 = sInF[0 * 256 + srcPerm];
                const float x1 = sInF[1 * 256 + srcPerm];
                const float x2 = sInF[2 * 256 + srcPerm];
                const float x3 = sInF[3 * 256 + srcPerm];
                const float x4 = sInF[4 * 256 + srcPerm];
                const float x5 = sInF[5 * 256 + srcPerm];
                const float x6 = sInF[6 * 256 + srcPerm];
                float a0 = mad(sWf[(t * 8 + 1) * 16 + chBase + 0], x1, mad(sWf[(t * 8 + 0) * 16 + chBase + 0], x0, 0.0f));
                a0 = mad(sWf[(t * 8 + 3) * 16 + chBase + 0], x3, mad(sWf[(t * 8 + 2) * 16 + chBase + 0], x2, a0));
                a0 = mad(sWf[(t * 8 + 5) * 16 + chBase + 0], x5, mad(sWf[(t * 8 + 4) * 16 + chBase + 0], x4, a0));
                a0 = mad(sWf[(t * 8 + 6) * 16 + chBase + 0], x6, a0);
                float a1 = mad(sWf[(t * 8 + 1) * 16 + chBase + 1], x1, mad(sWf[(t * 8 + 0) * 16 + chBase + 1], x0, 0.0f));
                a1 = mad(sWf[(t * 8 + 3) * 16 + chBase + 1], x3, mad(sWf[(t * 8 + 2) * 16 + chBase + 1], x2, a1));
                a1 = mad(sWf[(t * 8 + 5) * 16 + chBase + 1], x5, mad(sWf[(t * 8 + 4) * 16 + chBase + 1], x4, a1));
                a1 = mad(sWf[(t * 8 + 6) * 16 + chBase + 1], x6, a1);
                float a2 = mad(sWf[(t * 8 + 1) * 16 + chBase + 2], x1, mad(sWf[(t * 8 + 0) * 16 + chBase + 2], x0, 0.0f));
                a2 = mad(sWf[(t * 8 + 3) * 16 + chBase + 2], x3, mad(sWf[(t * 8 + 2) * 16 + chBase + 2], x2, a2));
                a2 = mad(sWf[(t * 8 + 5) * 16 + chBase + 2], x5, mad(sWf[(t * 8 + 4) * 16 + chBase + 2], x4, a2));
                a2 = mad(sWf[(t * 8 + 6) * 16 + chBase + 2], x6, a2);
                float a3 = mad(sWf[(t * 8 + 1) * 16 + chBase + 3], x1, mad(sWf[(t * 8 + 0) * 16 + chBase + 3], x0, 0.0f));
                a3 = mad(sWf[(t * 8 + 3) * 16 + chBase + 3], x3, mad(sWf[(t * 8 + 2) * 16 + chBase + 3], x2, a3));
                a3 = mad(sWf[(t * 8 + 5) * 16 + chBase + 3], x5, mad(sWf[(t * 8 + 4) * 16 + chBase + 3], x4, a3));
                a3 = mad(sWf[(t * 8 + 6) * 16 + chBase + 3], x6, a3);
                if (u == 0) lo = float4(a0, a1, a2, a3);
                else hi = float4(a0, a1, a2, a3);
            }
            if (pair == 0) t0 = lo + hi;
            else t1 = lo + hi;
        }
        float4 vs = mad(t0, one, t1);

        const uint4 bw = sBias4[g];
        const int4 quantized_vs = round((vs + asfloat(bw)) * rcpScale);
        const uint packed = (uint)pack_clamp_s8(quantized_vs);

        if (valid)
        {
            uint sxBase = gid.x << 3;
            uint syBase = gid.y << 3;
            uint lx = tileStartX >> 1;
            uint ly5 = tid >> 5;
            uint sx = sxBase | lx;
            uint sy = (syBase | 1) + ly5;
            uint byteAddress = mad(15392, sy, (sx << 4) + 16);
            ScratchBuffer.Store(byteAddress + 4 * g, packed);
        }
    }
}
