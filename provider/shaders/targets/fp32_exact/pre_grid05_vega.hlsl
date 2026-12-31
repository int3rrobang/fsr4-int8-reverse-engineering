// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) exact FP32-matmul FSR 4.1.2 Lite PRE — opt-in 0.5x
// strided neural-grid variant (FSR411_NEURAL_GRID).
//
// Full-resolution PRE history / dilation / colourspace math follows
// pre_rev_411_vega.hlsl, adjusted for the grid data path: history is sampled
// from the full-res R10G10B10A2 grid history (written saturated *0.5 by
// POST_B_GRID, read back *2), recurrent comes from the 0.5x rec grid
// (steerW x steerH), and there is no reprojTex write (POST_B reads the grid
// history directly).
//
// Reduced stem: each 16x16 steer tile (32x32 output pixels) produces 8x8 = 64
// stem cells at the 0.5x grid (480x270 for 1080p), written into the u11[0]
// plane with the full class stride ((960*K+2)*16) and 1-cell border. The
// middle passes then run at 0.5x via SetLiteOutputSize(2*gridW, 2*gridH).
//
// Strided 2x2 sampling: each steer thread owns the even (top-left) output
// pixel of a 2x2 output block; each grid cell combines the four steer
// sub-positions with the standard raw FP16 t18 stem weights (byte offsets
// 0..1024, same layout as pre_rev_411_vega.hlsl) + raw FP32 biases at byte
// 1024.
//
// Grid geometry is staged into b1 words u[25..28] (bytes 100..112):
//   +100 grid_w (workW), +104 grid_h (workH), +108 steer_w, +112 steer_h.

#define dilate_mv dilate_mv_orig
#define optimized_input_upscale_user optimized_input_upscale_user_orig
#define LoadInputVelocity LoadInputVelocity_orig
#define local_disocclusion_user local_disocclusion_user_orig
#define pad grid_w; uint grid_h; uint steer_w; uint steer_h; float pad_unused
#include "mlsr_optimized_includes.hlsli"
#undef pad
#undef dilate_mv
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

// Stem weights (t18[0..1023]) staged once per group as float in
// [tap][j][channel] order; raw FP32 biases at byte 1024.
groupshared float sWf[4 * 8 * 16];
// Steer-tile features (7 values per steer position, 256 positions per group).
groupshared float sInF[7 * 256];
groupshared uint4 sBias4[4];
groupshared float sDepth[24 * 24];
groupshared float sOne;

float load_depth_safe(int2 p)
{
    const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
    const int2 pc = ok ? p : int2(0, 0);
    return ok ? r_depth[pc] : 0.0f;
}

int2 dilate_mv_lds(uint2 tid, float2 origin_offset, int2 tileMin, bool useLds, float one)
{
    const float fx = float(tid.x);
    const float fy = float(tid.y);
    const int xm = int(round(mad(origin_offset.x, one, (fx - 1.0f) * inv_scale.x)));
    const int x0 = int(round(mad(origin_offset.x, one, fx * inv_scale.x)));
    const int xp = int(round(mad(origin_offset.x, one, (fx + 1.0f) * inv_scale.x)));
    const int ym = int(round(mad(origin_offset.y, one, (fy - 1.0f) * inv_scale.y)));
    const int y0 = int(round(mad(origin_offset.y, one, fy * inv_scale.y)));
    const int yp = int(round(mad(origin_offset.y, one, (fy + 1.0f) * inv_scale.y)));

    int2 selected_pos = int2(x0, y0);
    float closest_depth = useLds
        ? sDepth[mad(y0 - tileMin.y, 24u, x0 - tileMin.x)]
        : load_depth_safe(int2(x0, y0));
    int2 rel[8];
    rel[0] = int2(xm - tileMin.x, ym - tileMin.y);
    rel[1] = int2(xm - tileMin.x, y0 - tileMin.y);
    rel[2] = int2(xm - tileMin.x, yp - tileMin.y);
    rel[3] = int2(x0 - tileMin.x, ym - tileMin.y);
    rel[4] = int2(x0 - tileMin.x, yp - tileMin.y);
    rel[5] = int2(xp - tileMin.x, ym - tileMin.y);
    rel[6] = int2(xp - tileMin.x, y0 - tileMin.y);
    rel[7] = int2(xp - tileMin.x, yp - tileMin.y);
    int2 pos[8];
    pos[0] = int2(xm, ym); pos[1] = int2(xm, y0); pos[2] = int2(xm, yp);
    pos[3] = int2(x0, ym);                        pos[4] = int2(x0, yp);
    pos[5] = int2(xp, ym); pos[6] = int2(xp, y0); pos[7] = int2(xp, yp);
    [unroll(8)]
    for (uint i = 0; i < 8; i++)
    {
        float depth_neighbour = useLds
            ? sDepth[mad(rel[i].y, 24u, rel[i].x)]
            : load_depth_safe(pos[i]);
#if FFX_MLSR_DEPTH_INVERTED == 1
        if (depth_neighbour > closest_depth)
#else
        if (depth_neighbour < closest_depth)
#endif
        {
            closest_depth = depth_neighbour;
            selected_pos = pos[i];
        }
    }
    return selected_pos;
}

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
    const uint lx = tileStartX | quadOffsetX;
    const uint ly = tileStartY | quadOffsetY;
    // 0.5x strided PRE: each thread owns the top-left (even) output pixel of a
    // 2x2 output block; the 16x16 group covers a 16x16 steer tile (= 8x8 grid
    // cells / 32x32 output pixels).
    const uint2 half_xy = uint2((gid.x << 4) + lx, (gid.y << 4) + ly);
    const uint2 dtid = half_xy << 1;

    const bool valid = (dtid.x < width && dtid.y < height);

    const float2 origin_offset = 0.5 * inv_scale - 0.5f;

    // ---- Stage the depth LDS tile once per group ----------------------------
    const int2 gbase = int2(gid.x << 5, gid.y << 5);
    const int2 tileMin = int2(round(mad(origin_offset, 1.0f, float2(gbase - 1) * inv_scale)));
    const int2 tileMax = int2(round(mad(origin_offset, 1.0f, float2(gbase + 32) * inv_scale)));
    const bool useLds = (tileMax.x - tileMin.x) < 24 && (tileMax.y - tileMin.y) < 24;
    if (useLds)
    {
        [loop]
        for (uint i = tid; i < 24u * 24u; i += 256u)
        {
            const int2 p = tileMin + int2(int(i % 24u), int(i / 24u));
            sDepth[i] = load_depth_safe(p);
        }
    }

    // ---- Stage the raw t18 stem weights + FP32 biases as float in LDS ------
    {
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
    GroupMemoryBarrierWithGroupSync();

    const float one = sOne;

    const float exposureValue = LoadExposureValue();
    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, mad(origin_offset, one, float2(dtid) * inv_scale) + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

    int2 mv_dialated_pos = dilate_mv_lds(dtid, origin_offset, tileMin, useLds, one);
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

        bool onscreen = (0 <= history_xy.x && history_xy.x <= (width - 1) &&
                         0 <= history_xy.y && history_xy.y <= (height - 1));

        if (onscreen)
        {
            uint rw, rh;
            r_recurrent_0.GetDimensions(rw, rh);
            // rec_grid is the 0.5x steer texture (steerW x steerH); map the
            // full-res output coordinate onto it (2 output px per texel).
            const float2 rec_uv = (history_xy + 0.5f) * float2(0.5f / (float)rw, 0.5f / (float)rh);
            history = SampleHistoryColor(history_uv) * 2.0f;
            recurrent = SampleRecurrent0(rec_uv);
        }

        history = max(history, 0);
        history = RemoveMuLaw(history);
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        history = history / (r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure);
#endif
        history = ApplyMuLaw(history * exposureValue);
        history = temporal_sample_weight * upscale_input.rgb + (1.0 - temporal_sample_weight) * history;
    }

    // Zero reprojTex write: POST_B_GRID reads the grid history texture directly.

    // ---- Standard PRE stem features staged as float in LDS ------------------
    {
        const uint lin = (ly << 4) | lx;
        const float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);
        const float3 history_ycbcr = RGBtoYCbCr(history);
        const float color_distance = sqrt(pow(input_ycbcr.y - history_ycbcr.y, 2) + pow(input_ycbcr.z - history_ycbcr.z, 2) + 1e-6);
        const float f0 = valid ? float(MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(input_ycbcr.x))) : 0.0f;
        const float f1 = valid ? float(MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(history_ycbcr.x))) : 0.0f;
        const float f2 = valid ? float(NETWORK_DATA_TYPE(color_distance)) : 0.0f;
        const float f3 = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[0]))) : 0.0f;
        const float f4 = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[1]))) : 0.0f;
        const float f5 = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[2]))) : 0.0f;
        const float f6 = valid ? float(MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[3]))) : 0.0f;
        sInF[0 * 256 + lin] = f0;
        sInF[1 * 256 + lin] = f1;
        sInF[2 * 256 + lin] = f2;
        sInF[3 * 256 + lin] = f3;
        sInF[4 * 256 + lin] = f4;
        sInF[5 * 256 + lin] = f5;
        sInF[6 * 256 + lin] = f6;
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Reduced grid stem: 256 cell-channel tasks (4 waves x 64 lanes) -----
    // Wave g owns output channels 4g..4g+3; each lane owns one of the 8x8
    // grid cells in the tile and sums the 4 steer sub-positions (strided 2x2).
    const uint g = tid >> 6;
    const uint q = tid & 63u;
    const uint qx = q & 7u;
    const uint qy = q >> 3;

#ifdef __spirv__
    const uint gridW = vk_grid_w;
    const uint gridH = vk_grid_h;
#else
    const uint gridW = asuint(grid_w);
    const uint gridH = grid_h;
#endif
    const uint padW = (gridW + 3u) & ~3u;
    const uint padH = (gridH + 3u) & ~3u;
    const uint cx = (gid.x << 3) + qx;
    const uint cy = (gid.y << 3) + qy;
    if (cx >= padW || cy >= padH)
        return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint chBase = g * 4u;
    [loop] for (uint t = 0; t < 4; t++)
    {
        const uint tx = t & 1u;
        const uint ty = t >> 1;
        const uint bx = (qx << 1) + tx;
        const uint by = (qy << 1) + ty;
        const uint lin = (by << 4) | bx;
        const float x0 = sInF[0 * 256 + lin];
        const float x1 = sInF[1 * 256 + lin];
        const float x2 = sInF[2 * 256 + lin];
        const float x3 = sInF[3 * 256 + lin];
        const float x4 = sInF[4 * 256 + lin];
        const float x5 = sInF[5 * 256 + lin];
        const float x6 = sInF[6 * 256 + lin];
        const uint wb = t * 128u + chBase;
        acc0 = mad(sWf[wb + 6u * 16u + 0u], x6,
               mad(sWf[wb + 5u * 16u + 0u], x5,
               mad(sWf[wb + 4u * 16u + 0u], x4,
               mad(sWf[wb + 3u * 16u + 0u], x3,
               mad(sWf[wb + 2u * 16u + 0u], x2,
               mad(sWf[wb + 1u * 16u + 0u], x1,
               mad(sWf[wb + 0u * 16u + 0u], x0, acc0)))))));
        acc1 = mad(sWf[wb + 6u * 16u + 1u], x6,
               mad(sWf[wb + 5u * 16u + 1u], x5,
               mad(sWf[wb + 4u * 16u + 1u], x4,
               mad(sWf[wb + 3u * 16u + 1u], x3,
               mad(sWf[wb + 2u * 16u + 1u], x2,
               mad(sWf[wb + 1u * 16u + 1u], x1,
               mad(sWf[wb + 0u * 16u + 1u], x0, acc1)))))));
        acc2 = mad(sWf[wb + 6u * 16u + 2u], x6,
               mad(sWf[wb + 5u * 16u + 2u], x5,
               mad(sWf[wb + 4u * 16u + 2u], x4,
               mad(sWf[wb + 3u * 16u + 2u], x3,
               mad(sWf[wb + 2u * 16u + 2u], x2,
               mad(sWf[wb + 1u * 16u + 2u], x1,
               mad(sWf[wb + 0u * 16u + 2u], x0, acc2)))))));
        acc3 = mad(sWf[wb + 6u * 16u + 3u], x6,
               mad(sWf[wb + 5u * 16u + 3u], x5,
               mad(sWf[wb + 4u * 16u + 3u], x4,
               mad(sWf[wb + 3u * 16u + 3u], x3,
               mad(sWf[wb + 2u * 16u + 3u], x2,
               mad(sWf[wb + 1u * 16u + 3u], x1,
               mad(sWf[wb + 0u * 16u + 3u], x0, acc3)))))));
    }

    const uint4 bw = sBias4[g];
    const int4 quantized_vs = int4(round((float4(acc0, acc1, acc2, acc3) + asfloat(bw)) * 64.0f));
    const uint packed = (uint)pack_clamp_s8(quantized_vs);

#if FFX_MLSR_RESOLUTION == RESOLUTION_1080
    const uint kRowStride = 15392u;
#elif FFX_MLSR_RESOLUTION == RESOLUTION_2160
    const uint kRowStride = 30752u;
#elif FFX_MLSR_RESOLUTION == RESOLUTION_4320
    const uint kRowStride = 61472u;
#else
    const uint kRowStride = 15392u;
#endif

    const uint sy = cy + 1u;
    const uint byteAddress = mad(kRowStride, sy, (cx << 4) + 16u);
    ScratchBuffer.Store(byteAddress + 4u * g, (cx < gridW && cy < gridH) ? packed : 0u);
}
