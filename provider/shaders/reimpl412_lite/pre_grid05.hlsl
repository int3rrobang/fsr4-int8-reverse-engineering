// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite PRE — opt-in 0.5x strided neural-grid variant
// (generic SM6.6 DP4A target, standard 27,392-byte t18 layout).
//
// Full-resolution PRE (same history / dilation / colourspace math as
// reimpl411/pre_rev_411.hlsl), plus a reduced-resolution stem: each 16x16
// output tile produces 8x8 = 64 stem cells at the 0.5x grid (480x270 for
// 1080p), written into the u11[0] plane with the full class stride
// ((960*K+2)*16) and 1-cell border. The middle passes then run at 0.5x via
// SetLiteOutputSize(2*gridW, 2*gridH).
//
// Strided 2x2 sampling: each grid cell evaluates the standard PRE stem at the
// top-left pixel of each 2x2 output cell (full-res even pixels) and combines
// the four sub-positions with the raw FP16 t18 stem weights (byte offsets
// 0..1024, same layout as reimpl411/pre_rev_411.hlsl) + raw FP32 biases at
// byte 1024. No reprojected-colour write: POST_B_GRID reads the history
// texture (R10G10B10A2, written by POST_B_GRID) directly.
//
// Grid geometry is staged into b1 words u[25..28] (bytes 100..112):
//   +100 grid_w (workW), +104 grid_h (workH), +108 steer_w, +112 steer_h.
// Only written by the host when FSR411_NEURAL_GRID is active; the default
// PRE/POST shaders never read these words.

#include "../reimpl411/full_layout.hlsli"

#define pad grid_w; uint grid_h; uint steer_w; uint steer_h; float pad_unused
#include "mlsr_optimized_includes.hlsli"
#undef pad

#include "ml2code_runtime/tensor_float16.hlsli"
#include "ml2code_runtime/tensor_int8.hlsli"

#define RESOLUTION_1080 0
#define RESOLUTION_2160 1
#define RESOLUTION_4320 2

#define GROUP_SIZE_ 16

// 4 packed half2 words per thread x 256 threads = 4,096 B, indexed linearly by
// tile pixel (ly * 16 + lx) so the reduced-grid stem can read any 2x2 block.
groupshared uint sInH[4 * 256];
// Standard t18 PRE stem weights (256 dwords = 1 KB) + 16 fp32 biases
// (16 dwords) staged into LDS.
groupshared uint sW[272];

float16_t pre_hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t pre_hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
float16_t2 pre_u2h2(uint u) { return float16_t2(pre_hlo(u), pre_hhi(u)); }
uint pre_pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

[numthreads(GROUP_SIZE_*GROUP_SIZE_, 1, 1)]
void fsr4_model_v07_fp8_no_scale_prepass(uint3 gid : SV_GroupID, uint3 LocalThreadId : SV_GroupThreadID, uint3 Dtid : SV_DispatchThreadID)
{
    const uint tid = LocalThreadId.x;
    const uint quadNum = tid >> 2;
    const uint quadIdx = tid & 3;
    const uint tileStartX = (quadNum % (GROUP_SIZE_ >> 1)) << 1;
    const uint tileStartY = (quadNum / (GROUP_SIZE_ >> 1)) << 1;
    const uint lx = tileStartX | (quadIdx & 1);
    const uint ly = tileStartY | (quadIdx >> 1);
    // 0.5x strided PRE: each thread owns the top-left full-res pixel of a 2x2
    // output cell (even output coordinates).
    const uint2 half_xy = uint2((gid.x << 4) + lx, (gid.y << 4) + ly);
    const uint2 dtid = half_xy << 1;

    const bool valid = (dtid.x < width && dtid.y < height);
    const float2 origin_offset = 0.5f * inv_scale - 0.5f;

    const float exposureValue = LoadExposureValue();

    float4 upscale_input = optimized_input_upscale_user(
        dtid, origin_offset, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

    int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth);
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
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
        const float prevExp = r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure;
        const float expRatio = exposureValue / prevExp;
        if (abs(expRatio - 1.0f) > 1e-4f)
        {
            history = RemoveMuLaw(history);
            history = ApplyMuLaw(history * expRatio);
        }
#else
        history = RemoveMuLaw(history);
        history = ApplyMuLaw(history * exposureValue);
#endif
        history = temporal_sample_weight * upscale_input.rgb + (1.0 - temporal_sample_weight) * history;
    }

    // ---- Standard PRE stem features staged as packed half2 (raw FP16) ----
    {
        const uint lin = (ly << 4) | lx;
        const float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);
        const float3 history_ycbcr = RGBtoYCbCr(history);
        const float color_distance = sqrt(pow(input_ycbcr.y - history_ycbcr.y, 2) + pow(input_ycbcr.z - history_ycbcr.z, 2) + 1e-6);
        float16_t f0 = valid ? (float16_t)MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(input_ycbcr.x)) : (float16_t)0.0h;
        float16_t f1 = valid ? (float16_t)MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(history_ycbcr.x)) : (float16_t)0.0h;
        float16_t f2 = valid ? (float16_t)NETWORK_DATA_TYPE(color_distance) : (float16_t)0.0h;
        float16_t f3 = valid ? (float16_t)MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[0])) : (float16_t)0.0h;
        float16_t f4 = valid ? (float16_t)MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[1])) : (float16_t)0.0h;
        float16_t f5 = valid ? (float16_t)MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[2])) : (float16_t)0.0h;
        float16_t f6 = valid ? (float16_t)MODEL_RFM_NORMALIZE(NETWORK_DATA_TYPE(recurrent[3])) : (float16_t)0.0h;
        sInH[0 * 256 + lin] = pre_pack2h(f0, f1);
        sInH[1 * 256 + lin] = pre_pack2h(f2, f3);
        sInH[2 * 256 + lin] = pre_pack2h(f4, f5);
        sInH[3 * 256 + lin] = pre_pack2h(f6, (float16_t)0.0h);
    }

    // Stage the standard t18 PRE stem weights + FP32 biases into LDS.
    {
        const uint gL = tid >> 6;
        const uint rem = tid & 63u;
        const uint tL = rem >> 4;
        const uint cL = (rem >> 2) & 3u;
        const uint pairL = rem & 3u;
        const uint fL = (gL << 2) + cL;
        const uint off = (tL >> 1) * 512u + (tL & 1u) * 16u + fL * 32u + pairL * 4u;
        sW[tid] = InitializerBuffer.Load(off);
        if (tid < 16u)
            sW[256u + tid] = InitializerBuffer.Load(1024u + tid * 4u);
    }
    GroupMemoryBarrierWithGroupSync();

    // 256 cell-channel tasks: 4 waves x 64 lanes; wave g owns channels
    // 4g..4g+3, each lane owns one of the 8x8 grid cells in the tile.
    const uint g = tid >> 6;
    const uint q = tid & 63u;
    const uint qx = q & 7u;
    const uint qy = q >> 3;
    const uint cx = (gid.x << 3) + qx;
    const uint cy = (gid.y << 3) + qy;

#ifdef __spirv__
    const uint gridW = vk_grid_w;
    const uint gridH = vk_grid_h;
#else
    const uint gridW = asuint(grid_w);
    const uint gridH = grid_h;
#endif
    const uint padW = (gridW + 3u) & ~3u;
    const uint padH = (gridH + 3u) & ~3u;
    if (cx >= padW || cy >= padH)
        return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    [unroll] for (uint t = 0; t < 4; t++)
    {
        const uint tx = t & 1u;
        const uint ty = t >> 1;
        const uint bx = (qx << 1) + tx;
        const uint by = (qy << 1) + ty;
        const uint lin = (by << 4) | bx;

        const uint p01 = sInH[0 * 256 + lin];
        const uint p23 = sInH[1 * 256 + lin];
        const uint p45 = sInH[2 * 256 + lin];
        const uint p67 = sInH[3 * 256 + lin];
        const float16_t x0 = pre_hlo(p01);
        const float16_t x1 = pre_hhi(p01);
        const float16_t x2 = pre_hlo(p23);
        const float16_t x3 = pre_hhi(p23);
        const float16_t x4 = pre_hlo(p45);
        const float16_t x5 = pre_hhi(p45);
        const float16_t x6 = pre_hlo(p67);
        const float16_t x7 = (float16_t)0.0h;

        const uint wbase = (g << 6) + (t << 4);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            const uint wb = wbase + (c << 2);
            float a = dot2add(pre_u2h2(sW[wb + 0u]), float16_t2(x0, x1), 0.0f);
            a = dot2add(pre_u2h2(sW[wb + 1u]), float16_t2(x2, x3), a);
            a = dot2add(pre_u2h2(sW[wb + 2u]), float16_t2(x4, x5), a);
            a = dot2add(pre_u2h2(sW[wb + 3u]), float16_t2(x6, x7), a);
            if (c == 0u) acc0 += a;
            else if (c == 1u) acc1 += a;
            else if (c == 2u) acc2 += a;
            else acc3 += a;
        }
    }

    float4 bias = float4(
        asfloat(sW[256u + g * 4u + 0u]),
        asfloat(sW[256u + g * 4u + 1u]),
        asfloat(sW[256u + g * 4u + 2u]),
        asfloat(sW[256u + g * 4u + 3u]));
    const int4 quantized_vs = round((float4(acc0, acc1, acc2, acc3) + bias) * 64.0f);
    const uint packed = (uint)pack_clamp_s8(quantized_vs);

    const uint sy = cy + 1u;
    const uint byteAddress = mad(FSR411_ROW_FULL, sy, (cx << 4) + 16u);
    ScratchBuffer.Store(byteAddress + 4u * g, (cx < gridW && cy < gridH) ? packed : 0u);
}
