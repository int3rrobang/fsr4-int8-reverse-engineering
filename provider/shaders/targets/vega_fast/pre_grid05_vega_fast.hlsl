// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) FSR 4.1.2 Lite PRE — opt-in 0.5x neural-grid variant A.
//
// Full-resolution PRE (identical history / reprojTex math to
// pre_rev_411_vega_fast.hlsl), plus a reduced-resolution stem: each 16x16
// output tile produces 4x4 = 16 stem cells at the 0.5x grid (480x270 for
// 1080p), written into the u11[0] plane with the same (960+2)-cell stride and
// 1-cell border as the default stem. The middle passes then run at 0.5x via
// SetLiteOutputSize(2*workW, 2*workH).
//
// Uses strided 2x2 sampling (top-left pixel of each 2x2 block), which beat
// 2x2 box pooling on both turbo/sustained speed and perceptual quality.
//
// Grid geometry is staged into b1 words u[25..28] (bytes 100..112):
//   +100 grid_w (workW), +104 grid_h (workH), +108 steer_w, +112 steer_h.
// Only written by the host when FSR411_NEURAL_GRID is active; the default
// PRE/POST shaders never read these words.

#ifndef VEGA_FAST_DILATE_MODE
#  if defined(VEGA_FAST_DEPTH_DILATION) && (VEGA_FAST_DEPTH_DILATION == 0)
#    define VEGA_FAST_DILATE_MODE 2
#  else
#    define VEGA_FAST_DILATE_MODE 0
#  endif
#endif

#ifndef VEGA_FAST_HISTORY_MODE
#  if defined(VEGA_FAST_BILINEAR_HISTORY) && (VEGA_FAST_BILINEAR_HISTORY == 1)
#    define VEGA_FAST_HISTORY_MODE 2
#  else
#    define VEGA_FAST_HISTORY_MODE 1
#  endif
#endif

#define T18_PRE_W_F16 28672u
#define T18_PRE_B_F16 29696u

#define dilate_mv dilate_mv_orig
#define optimized_input_upscale_user optimized_input_upscale_user_orig
#define LoadInputVelocity LoadInputVelocity_orig
#define local_disocclusion_user local_disocclusion_user_orig
// Extend the shared b1 constant block with the grid geometry words. The
// header declares `float pad;` at +100; expand it into grid_w (+100, read
// through asuint), grid_h (+104), steer_w (+108), steer_h (+112).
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

// 4 packed half2 words per thread x 256 threads = 4,096 B, indexed linearly by
// tile pixel (ly * 16 + lx) so the reduced-grid stem can read any 2x2 block.
groupshared uint sInH[4 * 256];
// Stem weight/bias staging: 256 weight dwords (1 KB t18 table) + 8 bias dwords.
groupshared uint sW[264];
#if VEGA_FAST_DILATE_MODE < 2
groupshared float sDepth[18 * 18];
#endif

float16_t pre_hlo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t pre_hhi(uint u) { return asfloat16((uint16_t)(u >> 16)); }
float16_t2 pre_u2h2(uint u) { return float16_t2(pre_hlo(u), pre_hhi(u)); }
uint pre_pack2h(float16_t a, float16_t b)
{
    return (uint)asuint16(a) | ((uint)asuint16(b) << 16);
}

#if VEGA_FAST_HISTORY_MODE == 0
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
    float2 offset12 = w2 / w12;

    float2 texPos0 = (texPos1 - 1.0f) / texSize;
    float2 texPos3 = (texPos1 + 2.0f) / texSize;
    float2 texPos12 = (texPos1 + offset12) / texSize;

    float3 result = 0.0f;
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x,  texPos0.y),  0.0f) * (w0.x  * w0.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos0.y),  0.0f) * (w12.x * w0.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x,  texPos0.y),  0.0f) * (w3.x  * w0.y);

    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x,  texPos12.y), 0.0f) * (w0.x  * w12.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos12.y), 0.0f) * (w12.x * w12.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x,  texPos12.y), 0.0f) * (w3.x  * w12.y);

    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x,  texPos3.y),  0.0f) * (w0.x  * w3.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos3.y),  0.0f) * (w12.x * w3.y);
    result += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x,  texPos3.y),  0.0f) * (w3.x  * w3.y);

    history_color = result;
    return true;
}
#elif VEGA_FAST_HISTORY_MODE == 1
// 5-tap Jimenez Catmull-Rom: drops the 4 tiny corner taps and renormalizes.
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
    float2 offset12 = w2 / w12;

    float2 texPos0 = (texPos1 - 1.0f) / texSize;
    float2 texPos3 = (texPos1 + 2.0f) / texSize;
    float2 texPos12 = (texPos1 + offset12) / texSize;

    float wt = w12.x * w0.y;
    float wl = w0.x  * w12.y;
    float wc = w12.x * w12.y;
    float wr = w3.x  * w12.y;
    float wb = w12.x * w3.y;

    float3 result = r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos0.y),  0.0f) * wt;
    result       += r_history_color.SampleLevel(g_history_sampler, float2(texPos0.x,  texPos12.y), 0.0f) * wl;
    result       += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos12.y), 0.0f) * wc;
    result       += r_history_color.SampleLevel(g_history_sampler, float2(texPos3.x,  texPos12.y), 0.0f) * wr;
    result       += r_history_color.SampleLevel(g_history_sampler, float2(texPos12.x, texPos3.y),  0.0f) * wb;

    history_color = result * rcp(wt + wl + wc + wr + wb);
    return true;
}
#endif

#if VEGA_FAST_DILATE_MODE < 2
int2 dilate_mv_lds(uint2 tid, float2 origin_offset, int2 tileMin, uint dStride)
{
    const float fx = float(tid.x);
    const float fy = float(tid.y);
    const int xm = int(round(origin_offset.x + (fx - 1.0f) * inv_scale.x));
    const int x0 = int(round(origin_offset.x + fx * inv_scale.x));
    const int xp = int(round(origin_offset.x + (fx + 1.0f) * inv_scale.x));
    const int ym = int(round(origin_offset.y + (fy - 1.0f) * inv_scale.y));
    const int y0 = int(round(origin_offset.y + fy * inv_scale.y));
    const int yp = int(round(origin_offset.y + (fy + 1.0f) * inv_scale.y));
    const int rxm = xm - tileMin.x;
    const int rx0 = x0 - tileMin.x;
    const int rxp = xp - tileMin.x;
    const int rym = ym - tileMin.y;
    const int ry0 = y0 - tileMin.y;
    const int ryp = yp - tileMin.y;

    int2 selected_pos = int2(x0, y0);
    float closest_depth = sDepth[mad(ry0, dStride, rx0)];
#if VEGA_FAST_DILATE_MODE == 1
    int2 rel[4];
    rel[0] = int2(rxm, ry0); rel[1] = int2(rxp, ry0);
    rel[2] = int2(rx0, rym); rel[3] = int2(rx0, ryp);
    int2 pos[4];
    pos[0] = int2(xm, y0); pos[1] = int2(xp, y0);
    pos[2] = int2(x0, ym); pos[3] = int2(x0, yp);
    [unroll(4)]
    for (uint i = 0; i < 4; i++)
#else
    int2 rel[8];
    rel[0] = int2(rxm, rym); rel[1] = int2(rxm, ry0); rel[2] = int2(rxm, ryp);
    rel[3] = int2(rx0, rym);                          rel[4] = int2(rx0, ryp);
    rel[5] = int2(rxp, rym); rel[6] = int2(rxp, ry0); rel[7] = int2(rxp, ryp);
    int2 pos[8];
    pos[0] = int2(xm, ym); pos[1] = int2(xm, y0); pos[2] = int2(xm, yp);
    pos[3] = int2(x0, ym);                        pos[4] = int2(x0, yp);
    pos[5] = int2(xp, ym); pos[6] = int2(xp, y0); pos[7] = int2(xp, yp);
    [unroll(8)]
    for (uint i = 0; i < 8; i++)
#endif
    {
        float depth_neighbour = sDepth[mad(rel[i].y, dStride, rel[i].x)];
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
#endif

float4 optimized_input_upscale_user_f(uint2 tid, float2 input_pos_f, const float exposureValue)
{
    const int2 input_pos_i = int2(floor(input_pos_f));

    const int sample_pos_i_xL = input_pos_i.x;
    const int sample_pos_i_xR = input_pos_i.x + 1;
    const int sample_pos_i_yT = input_pos_i.y;
    const int sample_pos_i_yB = input_pos_i.y + 1;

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

    return float4(total_pixel * rcp(weight_sum), center_weight);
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
    const float2 origin_offset = 0.5f * inv_scale - 0.5f;

#if VEGA_FAST_DILATE_MODE < 2
    const int2 gbase = int2(gx16, gy16);
    const int2 tileMin = int2(round(origin_offset + float2(gbase - 1) * inv_scale));
    const int2 tileMax = int2(round(origin_offset + float2(gbase + 16) * inv_scale));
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
    GroupMemoryBarrierWithGroupSync();
#endif

    const float exposureValue = LoadExposureValue();

    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, origin_offset + float2(dtid) * inv_scale + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

#if VEGA_FAST_DILATE_MODE < 2
    int2 mv_dialated_pos = dilate_mv_lds(dtid, origin_offset, tileMin, dStride);
#elif FFX_MLSR_LOW_RES_MV == 1
    int2 mv_dialated_pos = int2(round(origin_offset + float2(dtid) * inv_scale));
#else
    int2 mv_dialated_pos = int2(dtid);
#endif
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
#if VEGA_FAST_HISTORY_MODE == 2
            history = r_history_color.SampleLevel(g_history_sampler, history_uv, 0.0f);
#else
            SampleTextureCatmullRom(history_uv, tex_size, history);
#endif
            recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);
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

    if (valid)
    {
        rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);
    }

    // ---- Packed FP16 Rapid Packed Math reduced-grid stem (0.5x) ----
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
        // Stage this thread's 7 features as 4 packed half2 words in LDS
        // (4,096 B), indexed linearly by tile pixel (ly * 16 + lx).
        {
            const uint lx = dtid.x & 15u;
            const uint ly = dtid.y & 15u;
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
        // Stage the 1 KB t18 weight table + 8 bias dwords into LDS.
        sW[tid] = InitializerBuffer.Load(T18_PRE_W_F16 + tid * 4u);
        if (tid < 8u) sW[256u + tid] = InitializerBuffer.Load(T18_PRE_B_F16 + tid * 4u);
        GroupMemoryBarrierWithGroupSync();

        // 64 cell tasks: one wave per channel group g (channels 4g..4g+3),
        // 16 active lanes per wave (q = 0..15) own the 4x4 reduced cells.
        // Wave-uniform g keeps the sW weight loads on the uniform path.
        const uint g = WaveReadLaneFirst(tid >> 6);
        const uint q = tid & 63u;
        if (q < 16u)
        {
            const uint qx = q & 3u;
            const uint qy = q >> 2;

            const uint2 bu = uint2(sW[256u + g * 2u], sW[257u + g * 2u]);
            float16_t2 acc01 = pre_u2h2(bu.x);
            float16_t2 acc23 = pre_u2h2(bu.y);

            [unroll]
            for (uint t = 0; t < 4; t++)
            {
                const uint tx = t & 1u;
                const uint ty = t >> 1;
                const uint bx = qx * 4u + tx * 2u;
                const uint by = qy * 4u + ty * 2u;
                const uint lin00 = (by << 4) | bx;

                // Strided sample: top-left pixel of the 2x2 block.
                const uint p01 = sInH[0 * 256 + lin00];
                const uint p23 = sInH[1 * 256 + lin00];
                const uint p45 = sInH[2 * 256 + lin00];
                const uint p67 = sInH[3 * 256 + lin00];
                const float16_t x0 = pre_hlo(p01);
                const float16_t x1 = pre_hhi(p01);
                const float16_t x2 = pre_hlo(p23);
                const float16_t x3 = pre_hhi(p23);
                const float16_t x4 = pre_hlo(p45);
                const float16_t x5 = pre_hhi(p45);
                const float16_t x6 = pre_hlo(p67);

                // Layout at sW: [t][g][pair(0=01, 1=23)][j(0..7)] -> 16 dwords per (t,g)
                const uint wbase = (t * 4u + g) * 16u;
                const uint4 w01_a = uint4(sW[wbase + 0u], sW[wbase + 1u], sW[wbase + 2u], sW[wbase + 3u]);
                const uint4 w01_b = uint4(sW[wbase + 4u], sW[wbase + 5u], sW[wbase + 6u], sW[wbase + 7u]);
                const uint4 w23_a = uint4(sW[wbase + 8u], sW[wbase + 9u], sW[wbase + 10u], sW[wbase + 11u]);
                const uint4 w23_b = uint4(sW[wbase + 12u], sW[wbase + 13u], sW[wbase + 14u], sW[wbase + 15u]);

                acc01 = mad((float16_t2)x0, pre_u2h2(w01_a.x), acc01);
                acc01 = mad((float16_t2)x1, pre_u2h2(w01_a.y), acc01);
                acc01 = mad((float16_t2)x2, pre_u2h2(w01_a.z), acc01);
                acc01 = mad((float16_t2)x3, pre_u2h2(w01_a.w), acc01);
                acc01 = mad((float16_t2)x4, pre_u2h2(w01_b.x), acc01);
                acc01 = mad((float16_t2)x5, pre_u2h2(w01_b.y), acc01);
                acc01 = mad((float16_t2)x6, pre_u2h2(w01_b.z), acc01);

                acc23 = mad((float16_t2)x0, pre_u2h2(w23_a.x), acc23);
                acc23 = mad((float16_t2)x1, pre_u2h2(w23_a.y), acc23);
                acc23 = mad((float16_t2)x2, pre_u2h2(w23_a.z), acc23);
                acc23 = mad((float16_t2)x3, pre_u2h2(w23_a.w), acc23);
                acc23 = mad((float16_t2)x4, pre_u2h2(w23_b.x), acc23);
                acc23 = mad((float16_t2)x5, pre_u2h2(w23_b.y), acc23);
                acc23 = mad((float16_t2)x6, pre_u2h2(w23_b.z), acc23);
            }

            const int4 quantized_vs = round(float4((float)acc01.x, (float)acc01.y, (float)acc23.x, (float)acc23.y));
            const uint packed = (uint)pack_clamp_s8(quantized_vs);

            // 0-based cell coordinate (cx, cy); plane stores it at (cy + 1, cx + 1).
            const uint cx = gid.x * 4u + qx;
            const uint cy = gid.y * 4u + qy;
            const uint gridW = asuint(grid_w);
            const uint gridH = grid_h;
            const uint padW = (gridW + 3u) & ~3u;
            const uint padH = (gridH + 3u) & ~3u;
            if (cx < padW && cy < padH)
            {
                const uint sy = cy + 1u;
                const uint byteAddress = mad(kRowStride, sy, (cx << 4) + 16u);
                ScratchBuffer.Store(byteAddress + 4u * g, (cx < gridW && cy < gridH) ? packed : 0u);
            }
        }
    }
}
