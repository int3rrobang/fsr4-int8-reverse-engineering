// SPDX-License-Identifier: MIT
// V6 P6 adaptive checker guard (FSR411_REUSE_MODE=3 + FSR411_CHECKER_ADAPT=1).
//
// Tiny single-group reduce pass: samples the caller motion-vector texture on a
// fixed 64x36 grid (2304 samples, independent of resolution), converts to
// screen-UV magnitude with mv_scale, and writes
//   rw_guard[0..3] = (mean |vel|_uv, frac(|vel|_uv > kHi), max |vel|_uv, samples)
// into a 64-B default-heap buffer. The host copies it to a readback buffer and
// maps it (non-blocking) at the start of the NEXT frame to decide whether the
// frame runs the full chain (rapid pan / cut) or the 50% checkerboard.
// cbuffer layout == checker_warp's (rootPost_, b1).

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

Texture2D<float2> r_velocity : register(t1);
RWByteAddressBuffer rw_guard : register(u0);

#define GUARD_GX 64u
#define GUARD_GY 36u
// |vel|_uv above this counts toward the high-motion fraction (~32 output px
// at 1920x1080 = 1.67% of the width).
#define GUARD_HI 0.01667f

groupshared float s_sum[64];
groupshared float s_max[64];
groupshared uint s_hi[64];

[numthreads(64, 1, 1)]
void fsr4_checker_guard(uint3 DTID : SV_DispatchThreadID)
{
    const uint tid = DTID.x;
    const int2 vmax = int2((int)width_lr - 1, (int)height_lr - 1);
    const uint total = GUARD_GX * GUARD_GY;
    float sum = 0.0f;
    float mx = 0.0f;
    uint hi = 0u;
    for (uint i = tid; i < total; i += 64u)
    {
        const uint sx = i % GUARD_GX;
        const uint sy = i / GUARD_GX;
        const float2 uv = float2((float(sx) + 0.5f) / float(GUARD_GX),
                                 (float(sy) + 0.5f) / float(GUARD_GY));
        const int2 p = clamp(int2(uv * float2((float)width_lr, (float)height_lr)),
                             int2(0, 0), vmax);
        const float2 v = r_velocity[p] * mv_scale;
        float m = length(v);
        // NaN/Inf (scene-cut garbage MVs) saturate to 1.0 -> triggers full frame.
        m = (m == m && abs(m) < 1e30f) ? min(m, 1.0f) : 1.0f;
        sum += m;
        mx = max(mx, m);
        hi += (m > GUARD_HI) ? 1u : 0u;
    }

    s_sum[tid] = sum;
    s_max[tid] = mx;
    s_hi[tid] = hi;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = 32u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_sum[tid] += s_sum[tid + s];
            s_max[tid] = max(s_max[tid], s_max[tid + s]);
            s_hi[tid] += s_hi[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        const float inv = 1.0f / float(total);
        rw_guard.Store4(0, asuint(float4(s_sum[0] * inv, float(s_hi[0]) * inv,
                                         s_max[0], float(total))));
    }
}
