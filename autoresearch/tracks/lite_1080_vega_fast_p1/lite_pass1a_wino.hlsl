// SPDX-License-Identifier: MIT
// Vega 8 (gfx902) Rapid Packed Math + Wave-Uniform Winograd F(2x2, 3x3)
// FSR 4.1.2 Lite pass1a: Stage 1 only (DW 3x3 16->16 + requant -> int8).
//
// Split out of lite_pass1_fast.hlsl so Stage 1 and Stages 2-4 get independent
// VGPR/LDS budgets. Reads PRE output from u11[0..OFF_S1), writes the requantized
// int8 dw_out to u11[OFF_S1 + center_addr] (that region is free during Stage 1).
// No sOut parking: each 8-oc chunk is requantized and stored directly. The
// 66x10 input tile is staged cooperatively into a swizzled 10.9 KB LDS tile
// (coalesced global loads), plus 8 KB sRed for the Winograd reduction.
//
// Dispatch: [ceil(240*LITE_K / 16), ceil(270*LITE_K / 4), 1] = [15*K, (270*K+3)>>2, 1]

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif

#define IMG_W (960u * LITE_K)
#define IMG_H (540u * LITE_K)
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_32 ((480u * LITE_K + 2u) * 32u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

#define T18_DW_B  80896u
#define T18_WINO  98304u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// 8 KB LDS: Winograd reduction [u][oc(8)][lane(64)] = 2048 uint.
groupshared uint sLds[2048];

float16_t h_lo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t h_hi(uint u) { return asfloat16((uint16_t)(u >> 16)); }

uint pack_h2(float16_t2 v)
{
    return (uint)asuint16(v.x) | ((uint)asuint16(v.y) << 16);
}

float16_t2 unpack_h2(uint u)
{
    return float16_t2(asfloat16((uint16_t)(u & 0xFFFFu)), asfloat16((uint16_t)(u >> 16)));
}

float16_t2 round_clamp_i8_x2(float16_t2 v)
{
    return clamp(round(v), (float16_t2)-128.0h, (float16_t2)127.0h);
}

// Row transform of wave u for two columns (colA, colB), all 16 channels.
void load_col2(uint addrA, uint addrB, uint colA, uint colB,
               float16_t2 sA, float16_t2 sB, out float16_t2 T[16])
{
    uint4 va0 = ScratchBuffer.Load4(addrA + colA * 16u);
    uint4 vb0 = ScratchBuffer.Load4(addrB + colA * 16u);
    uint4 va1 = ScratchBuffer.Load4(addrA + colB * 16u);
    uint4 vb1 = ScratchBuffer.Load4(addrB + colB * 16u);
    [unroll] for (uint c = 0; c < 4; c++)
    {
        int4 sa0 = unpack_s8s32(va0[c]);
        int4 sb0 = unpack_s8s32(vb0[c]);
        int4 sa1 = unpack_s8s32(va1[c]);
        int4 sb1 = unpack_s8s32(vb1[c]);
        T[c * 4 + 0] = mad(float16_t2((float16_t)sa0.x, (float16_t)sa1.x), sA,
                           float16_t2((float16_t)sb0.x, (float16_t)sb1.x) * sB);
        T[c * 4 + 1] = mad(float16_t2((float16_t)sa0.y, (float16_t)sa1.y), sA,
                           float16_t2((float16_t)sb0.y, (float16_t)sb1.y) * sB);
        T[c * 4 + 2] = mad(float16_t2((float16_t)sa0.z, (float16_t)sa1.z), sA,
                           float16_t2((float16_t)sb0.z, (float16_t)sb1.z) * sB);
        T[c * 4 + 3] = mad(float16_t2((float16_t)sa0.w, (float16_t)sa1.w), sA,
                           float16_t2((float16_t)sb0.w, (float16_t)sb1.w) * sB);
    }
}

// Row transform of wave u for two columns (colA, colB), 8-channel half (half=0/1).
void load_col2_half(uint addrA, uint addrB, uint colA, uint colB, uint half,
                    float16_t2 sA, float16_t2 sB, out float16_t2 T[8])
{
    uint off = half * 8u;
    uint2 va0 = ScratchBuffer.Load2(addrA + colA * 16u + off);
    uint2 vb0 = ScratchBuffer.Load2(addrB + colA * 16u + off);
    uint2 va1 = ScratchBuffer.Load2(addrA + colB * 16u + off);
    uint2 vb1 = ScratchBuffer.Load2(addrB + colB * 16u + off);
    [unroll] for (uint c = 0; c < 2; c++)
    {
        int4 sa0 = unpack_s8s32(va0[c]);
        int4 sb0 = unpack_s8s32(vb0[c]);
        int4 sa1 = unpack_s8s32(va1[c]);
        int4 sb1 = unpack_s8s32(vb1[c]);
        T[c * 4 + 0] = mad(float16_t2((float16_t)sa0.x, (float16_t)sa1.x), sA,
                           float16_t2((float16_t)sb0.x, (float16_t)sb1.x) * sB);
        T[c * 4 + 1] = mad(float16_t2((float16_t)sa0.y, (float16_t)sa1.y), sA,
                           float16_t2((float16_t)sb0.y, (float16_t)sb1.y) * sB);
        T[c * 4 + 2] = mad(float16_t2((float16_t)sa0.z, (float16_t)sa1.z), sA,
                           float16_t2((float16_t)sb0.z, (float16_t)sb1.z) * sB);
        T[c * 4 + 3] = mad(float16_t2((float16_t)sa0.w, (float16_t)sa1.w), sA,
                           float16_t2((float16_t)sb0.w, (float16_t)sb1.w) * sB);
    }
}

// DST[8] += sum_{k=0..15} V[k] * W[k][8 oc]; VEXPR uses k_.
#define WINO_ACC16(DST, WBASE, VEXPR)                                                             \
    [unroll] for (uint k_ = 0; k_ < 16; k_++)                                                     \
    {                                                                                             \
        float16_t2 vk_ = VEXPR;                                                                   \
        uint4 w0_ = InitializerBuffer.Load4((WBASE) + k_ * 32u);                                  \
        [unroll] for (uint c_ = 0; c_ < 4; c_++)                                                  \
        {                                                                                         \
            float16_t wl_ = h_lo(w0_[c_]);                                                        \
            float16_t wh_ = h_hi(w0_[c_]);                                                        \
            DST[c_ * 2u + 0u] = mad(vk_, float16_t2(wl_, wl_), DST[c_ * 2u + 0u]);                \
            DST[c_ * 2u + 1u] = mad(vk_, float16_t2(wh_, wh_), DST[c_ * 2u + 1u]);                \
        }                                                                                         \
    }

// DST[8] += sum_{k=KSTART..KSTART+7} V[k] * W[k][8 oc]; VEXPR uses kk_ (0..7).
#define WINO_ACC8(DST, WBASE, KSTART, VEXPR)                                                      \
    [unroll] for (uint kk_ = 0; kk_ < 8; kk_++)                                                   \
    {                                                                                             \
        uint k_ = (KSTART) + kk_;                                                                 \
        float16_t2 vk_ = VEXPR;                                                                   \
        uint4 w0_ = InitializerBuffer.Load4((WBASE) + k_ * 32u);                                  \
        [unroll] for (uint c_ = 0; c_ < 4; c_++)                                                  \
        {                                                                                         \
            float16_t wl_ = h_lo(w0_[c_]);                                                        \
            float16_t wh_ = h_hi(w0_[c_]);                                                        \
            DST[c_ * 2u + 0u] = mad(vk_, float16_t2(wl_, wl_), DST[c_ * 2u + 0u]);                \
            DST[c_ * 2u + 1u] = mad(vk_, float16_t2(wh_, wh_), DST[c_ * 2u + 1u]);                \
        }                                                                                         \
    }

[numthreads(256, 1, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint tid = GTID.x;
    uint u = WaveReadLaneFirst(tid >> 6); // 0..3, forced wave-uniform (SGPR)
    uint lane = tid & 63u;
    uint tx = lane & 15u;
    uint ty = lane >> 4;

    uint x0 = min((GID.x << 6) + (tx << 2), IMG_W - 2u);
    uint y0 = min((GID.y << 3) + (ty << 1), IMG_H - 2u);

    uint rowA = (u == 0u) ? 0u : 1u;
    uint rowB = (u == 3u) ? 3u : 2u;
    float16_t2 sA = (u == 2u) ? (float16_t2)-1.0h : (float16_t2)1.0h;
    float16_t2 sB = (u == 1u || u == 2u) ? (float16_t2)1.0h : (float16_t2)-1.0h;
    uint addrA = (y0 + rowA) * LITE_STRIDE_16 + x0 * 16u;
    uint addrB = (y0 + rowB) * LITE_STRIDE_16 + x0 * 16u;

    // Output pixel of wave u for tile0 / tile1 (2 px apart).
    uint ox = u >> 1;
    uint oy = u & 1u;
    uint rx0 = x0 + ox + 1u;
    uint ry = y0 + oy + 1u;
    uint out0 = LITE_OFF_S1 + ry * LITE_STRIDE_16 + rx0 * 16u;
    bool write1 = (x0 + 2u + ox < IMG_W);
    float16_t2 sc = (LITE_UP ? (float16_t2)0.25h : (float16_t2)0.5h);

    uint ub = T18_WINO + u * 2048u;

    float16_t2 t1[16], t2[16];
    load_col2(addrA, addrB, 1u, 3u, sA, sB, t1);
    load_col2(addrA, addrB, 2u, 4u, sA, sB, t2);

    [unroll] for (uint c = 0; c < 2; c++)
    {
        uint wc = c * 16u; // oc chunk byte offset in each k row (8 oc = 16 B)
        float16_t2 R0[8], R1[8];
        [unroll] for (uint i = 0; i < 8; i++)
        {
            R0[i] = (float16_t2)0.0h;
            R1[i] = (float16_t2)0.0h;
        }

        // v=1: V = t1 + t2 -> R0 = M1; R1 = M1
        WINO_ACC16(R0, ub + 512u + wc, t1[k_] + t2[k_])
        [unroll] for (uint i = 0; i < 8; i++) R1[i] = R0[i];

        // v=2: V = t2 - t1 -> R0 = M1 + M2; R1 = 2*R1 - R0 = M1 - M2
        WINO_ACC16(R0, ub + 1024u + wc, t2[k_] - t1[k_])
        [unroll] for (uint i = 0; i < 8; i++) R1[i] = R1[i] + R1[i] - R0[i];

        // v=0: V = t0 - t2 -> R0 = M0 + M1 + M2 (k halves keep t0 transient at 8 VGPRs)
        [unroll] for (uint h = 0; h < 2; h++)
        {
            float16_t2 t0h[8];
            load_col2_half(addrA, addrB, 0u, 2u, h, sA, sB, t0h);
            WINO_ACC8(R0, ub + 0u + wc, h * 8u, t0h[kk_] - t2[k_])
        }

        float16_t2 oc_res[8];
        // Publish R0 (S0[u] partial) to LDS.
        [unroll] for (uint i = 0; i < 8; i++)
            sLds[u * 512u + i * 64u + lane] = pack_h2(R0[i]);
        GroupMemoryBarrierWithGroupSync();

        if (u < 2u)
        {
            [unroll] for (uint i = 0; i < 8; i++)
            {
                float16_t2 m0 = unpack_h2(sLds[0u * 512u + i * 64u + lane]);
                float16_t2 m1 = unpack_h2(sLds[1u * 512u + i * 64u + lane]);
                float16_t2 m2 = unpack_h2(sLds[2u * 512u + i * 64u + lane]);
                float16_t2 m3 = unpack_h2(sLds[3u * 512u + i * 64u + lane]);
                oc_res[i] = (u == 0u) ? (m0 + m1 + m2) : (m1 - m2 - m3);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // v=3: V' = t3 - t1 = -V3 -> R1 += M3' = R1 - M3
        [unroll] for (uint h = 0; h < 2; h++)
        {
            float16_t2 t3h[8];
            load_col2_half(addrA, addrB, 3u, 5u, h, sA, sB, t3h);
            WINO_ACC8(R1, ub + 1536u + wc, h * 8u, t3h[kk_] - t1[k_])
        }

        [unroll] for (uint i = 0; i < 8; i++)
            sLds[u * 512u + i * 64u + lane] = pack_h2(R1[i]);
        GroupMemoryBarrierWithGroupSync();

        if (u >= 2u)
        {
            [unroll] for (uint i = 0; i < 8; i++)
            {
                float16_t2 m0 = unpack_h2(sLds[0u * 512u + i * 64u + lane]);
                float16_t2 m1 = unpack_h2(sLds[1u * 512u + i * 64u + lane]);
                float16_t2 m2 = unpack_h2(sLds[2u * 512u + i * 64u + lane]);
                float16_t2 m3 = unpack_h2(sLds[3u * 512u + i * 64u + lane]);
                oc_res[i] = (u == 2u) ? (m0 + m1 + m2) : (m1 - m2 - m3);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Requantize this 8-channel chunk and store directly (no sOut parking).
        uint4 b0 = InitializerBuffer.Load4(T18_DW_B + c * 16u);
        float16_t2 q[8];
        [unroll] for (uint j = 0; j < 8; j++)
        {
            float16_t bb = (j & 1u) ? h_hi(b0[j >> 1]) : h_lo(b0[j >> 1]);
            q[j] = round_clamp_i8_x2((oc_res[j] + float16_t2(bb, bb)) * sc);
        }
        uint2 o0, o1;
        o0.x = (uint)pack_clamp_s8(int4((int)q[0].x, (int)q[1].x, (int)q[2].x, (int)q[3].x));
        o0.y = (uint)pack_clamp_s8(int4((int)q[4].x, (int)q[5].x, (int)q[6].x, (int)q[7].x));
        o1.x = (uint)pack_clamp_s8(int4((int)q[0].y, (int)q[1].y, (int)q[2].y, (int)q[3].y));
        o1.y = (uint)pack_clamp_s8(int4((int)q[4].y, (int)q[5].y, (int)q[6].y, (int)q[7].y));
        ScratchBuffer.Store2(out0 + c * 8u, o0);
        if (write1) ScratchBuffer.Store2(out0 + 32u + c * 8u, o1);
    }
}
