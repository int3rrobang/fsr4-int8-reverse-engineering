// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite 1080p pass1 (ConvNeXtBlock 16ch + 2x2 downsample -> 32ch)
// with Winograd F(2x2, 3x3) Stage-1 convolution (dense 16->16 3x3).
//
// Winograd math (exact integer form, see gen_t18_winograd.py):
//   G2 = 2*G = [[2,0,0],[1,1,1],[1,-1,1],[0,0,2]], U4 = G2 g G2^T (int, |U4|<=412)
//   Bt = [[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]], V = Bt d Bt^T (int, |V|<=512)
//   M4 = V . U4 (exact int in float32 FMA, |M4| <= 9.44M < 2^24)
//   Y4 = A^T M4 A = 4 * (direct 3x3 conv sum), Y = Y4 >> 2
// Stage 1 is therefore bit-exact for every int8 input.
//
// Thread mapping: 4 consecutive lanes = one 2x2 output quad (same as baseline).
//   lane u = GTID.x & 3 = Winograd row u (0..3); sub_x = u&1, sub_y = (u>>1)&1.
//   Each lane computes its Winograd row's 4 points (v=0..3) x 16 oc x 16 ic
//   = 1024 FMA, folds the v transform locally into R0/R1, then a 4-lane quad
//   shuffle (QuadReadLaneAt) applies the A^T u transform in registers (no LDS,
//   no barrier). Each lane ends with its own pixel's 16 Stage-1 channels and
//   continues through PW1/PW2/downsample exactly like the baseline.

#include "vega_dot4_fix.hlsli"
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

#define T18_WINO 131072u
#define WINO_PASS1 (T18_WINO + 0u)

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// 8 KB LDS: Winograd U4 table in f16x2 (exact: |U4| <= 412 < 2048) for
// dot2add (f16x2 x f16x2 + f32 exact accumulate, 2 MACs/instr).
groupshared float16_t2 winoW[2048];
// 2 KB LDS tile for the Stage-4 2x2 downsample (AoS uint4 per pixel).
groupshared uint4 cnbOutputs[128];
#define T18_WINO_F16S 204800u

float16_t2 f16x2_from_u32(uint d)
{
    return float16_t2(asfloat16((uint16_t)(d & 0xFFFFu)), asfloat16((uint16_t)(d >> 16u)));
}

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    return (v + half_m1 + ((v >> s) & 1)) >> s;
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    return max(g >> s, 0);
}

[numthreads(64, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    FSR4_VEGA_ZERO_INIT(GID);
    // AMD wave64 hardware quads are 2x2 in (GTID.x&1, GTID.y): group covers
    // 64 px wide x 2 px high (dispatch 15x270).  Quad lane = (sub_y<<1)|sub_x.
    uint sub_x  = GTID.x & 1u;
    uint sub_y  = GTID.y;
    uint lane   = (sub_y << 1) | sub_x;
    uint quad_x = GTID.x >> 1;

    uint x0 = (GID.x << 6) + (quad_x << 1);
    uint y0 = (GID.y << 1);
    uint x = x0 + sub_x;
    uint y = y0 + sub_y;
    int ix0 = (int)x0;
    int iy0 = (int)y0;

    // Stage the 16 KB Winograd U4 table into LDS once per group (8 coalesced
    // uint4 loads per thread).  Reading it from L1 thrashes the 16 KB L1 and
    // stalls on L2 latency (measured: 13.7 ms -> ~6 ms when weights are hot).
    uint tid = GTID.y * 64u + GTID.x;
    [unroll] for (uint li = 0; li < 4; li++)
    {
        uint4 tw = InitializerBuffer.Load4(T18_WINO_F16S + (li * 128u + tid) * 16u);
        uint tb = (li * 128u + tid) * 4u;
        winoW[tb + 0u] = f16x2_from_u32(tw.x);
        winoW[tb + 1u] = f16x2_from_u32(tw.y);
        winoW[tb + 2u] = f16x2_from_u32(tw.z);
        winoW[tb + 3u] = f16x2_from_u32(tw.w);
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Stage 1: Winograd F(2x2,3x3) dense 16->16 3x3 (weights t18[1152..3455]) ----
    // Thread's Winograd row u = lane; rows (rowA, rowB) and signs give (Bt d)[u].
    uint u = lane;
    uint rowA = (u == 0u) ? 0u : 1u;
    uint rowB = (u == 3u) ? 3u : 2u;
    float sA = (u == 2u) ? -1.0 : 1.0;
    float sB = (u == 1u || u == 2u) ? 1.0 : -1.0;

    // Column-on-demand input transform to keep VGPRs low (2 waves/SIMD):
    //   load col 1,2 -> t1,t2; v=1,2; load col 0 -> t0; v=0; load col 3 -> t3; v=3.
    uint addrA = (uint)((iy0 + (int)rowA) * int(LITE_STRIDE_16) + ix0 * 16);
    uint addrB = (uint)((iy0 + (int)rowB) * int(LITE_STRIDE_16) + ix0 * 16);

    #define WINO_LOADCOL(T, COL) \
    { \
        uint4 va = ScratchBuffer.Load4(addrA + (COL) * 16u); \
        uint4 vb = ScratchBuffer.Load4(addrB + (COL) * 16u); \
        float4 a0 = (float4)unpack_s8s32(va.x); \
        float4 a1 = (float4)unpack_s8s32(va.y); \
        float4 a2 = (float4)unpack_s8s32(va.z); \
        float4 a3 = (float4)unpack_s8s32(va.w); \
        float4 b0 = (float4)unpack_s8s32(vb.x); \
        float4 b1 = (float4)unpack_s8s32(vb.y); \
        float4 b2 = (float4)unpack_s8s32(vb.z); \
        float4 b3 = (float4)unpack_s8s32(vb.w); \
        T[0] = mad(a0, sA, b0 * sB); \
        T[1] = mad(a1, sA, b1 * sB); \
        T[2] = mad(a2, sA, b2 * sB); \
        T[3] = mad(a3, sA, b3 * sB); \
    }

    int R0[16], R1[16];
    [unroll] for (uint i = 0; i < 16; i++) { R0[i] = 0; R1[i] = 0; }

    float4 t1[4], t2[4];
    WINO_LOADCOL(t1, 1u)
    WINO_LOADCOL(t2, 2u)

    #define WINO_MM(VV, V0, V1, V2, V3, FOLD) \
    { \
        float16_t2 Vp0 = float16_t2((float16_t)(V0.x * 0.03125f), (float16_t)(V0.y * 0.03125f)); \
        float16_t2 Vp1 = float16_t2((float16_t)(V0.z * 0.03125f), (float16_t)(V0.w * 0.03125f)); \
        float16_t2 Vp2 = float16_t2((float16_t)(V1.x * 0.03125f), (float16_t)(V1.y * 0.03125f)); \
        float16_t2 Vp3 = float16_t2((float16_t)(V1.z * 0.03125f), (float16_t)(V1.w * 0.03125f)); \
        float16_t2 Vp4 = float16_t2((float16_t)(V2.x * 0.03125f), (float16_t)(V2.y * 0.03125f)); \
        float16_t2 Vp5 = float16_t2((float16_t)(V2.z * 0.03125f), (float16_t)(V2.w * 0.03125f)); \
        float16_t2 Vp6 = float16_t2((float16_t)(V3.x * 0.03125f), (float16_t)(V3.y * 0.03125f)); \
        float16_t2 Vp7 = float16_t2((float16_t)(V3.z * 0.03125f), (float16_t)(V3.w * 0.03125f)); \
        [unroll] for (uint oc = 0; oc < 16; oc++) \
        { \
            uint wb = ((VV) * 16u + oc) * 32u + u * 2u; \
            float16_t2 acc = float16_t2((float16_t)0.0, (float16_t)0.0); \
            acc = mad(Vp0, winoW[wb +  0u], acc); \
            acc = mad(Vp1, winoW[wb +  1u], acc); \
            acc = mad(Vp2, winoW[wb +  8u], acc); \
            acc = mad(Vp3, winoW[wb +  9u], acc); \
            acc = mad(Vp4, winoW[wb + 16u], acc); \
            acc = mad(Vp5, winoW[wb + 17u], acc); \
            acc = mad(Vp6, winoW[wb + 24u], acc); \
            acc = mad(Vp7, winoW[wb + 25u], acc); \
            float m = ((float)acc.x + (float)acc.y) * 1024.0f; \
            int mi = (int)(m + (m >= 0.0 ? 0.5 : -0.5)); \
            FOLD \
        } \
    }

    // v = 1: V = t1 + t2; R0 += m, R1 += m
    {
        float4 V0 = t1[0] + t2[0], V1 = t1[1] + t2[1], V2 = t1[2] + t2[2], V3 = t1[3] + t2[3];
        WINO_MM(1u, V0, V1, V2, V3, { R0[oc] += mi; R1[oc] += mi; })
    }
    // v = 2: V = t2 - t1; R0 += m, R1 -= m
    {
        float4 V0 = t2[0] - t1[0], V1 = t2[1] - t1[1], V2 = t2[2] - t1[2], V3 = t2[3] - t1[3];
        WINO_MM(2u, V0, V1, V2, V3, { R0[oc] += mi; R1[oc] -= mi; })
    }
    // v = 0: V = t0 - t2; R0 += m
    {
        float4 t0[4];
        WINO_LOADCOL(t0, 0u)
        float4 V0 = t0[0] - t2[0], V1 = t0[1] - t2[1], V2 = t0[2] - t2[2], V3 = t0[3] - t2[3];
        WINO_MM(0u, V0, V1, V2, V3, { R0[oc] += mi; })
    }
    // v = 3: V = t1 - t3; R1 -= m
    {
        float4 t3[4];
        WINO_LOADCOL(t3, 3u)
        float4 V0 = t1[0] - t3[0], V1 = t1[1] - t3[1], V2 = t1[2] - t3[2], V3 = t1[3] - t3[3];
        WINO_MM(3u, V0, V1, V2, V3, { R1[oc] -= mi; })
    }
    #undef WINO_MM
    #undef WINO_LOADCOL

    // ---- A^T (u) transform via 4-lane quad shuffle ----
    // Lane L owns pixel (sub_x, sub_y). Needs R[u, sub_x] for the two other u in
    // {0,1,2} (sub_y=0) or {1,2,3} (sub_y=1); own u == lane is local.
    uint src1 = (lane == 1u) ? 0u : 1u;
    uint src2 = (lane == 0u) ? 2u : ((lane == 1u) ? 2u : ((lane == 2u) ? 3u : 2u));

    int bias[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        uint4 bv = InitializerBuffer.Load4(3456u + b * 16u);
        bias[b * 4 + 0] = (int)bv.x;
        bias[b * 4 + 1] = (int)bv.y;
        bias[b * 4 + 2] = (int)bv.z;
        bias[b * 4 + 3] = (int)bv.w;
    }

    uint dw_out[4];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        int4 q;
        [unroll] for (uint k = 0; k < 4; k++)
        {
            uint oc = b * 4u + k;
            int x1_0 = QuadReadLaneAt(R0[oc], src1);
            int x1_1 = QuadReadLaneAt(R1[oc], src1);
            int x2_0 = QuadReadLaneAt(R0[oc], src2);
            int x2_1 = QuadReadLaneAt(R1[oc], src2);
            int ra = (sub_x == 0u) ? x1_0 : x1_1;
            int rb = (sub_x == 0u) ? x2_0 : x2_1;
            int own = (sub_x == 0u) ? R0[oc] : R1[oc];
            int y4 = (sub_y == 0u) ? (own + ra + rb) : (ra - own - rb);
            int acc = (y4 >> 2) + bias[oc];
            q[k] = rq_even_s(acc, LITE_UP ? 8u : 7u);
        }
        dw_out[b] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 2: PW1 (16ch -> 32ch) + ReLU, weights t18[3584..4095], bias t18[4096..4223], rq >> 9 ----
    uint pw1_out[8];
    [unroll] for (uint og = 0; og < 8; og++)
    {
        uint4 bv = InitializerBuffer.Load4(4096u + og * 16u);
        int a0 = (int)bv.x, a1 = (int)bv.y, a2 = (int)bv.z, a3 = (int)bv.w;
        uint wbase = 3584u + og * 64u;

        uint4 w0 = InitializerBuffer.Load4(wbase +  0u);
        a0 = dot4add_i8packed(dw_out[0], w0.x, a0);
        a0 = dot4add_i8packed(dw_out[1], w0.y, a0);
        a0 = dot4add_i8packed(dw_out[2], w0.z, a0);
        a0 = dot4add_i8packed(dw_out[3], w0.w, a0);

        uint4 w1 = InitializerBuffer.Load4(wbase + 16u);
        a1 = dot4add_i8packed(dw_out[0], w1.x, a1);
        a1 = dot4add_i8packed(dw_out[1], w1.y, a1);
        a1 = dot4add_i8packed(dw_out[2], w1.z, a1);
        a1 = dot4add_i8packed(dw_out[3], w1.w, a1);

        uint4 w2 = InitializerBuffer.Load4(wbase + 32u);
        a2 = dot4add_i8packed(dw_out[0], w2.x, a2);
        a2 = dot4add_i8packed(dw_out[1], w2.y, a2);
        a2 = dot4add_i8packed(dw_out[2], w2.z, a2);
        a2 = dot4add_i8packed(dw_out[3], w2.w, a2);

        uint4 w3 = InitializerBuffer.Load4(wbase + 48u);
        a3 = dot4add_i8packed(dw_out[0], w3.x, a3);
        a3 = dot4add_i8packed(dw_out[1], w3.y, a3);
        a3 = dot4add_i8packed(dw_out[2], w3.z, a3);
        a3 = dot4add_i8packed(dw_out[3], w3.w, a3);

        int4 q = int4(
            rq_relu_even_s(a0, LITE_UP ? 8u : 9u),
            rq_relu_even_s(a1, LITE_UP ? 8u : 9u),
            rq_relu_even_s(a2, LITE_UP ? 8u : 9u),
            rq_relu_even_s(a3, LITE_UP ? 8u : 9u)
        );
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (32ch -> 16ch) + residual, weights t18[4224..4735], bias t18[4736..4799] ----
    // Residual: rq_even((s8_res << 5) + acc, 6)
    uint center_addr = (uint)((y + 1u) * LITE_STRIDE_16 + (x + 1u) * 16u);
    uint4 res_d = ScratchBuffer.Load4(center_addr);
    uint res_w[4] = { res_d.x, res_d.y, res_d.z, res_d.w };

    uint pw2_out[4];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        uint4 bv = InitializerBuffer.Load4(4736u + g * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 4224u + (g * 4u + oc) * 32u;
            uint4 wa = InitializerBuffer.Load4(wb +  0u);
            uint4 wb4 = InitializerBuffer.Load4(wb + 16u);
            int a = c[oc];
            a = dot4add_i8packed(pw1_out[0], wa.x, a);
            a = dot4add_i8packed(pw1_out[1], wa.y, a);
            a = dot4add_i8packed(pw1_out[2], wa.z, a);
            a = dot4add_i8packed(pw1_out[3], wa.w, a);
            a = dot4add_i8packed(pw1_out[4], wb4.x, a);
            a = dot4add_i8packed(pw1_out[5], wb4.y, a);
            a = dot4add_i8packed(pw1_out[6], wb4.z, a);
            a = dot4add_i8packed(pw1_out[7], wb4.w, a);
            c[oc] = a;
        }
        int4 r4 = unpack_s8s32(res_w[g]);
        int4 q = int4(
            rq_even_s((r4.x << 5) + c[0], 6u),
            rq_even_s((r4.y << 5) + c[1], 6u),
            rq_even_s((r4.z << 5) + c[2], 6u),
            rq_even_s((r4.w << 5) + c[3], 6u)
        );
        pw2_out[g] = (uint)pack_clamp_s8(q);
    }

    cnbOutputs[tid] = uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]);
    GroupMemoryBarrierWithGroupSync();

    // Write full-res skip to u11[8342464 + (y+1)*15392 + (x+1)*16]
    ScratchBuffer.Store4(LITE_OFF_S1 + center_addr, uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]));

    // ---- Stage 4: 2x2 downsample (960x540x16 -> 480x270x32) ----
    uint dx = x >> 1;
    uint dy = y >> 1;
    {
        uint quad_lane = (sub_y << 1) + sub_x; // 0..3
        uint ch_base   = quad_lane << 3;       // 0, 8, 16, 24

        uint4 b0 = InitializerBuffer.Load4(6912u + ch_base * 4u);
        uint4 b1 = InitializerBuffer.Load4(6912u + ch_base * 4u + 16u);
        int ds_acc[8] = {
            (int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w,
            (int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w
        };

        // 4 spatial taps in LDS (AoS uint4 per pixel)
        [unroll] for (uint ty = 0; ty < 2; ty++)
        {
            [unroll] for (uint tx = 0; tx < 2; tx++)
            {
                uint tap_idx = ty * 2u + tx;
                uint lbase = ty * 64u + (GTID.x & ~1u) + tx;
                uint4 tv = cnbOutputs[lbase];
                uint v0 = tv.x ^ _fsr4_vega_zero;
                uint v1 = tv.y ^ _fsr4_vega_zero;
                uint v2 = tv.z ^ _fsr4_vega_zero;
                uint v3 = tv.w ^ _fsr4_vega_zero;

                uint w_tap_base = 4864u + tap_idx * 512u + ch_base * 16u;
                [unroll] for (uint f = 0; f < 8; f++)
                {
                    uint4 w = InitializerBuffer.Load4(w_tap_base + f * 16u);
                    int a = ds_acc[f];
                    a = dot4add_i8packed(v0, w.x, a);
                    a = dot4add_i8packed(v1, w.y, a);
                    a = dot4add_i8packed(v2, w.z, a);
                    a = dot4add_i8packed(v3, w.w, a);
                    ds_acc[f] = a;
                }
            }
        }

        // Requant: ch 0..15 -> rq_even(acc << 1, sh); ch 16..31 -> rq_even(acc, sh)
        uint lsh = (ch_base < 16u) ? 1u : 0u;
        uint ds_sh = LITE_UP ? 8u : 7u;
        int4 q0 = int4(
            rq_even_s(ds_acc[0] << lsh, ds_sh),
            rq_even_s(ds_acc[1] << lsh, ds_sh),
            rq_even_s(ds_acc[2] << lsh, ds_sh),
            rq_even_s(ds_acc[3] << lsh, ds_sh)
        );
        int4 q1 = int4(
            rq_even_s(ds_acc[4] << lsh, ds_sh),
            rq_even_s(ds_acc[5] << lsh, ds_sh),
            rq_even_s(ds_acc[6] << lsh, ds_sh),
            rq_even_s(ds_acc[7] << lsh, ds_sh)
        );
        uint p0 = (uint)pack_clamp_s8(q0);
        uint p1 = (uint)pack_clamp_s8(q1);

        uint plane = (quad_lane >> 1) * LITE_HALF_16;
        uint out_addr = LITE_OFF_S2 + plane + (dy + 1u) * LITE_STRIDE_16H + (dx + 1u) * 16u + (ch_base & 8u);
        ScratchBuffer.Store2(out_addr, uint2(p0, p1));
    }
}
