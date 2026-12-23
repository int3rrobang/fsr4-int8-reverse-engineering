// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite 1080p lite_pass3 kernel with Winograd F(2x2, 3x3) Stage-1
// convolution (dense 16->16 3x3).  Bit-exact integer Winograd (see
// gen_t18_winograd.py): U4 = 4*G g G^T (int), V = Bt d Bt^T (int),
// M4 = V.U4 (exact int in f32 FMA), Y4 = A^T M4 A = 4*conv, Y = Y4 >> 2.
//
// Thread mapping: numthreads(32,4,1) x dispatch(15,68) = 130,560 threads.
// Hardware quads are 2x2 in (GTID.x&1, GTID.y&1): each quad = one 2x2 pixel
// tile, quad lane u = (sub_y<<1)|sub_x = Winograd row.  The last group row
// (2 pixel rows) is masked after the LDS table staging barrier.
// The 16 KB U4 table is staged into LDS once per group (8 uint4/thread) and
// read via scalarized dword LDS loads; A^T transform via QuadReadLaneAt.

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
#define WINO_PASS2 (T18_WINO + 16384u)
#define WINO_PASS3 (T18_WINO + 32768u)
#define WINO_TABLE WINO_PASS3
#define WINO_BIAS 16256u
#define WINO_RQSH (LITE_UP ? 9u : 8u)
#define WINO_IN_BASE 0u

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// 16 KB LDS: Winograd U4 table [v][oc][g][u] during Stage 1.
groupshared uint4 winoW[1024];

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    return clamp((v + half_m1 + ((v >> s) & 1)) >> s, -128, 127);
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    return clamp(g >> s, 0, 127);
}

[numthreads(32, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass3(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    FSR4_VEGA_ZERO_INIT(GID);
    // Hardware-quad mapping: group = 32 px wide x 4 px high (128 threads).
    uint sub_x  = GTID.x & 1u;
    uint sub_y  = GTID.y & 1u;
    uint lane   = (sub_y << 1) | sub_x;
    uint quad_x = GTID.x >> 1;
    uint quad_y = GTID.y >> 1;
    uint x0 = (GID.x << 5) + (quad_x << 1);
    uint y0 = (GID.y << 2) + (quad_y << 1);
    uint x = x0 + sub_x;
    uint y = y0 + sub_y;

    // Stage the 16 KB Winograd U4 table into LDS (8 uint4 loads per thread).
    uint tid = GTID.y * 32u + GTID.x;
    [unroll] for (uint li = 0; li < 8; li++)
        winoW[li * 128u + tid] = InitializerBuffer.Load4(WINO_TABLE + (li * 128u + tid) * 16u);
    GroupMemoryBarrierWithGroupSync();
    if (y0 >= 270u * LITE_K)
        return;

    // ---- Stage 1: Winograd F(2x2,3x3) dense 16->16 3x3 (weights t18[1152..3455]) ----
    // Thread's Winograd row u = lane; rows (rowA, rowB) and signs give (Bt d)[u].
    uint u = lane;
    uint rowA = (u == 0u) ? 0u : 1u;
    uint rowB = (u == 3u) ? 3u : 2u;
    float sA = (u == 2u) ? -1.0 : 1.0;
    float sB = (u == 1u || u == 2u) ? 1.0 : -1.0;

    // Column-on-demand input transform to keep VGPRs low (2 waves/SIMD):
    //   load col 1,2 -> t1,t2; v=1,2; load col 0 -> t0; v=0; load col 3 -> t3; v=3.
    uint addrA = (WINO_IN_BASE + (y0 + rowA) * LITE_STRIDE_16H + x0 * 16u);
    uint addrB = (WINO_IN_BASE + (y0 + rowB) * LITE_STRIDE_16H + x0 * 16u);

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
    [unroll] for (uint oc = 0; oc < 16; oc++) \
    { \
        uint widx = ((VV) * 16u + oc) * 16u + u; \
        float4 w0 = asfloat(winoW[widx +  0u]); \
        float4 w1 = asfloat(winoW[widx +  4u]); \
        float4 w2 = asfloat(winoW[widx +  8u]); \
        float4 w3 = asfloat(winoW[widx + 12u]); \
        float m = 0.0; \
        m = mad(V0.x, w0.x, m); m = mad(V0.y, w0.y, m); m = mad(V0.z, w0.z, m); m = mad(V0.w, w0.w, m); \
        m = mad(V1.x, w1.x, m); m = mad(V1.y, w1.y, m); m = mad(V1.z, w1.z, m); m = mad(V1.w, w1.w, m); \
        m = mad(V2.x, w2.x, m); m = mad(V2.y, w2.y, m); m = mad(V2.z, w2.z, m); m = mad(V2.w, w2.w, m); \
        m = mad(V3.x, w3.x, m); m = mad(V3.y, w3.y, m); m = mad(V3.z, w3.z, m); m = mad(V3.w, w3.w, m); \
        int mi = (int)m; \
        FOLD \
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
        uint4 bv = InitializerBuffer.Load4(WINO_BIAS + b * 16u);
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
            q[k] = rq_even_s(acc, WINO_RQSH);
        }
        dw_out[b] = (uint)pack_clamp_s8(q);
    }

    uint feat[8];
    feat[0] = dw_out[0];
    feat[1] = dw_out[1];
    feat[2] = dw_out[2];
    feat[3] = dw_out[3];
    // Passthrough ch 16..31 from u11[2097664]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_lo = ScratchBuffer.Load4(0u + center_off);
    uint4 center_hi = ScratchBuffer.Load4(LITE_HALF_16 + center_off);
    feat[4] = center_hi.x;
    feat[5] = center_hi.y;
    feat[6] = center_hi.z;
    feat[7] = center_hi.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, weights t18[16384..18431], bias t18[18432..18687], rq >> 7 ----
    uint pw1_out[16];
    [unroll] for (uint og = 0; og < 16; og++)
    {
        uint4 bv = InitializerBuffer.Load4(18432u + og * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 16384u + (og * 4u + oc) * 32u;
            uint4 wa = InitializerBuffer.Load4(wb +  0u);
            uint4 wb4 = InitializerBuffer.Load4(wb + 16u);
            int a = c[oc];
            a = dot4add_i8packed(feat[0], wa.x, a);
            a = dot4add_i8packed(feat[1], wa.y, a);
            a = dot4add_i8packed(feat[2], wa.z, a);
            a = dot4add_i8packed(feat[3], wa.w, a);
            a = dot4add_i8packed(feat[4], wb4.x, a);
            a = dot4add_i8packed(feat[5], wb4.y, a);
            a = dot4add_i8packed(feat[6], wb4.z, a);
            a = dot4add_i8packed(feat[7], wb4.w, a);
            c[oc] = a;
        }
        int4 q = int4(
            rq_relu_even_s(c[0], 7u),
            rq_relu_even_s(c[1], 7u),
            rq_relu_even_s(c[2], 7u),
            rq_relu_even_s(c[3], 7u)
        );
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, weights t18[18688..20735], bias t18[20736..20863] ----
    // Residual:
    //   ch  0..15: rq_even((s8_res << 6) + acc, 6)
    //   ch 16..31: rq_even((s8_res << 7) + acc, 6)
    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint pw2_out[8];
    [unroll] for (uint g = 0; g < 8; g++)
    {
        uint4 bv = InitializerBuffer.Load4(20736u + g * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 18688u + (g * 4u + oc) * 64u;
            int a = c[oc];
            [unroll] for (uint k = 0; k < 4; k++)
            {
                uint4 w = InitializerBuffer.Load4(wb + k * 16u);
                a = dot4add_i8packed(pw1_out[k * 4 + 0], w.x, a);
                a = dot4add_i8packed(pw1_out[k * 4 + 1], w.y, a);
                a = dot4add_i8packed(pw1_out[k * 4 + 2], w.z, a);
                a = dot4add_i8packed(pw1_out[k * 4 + 3], w.w, a);
            }
            c[oc] = a;
        }
        int4 r4 = unpack_s8s32(res_arr[g]);
        uint rsh = (g < 4u) ? 6u : 7u;
        uint pw2_sh = LITE_UP ? 7u : 6u;
        int4 q = int4(
            rq_even_s((r4.x << rsh) + c[0], pw2_sh),
            rq_even_s((r4.y << rsh) + c[1], pw2_sh),
            rq_even_s((r4.z << rsh) + c[2], pw2_sh),
            rq_even_s((r4.w << rsh) + c[3], pw2_sh)
        );
        pw2_out[g] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 4: 2x2 CT2D upsample (480x270x32 -> 960x540x16) + skip from u11[8342464] ----
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= sx || y >= sy)
        return;

    uint4 ct_b0 = InitializerBuffer.Load4(22912u +  0u);
    uint4 ct_b1 = InitializerBuffer.Load4(22912u + 16u);
    uint4 ct_b2 = InitializerBuffer.Load4(22912u + 32u);
    uint4 ct_b3 = InitializerBuffer.Load4(22912u + 48u);
    int ct_bias[16] = {
        (int)ct_b0.x, (int)ct_b0.y, (int)ct_b0.z, (int)ct_b0.w,
        (int)ct_b1.x, (int)ct_b1.y, (int)ct_b1.z, (int)ct_b1.w,
        (int)ct_b2.x, (int)ct_b2.y, (int)ct_b2.z, (int)ct_b2.w,
        (int)ct_b3.x, (int)ct_b3.y, (int)ct_b3.z, (int)ct_b3.w
    };

    [unroll] for (uint uy = 0; uy < 2; uy++)
    {
        [unroll] for (uint ux = 0; ux < 2; ux++)
        {
            uint ox = (x << 1) + ux;
            uint oy = (y << 1) + uy;
            uint plane_off = (oy + 1u) * LITE_STRIDE_16 + (ox + 1u) * 16u;
            uint4 skip_d = ScratchBuffer.Load4(LITE_OFF_S1 + plane_off);
            uint skip_arr[4] = { skip_d.x, skip_d.y, skip_d.z, skip_d.w };

            uint w_sub_base = 20864u + uy * 1024u + ux * 512u;
            uint out_w[4];
            [unroll] for (uint g = 0; g < 4; g++)
            {
                int c[4];
                [unroll] for (uint oc = 0; oc < 4; oc++)
                {
                    uint ch = g * 4u + oc;
                    uint wb = w_sub_base + ch * 32u;
                    uint4 wa = InitializerBuffer.Load4(wb +  0u);
                    uint4 wb4 = InitializerBuffer.Load4(wb + 16u);
                    int a = ct_bias[ch];
                    a = dot4add_i8packed(pw2_out[0], wa.x, a);
                    a = dot4add_i8packed(pw2_out[1], wa.y, a);
                    a = dot4add_i8packed(pw2_out[2], wa.z, a);
                    a = dot4add_i8packed(pw2_out[3], wa.w, a);
                    a = dot4add_i8packed(pw2_out[4], wb4.x, a);
                    a = dot4add_i8packed(pw2_out[5], wb4.y, a);
                    a = dot4add_i8packed(pw2_out[6], wb4.z, a);
                    a = dot4add_i8packed(pw2_out[7], wb4.w, a);
                    c[oc] = a;
                }
                int4 s4 = unpack_s8s32(skip_arr[g]);
                uint sk_sh = LITE_UP ? 7u : 8u;
                int4 q = int4(
                    rq_even_s((s4.x << sk_sh) + c[0], 8u),
                    rq_even_s((s4.y << sk_sh) + c[1], 8u),
                    rq_even_s((s4.z << sk_sh) + c[2], 8u),
                    rq_even_s((s4.w << sk_sh) + c[3], 8u)
                );
                out_w[g] = (uint)pack_clamp_s8(q);
            }
            ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
        }
    }
}
