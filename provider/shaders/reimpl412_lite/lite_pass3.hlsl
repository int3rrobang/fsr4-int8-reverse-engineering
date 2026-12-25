// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite pass3 kernel (FasterNetBlock 32ch @ 480k x 270k + 2x2 CT2D upsample -> 960k x 540k x 16ch + skip).
// Reads u11[0] & u11[LITE_HALF_16] (480k x 270k x 32ch) and skip u11[LITE_OFF_S1], writes u11[LITE_OFF_S2].
// All weights and biases are read dynamically from InitializerBuffer (t18); zero embedded weights.
// Structural wins folded in (bit-exact, hardware-agnostic DP4A):
//   - numthreads(32,2,1) x dispatch(15k, 135k) eliminates 6.25% idle tail lanes,
//   - hoists tensorSizes[4] guard to entry (no mid-shader branch split),
//   - [unroll] PW1/PW2 loops keep feature arrays in registers,
//   - drops redundant clamp() in rq_*_s (pack_clamp_s8 already saturates).

#include "../vega_dot4_fix.hlsli"
#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#ifndef CHECKER_PARITY
#define CHECKER_PARITY 0
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_32 ((480u * LITE_K + 2u) * 32u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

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

#ifdef CHECKER_TILE
[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass3(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                                       uint3 gtid : SV_GroupThreadID)
#else
[numthreads(32, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass3(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
#endif
{
    FSR4_VEGA_ZERO_INIT(gid);
#ifdef CHECKER_TILE
    // V5 checkerboard mode 3: tile = 16x16 cells of the 480x270 plane
    // (32x32 working-plane px = 64x64 output px). GID.x = active tile column,
    // GID.y = tile row * 4 + sub-row (4 groups of 4 rows cover one tile row).
    uint crow = gid.y >> 2;
    uint csub = gid.y & 3u;
    uint ctilex = (gid.x << 1) + ((CHECKER_PARITY ^ (crow & 1u)) & 1u);
    uint x = (ctilex << 4) + gtid.x;
    uint y = (crow << 4) + (csub << 2) + gtid.y;
#else
    uint x = dtid.x;
    uint y = dtid.y;
#endif
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y >= 270u * LITE_K || x >= sx || y >= sy)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[0], weights t18[13952..16255], bias t18[16256..16319], rq >> 8 ----
    int s1_acc[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        uint4 bv = InitializerBuffer.Load4(16256u + b * 16u);
        s1_acc[b * 4 + 0] = (int)bv.x;
        s1_acc[b * 4 + 1] = (int)bv.y;
        s1_acc[b * 4 + 2] = (int)bv.z;
        s1_acc[b * 4 + 3] = (int)bv.w;
    }

    uint4 center_lo = uint4(0, 0, 0, 0);
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint tap = ky * 3u + kx;
            uint addr = (y + ky) * LITE_STRIDE_16H + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(addr);
            if (ky == 1u && kx == 1u)
                center_lo = d;

            uint wbase = 13952u + tap * 256u;
            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint4 w = InitializerBuffer.Load4(wbase + oc * 16u);
                int a = s1_acc[oc];
                a = FSR4_DOT4_I8_BOTH(d.x, w.x, a);
                a = FSR4_DOT4_I8_BOTH(d.y, w.y, a);
                a = FSR4_DOT4_I8_BOTH(d.z, w.z, a);
                a = FSR4_DOT4_I8_BOTH(d.w, w.w, a);
                s1_acc[oc] = a;
            }
        }
    }

    uint feat[8];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s(s1_acc[i * 4 + 0], LITE_UP ? 9u : 8u),
            rq_even_s(s1_acc[i * 4 + 1], LITE_UP ? 9u : 8u),
            rq_even_s(s1_acc[i * 4 + 2], LITE_UP ? 9u : 8u),
            rq_even_s(s1_acc[i * 4 + 3], LITE_UP ? 9u : 8u)
        );
        feat[i] = (uint)pack_clamp_s8(q);
    }

    // Passthrough ch 16..31 from u11[LITE_HALF_16]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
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
            a = FSR4_DOT4_I8_BOTH(feat[0], wa.x, a);
            a = FSR4_DOT4_I8_BOTH(feat[1], wa.y, a);
            a = FSR4_DOT4_I8_BOTH(feat[2], wa.z, a);
            a = FSR4_DOT4_I8_BOTH(feat[3], wa.w, a);
            a = FSR4_DOT4_I8_BOTH(feat[4], wb4.x, a);
            a = FSR4_DOT4_I8_BOTH(feat[5], wb4.y, a);
            a = FSR4_DOT4_I8_BOTH(feat[6], wb4.z, a);
            a = FSR4_DOT4_I8_BOTH(feat[7], wb4.w, a);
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
                a = FSR4_DOT4_I8_BOTH(pw1_out[k * 4 + 0], w.x, a);
                a = FSR4_DOT4_I8_BOTH(pw1_out[k * 4 + 1], w.y, a);
                a = FSR4_DOT4_I8_BOTH(pw1_out[k * 4 + 2], w.z, a);
                a = FSR4_DOT4_I8_BOTH(pw1_out[k * 4 + 3], w.w, a);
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

    // ---- Stage 4: 2x2 CT2D upsample (480k x 270k x 32 -> 960k x 540k x 16) + skip from u11[LITE_OFF_S1] ----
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
                    a = FSR4_DOT4_I8_BOTH(pw2_out[0], wa.x, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[1], wa.y, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[2], wa.z, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[3], wa.w, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[4], wb4.x, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[5], wb4.y, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[6], wb4.z, a);
                    a = FSR4_DOT4_I8_BOTH(pw2_out[7], wb4.w, a);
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
