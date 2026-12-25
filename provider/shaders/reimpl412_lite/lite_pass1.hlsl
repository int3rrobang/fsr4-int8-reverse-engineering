// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite pass1 kernel (ConvNeXtBlock 16ch + 2x2 downsample -> 32ch).
// All weights and biases are read dynamically from InitializerBuffer (t18); zero embedded weights.
// Vega-safe dot4 support via vega_dot4_fix.hlsli (FSR4_VEGA_DOT4_DYN / FSR4_VEGA_FP16_DOT4).
// Structural wins folded in (bit-exact, hardware-agnostic DP4A):
//   - AoS uint4 cnbOutputs[128] LDS layout (4x fewer LDS ops),
//   - drops redundant clamp() in rq_*_s (pack_clamp_s8 already saturates),
//   - unconditional Stage 1 3x3 loads (lite_pass0_post zero-pads the 1-px border + corner).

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

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// LDS tile: [gtid.y (0..1)][gtid.x>>2 (0..15)][sub_x (0..1)][sub_y (0..1)] = 128 uint4
groupshared uint4 cnbOutputs[128];

int rq_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    // pack_clamp_s8 saturates to [-128, 127] at every call site.
    return (v + half_m1 + ((v >> s) & 1)) >> s;
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    // pack_clamp_s8 handles upper saturation; only ReLU lower bound needed.
    return max(g >> s, 0);
}

[numthreads(64, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    FSR4_VEGA_ZERO_INIT(GID);
    uint quad_x = GTID.x >> 2;
    uint sub_x  = GTID.x & 1u;
    uint sub_y  = (GTID.x >> 1) & 1u;

#ifdef CHECKER_TILE
    // V5 checkerboard mode 3: tile = 32x32 working-plane px (16x16 half-res
    // cells = 64x64 output px). GID.x = active tile column, GID.y = tile row
    // * 8 + sub-row (8 groups of 4 rows cover one tile row).
    uint crow = GID.y >> 3;
    uint csub = GID.y & 7u;
    uint ctilex = (GID.x << 1) + ((CHECKER_PARITY ^ (crow & 1u)) & 1u);
    uint x = (ctilex << 5) + (quad_x << 1) + sub_x;
    uint y = (crow << 5) + (csub << 2) + (GTID.y << 1) + sub_y;
    if (y >= 540u * LITE_K) return;
#else
    uint x = (GID.x << 5) + (quad_x << 1) + sub_x;
    uint y = (GID.y << 2) + (GTID.y << 1) + sub_y;
#endif

    // ---- Stage 1: DW 3x3 (16ch -> 16ch), weights t18[1152..3455], bias t18[3456..3519], rq >> 7 ----
    int acc[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        uint4 bv = InitializerBuffer.Load4(3456u + b * 16u);
        acc[b * 4 + 0] = (int)bv.x;
        acc[b * 4 + 1] = (int)bv.y;
        acc[b * 4 + 2] = (int)bv.z;
        acc[b * 4 + 3] = (int)bv.w;
    }

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            // lite_pass0_post zero-pads the 1-pixel border (incl. corner y+1,x+1).
            uint in_addr = (y + ky) * LITE_STRIDE_16 + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(in_addr);
            uint tap_base = 1152u + (ky * 3u + kx) * 256u;

            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint4 w = InitializerBuffer.Load4(tap_base + oc * 16u);
                int a = acc[oc];
                a = FSR4_DOT4_I8_BOTH(d.x, w.x, a);
                a = FSR4_DOT4_I8_BOTH(d.y, w.y, a);
                a = FSR4_DOT4_I8_BOTH(d.z, w.z, a);
                a = FSR4_DOT4_I8_BOTH(d.w, w.w, a);
                acc[oc] = a;
            }
        }
    }

    uint dw_out[4];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s(acc[i * 4 + 0], LITE_UP ? 8u : 7u),
            rq_even_s(acc[i * 4 + 1], LITE_UP ? 8u : 7u),
            rq_even_s(acc[i * 4 + 2], LITE_UP ? 8u : 7u),
            rq_even_s(acc[i * 4 + 3], LITE_UP ? 8u : 7u)
        );
        dw_out[i] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 2: PW1 (16ch -> 32ch) + ReLU, weights t18[3584..4095], bias t18[4096..4223], rq >> 9 ----
    uint pw1_out[8];
    [unroll] for (uint og = 0; og < 8; og++)
    {
        uint4 bv = InitializerBuffer.Load4(4096u + og * 16u);
        int a0 = (int)bv.x, a1 = (int)bv.y, a2 = (int)bv.z, a3 = (int)bv.w;
        uint wbase = 3584u + og * 64u;

        uint4 w0 = InitializerBuffer.Load4(wbase +  0u);
        a0 = FSR4_DOT4_I8_BOTH(dw_out[0], w0.x, a0);
        a0 = FSR4_DOT4_I8_BOTH(dw_out[1], w0.y, a0);
        a0 = FSR4_DOT4_I8_BOTH(dw_out[2], w0.z, a0);
        a0 = FSR4_DOT4_I8_BOTH(dw_out[3], w0.w, a0);

        uint4 w1 = InitializerBuffer.Load4(wbase + 16u);
        a1 = FSR4_DOT4_I8_BOTH(dw_out[0], w1.x, a1);
        a1 = FSR4_DOT4_I8_BOTH(dw_out[1], w1.y, a1);
        a1 = FSR4_DOT4_I8_BOTH(dw_out[2], w1.z, a1);
        a1 = FSR4_DOT4_I8_BOTH(dw_out[3], w1.w, a1);

        uint4 w2 = InitializerBuffer.Load4(wbase + 32u);
        a2 = FSR4_DOT4_I8_BOTH(dw_out[0], w2.x, a2);
        a2 = FSR4_DOT4_I8_BOTH(dw_out[1], w2.y, a2);
        a2 = FSR4_DOT4_I8_BOTH(dw_out[2], w2.z, a2);
        a2 = FSR4_DOT4_I8_BOTH(dw_out[3], w2.w, a2);

        uint4 w3 = InitializerBuffer.Load4(wbase + 48u);
        a3 = FSR4_DOT4_I8_BOTH(dw_out[0], w3.x, a3);
        a3 = FSR4_DOT4_I8_BOTH(dw_out[1], w3.y, a3);
        a3 = FSR4_DOT4_I8_BOTH(dw_out[2], w3.z, a3);
        a3 = FSR4_DOT4_I8_BOTH(dw_out[3], w3.w, a3);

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
    uint center_addr = (y + 1u) * LITE_STRIDE_16 + (x + 1u) * 16u;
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
            a = FSR4_DOT4_I8_BOTH(pw1_out[0], wa.x, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[1], wa.y, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[2], wa.z, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[3], wa.w, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[4], wb4.x, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[5], wb4.y, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[6], wb4.z, a);
            a = FSR4_DOT4_I8_BOTH(pw1_out[7], wb4.w, a);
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

    // Store to LDS for 2x2 downsample (AoS uint4 per pixel)
    uint lds_pix = GTID.y * 64u + quad_x * 4u + sub_x * 2u + sub_y;
    cnbOutputs[lds_pix] = uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]);

    GroupMemoryBarrierWithGroupSync();

    // Write full-res skip to u11[LITE_OFF_S1 + (y+1)*stride + (x+1)*16]
    // Dispatch ceil(workW/32) x ceil(workH/4) always stays within 960k x 540k
    // since 960 % 32 == 0 and 540 % 4 == 0.
    ScratchBuffer.Store4(LITE_OFF_S1 + center_addr, uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]));

    // ---- Stage 4: 2x2 downsample (960k x 540k x 16 -> 480k x 270k x 32) ----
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

        // 4 spatial taps in LDS: (0,0)->+0, (1,0)->+512, (0,1)->+1024, (1,1)->+1536
        [unroll] for (uint ty = 0; ty < 2; ty++)
        {
            [unroll] for (uint tx = 0; tx < 2; tx++)
            {
                uint tap_idx = ty * 2u + tx;
                uint lbase = GTID.y * 64u + quad_x * 4u + tx * 2u + ty;
                uint4 tv = cnbOutputs[lbase];

                uint w_tap_base = 4864u + tap_idx * 512u + ch_base * 16u;
                [unroll] for (uint f = 0; f < 8; f++)
                {
                    uint4 w = InitializerBuffer.Load4(w_tap_base + f * 16u);
                    int a = ds_acc[f];
                    a = FSR4_DOT4_I8_BOTH(tv.x, w.x, a);
                    a = FSR4_DOT4_I8_BOTH(tv.y, w.y, a);
                    a = FSR4_DOT4_I8_BOTH(tv.z, w.z, a);
                    a = FSR4_DOT4_I8_BOTH(tv.w, w.w, a);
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
