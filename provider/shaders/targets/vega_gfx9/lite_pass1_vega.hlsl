// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) exact FP32-matmul FSR 4.1.2 Lite pass1 kernel (ConvNeXtBlock 16ch + 2x2 downsample -> 32ch).
// All weights/biases come from the host-expanded 294,912 B float32 t18 initializer (T18_F32=131072, T18_B32=262144);
// every int8*int8 dot product is an integer with |v| <= 144*128*128 < 2^24, so
// float32 FMA accumulation is 100% bit-exact for all int8 inputs with zero dot4AddPacked calls.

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

#define T18_F32 131072u
#define T18_B32 262144u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// LDS tile: AoS uint4 per pixel, [gtid.y (0..1)][gtid.x>>2 (0..15)][sub_x (0..1)][sub_y (0..1)]
groupshared uint4 cnbOutputs[128];

float4 ldb4(uint i8off)
{
    return asfloat(InitializerBuffer.Load4(T18_B32 + i8off));
}

float4 s8x4_to_f4(uint p)
{
    return (float4)unpack_s8s32(p);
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

    // ---- Stage 1: DW 3x3 (16ch -> 16ch), weights t18[1152..3455], bias t18[3456..3519] ----
    float acc[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        float4 bv = ldb4(3456u + b * 16u);
        acc[b * 4 + 0] = bv.x;
        acc[b * 4 + 1] = bv.y;
        acc[b * 4 + 2] = bv.z;
        acc[b * 4 + 3] = bv.w;
    }

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            // lite_pass0_post zero-pads the 1-pixel border (incl. corner y+1,x+1).
            uint in_addr = (y + ky) * LITE_STRIDE_16 + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(in_addr);
            float4 df0 = s8x4_to_f4(d.x);
            float4 df1 = s8x4_to_f4(d.y);
            float4 df2 = s8x4_to_f4(d.z);
            float4 df3 = s8x4_to_f4(d.w);

            uint tap_base = 1152u + (ky * 3u + kx) * 256u;
            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint fb = T18_F32 + (tap_base + oc * 16u) * 4u;
                float4 w0 = asfloat(InitializerBuffer.Load4(fb +  0u));
                float4 w1 = asfloat(InitializerBuffer.Load4(fb + 16u));
                float4 w2 = asfloat(InitializerBuffer.Load4(fb + 32u));
                float4 w3 = asfloat(InitializerBuffer.Load4(fb + 48u));
                float a = acc[oc];
                a = mad(df0.x, w0.x, a);
                a = mad(df0.y, w0.y, a);
                a = mad(df0.z, w0.z, a);
                a = mad(df0.w, w0.w, a);
                a = mad(df1.x, w1.x, a);
                a = mad(df1.y, w1.y, a);
                a = mad(df1.z, w1.z, a);
                a = mad(df1.w, w1.w, a);
                a = mad(df2.x, w2.x, a);
                a = mad(df2.y, w2.y, a);
                a = mad(df2.z, w2.z, a);
                a = mad(df2.w, w2.w, a);
                a = mad(df3.x, w3.x, a);
                a = mad(df3.y, w3.y, a);
                a = mad(df3.z, w3.z, a);
                a = mad(df3.w, w3.w, a);
                acc[oc] = a;
            }
        }
    }

    uint dw_out[4];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s((int)acc[i * 4 + 0], LITE_UP ? 8u : 7u),
            rq_even_s((int)acc[i * 4 + 1], LITE_UP ? 8u : 7u),
            rq_even_s((int)acc[i * 4 + 2], LITE_UP ? 8u : 7u),
            rq_even_s((int)acc[i * 4 + 3], LITE_UP ? 8u : 7u)
        );
        dw_out[i] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 2: PW1 (16ch -> 32ch) + ReLU, weights t18[3584..4095], bias t18[4096..4223] ----
    float4 dwf[4];
    [unroll] for (uint i = 0; i < 4; i++)
        dwf[i] = s8x4_to_f4(dw_out[i]);

    uint pw1_out[8];
    [unroll] for (uint og = 0; og < 8; og++)
    {
        float4 bv = ldb4(4096u + og * 16u);
        float cc[4] = { bv.x, bv.y, bv.z, bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint row = og * 4u + oc;
            uint fb = T18_F32 + (3584u + row * 16u) * 4u;
            float a = cc[oc];
            [unroll] for (uint k = 0; k < 4; k++)
            {
                float4 w = asfloat(InitializerBuffer.Load4(fb + k * 16u));
                float4 f = dwf[k];
                a = mad(f.x, w.x, a);
                a = mad(f.y, w.y, a);
                a = mad(f.z, w.z, a);
                a = mad(f.w, w.w, a);
            }
            cc[oc] = a;
        }
        int4 q = int4(
            rq_relu_even_s((int)cc[0], LITE_UP ? 8u : 9u),
            rq_relu_even_s((int)cc[1], LITE_UP ? 8u : 9u),
            rq_relu_even_s((int)cc[2], LITE_UP ? 8u : 9u),
            rq_relu_even_s((int)cc[3], LITE_UP ? 8u : 9u)
        );
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (32ch -> 16ch) + residual, weights t18[4224..4735], bias t18[4736..4799] ----
    uint center_addr = (y + 1u) * LITE_STRIDE_16 + (x + 1u) * 16u;
    uint4 res_d = ScratchBuffer.Load4(center_addr);
    uint res_w[4] = { res_d.x, res_d.y, res_d.z, res_d.w };

    float4 pwf[8];
    [unroll] for (uint i = 0; i < 8; i++)
        pwf[i] = s8x4_to_f4(pw1_out[i]);

    uint pw2_out[4];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        float4 bv = ldb4(4736u + g * 16u);
        float cc[4] = { bv.x, bv.y, bv.z, bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint row = g * 4u + oc;
            uint fb = T18_F32 + (4224u + row * 32u) * 4u;
            float a = cc[oc];
            [unroll] for (uint k = 0; k < 8; k++)
            {
                float4 w = asfloat(InitializerBuffer.Load4(fb + k * 16u));
                float4 f = pwf[k];
                a = mad(f.x, w.x, a);
                a = mad(f.y, w.y, a);
                a = mad(f.z, w.z, a);
                a = mad(f.w, w.w, a);
            }
            cc[oc] = a;
        }
        int4 r4 = unpack_s8s32(res_w[g]);
        int4 q = int4(
            rq_even_s((r4.x << 5) + (int)cc[0], 6u),
            rq_even_s((r4.y << 5) + (int)cc[1], 6u),
            rq_even_s((r4.z << 5) + (int)cc[2], 6u),
            rq_even_s((r4.w << 5) + (int)cc[3], 6u)
        );
        pw2_out[g] = (uint)pack_clamp_s8(q);
    }

    uint lds_pix = GTID.y * 64u + quad_x * 4u + sub_x * 2u + sub_y;
    cnbOutputs[lds_pix] = uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]);

    GroupMemoryBarrierWithGroupSync();

    ScratchBuffer.Store4(LITE_OFF_S1 + center_addr, uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]));

    // ---- Stage 4: 2x2 downsample (960k x 540k x 16 -> 480k x 270k x 32) ----
    uint dx = x >> 1;
    uint dy = y >> 1;
    {
        uint quad_lane = (sub_y << 1) + sub_x;
        uint ch_base   = quad_lane << 3;

        float4 b0 = ldb4(6912u + ch_base * 4u);
        float4 b1 = ldb4(6912u + ch_base * 4u + 16u);
        float ds_acc[8] = {
            b0.x, b0.y, b0.z, b0.w,
            b1.x, b1.y, b1.z, b1.w
        };

        [unroll] for (uint ty = 0; ty < 2; ty++)
        {
            [unroll] for (uint tx = 0; tx < 2; tx++)
            {
                uint tap_idx = ty * 2u + tx;
                uint lbase = GTID.y * 64u + quad_x * 4u + tx * 2u + ty;
                uint4 tv = cnbOutputs[lbase];
                float4 vf0 = s8x4_to_f4(tv.x);
                float4 vf1 = s8x4_to_f4(tv.y);
                float4 vf2 = s8x4_to_f4(tv.z);
                float4 vf3 = s8x4_to_f4(tv.w);

                uint w_tap_base = 4864u + tap_idx * 512u + ch_base * 16u;
                [unroll] for (uint f = 0; f < 8; f++)
                {
                    uint fb = T18_F32 + (w_tap_base + f * 16u) * 4u;
                    float4 w0 = asfloat(InitializerBuffer.Load4(fb +  0u));
                    float4 w1 = asfloat(InitializerBuffer.Load4(fb + 16u));
                    float4 w2 = asfloat(InitializerBuffer.Load4(fb + 32u));
                    float4 w3 = asfloat(InitializerBuffer.Load4(fb + 48u));
                    float a = ds_acc[f];
                    a = mad(vf0.x, w0.x, a);
                    a = mad(vf0.y, w0.y, a);
                    a = mad(vf0.z, w0.z, a);
                    a = mad(vf0.w, w0.w, a);
                    a = mad(vf1.x, w1.x, a);
                    a = mad(vf1.y, w1.y, a);
                    a = mad(vf1.z, w1.z, a);
                    a = mad(vf1.w, w1.w, a);
                    a = mad(vf2.x, w2.x, a);
                    a = mad(vf2.y, w2.y, a);
                    a = mad(vf2.z, w2.z, a);
                    a = mad(vf2.w, w2.w, a);
                    a = mad(vf3.x, w3.x, a);
                    a = mad(vf3.y, w3.y, a);
                    a = mad(vf3.z, w3.z, a);
                    a = mad(vf3.w, w3.w, a);
                    ds_acc[f] = a;
                }
            }
        }

        uint lsh = (ch_base < 16u) ? 1u : 0u;
        uint ds_sh = LITE_UP ? 8u : 7u;
        int4 q0 = int4(
            rq_even_s(((int)ds_acc[0]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[1]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[2]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[3]) << lsh, ds_sh)
        );
        int4 q1 = int4(
            rq_even_s(((int)ds_acc[4]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[5]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[6]) << lsh, ds_sh),
            rq_even_s(((int)ds_acc[7]) << lsh, ds_sh)
        );
        uint p0 = (uint)pack_clamp_s8(q0);
        uint p1 = (uint)pack_clamp_s8(q1);

        uint plane = (quad_lane >> 1) * LITE_HALF_16;
        uint out_addr = LITE_OFF_S2 + plane + (dy + 1u) * LITE_STRIDE_16H + (dx + 1u) * 16u + (ch_base & 8u);
        ScratchBuffer.Store2(out_addr, uint2(p0, p1));
    }
}
