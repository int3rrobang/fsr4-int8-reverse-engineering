// SPDX-License-Identifier: MIT
// Vega/GCN5 (gfx902) exact FP32-matmul FSR 4.1.2 Lite pass2 kernel (FasterNetBlock 32ch @ 480k x 270k).
// Reads u11[LITE_OFF_S2] (ch 0..15) & u11[LITE_OFF_S3] (ch 16..31), writes u11[0] & u11[LITE_HALF_16].
// Zero dot4AddPacked calls; uses host-expanded FP32 t18 weights (T18_F32=131072, T18_B32=262144).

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
#define T18_F32 131072u
#define T18_B32 262144u
RWByteAddressBuffer ScratchBuffer : register(u11);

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

#ifdef CHECKER_TILE
[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                                       uint3 gtid : SV_GroupThreadID)
#else
[numthreads(32, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
#endif
{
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

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[LITE_OFF_S2], weights t18[7040..9343], bias t18[9344..9407], rq >> 8 ----
    float s1_acc[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        float4 bv = ldb4(9344u + b * 16u);
        s1_acc[b * 4 + 0] = bv.x;
        s1_acc[b * 4 + 1] = bv.y;
        s1_acc[b * 4 + 2] = bv.z;
        s1_acc[b * 4 + 3] = bv.w;
    }

    uint4 center_lo = uint4(0, 0, 0, 0);
    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint tap = ky * 3u + kx;
            uint addr = LITE_OFF_S2 + (y + ky) * LITE_STRIDE_16H + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(addr);
            if (ky == 1u && kx == 1u)
                center_lo = d;

            float4 df0 = s8x4_to_f4(d.x);
            float4 df1 = s8x4_to_f4(d.y);
            float4 df2 = s8x4_to_f4(d.z);
            float4 df3 = s8x4_to_f4(d.w);

            uint wbase = 7040u + tap * 256u;
            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint fb = T18_F32 + (wbase + oc * 16u) * 4u;
                float4 w0 = asfloat(InitializerBuffer.Load4(fb +  0u));
                float4 w1 = asfloat(InitializerBuffer.Load4(fb + 16u));
                float4 w2 = asfloat(InitializerBuffer.Load4(fb + 32u));
                float4 w3 = asfloat(InitializerBuffer.Load4(fb + 48u));
                float a = s1_acc[oc];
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
                s1_acc[oc] = a;
            }
        }
    }

    uint feat[8];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s((int)s1_acc[i * 4 + 0], 8u),
            rq_even_s((int)s1_acc[i * 4 + 1], 8u),
            rq_even_s((int)s1_acc[i * 4 + 2], 8u),
            rq_even_s((int)s1_acc[i * 4 + 3], 8u)
        );
        feat[i] = (uint)pack_clamp_s8(q);
    }

    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_hi = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    feat[4] = center_hi.x;
    feat[5] = center_hi.y;
    feat[6] = center_hi.z;
    feat[7] = center_hi.w;

    // ---- Stage 2: PW1 (32ch -> 64ch) + ReLU, weights t18[9472..11519], bias t18[11520..11775], rq >> 8 ----
    float4 ff[8];
    [unroll] for (uint i = 0; i < 8; i++)
        ff[i] = s8x4_to_f4(feat[i]);

    uint pw1_out[16];
    [unroll] for (uint og = 0; og < 16; og++)
    {
        float4 bv = ldb4(11520u + og * 16u);
        float cc[4] = { bv.x, bv.y, bv.z, bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint row = og * 4u + oc;
            uint fb = T18_F32 + (9472u + row * 32u) * 4u;
            float a = cc[oc];
            [unroll] for (uint k = 0; k < 8; k++)
            {
                float4 w = asfloat(InitializerBuffer.Load4(fb + k * 16u));
                float4 f = ff[k];
                a = mad(f.x, w.x, a);
                a = mad(f.y, w.y, a);
                a = mad(f.z, w.z, a);
                a = mad(f.w, w.w, a);
            }
            cc[oc] = a;
        }
        int4 q = int4(
            rq_relu_even_s((int)cc[0], 8u),
            rq_relu_even_s((int)cc[1], 8u),
            rq_relu_even_s((int)cc[2], 8u),
            rq_relu_even_s((int)cc[3], 8u)
        );
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, weights t18[11776..13823], bias t18[13824..13951] ----
    float4 pf[16];
    [unroll] for (uint i = 0; i < 16; i++)
        pf[i] = s8x4_to_f4(pw1_out[i]);

    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint out_lo[4];
    uint out_hi[4];

    [unroll] for (uint g = 0; g < 8; g++)
    {
        float4 bv = ldb4(13824u + g * 16u);
        float cc[4] = { bv.x, bv.y, bv.z, bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint row = g * 4u + oc;
            uint fb = T18_F32 + (11776u + row * 64u) * 4u;
            float a = cc[oc];
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float4 w = asfloat(InitializerBuffer.Load4(fb + k * 16u));
                float4 f = pf[k];
                a = mad(f.x, w.x, a);
                a = mad(f.y, w.y, a);
                a = mad(f.z, w.z, a);
                a = mad(f.w, w.w, a);
            }
            cc[oc] = a;
        }
        int4 r4 = unpack_s8s32(res_arr[g]);
        uint acc_sh = (g < 4u) ? 1u : 0u;
        int4 q = int4(
            rq_even_s(((int)cc[0] << acc_sh) + (r4.x << 6), 7u),
            rq_even_s(((int)cc[1] << acc_sh) + (r4.y << 6), 7u),
            rq_even_s(((int)cc[2] << acc_sh) + (r4.z << 6), 7u),
            rq_even_s(((int)cc[3] << acc_sh) + (r4.w << 6), 7u)
        );
        uint packed = (uint)pack_clamp_s8(q);
        if (g < 4u) out_lo[g] = packed;
        else out_hi[g - 4u] = packed;
    }

    ScratchBuffer.Store4(center_off, uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]));
    ScratchBuffer.Store4(LITE_HALF_16 + center_off, uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]));
}
