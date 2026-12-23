// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite 1080p pass2 kernel (FasterNetBlock 32ch @ 480x270).
// Reads u11[16684928] (ch 0..15) & u11[18782592] (ch 16..31), writes u11[0] & u11[2097664].
//
// EXACT optimization:
//  - numthreads(32,2,1) x dispatch(15,135) fills every wave64 lane exactly
//    (480x270 = 129,600 threads = 2,025 full waves, zero masked lanes),
//  - all dot4AddPacked operands are runtime-dynamic (loads / pack4x8), so the
//    Vega DYN XOR wrappers are dropped (audited safe by vega_dot4_dyn_dxil),
//  - PW1/PW2 loops are fully unrolled so pw1_out and the residual arrays stay
//    in registers instead of local-memory allocas (no alloca, no extra XORs).

#include "vega_dot4_fix.hlsli"
#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
// Hidden-channel count for PW1 (32->H) + PW2 (H->32). Must be a multiple of 4 and <= 64.
#ifndef LITE_HIDDEN
#define LITE_HIDDEN 64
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
    return clamp((v + half_m1 + ((v >> s) & 1)) >> s, -128, 127);
}

int rq_relu_even_s(int v, uint s)
{
    int half_m1 = int(1u << (s - 1u)) - 1;
    int g = v + half_m1 + ((v >> s) & 1);
    return clamp(g >> s, 0, 127);
}

[numthreads(32, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass2(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    FSR4_VEGA_ZERO_INIT(gid);
    uint x = dtid.x;
    uint y = dtid.y;
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y >= 270u * LITE_K || x >= sx || y >= sy)
        return;

    // ---- Stage 1: partial 3x3 on ch 0..15 from u11[16684928], weights t18[7040..9343], bias t18[9344..9407], rq >> 8 ----
    int s1_acc[16];
    [unroll] for (uint b = 0; b < 4; b++)
    {
        uint4 bv = InitializerBuffer.Load4(9344u + b * 16u);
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
            uint addr = LITE_OFF_S2 + (y + ky) * LITE_STRIDE_16H + (x + kx) * 16u;
            uint4 d = ScratchBuffer.Load4(addr);
            if (ky == 1u && kx == 1u)
                center_lo = d;

            uint wbase = 7040u + tap * 256u;
            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint4 w = InitializerBuffer.Load4(wbase + oc * 16u);
                int a = s1_acc[oc];
                a = dot4add_i8packed(d.x, w.x, a);
                a = dot4add_i8packed(d.y, w.y, a);
                a = dot4add_i8packed(d.z, w.z, a);
                a = dot4add_i8packed(d.w, w.w, a);
                s1_acc[oc] = a;
            }
        }
    }

    uint feat[8];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s(s1_acc[i * 4 + 0], 8u),
            rq_even_s(s1_acc[i * 4 + 1], 8u),
            rq_even_s(s1_acc[i * 4 + 2], 8u),
            rq_even_s(s1_acc[i * 4 + 3], 8u)
        );
        feat[i] = (uint)pack_clamp_s8(q);
    }

    // Passthrough ch 16..31 from u11[16684928 + 2097664]
    uint center_off = (y + 1u) * LITE_STRIDE_16H + (x + 1u) * 16u;
    uint4 center_hi = ScratchBuffer.Load4(LITE_OFF_S3 + center_off);
    feat[4] = center_hi.x;
    feat[5] = center_hi.y;
    feat[6] = center_hi.z;
    feat[7] = center_hi.w;

    // ---- Stage 2: PW1 (32ch -> LITE_HIDDEN) + ReLU, weights t18[9472..11519], bias t18[11520..11775], rq >> 8 ----
    uint pw1_out[LITE_HIDDEN / 4];
    [unroll] for (uint og = 0; og < LITE_HIDDEN / 4; og++)
    {
        uint4 bv = InitializerBuffer.Load4(11520u + og * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 9472u + (og * 4u + oc) * 32u;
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
            rq_relu_even_s(c[0], 8u),
            rq_relu_even_s(c[1], 8u),
            rq_relu_even_s(c[2], 8u),
            rq_relu_even_s(c[3], 8u)
        );
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (64ch -> 32ch) + residual, weights t18[11776..13823], bias t18[13824..13951] ----
    // Residual:
    //   ch  0..15: rq_even((acc << 1) + (s8_res << 6), 7) -> u11[0 + center_off]
    //   ch 16..31: rq_even( acc       + (s8_res << 6), 7) -> u11[2097664 + center_off]
    uint res_arr[8] = {
        center_lo.x, center_lo.y, center_lo.z, center_lo.w,
        center_hi.x, center_hi.y, center_hi.z, center_hi.w
    };
    uint out_lo[4];
    uint out_hi[4];

    [unroll] for (uint g = 0; g < 8; g++)
    {
        uint4 bv = InitializerBuffer.Load4(13824u + g * 16u);
        int c[4] = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
        [unroll] for (uint oc = 0; oc < 4; oc++)
        {
            uint wb = 11776u + (g * 4u + oc) * 64u;
            int a = c[oc];
            [unroll] for (uint k = 0; k < LITE_HIDDEN / 4; k++)
            {
                uint4 w = InitializerBuffer.Load4(wb + (k >> 2) * 16u);
                uint wsel = (k & 3u) == 0u ? w.x : ((k & 3u) == 1u ? w.y : ((k & 3u) == 2u ? w.z : w.w));
                a = dot4add_i8packed(pw1_out[k], wsel, a);
            }
            c[oc] = a;
        }
        int4 r4 = unpack_s8s32(res_arr[g]);
        uint acc_sh = (g < 4u) ? 1u : 0u;
        int4 q = int4(
            rq_even_s((c[0] << acc_sh) + (r4.x << 6), 7u),
            rq_even_s((c[1] << acc_sh) + (r4.y << 6), 7u),
            rq_even_s((c[2] << acc_sh) + (r4.z << 6), 7u),
            rq_even_s((c[3] << acc_sh) + (r4.w << 6), 7u)
        );
        uint packed = (uint)pack_clamp_s8(q);
        if (g < 4u) out_lo[g] = packed;
        else out_hi[g - 4u] = packed;
    }

    ScratchBuffer.Store4(center_off, uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]));
    ScratchBuffer.Store4(LITE_HALF_16 + center_off, uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]));
}
