// SPDX-License-Identifier: MIT
// Vega 8 (gfx902) Rapid Packed Math direct 3x3 DW (Stage 1 only).
// FSR 4.1.2 Lite pass1a alternative: 2 horizontal pixels per thread packed in
// float16_t2, streaming 1 tap-pair at a time (zero LDS, zero barriers).
// Reads PRE output from u11[0..OFF_S1), writes int8 dw_out to
// u11[OFF_S1 + center_addr].
//
// Dispatch: [15*LITE_K, 135*LITE_K, 1] (numthreads(32,4,1) -> 64x4 px/group).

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

#define T18_DW    32768u
#define T18_DW_B  80896u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

float16_t h_lo(uint u) { return asfloat16((uint16_t)(u & 0xFFFFu)); }
float16_t h_hi(uint u) { return asfloat16((uint16_t)(u >> 16)); }

float16_t2 round_clamp_i8_x2(float16_t2 v)
{
    return clamp(round(v), (float16_t2)-128.0h, (float16_t2)127.0h);
}

void unpack_pair(uint4 da, uint4 db, out float16_t2 a[16])
{
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 sa = unpack_s8s32(da[i]);
        int4 sb = unpack_s8s32(db[i]);
        a[i * 4 + 0] = float16_t2((float16_t)sa.x, (float16_t)sb.x);
        a[i * 4 + 1] = float16_t2((float16_t)sa.y, (float16_t)sb.y);
        a[i * 4 + 2] = float16_t2((float16_t)sa.z, (float16_t)sb.z);
        a[i * 4 + 3] = float16_t2((float16_t)sa.w, (float16_t)sb.w);
    }
}

[numthreads(32, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint x2 = ((GID.x << 5) + GTID.x) << 1;
    uint y = (GID.y << 2) + GTID.y;

    float16_t2 acc[16];
    [unroll] for (uint i = 0; i < 16; i++) acc[i] = (float16_t2)0.0h;

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        uint row_off = (y + ky) * LITE_STRIDE_16 + x2 * 16u;
        uint4 d_prev = ScratchBuffer.Load4(row_off + 0u);
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            uint4 d_next = ScratchBuffer.Load4(row_off + (kx + 1u) * 16u);
            float16_t2 act[16];
            unpack_pair(d_prev, d_next, act);
            d_prev = d_next;
            uint tap_base = T18_DW + (ky * 3u + kx) * 512u;
            [unroll] for (uint k = 0; k < 16; k++)
            {
                float16_t2 ak = act[k];
                uint4 w0 = InitializerBuffer.Load4(tap_base + k * 32u + 0u);
                uint4 w1 = InitializerBuffer.Load4(tap_base + k * 32u + 16u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    float16_t wl = h_lo(w0[c]);
                    float16_t wh = h_hi(w0[c]);
                    acc[c * 2 + 0] = mad(ak, float16_t2(wl, wl), acc[c * 2 + 0]);
                    acc[c * 2 + 1] = mad(ak, float16_t2(wh, wh), acc[c * 2 + 1]);
                }
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    float16_t wl = h_lo(w1[c]);
                    float16_t wh = h_hi(w1[c]);
                    acc[8 + c * 2 + 0] = mad(ak, float16_t2(wl, wl), acc[8 + c * 2 + 0]);
                    acc[8 + c * 2 + 1] = mad(ak, float16_t2(wh, wh), acc[8 + c * 2 + 1]);
                }
            }
        }
    }

    // Bias + requant: (conv + bias) * scale, round/clamp to int8.
    float16_t2 sc = (LITE_UP ? (float16_t2)0.25h : (float16_t2)0.5h);
    uint4 b0 = InitializerBuffer.Load4(T18_DW_B);
    uint4 b1 = InitializerBuffer.Load4(T18_DW_B + 16u);
    [unroll] for (uint c = 0; c < 4; c++)
    {
        float16_t bl0 = h_lo(b0[c]);
        float16_t bh0 = h_hi(b0[c]);
        acc[c * 2 + 0] = round_clamp_i8_x2((acc[c * 2 + 0] + float16_t2(bl0, bl0)) * sc);
        acc[c * 2 + 1] = round_clamp_i8_x2((acc[c * 2 + 1] + float16_t2(bh0, bh0)) * sc);
        float16_t bl1 = h_lo(b1[c]);
        float16_t bh1 = h_hi(b1[c]);
        acc[8 + c * 2 + 0] = round_clamp_i8_x2((acc[8 + c * 2 + 0] + float16_t2(bl1, bl1)) * sc);
        acc[8 + c * 2 + 1] = round_clamp_i8_x2((acc[8 + c * 2 + 1] + float16_t2(bh1, bh1)) * sc);
    }

    uint4 o0, o1;
    [unroll] for (uint i = 0; i < 4; i++)
    {
        o0[i] = (uint)pack_clamp_s8(int4((int)acc[i * 4 + 0].x, (int)acc[i * 4 + 1].x,
                                         (int)acc[i * 4 + 2].x, (int)acc[i * 4 + 3].x));
        o1[i] = (uint)pack_clamp_s8(int4((int)acc[i * 4 + 0].y, (int)acc[i * 4 + 1].y,
                                         (int)acc[i * 4 + 2].y, (int)acc[i * 4 + 3].y));
    }
    uint out_off = LITE_OFF_S1 + (y + 1u) * LITE_STRIDE_16 + (x2 + 1u) * 16u;
    ScratchBuffer.Store4(out_off, o0);
    ScratchBuffer.Store4(out_off + 16u, o1);
}
