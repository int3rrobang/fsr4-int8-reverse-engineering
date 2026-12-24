// SPDX-License-Identifier: MIT
// Vega 8 (gfx902) Rapid Packed Math + Wave-Uniform Winograd F(2x2, 3x3)
// FSR 4.1.2 Lite pass1 (ConvNeXtBlock 16ch + 2x2 downsample -> 32ch).
//
// APPROXIMATE track: every matmul accumulates in FP16 pairs (float16_t2 ->
// v_pk_fma_f16 at 2x rate) from the unified 131,072 B `t18_vega_fast.bin`
// initializer (pre-scaled FP16 weights/biases + Winograd U4/256 table).
//
// Thread mapping (numthreads(256,1,1) = 4 waves per group):
//   - Each group covers 64 x 8 input pixels = 16 tile-pairs wide x 4 tile-rows
//     (32 x 4 output pixels); a tile-pair is two horizontally adjacent 2x2
//     Winograd tiles (4x2 px).
//   - Wave u = tid>>6 (0..3, wave-uniform via WaveReadLaneFirst) computes
//     Winograd transform row u of the 4x4 grid; each lane owns one tile-pair
//     (2 tiles packed into every float16_t2 during Stage 1).
//   - Stage 1 is split into two 8-output-channel chunks (R0[8]+R1[8]) to keep
//     VGPR pressure low; the 4 waves exchange their row contributions through
//     an 8 KB LDS tile (sRed), while chunk-0 results are parked in a second
//     8 KB LDS tile (sOut).
//   - Stages 2-4 use output-channel-pair packing: each weight dword is consumed
//     directly as a float16_t2 pair and scalar activations are broadcast. Both
//     tiles of the tile-pair are processed with two accumulator sets so each
//     weight pair feeds two FMAs.
//   - Stage 3 output is staged in LDS as int8 (SoA [tile][u][dword][lane], 8 KB
//     reusing sLds) for the 2x2 downsample (Stage 4).
//
// Dispatch: [ceil(240*LITE_K / 16), ceil(270*LITE_K / 4), 1] = [15*K, (270*K+3)>>2, 1]
//   LITE_K=1 -> [15,68,1], LITE_K=2 -> [30,135,1], LITE_K=4 -> [60,270,1].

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

// t18_vega_fast.bin layout
#define T18_PW1   37376u
#define T18_PW2   38400u
#define T18_DS    39424u
#define T18_DW_B  80896u
#define T18_PW1_B 80928u
#define T18_PW2_B 80992u
#define T18_DS_B  81024u
#define T18_WINO  98304u

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// 16 KB LDS:
//   Stage 1 chunk reduction  [u][oc(8)][lane] : sLds[0..2047]
//   Stage 1 chunk-0 parking  [u][oc(8)][lane] : sLds[2048..4095]
//   Stage 3 staging (int8)   [tile][u][dw(4)][lane]: sLds[0..2047] (reused)
groupshared uint sLds[4096];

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

// A weight dword holds two consecutive FP16 output channels; treat it as an
// f16x2 pair directly.
float16_t2 wpair(uint d)
{
    return float16_t2(h_lo(d), h_hi(d));
}

// Native FP16 round-to-nearest-even (dx.op.unary.f16 Round_ne); the magic
// (v + 1536) - 1536 trick is folded away by the compiler on this driver.
float16_t2 round_clamp_i8_x2(float16_t2 v)
{
    return clamp(round(v), (float16_t2)-128.0h, (float16_t2)127.0h);
}

float16_t2 round_relu_i8_x2(float16_t2 v)
{
    return clamp(round(v), (float16_t2)0.0h, (float16_t2)127.0h);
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

// DST[8] += sum_{k=0..15} V[k] * W[k][8 oc]; V = VEXPR with k_ in 0..15.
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

    // ---- Stage 1: Winograd F(2x2, 3x3) DW 3x3 16->16, 2 oc chunks of 8 ----
    uint ub = T18_WINO + u * 2048u;

    float16_t2 t1[16], t2[16];
    load_col2(addrA, addrB, 1u, 3u, sA, sB, t1);
    load_col2(addrA, addrB, 2u, 4u, sA, sB, t2);

    float16_t2 out_hi[8], out_lo[8];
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

        if (c == 0u)
        {
            [unroll] for (uint i = 0; i < 8; i++)
                sLds[2048u + u * 512u + i * 64u + lane] = pack_h2(oc_res[i]);
        }
        else
        {
            [unroll] for (uint i = 0; i < 8; i++) out_hi[i] = oc_res[i];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float16_t2 out_ch[16];
    [unroll] for (uint i = 0; i < 8; i++)
        out_ch[i] = unpack_h2(sLds[2048u + u * 512u + i * 64u + lane]);
    [unroll] for (uint i = 0; i < 8; i++) out_ch[8u + i] = out_hi[i];
    GroupMemoryBarrierWithGroupSync();

    // ---- Stage-1 output requant: (Y4 + bias) * scale, round/clamp ----
    // out_ch[i] is float16_t2(tile0, tile1) for output channel i; bias is per-channel
    // so it is broadcast across the two tile lanes.
    {
        uint4 b0 = InitializerBuffer.Load4(T18_DW_B);
        uint4 b1 = InitializerBuffer.Load4(T18_DW_B + 16u);
        float16_t2 sc = (LITE_UP ? (float16_t2)0.25h : (float16_t2)0.5h);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            float16_t bl0 = h_lo(b0[c]);
            float16_t bh0 = h_hi(b0[c]);
            out_ch[c * 2 + 0] = round_clamp_i8_x2((out_ch[c * 2 + 0] + float16_t2(bl0, bl0)) * sc);
            out_ch[c * 2 + 1] = round_clamp_i8_x2((out_ch[c * 2 + 1] + float16_t2(bh0, bh0)) * sc);
            float16_t bl1 = h_lo(b1[c]);
            float16_t bh1 = h_hi(b1[c]);
            out_ch[8u + c * 2 + 0] = round_clamp_i8_x2((out_ch[8u + c * 2 + 0] + float16_t2(bl1, bl1)) * sc);
            out_ch[8u + c * 2 + 1] = round_clamp_i8_x2((out_ch[8u + c * 2 + 1] + float16_t2(bh1, bh1)) * sc);
        }
    }

    // ---- Stage 2 (PW1 16->32 + ReLU) fused with Stage 3 (PW2 32->16 + residual) ----
    // out_ch[k] = float16_t2(tile0 channel k, tile1 channel k).
    float16_t2 pw2_t0[8], pw2_t1[8];
    {
        uint4 b0 = InitializerBuffer.Load4(T18_PW2_B);
        uint4 b1 = InitializerBuffer.Load4(T18_PW2_B + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            pw2_t0[c] = wpair(b0[c]); pw2_t1[c] = wpair(b0[c]);
            pw2_t0[4u + c] = wpair(b1[c]); pw2_t1[4u + c] = wpair(b1[c]);
        }
    }

    [unroll] for (uint ch = 0; ch < 4; ch++)
    {
        uint oc_base = ch * 8u;
        float16_t2 pw1_t0[4], pw1_t1[4];
        {
            uint4 pb = InitializerBuffer.Load4(T18_PW1_B + oc_base * 2u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t2 bp = wpair(pb[c]);
                pw1_t0[c] = bp; pw1_t1[c] = bp;
            }
        }
        [unroll] for (uint k = 0; k < 16; k++)
        {
            float16_t a0 = out_ch[k].x;
            float16_t a1 = out_ch[k].y;
            float16_t2 b0 = float16_t2(a0, a0);
            float16_t2 b1 = float16_t2(a1, a1);
            uint4 w = InitializerBuffer.Load4(T18_PW1 + k * 64u + oc_base * 2u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t2 wp = wpair(w[c]);
                pw1_t0[c] = mad(b0, wp, pw1_t0[c]);
                pw1_t1[c] = mad(b1, wp, pw1_t1[c]);
            }
        }
        float16_t2 pw1_sc = (LITE_UP ? (float16_t2)0.125h : (float16_t2)0.0625h);
        [unroll] for (uint p = 0; p < 4; p++)
        {
            pw1_t0[p] = round_relu_i8_x2(pw1_t0[p] * pw1_sc);
            pw1_t1[p] = round_relu_i8_x2(pw1_t1[p] * pw1_sc);
        }

        [unroll] for (uint j = 0; j < 8; j++)
        {
            uint kk = oc_base + j;
            float16_t a0 = (j & 1u) ? pw1_t0[j >> 1].y : pw1_t0[j >> 1].x;
            float16_t a1 = (j & 1u) ? pw1_t1[j >> 1].y : pw1_t1[j >> 1].x;
            float16_t2 b0 = float16_t2(a0, a0);
            float16_t2 b1 = float16_t2(a1, a1);
            uint4 w0 = InitializerBuffer.Load4(T18_PW2 + kk * 32u);
            uint4 w1 = InitializerBuffer.Load4(T18_PW2 + kk * 32u + 16u);
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t2 wp0 = wpair(w0[c]);
                pw2_t0[c] = mad(b0, wp0, pw2_t0[c]);
                pw2_t1[c] = mad(b1, wp0, pw2_t1[c]);
            }
            [unroll] for (uint c = 0; c < 4; c++)
            {
                float16_t2 wp1 = wpair(w1[c]);
                pw2_t0[4u + c] = mad(b0, wp1, pw2_t0[4u + c]);
                pw2_t1[4u + c] = mad(b1, wp1, pw2_t1[4u + c]);
            }
        }
    }

    // Residual (input pixels at padded (y+1, x+1) and (y+1, x+3)) and Stage-3 requant.
    uint ox = u >> 1;
    uint oy = u & 1u;
    uint rx0 = x0 + ox + 1u;
    uint ry = y0 + oy + 1u;

    float16_t2 q_t0[8], q_t1[8];
    {
        uint4 r0 = ScratchBuffer.Load4(ry * LITE_STRIDE_16 + rx0 * 16u);
        uint4 r1 = ScratchBuffer.Load4(ry * LITE_STRIDE_16 + (rx0 + 2u) * 16u);
        float16_t2 half2 = (float16_t2)0.5h;
        [unroll] for (uint c = 0; c < 4; c++)
        {
            int4 a = unpack_s8s32(r0[c]);
            int4 b = unpack_s8s32(r1[c]);
            q_t0[c * 2 + 0] = mad(pw2_t0[c * 2 + 0], half2, float16_t2((float16_t)a.x, (float16_t)a.y) * half2);
            q_t0[c * 2 + 1] = mad(pw2_t0[c * 2 + 1], half2, float16_t2((float16_t)a.z, (float16_t)a.w) * half2);
            q_t1[c * 2 + 0] = mad(pw2_t1[c * 2 + 0], half2, float16_t2((float16_t)b.x, (float16_t)b.y) * half2);
            q_t1[c * 2 + 1] = mad(pw2_t1[c * 2 + 1], half2, float16_t2((float16_t)b.z, (float16_t)b.w) * half2);
        }
        [unroll] for (uint i = 0; i < 8; i++)
        {
            q_t0[i] = round_clamp_i8_x2(q_t0[i]);
            q_t1[i] = round_clamp_i8_x2(q_t1[i]);
        }
    }

    // Skip output for pass2/pass3 (int8) and Stage-3 output -> LDS for Stage 4.
    {
        uint4 o0, o1;
        [unroll] for (uint g = 0; g < 4; g++)
        {
            o0[g] = (uint)pack_clamp_s8(int4((int)q_t0[g * 2].x, (int)q_t0[g * 2].y,
                                            (int)q_t0[g * 2 + 1].x, (int)q_t0[g * 2 + 1].y));
            o1[g] = (uint)pack_clamp_s8(int4((int)q_t1[g * 2].x, (int)q_t1[g * 2].y,
                                            (int)q_t1[g * 2 + 1].x, (int)q_t1[g * 2 + 1].y));
        }
        uint row = LITE_OFF_S1 + ry * LITE_STRIDE_16;
        ScratchBuffer.Store4(row + rx0 * 16u, o0);
        if (x0 + 2u + ox < IMG_W)
            ScratchBuffer.Store4(row + (rx0 + 2u) * 16u, o1);

        // LDS staging (int8): [tile][u][dword(4)][lane]
        [unroll] for (uint g = 0; g < 4; g++)
        {
            sLds[u * 256u + g * 64u + lane] = o0[g];
            sLds[1024u + u * 256u + g * 64u + lane] = o1[g];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Stage 4: 2x2 downsample (960K x 540K x 16 -> 480K x 270K x 32) ----
    uint h = WaveReadLaneFirst(tid >> 7); // 0: ch 0..15, 1: ch 16..31 (wave-uniform)
    uint op = tid & 127u;
    uint oxl = op & 31u;
    uint oyl = op >> 5;
    uint dx = (GID.x << 5) + oxl;
    uint dy = (GID.y << 2) + oyl;

    uint s_tile = oxl & 1u;
    uint s_lane = (oyl << 4) | (oxl >> 1);
    uint s_base = s_tile * 1024u;

    float16_t2 acc[8];
    {
        uint4 b0 = InitializerBuffer.Load4(T18_DS_B + h * 32u);
        uint4 b1 = InitializerBuffer.Load4(T18_DS_B + h * 32u + 16u);
        [unroll] for (uint c = 0; c < 4; c++)
        {
            acc[c] = wpair(b0[c]);
            acc[4u + c] = wpair(b1[c]);
        }
    }

    [unroll] for (uint tap = 0; tap < 4; tap++)
    {
        uint uu = (tap == 1u) ? 2u : ((tap == 2u) ? 1u : tap);
        uint lb = s_base + uu * 256u + s_lane;
        [unroll] for (uint g = 0; g < 4; g++)
        {
            int4 v = unpack_s8s32(sLds[lb + g * 64u]);
            int ch[4] = { v.x, v.y, v.z, v.w };
            [unroll] for (uint j = 0; j < 4; j++)
            {
                uint k = g * 4u + j;
                float16_t a = (float16_t)ch[j];
                float16_t2 b = float16_t2(a, a);
                uint4 w0 = InitializerBuffer.Load4(T18_DS + tap * 1024u + k * 64u + h * 32u);
                uint4 w1 = InitializerBuffer.Load4(T18_DS + tap * 1024u + k * 64u + h * 32u + 16u);
                [unroll] for (uint c = 0; c < 4; c++)
                {
                    acc[c] = mad(b, wpair(w0[c]), acc[c]);
                    acc[4u + c] = mad(b, wpair(w1[c]), acc[4u + c]);
                }
            }
        }
    }

    float16_t scl = (h == 0u)
        ? (LITE_UP ? (float16_t)0.25h : (float16_t)0.5h)
        : (LITE_UP ? (float16_t)0.125h : (float16_t)0.25h);
    float16_t2 scl2 = float16_t2(scl, scl);

    if (dx < 480u * LITE_K && dy < 270u * LITE_K)
    {
        uint4 ov;
        [unroll] for (uint g = 0; g < 4; g++)
        {
            float16_t2 a0 = round_clamp_i8_x2(acc[g * 2 + 0] * scl2);
            float16_t2 a1 = round_clamp_i8_x2(acc[g * 2 + 1] * scl2);
            ov[g] = (uint)pack_clamp_s8(int4((int)a0.x, (int)a0.y, (int)a1.x, (int)a1.y));
        }
        uint base = (h == 0u) ? LITE_OFF_S2 : LITE_OFF_S3;
        ScratchBuffer.Store4(base + (dy + 1u) * LITE_STRIDE_16H + (dx + 1u) * 16u, ov);
    }
}
