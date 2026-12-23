// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite 1080p pass1 -- native FP16 (scalar half FMA) experiment.
//
// Findings on Vega 8 (gfx902) + DXC 10.0.26100:
//  - DXC scalarizes float16_t2 to scalar half ops (DXIL has no <2 x half>),
//    but the AMD driver packs pairs into v_pk_fma_f16 (~0.5 cycle/MAC).
//  - `sitofp i32 -> half` costs ~2.3 cycles; LDS/UAV weight loads are
//    latency-bound (~6-24 cycles each). The t18 SRV loads are uniform and
//    cheap, so weights are loaded from t18 and converted inline per oc-tap.
//  - A magic-number int8 -> half conversion (asfloat16(0x6480+v) - 1152.0h)
//    timed the same as sitofp; this file keeps the simpler sitofp form.
//
// RESULT (Vega 8 gfx902, DXC 10.0.26100): FP16 scalar does NOT beat the exact
// dot4 baseline. PSNR is 45.42 dB (real) / 45.17 dB (synth_seed42), but the
// per-pixel weight byte-extraction + int8->half conversion (~14k ops) plus
// memory-load overhead exceeds the baseline's ~12.5k dot4 ops. See the
// autoresearch results.jsonl ledger for the full experiment table.
//
// Activations are unpacked once per tap and scaled by 1/16; weights are left
// unscaled int8 (exact in fp16). Per-lane fp16 sums stay far below FP16 max
// (8 * 128 * 127/16 = 8128 < 65504). Per-tap horizontal sums are promoted to
// float32 before the integer requant (multiplied by 16 to undo the 1/16
// activation scale).

#ifndef LITE_K
#define LITE_K 1
#endif
#ifndef LITE_UP
#define LITE_UP 0
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

// LDS tile: [gtid.y (0..1)][gtid.x>>2 (0..15)][sub_x (0..1)][sub_y (0..1)][dword (0..3)] = 512 uints
groupshared uint cnbOutputs[512];

static const float16_t kScale = (float16_t)0.0625; // 1/16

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

// 4 packed int8 activations -> two float16_t2, scaled 1/16.
void unpack_act4(uint u, out float16_t2 lo, out float16_t2 hi)
{
    int b0 = (int)(u << 24) >> 24;
    int b1 = (int)(u << 16) >> 24;
    int b2 = (int)(u << 8) >> 24;
    int b3 = (int)u >> 24;
    lo = float16_t2((float16_t)b0 * kScale, (float16_t)b1 * kScale);
    hi = float16_t2((float16_t)b2 * kScale, (float16_t)b3 * kScale);
}

void unpack_act16(uint4 raw, out float16_t2 a[8])
{
    unpack_act4(raw.x, a[0], a[1]);
    unpack_act4(raw.y, a[2], a[3]);
    unpack_act4(raw.z, a[4], a[5]);
    unpack_act4(raw.w, a[6], a[7]);
}

// 4 packed int8 weights -> two float16_t2 (unscaled, exact).
void unpack_w4(uint u, out float16_t2 lo, out float16_t2 hi)
{
    int b0 = (int)(u << 24) >> 24;
    int b1 = (int)(u << 16) >> 24;
    int b2 = (int)(u << 8) >> 24;
    int b3 = (int)u >> 24;
    lo = float16_t2((float16_t)b0, (float16_t)b1);
    hi = float16_t2((float16_t)b2, (float16_t)b3);
}

void unpack_w16(uint4 raw, out float16_t2 w[8])
{
    unpack_w4(raw.x, w[0], w[1]);
    unpack_w4(raw.y, w[2], w[3]);
    unpack_w4(raw.z, w[4], w[5]);
    unpack_w4(raw.w, w[6], w[7]);
}

[numthreads(64, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass1(uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    uint quad_x = GTID.x >> 2;
    uint sub_x  = GTID.x & 1u;
    uint sub_y  = (GTID.x >> 1) & 1u;

    uint x = (GID.x << 5) + (quad_x << 1) + sub_x;
    uint y = (GID.y << 2) + (GTID.y << 1) + sub_y;
    int ix = (int)x;
    int iy = (int)y;

    // ---- Stage 1: DW 3x3 (16ch -> 16ch), weights t18[1152..3455], bias t18[3456..3519], rq >> 7 ----
    float facc[16];
    [unroll] for (uint oc = 0; oc < 16; oc++)
        facc[oc] = 0.0f;

    [unroll] for (uint ky = 0; ky < 3; ky++)
    {
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            int lx = ix - 1 + (int)kx;
            int ly = iy - 1 + (int)ky;
            if (lx < 0 || ly < 0 || lx >= int(960u * LITE_K) || ly >= int(540u * LITE_K))
                continue;

            uint in_addr = (uint)((iy + (int)ky) * int(LITE_STRIDE_16) + (ix + (int)kx) * 16);
            uint4 d = ScratchBuffer.Load4(in_addr);
            float16_t2 act[8];
            unpack_act16(d, act);

            uint tap_base = 1152u + (ky * 3u + kx) * 256u;
            [unroll] for (uint oc = 0; oc < 16; oc++)
            {
                uint4 wraw = InitializerBuffer.Load4(tap_base + oc * 16u);
                float16_t2 w[8];
                unpack_w16(wraw, w);
                float16_t2 acc = float16_t2(0, 0);
                acc = mad(act[0], w[0], acc);
                acc = mad(act[1], w[1], acc);
                acc = mad(act[2], w[2], acc);
                acc = mad(act[3], w[3], acc);
                acc = mad(act[4], w[4], acc);
                acc = mad(act[5], w[5], acc);
                acc = mad(act[6], w[6], acc);
                acc = mad(act[7], w[7], acc);
                facc[oc] += (float)acc.x + (float)acc.y;
            }
        }
    }

    uint dw_out[4];
    [unroll] for (uint i = 0; i < 4; i++)
    {
        int4 q = int4(
            rq_even_s((int)round(facc[i * 4 + 0] * 16.0f) + (int)InitializerBuffer.Load(3456u + (i * 4 + 0) * 4u), LITE_UP ? 8u : 7u),
            rq_even_s((int)round(facc[i * 4 + 1] * 16.0f) + (int)InitializerBuffer.Load(3456u + (i * 4 + 1) * 4u), LITE_UP ? 8u : 7u),
            rq_even_s((int)round(facc[i * 4 + 2] * 16.0f) + (int)InitializerBuffer.Load(3456u + (i * 4 + 2) * 4u), LITE_UP ? 8u : 7u),
            rq_even_s((int)round(facc[i * 4 + 3] * 16.0f) + (int)InitializerBuffer.Load(3456u + (i * 4 + 3) * 4u), LITE_UP ? 8u : 7u)
        );
        dw_out[i] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 2: PW1 (16ch -> 32ch) + ReLU, weights t18[3584..4095], bias t18[4096..4223], rq >> 9 ----
    float16_t2 act2[8];
    unpack_act16(uint4(dw_out[0], dw_out[1], dw_out[2], dw_out[3]), act2);

    int pw1_q[32];
    [unroll] for (uint oc = 0; oc < 32; oc++)
    {
        uint4 wraw = InitializerBuffer.Load4(3584u + oc * 16u);
        float16_t2 w[8];
        unpack_w16(wraw, w);
        float16_t2 acc = float16_t2(0, 0);
        acc = mad(act2[0], w[0], acc);
        acc = mad(act2[1], w[1], acc);
        acc = mad(act2[2], w[2], acc);
        acc = mad(act2[3], w[3], acc);
        acc = mad(act2[4], w[4], acc);
        acc = mad(act2[5], w[5], acc);
        acc = mad(act2[6], w[6], acc);
        acc = mad(act2[7], w[7], acc);
        int total = (int)InitializerBuffer.Load(4096u + oc * 4u)
                  + (int)round(((float)acc.x + (float)acc.y) * 16.0f);
        pw1_q[oc] = rq_relu_even_s(total, LITE_UP ? 8u : 9u);
    }
    uint pw1_out[8];
    [unroll] for (uint og = 0; og < 8; og++)
    {
        int4 q = int4(pw1_q[og * 4 + 0], pw1_q[og * 4 + 1], pw1_q[og * 4 + 2], pw1_q[og * 4 + 3]);
        pw1_out[og] = (uint)pack_clamp_s8(q);
    }

    // ---- Stage 3: PW2 (32ch -> 16ch) + residual, weights t18[4224..4735], bias t18[4736..4799] ----
    float16_t2 act3[16];
    unpack_act4(pw1_out[0], act3[0], act3[1]);
    unpack_act4(pw1_out[1], act3[2], act3[3]);
    unpack_act4(pw1_out[2], act3[4], act3[5]);
    unpack_act4(pw1_out[3], act3[6], act3[7]);
    unpack_act4(pw1_out[4], act3[8], act3[9]);
    unpack_act4(pw1_out[5], act3[10], act3[11]);
    unpack_act4(pw1_out[6], act3[12], act3[13]);
    unpack_act4(pw1_out[7], act3[14], act3[15]);

    int c3[16];
    [unroll] for (uint oc = 0; oc < 16; oc++)
    {
        uint4 wraw0 = InitializerBuffer.Load4(4224u + oc * 32u);
        uint4 wraw1 = InitializerBuffer.Load4(4224u + oc * 32u + 16u);
        float16_t2 w0[8];
        float16_t2 w1[8];
        unpack_w16(wraw0, w0);
        unpack_w16(wraw1, w1);
        float16_t2 acc = float16_t2(0, 0);
        acc = mad(act3[0], w0[0], acc);
        acc = mad(act3[1], w0[1], acc);
        acc = mad(act3[2], w0[2], acc);
        acc = mad(act3[3], w0[3], acc);
        acc = mad(act3[4], w0[4], acc);
        acc = mad(act3[5], w0[5], acc);
        acc = mad(act3[6], w0[6], acc);
        acc = mad(act3[7], w0[7], acc);
        acc = mad(act3[8], w1[0], acc);
        acc = mad(act3[9], w1[1], acc);
        acc = mad(act3[10], w1[2], acc);
        acc = mad(act3[11], w1[3], acc);
        acc = mad(act3[12], w1[4], acc);
        acc = mad(act3[13], w1[5], acc);
        acc = mad(act3[14], w1[6], acc);
        acc = mad(act3[15], w1[7], acc);
        c3[oc] = (int)InitializerBuffer.Load(4736u + oc * 4u)
               + (int)round(((float)acc.x + (float)acc.y) * 16.0f);
    }

    uint center_addr = (uint)((iy + 1) * int(LITE_STRIDE_16) + (ix + 1) * 16);
    uint4 res_d = ScratchBuffer.Load4(center_addr);
    uint res_w[4] = { res_d.x, res_d.y, res_d.z, res_d.w };

    uint pw2_out[4];
    [unroll] for (uint g = 0; g < 4; g++)
    {
        int4 r4 = unpack_s8s32(res_w[g]);
        int4 q = int4(
            rq_even_s((r4.x << 5) + c3[g * 4 + 0], 6u),
            rq_even_s((r4.y << 5) + c3[g * 4 + 1], 6u),
            rq_even_s((r4.z << 5) + c3[g * 4 + 2], 6u),
            rq_even_s((r4.w << 5) + c3[g * 4 + 3], 6u)
        );
        pw2_out[g] = (uint)pack_clamp_s8(q);
    }

    // Store to LDS for 2x2 downsample
    uint lds_base = (((GTID.y * 16u + quad_x) * 2u + sub_x) * 2u + sub_y) * 4u;
    cnbOutputs[lds_base + 0u] = pw2_out[0];
    cnbOutputs[lds_base + 1u] = pw2_out[1];
    cnbOutputs[lds_base + 2u] = pw2_out[2];
    cnbOutputs[lds_base + 3u] = pw2_out[3];

    GroupMemoryBarrierWithGroupSync();

    // Write full-res skip to u11[8342464 + (y+1)*15392 + (x+1)*16]
    if (x < 960u * LITE_K && y < 540u * LITE_K)
    {
        ScratchBuffer.Store4(LITE_OFF_S1 + center_addr, uint4(pw2_out[0], pw2_out[1], pw2_out[2], pw2_out[3]));
    }

    // ---- Stage 4: 2x2 downsample (960x540x16 -> 480x270x32) ----
    uint dx = x >> 1;
    uint dy = y >> 1;
    if (dx < 480u * LITE_K && dy < 270u * LITE_K)
    {
        uint quad_lane = (sub_y << 1) + sub_x; // 0..3
        uint ch_base   = quad_lane << 3;       // 0, 8, 16, 24

        float facc4[8];
        [unroll] for (uint f = 0; f < 8; f++)
            facc4[f] = 0.0f;

        // 4 spatial taps in LDS: (0,0)->+0, (1,0)->+512, (0,1)->+1024, (1,1)->+1536
        uint quad_lds = (GTID.y * 16u + quad_x) * 16u;
        [unroll] for (uint ty = 0; ty < 2; ty++)
        {
            [unroll] for (uint tx = 0; tx < 2; tx++)
            {
                uint tap_idx = ty * 2u + tx;
                uint lbase = quad_lds + (tx * 2u + ty) * 4u;
                uint v0 = cnbOutputs[lbase + 0u];
                uint v1 = cnbOutputs[lbase + 1u];
                uint v2 = cnbOutputs[lbase + 2u];
                uint v3 = cnbOutputs[lbase + 3u];

                float16_t2 act4[8];
                unpack_act16(uint4(v0, v1, v2, v3), act4);

                uint tap_base = 4864u + tap_idx * 512u + ch_base * 16u;
                [unroll] for (uint f = 0; f < 8; f++)
                {
                    uint4 wraw = InitializerBuffer.Load4(tap_base + f * 16u);
                    float16_t2 w[8];
                    unpack_w16(wraw, w);
                    float16_t2 acc = float16_t2(0, 0);
                    acc = mad(act4[0], w[0], acc);
                    acc = mad(act4[1], w[1], acc);
                    acc = mad(act4[2], w[2], acc);
                    acc = mad(act4[3], w[3], acc);
                    acc = mad(act4[4], w[4], acc);
                    acc = mad(act4[5], w[5], acc);
                    acc = mad(act4[6], w[6], acc);
                    acc = mad(act4[7], w[7], acc);
                    facc4[f] += (float)acc.x + (float)acc.y;
                }
            }
        }

        int ds_acc[8];
        [unroll] for (uint f = 0; f < 8; f++)
        {
            ds_acc[f] = (int)InitializerBuffer.Load(6912u + (ch_base + f) * 4u)
                      + (int)round(facc4[f] * 16.0f);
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
