// SPDX-License-Identifier: MIT
// FSR 4.1.2 Lite pass3b: 2x2 CT2D upsample (32 -> 4x16) + skip for AMD
// Vega 8 (gfx902), Rapid Packed Math 2 vertically adjacent pixels per thread
// in float16_t2.
//
// Reads the 32 int8 PW2 channels of the two input pixels from the scratch gap
// (written by pass3a) ONCE into 16 VGPRs, then loops over the four subpixels
// with a single 16-VGPR float16_t2 accumulator set. Output pixels of a pair
// are two rows apart at the same column, and the 32-wide x workgroup makes
// both the skip reads and the output stores 100% line-coalesced.

#include "vega_fast_common.hlsli"
#include "reimpl412_lite/checker_tile.hlsli"

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};

ByteAddressBuffer InitializerBuffer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

#ifdef CHECKER_TILE
[numthreads(16, 4, 1)]
void fsr4_model_v07_fp8_no_scale_pass3b(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
#else
[numthreads(32, 2, 1)]
void fsr4_model_v07_fp8_no_scale_pass3b(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
#endif
{
#ifdef CHECKER_TILE
    // Checkerboard tile mapping: GID.y = tile row, GID.x = k*2 + sub.
    uint crow = gid.y;
    uint ck = gid.x >> 1;
    uint csub = gid.x & 1u;
    uint ctilex = checker_tile_x(ck, crow);
    uint x = (ctilex << 4) + gtid.x;
    uint y2 = (crow << 4) + (csub << 3) + (gtid.y << 1);
#else
    uint x = dtid.x;
    uint y2 = dtid.y * 2u;
#endif
    uint sx = tensorSizes[4].x;
    uint sy = tensorSizes[4].y;
    if (x >= 480u * LITE_K || y2 >= 270u * LITE_K || x >= sx || y2 >= sy)
        return;

    uint gcell = (y2 >> 1) * (480u * LITE_K) + x;
    uint nthreads = 64800u * LITE_K * LITE_K;
    uint gap = 2u * LITE_HALF_16 + gcell * 64u;
    if (gcell == nthreads - 1u)
        gap = LITE_OFF_S2;
    uint offA = gap;
    uint offB = gap + 32u;

    uint4 qa = ScratchBuffer.Load4(offA);
    uint4 qb = ScratchBuffer.Load4(offA + 16u);
    uint4 qc = ScratchBuffer.Load4(offB);
    uint4 qd = ScratchBuffer.Load4(offB + 16u);
    uint p0[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    uint p1[8] = { qc.x, qc.y, qc.z, qc.w, qd.x, qd.y, qd.z, qd.w };

    float16_t sk_m = (float16_t)(LITE_UP ? 0.5 : 1.0);

    // Prefetch all 8 skip pixels (2 rows x 4 subpixels) before the CT2D FMAs.
    uint4 skA[4];
    uint4 skB[4];
    [unroll] for (uint ps = 0; ps < 4; ps++)
    {
        uint puy = ps >> 1;
        uint pux = ps & 1u;
        uint pox = (x << 1) + pux;
        uint poy = (y2 << 1) + puy;
        uint poff = (poy + 1u) * LITE_STRIDE_16 + (pox + 1u) * 16u;
        skA[ps] = ScratchBuffer.Load4(LITE_OFF_S1 + poff);
        skB[ps] = ScratchBuffer.Load4(LITE_OFF_S1 + poff + 2u * LITE_STRIDE_16);
    }

    [unroll] for (uint sub = 0; sub < 4; sub++)
    {
        uint uy = sub >> 1;
        uint ux = sub & 1u;
        float16_t2 acc[16];
        VF_LOAD_BIAS16(InitializerBuffer, T18_P3_CT_B, acc, 0u);
        uint wbase = T18_P3_CT_W + sub * 2048u;
        [unroll] for (uint w = 0; w < 8; w++)
        {
            [unroll] for (uint j = 0; j < 4; j++)
            {
                uint k = w * 4u + j;
                float16_t2 ak = vf_pair_cvt(p0[w], p1[w], j);
                VF_FMA16(ak, InitializerBuffer, wbase + k * 64u, acc, 0u);
            }
        }

        // Output pixels: (2x + ux, 2*y2 + uy) and (2x + ux, 2*y2 + 2 + uy).
        uint ox = (x << 1) + ux;
        uint oy = (y2 << 1) + uy;
        uint row = (oy + 1u) * LITE_STRIDE_16;
        uint col = (ox + 1u) * 16u;
        uint offA = row + col;
        uint offB = offA + 2u * LITE_STRIDE_16;
        uint4 sk0 = skA[sub];
        uint4 sk1 = skB[sub];
        uint ow0[4];
        uint ow1[4];
        VF_EPILOGUE16(acc, 0u, sk0, sk1, (float16_t)0.125h, sk_m, true, ow0, ow1);
        ScratchBuffer.Store4(LITE_OFF_S2 + offA, uint4(ow0[0], ow0[1], ow0[2], ow0[3]));
        ScratchBuffer.Store4(LITE_OFF_S2 + offB, uint4(ow1[0], ow1[1], ow1[2], ow1[3]));
    }
}
