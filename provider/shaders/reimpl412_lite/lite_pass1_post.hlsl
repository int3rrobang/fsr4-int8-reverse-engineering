// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite 1080p pass1_post epilogue (zero-pads u11[16684928] & u11[18782592], 480x270, stride 7712).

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

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};
RWByteAddressBuffer ScratchBuffer : register(u11);

[numthreads(32, 1, 1)]
void fsr4_model_v07_fp8_no_scale_pass1_post(uint3 dtid : SV_DispatchThreadID)
{
    uint tid = dtid.x;
    uint x = tensorSizes[4].x;
    uint y = tensorSizes[4].y;
    uint a = (480u * LITE_K + 1u) - x;
    uint b = (270u * LITE_K + 1u) - y;
    uint c = min(a, 5u);
    uint d = min(b, 1u);
    uint e = x + 1u;
    uint f = e + c;
    uint g = y * c;
    uint h = f * d;
    uint i = f + y;
    uint j = i + g;
    uint k = j + h;
    if (tid >= k) return;
    uint ox, oy, idx, div;
    if (tid < f) { ox = 0u; oy = 0u; idx = tid; div = f; }
    else if (tid < i) { ox = 0u; oy = 1u; idx = tid - f; div = 1u; }
    else if (tid < j) { ox = e; oy = 1u; idx = (tid - y) - f; div = c; }
    else { ox = 0u; oy = y + 1u; idx = ((tid - y) - g) - f; div = f; }
    int q = int(idx) / int(div);
    int r = int(idx) % int(div);
    uint ox2 = uint(r) + ox;
    uint oy2 = uint(q) + oy;
    uint base = LITE_OFF_S2 + LITE_STRIDE_16H * oy2 + (ox2 << 4);
    ScratchBuffer.Store4(base, uint4(0, 0, 0, 0));
    ScratchBuffer.Store4(LITE_OFF_S3 + LITE_STRIDE_16H * oy2 + (ox2 << 4), uint4(0, 0, 0, 0));
}
