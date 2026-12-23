// SPDX-License-Identifier: MIT
// Clean-room FSR 4.1.2 Lite pass0_post epilogue (zero-pads u11[0] plane 0, 960k x 540k, stride (960k+2)*16).
// Parameterized by LITE_K (1=1080, 2=2160, 4=4320) and zeros the bottom-right corner cell (y+1, x+1)
// so lite_pass1 can read all 3x3 taps unconditionally.

#ifndef LITE_K
#define LITE_K 1
#endif
#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)

cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};
RWByteAddressBuffer ScratchBuffer : register(u11);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint tid = dtid.x;
    uint x = tensorSizes[0].x;
    uint y = tensorSizes[0].y;
    uint a = (960u * LITE_K + 1u) - x;
    uint b = (540u * LITE_K + 1u) - y;
    uint c = min(a, 5u);
    uint d = min(b, 1u);
    uint e = x + 1u;
    uint f = e + c;
    uint g = y * c;
    uint h = f * d;
    uint i = f + y;
    uint j = i + g;
    uint k = j + h;
    if (tid == k)
    {
        ScratchBuffer.Store4(LITE_STRIDE_16 * (y + 1u) + (x + 1u) * 16u, uint4(0, 0, 0, 0));
        return;
    }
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
    uint base = LITE_STRIDE_16 * oy2 + (ox2 << 4);
    ScratchBuffer.Store4(base, uint4(0, 0, 0, 0));
}
