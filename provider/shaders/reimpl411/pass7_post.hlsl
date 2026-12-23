// SPDX-License-Identifier: MIT
// Reimplemented FSR 4.1.1 kernel: semantics reconstructed from the AMD 4.1.1
// provider (Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll,
// SHA-256 d0dcccc74a43c44ba435b7a369b456e0970d8a4464e4bd683119b374f2c9fb46,
// MIT-licensed per FidelityFX-SDK docs/license.md) and validated byte-exact
// against the AMD container. See README.md and docs/evidence411/.
// Copyright (C) 2025 Advanced Micro Devices, Inc. (upstream implementation)
// Copyright (C) 2026 int3rrobang (reimplementation)
//
// Parameterized over resolution class: -DFULL_K=1 (1080), 2 (2160), 4 (4320).
#include "full_layout.hlsli"

// 411 epilogue reconstruction: fsr4_model_v07_fp8_no_scale_pass7_post (DLL sha 8055e7867a78)
// M411RunHash-equivalent vs DLL on tested tensor blocks (see report).
cbuffer CsTensorSizes : register(b0)
{
    uint4 tensorSizes[17];
};
RWByteAddressBuffer ScratchBuffer : register(u11);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint tid = dtid.x;
    uint x = tensorSizes[8].x;
    uint y = tensorSizes[8].y;
    uint a = (FSR411_QTR_W + 1u) - x;
    uint b = (FSR411_QTR_H + 1u) - y;
    uint c = min(a, 5u);
    uint d = min(b, 1u);
    uint e = x + 1;
    uint f = e + c;
    uint g = y * c;
    uint h = f * d;
    uint i = f + y;
    uint j = i + g;
    uint k = j + h;
    if (tid >= k) return;
    uint ox, oy, idx, div;
    if (tid < f) { ox = 0; oy = 0; idx = tid; div = f; }
    else if (tid < i) { ox = 0; oy = 1; idx = tid - f; div = 1; }
    else if (tid < j) { ox = e; oy = 1; idx = (tid - y) - f; div = c; }
    else { ox = 0; oy = y + 1; idx = ((tid - y) - g) - f; div = f; }
    int q = int(idx) / int(div);
    int r = int(idx) % int(div);
    uint ox2 = uint(r) + ox;
    uint oy2 = uint(q) + oy;
    int base = int(FSR411_ROW_QTR * oy2 + ox2 * 16);
    { int _g0 = base + int(FSR411_BASE_MID); if (_g0 >= 0) ScratchBuffer.Store4(uint(_g0), uint4(0, 0, 0, 0)); }
    { int _g1 = base + int((FSR411_BASE_MID + FSR411_PLANE_QTR)); if (_g1 >= 0) ScratchBuffer.Store4(uint(_g1), uint4(0, 0, 0, 0)); }
    { int _g2 = base + int((FSR411_BASE_MID + 2u * FSR411_PLANE_QTR)); if (_g2 >= 0) ScratchBuffer.Store4(uint(_g2), uint4(0, 0, 0, 0)); }
    { int _g3 = base + int((FSR411_BASE_MID + 3u * FSR411_PLANE_QTR)); if (_g3 >= 0) ScratchBuffer.Store4(uint(_g3), uint4(0, 0, 0, 0)); }
}
