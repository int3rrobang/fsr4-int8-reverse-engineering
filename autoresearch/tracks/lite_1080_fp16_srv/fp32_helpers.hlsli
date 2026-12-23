// SPDX-License-Identifier: MIT
// Shared helpers for the Lite 1080p FP32-SRV path (exact int8 math on float).
#ifndef LITE1080_FP32_HELPERS_HLSLI
#define LITE1080_FP32_HELPERS_HLSLI

// 4 packed signed int8 -> float4 (exact).
// Magic-number conversion: asfloat((b ^ 0x80) | 0x4B000000) - 8388736.0 == b,
// because binary32 has ulp 1.0 on [2^23, 2^24) and 0x4B000000 is 8388608.0.
float4 unpack_s8x4_f32(uint u)
{
    uint flip = u ^ 0x80808080u;
    return float4(
        asfloat((flip & 0xFFu) | 0x4B000000u) - 8388736.0f,
        asfloat(((flip >> 8) & 0xFFu) | 0x4B000000u) - 8388736.0f,
        asfloat(((flip >> 16) & 0xFFu) | 0x4B000000u) - 8388736.0f,
        asfloat((flip >> 24) | 0x4B000000u) - 8388736.0f);
}

// 16 packed signed int8 (4 uint32) -> 16 float, channel 0 first.
void unpack_s8x16_f32(uint4 d, out float a[16])
{
    float4 v0 = unpack_s8x4_f32(d.x);
    float4 v1 = unpack_s8x4_f32(d.y);
    float4 v2 = unpack_s8x4_f32(d.z);
    float4 v3 = unpack_s8x4_f32(d.w);
    a[0] = v0.x; a[1] = v0.y; a[2] = v0.z; a[3] = v0.w;
    a[4] = v1.x; a[5] = v1.y; a[6] = v1.z; a[7] = v1.w;
    a[8] = v2.x; a[9] = v2.y; a[10] = v2.z; a[11] = v2.w;
    a[12] = v3.x; a[13] = v3.y; a[14] = v3.z; a[15] = v3.w;
}

// Load 8 consecutive float weights (32 bytes = 2 x Load4) from the initializer SRV.
void load_f8(ByteAddressBuffer buf, uint off, out float4 w0, out float4 w1)
{
    w0 = asfloat(buf.Load4(off));
    w1 = asfloat(buf.Load4(off + 16u));
}

#endif // LITE1080_FP32_HELPERS_HLSLI
