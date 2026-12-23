// SPDX-License-Identifier: MIT
// Shared helpers for the Lite 1080p FP16-SRV track (Vega 8 gfx902).
//
// NOTE: `ByteAddressBuffer::Load<float16_t4>` is pathologically slow on the
// Vega Windows D3D12 driver (measured 58 ms load-only in a micro-benchmark vs
// 3.7 ms for the same MACs via Load4), so every FP16 weight load goes through
// `Load4` (rawBufferLoad.i32 x4, the same scalar s_buffer_load_dwordx4 path
// the exact int8 kernels use) and is bit-reinterpreted to halves.
#ifndef LITE1080_FP16_HELPERS_HLSLI
#define LITE1080_FP16_HELPERS_HLSLI

// Reinterpret 4 halves packed in two uint32 -> float16_t4 (zero instructions).
float16_t4 h4_from_u2(uint lo, uint hi)
{
    return float16_t4(
        asfloat16((uint16_t)(lo & 0xFFFFu)),
        asfloat16((uint16_t)(lo >> 16)),
        asfloat16((uint16_t)(hi & 0xFFFFu)),
        asfloat16((uint16_t)(hi >> 16)));
}

// Load 8 consecutive half weights (16 bytes) from the initializer SRV.
void load_h8(ByteAddressBuffer buf, uint off, out float16_t4 w0, out float16_t4 w1)
{
    uint4 r = buf.Load4(off);
    w0 = h4_from_u2(r.x, r.y);
    w1 = h4_from_u2(r.z, r.w);
}

// Magic-number int8 -> binary16 conversion (exact, no cvt instruction):
//   asfloat16(0x6480 + (b ^ 0x80)) - 1280.0h == b
// because binary16 has ulp 1.0 on [1024, 2048) and 0x6480 is 1152.0.
// Two halves are built per uint32 with one add (0x64806480), so 4 int8 take
// 1 xor + 2 and + 1 shift + 2 add + 4 fadd.
float16_t2 _lite_u8x2_to_f16(uint pair_bits)
{
    float16_t lo = asfloat16((uint16_t)(pair_bits & 0xFFFFu));
    float16_t hi = asfloat16((uint16_t)(pair_bits >> 16));
    return float16_t2(lo, hi) - float16_t2((float16_t)1280.0, (float16_t)1280.0);
}

// 4 packed signed int8 (little-endian b0..b3) -> float16_t4 (b0, b1, b2, b3).
float16_t4 unpack_s8x4(uint u)
{
    uint flip = u ^ 0x80808080u;
    uint p0 = (flip & 0x00FF00FFu) + 0x64806480u;         // lanes b0, b2
    uint p1 = ((flip >> 8) & 0x00FF00FFu) + 0x64806480u;  // lanes b1, b3
    float16_t2 a = _lite_u8x2_to_f16(p0);
    float16_t2 b = _lite_u8x2_to_f16(p1);
    return float16_t4(a.x, b.x, a.y, b.y);
}

// 16 packed signed int8 (4 uint32) -> 16 float16_t, channel 0 first.
void unpack_s8x16(uint4 d, out float16_t a[16])
{
    float16_t4 v0 = unpack_s8x4(d.x);
    float16_t4 v1 = unpack_s8x4(d.y);
    float16_t4 v2 = unpack_s8x4(d.z);
    float16_t4 v3 = unpack_s8x4(d.w);
    a[0] = v0.x; a[1] = v0.y; a[2] = v0.z; a[3] = v0.w;
    a[4] = v1.x; a[5] = v1.y; a[6] = v1.z; a[7] = v1.w;
    a[8] = v2.x; a[9] = v2.y; a[10] = v2.z; a[11] = v2.w;
    a[12] = v3.x; a[13] = v3.y; a[14] = v3.z; a[15] = v3.w;
}

// 32 packed signed int8 (8 uint32) -> 32 float16_t.
void unpack_s8x32(const uint pw[8], out float16_t a[32])
{
    float16_t t0[16];
    float16_t t1[16];
    unpack_s8x16(uint4(pw[0], pw[1], pw[2], pw[3]), t0);
    unpack_s8x16(uint4(pw[4], pw[5], pw[6], pw[7]), t1);
    [unroll] for (uint i = 0; i < 16; i++)
    {
        a[i] = t0[i];
        a[i + 16u] = t1[i];
    }
}

// Accumulator (weights pre-scaled by 1/32) -> rounded integer MAC sum.
int round_i32(float16_t h)
{
    return (int)round((float)h * 32.0f);
}

#endif // LITE1080_FP16_HELPERS_HLSLI
