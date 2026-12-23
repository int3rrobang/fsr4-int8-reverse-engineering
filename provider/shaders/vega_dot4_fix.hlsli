// SPDX-License-Identifier: MIT
// Vega / GCN5 (gfx900/gfx902/gfx904/gfx90c) & RDNA 1 (gfx1010) INT8 dot4
// helpers for AMD FSR 4 clean-room HLSL kernels.
//
// Background (see zgauthier2000/fsr4-shader-performance-overrides PR #66):
//   On GPUs without native v_dot4_i32_i8 (Vega 8 gfx902, RX Vega gfx900,
//   Renoir/Cezanne gfx90c, RDNA 1 gfx1010), Windows amdxc64.dll lowers
//   dx.op.dot4AddPacked.i32 (opcode 163) to four v_mul_i32_i24_sdwa byte
//   products. When either packed operand is a compile-time constant (or
//   constant-folded from a static const array / alloca+phi weight table),
//   amdxc64.dll zero-extends extracted bytes (0x80 -> +128) instead of
//   sign-extending (-128), causing postpass exp() overflow -> NaN -> black
//   screen.
//
// Two compile-time modes are provided:
//   1. -DFSR4_VEGA_DOT4_DYN (BIT-EXACT BASELINE):
//      XORs constant/dynamic operands with `gid.x >> 31u` (always 0 at runtime
//      since D3D12 max dispatch per dimension is 65535). Forces amdxc64.dll
//      onto the dynamic `v_mul_i32_i24_sdwa sext(BYTE_k)` lowering while
//      keeping uniform weights in SGPRs. Zero root-signature changes.
//
//   2. -DFSR4_VEGA_FP16_DOT4 (APPROXIMATE PACKED-FP16 SPEED EXPERIMENT):
//      Replaces software-emulated dot4add_i8packed with native 2x-rate packed
//      FP16 multiplies (`v_pk_mul_f16` on Vega gfx902) + FP32 accumulation.
//      Requires `-enable-16bit-types` and `-T cs_6_6` (or `cs_6_4`).
//      Precision note: every int8 in [-128, 127] is exact in IEEE-754 binary16,
//      but binary16 has 11 bits of significand (integer-exact up to 2048).
//      Products in (2048, 16384] round to multiples of 2/4/8 (e.g. 127*127 =
//      16129 -> 16128), so this path is APPROXIMATE — benchmark visual quality
//      (PSNR/SSIM) against the bit-exact `--vega-fix` baseline on replays.
//      Eliminates all dx.op.dot4AddPacked calls (immune to the amdxc64.dll bug).

#ifndef FSR4_VEGA_DOT4_FIX_HLSLI
#define FSR4_VEGA_DOT4_FIX_HLSLI

#ifdef FSR4_VEGA_DOT4_DYN
#define FSR4_VEGA_ZERO_INIT(gid) const uint _fsr4_vega_zero = ((gid).x >> 31u)
#define FSR4_DOT4_I8(dyn_a, const_b, acc) \
    dot4add_i8packed((dyn_a), ((const_b) ^ _fsr4_vega_zero), (acc))
#define FSR4_DOT4_I8_BOTH(a, b, acc) \
    dot4add_i8packed(((a) ^ _fsr4_vega_zero), ((b) ^ _fsr4_vega_zero), (acc))

#elif defined(FSR4_VEGA_FP16_DOT4)
#define FSR4_VEGA_ZERO_INIT(gid) const uint _fsr4_vega_zero = 0u

// Sign-extend 4 packed int8 lanes into float16_t4 (all int8 values [-128,127]
// are exact in IEEE-754 binary16).
static float16_t4 _fsr4_unpack_s8x4_f16(uint packed)
{
    int b0 = (int)(packed << 24u) >> 24;
    int b1 = (int)(packed << 16u) >> 24;
    int b2 = (int)(packed <<  8u) >> 24;
    int b3 = (int)(packed)        >> 24;
    return float16_t4((float16_t)b0, (float16_t)b1, (float16_t)b2, (float16_t)b3);
}

// Approximate packed-FP16 dot4 targeting Vega's 2x-rate v_pk_mul_f16.
// Exact for |a_k * b_k| <= 2048; rounds to step 2/4/8 for larger products up
// to 16384. Promoted to float32 before summing so 4 * 16384 = 65536 never
// overflows FP16 max (65504).
static int _fsr4_dot4_i8_via_f16(uint a_packed, uint b_packed, int acc)
{
    float16_t4 va = _fsr4_unpack_s8x4_f16(a_packed);
    float16_t4 vb = _fsr4_unpack_s8x4_f16(b_packed);
    float16_t2 p01 = va.xy * vb.xy;
    float16_t2 p23 = va.zw * vb.zw;
    float sum = ((float)p01.x + (float)p01.y) + ((float)p23.x + (float)p23.y);
    return acc + (int)sum;
}

#define FSR4_DOT4_I8(dyn_a, const_b, acc)      _fsr4_dot4_i8_via_f16((dyn_a), (const_b), (acc))
#define FSR4_DOT4_I8_BOTH(a, b, acc)           _fsr4_dot4_i8_via_f16((a), (b), (acc))

#else
#define FSR4_VEGA_ZERO_INIT(gid) const uint _fsr4_vega_zero = 0u
#define FSR4_DOT4_I8(dyn_a, const_b, acc)      dot4add_i8packed((dyn_a), (const_b), (acc))
#define FSR4_DOT4_I8_BOTH(a, b, acc)           dot4add_i8packed((a), (b), (acc))
#endif

#endif // FSR4_VEGA_DOT4_FIX_HLSLI
