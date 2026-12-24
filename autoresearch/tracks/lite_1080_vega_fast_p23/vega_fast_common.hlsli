// SPDX-License-Identifier: MIT
// Shared helpers for the Vega 8 (gfx902) Rapid Packed Math 2-pixel FP16
// Lite pass2/pass3 track. Every float16_t2 holds two horizontally adjacent
// pixels; scalar uniform FP16 weights are broadcast to both halves so the
// driver emits 2x-rate v_pk_fma_f16 (measured ~610 G MAC/s vs ~330 G FP32).
//
// NOTE: everything is a macro, not a function taking arrays, because DXC
// materializes array parameters as local-memory allocas (measured 2-3x slower).

#ifndef VEGA_FAST_COMMON_HLSLI
#define VEGA_FAST_COMMON_HLSLI

// Magic-number int8 -> binary16 conversion for a pair of pixels.
// f0/f1 are the two pixels' 4x int8 words already XORed with 0x80808080.
// 0x6480 + byte is 1152.0 + byte in binary16; subtract 1280.0 -> signed int8.
float16_t2 vf_magic_pair(uint f0, uint f1, uint j)
{
    uint s = j * 8u;
    uint pu = 0x64806480u + ((f0 >> s) & 0xFFu) + (((f1 >> s) & 0xFFu) << 16);
    return float16_t2(asfloat16((uint16_t)(pu & 0xFFFFu)), asfloat16((uint16_t)(pu >> 16)))
         - float16_t2((float16_t)1280.0, (float16_t)1280.0);
}

// Direct signed int8 -> binary16 pair conversion for raw words.
// Sign-extends byte j via (x << (24 - 8j)) >> 24 (arithmetic shift).
float16_t2 vf_pair_cvt(uint f0, uint f1, uint j)
{
    uint s = 24u - j * 8u;
    int b0 = ((int)(f0 << s)) >> 24;
    int b1 = ((int)(f1 << s)) >> 24;
    return float16_t2((float16_t)b0, (float16_t)b1);
}

// Load 16 pre-scaled f16 biases at byte offset off, broadcast to both pixels.
#define VF_LOAD_BIAS16(buf, off, acc) \
{ \
    uint4 _b0 = (buf).Load4(off); \
    uint4 _b1 = (buf).Load4((off) + 16u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        float16_t _l0 = asfloat16((uint16_t)(_b0[_c] & 0xFFFFu)); \
        float16_t _h0 = asfloat16((uint16_t)(_b0[_c] >> 16)); \
        (acc)[_c * 2u + 0u] = float16_t2(_l0, _l0); \
        (acc)[_c * 2u + 1u] = float16_t2(_h0, _h0); \
        float16_t _l1 = asfloat16((uint16_t)(_b1[_c] & 0xFFFFu)); \
        float16_t _h1 = asfloat16((uint16_t)(_b1[_c] >> 16)); \
        (acc)[8u + _c * 2u + 0u] = float16_t2(_l1, _l1); \
        (acc)[8u + _c * 2u + 1u] = float16_t2(_h1, _h1); \
    } \
}

// 16 output-channel FMA: acc[oc] = mad(ak, (w,w), acc[oc]).
// Weights are 16 f16 (32 B) contiguous at byte offset off. The two 16 B
// halves are streamed through one uint4 to keep live VGPRs low.
#define VF_FMA16(ak, buf, off, acc) \
{ \
    uint4 _w = (buf).Load4(off); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        float16_t _wl = asfloat16((uint16_t)(_w[_c] & 0xFFFFu)); \
        float16_t _wh = asfloat16((uint16_t)(_w[_c] >> 16)); \
        (acc)[_c * 2u + 0u] = mad(ak, float16_t2(_wl, _wl), (acc)[_c * 2u + 0u]); \
        (acc)[_c * 2u + 1u] = mad(ak, float16_t2(_wh, _wh), (acc)[_c * 2u + 1u]); \
    } \
    _w = (buf).Load4((off) + 16u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        float16_t _wl = asfloat16((uint16_t)(_w[_c] & 0xFFFFu)); \
        float16_t _wh = asfloat16((uint16_t)(_w[_c] >> 16)); \
        (acc)[8u + _c * 2u + 0u] = mad(ak, float16_t2(_wl, _wl), (acc)[8u + _c * 2u + 0u]); \
        (acc)[8u + _c * 2u + 1u] = mad(ak, float16_t2(_wh, _wh), (acc)[8u + _c * 2u + 1u]); \
    } \
}

// Pack 16 f16x2 channels (acc[0..15]) into 4 int8 words per pixel.
// scale is the requant multiplier; relu applies max(x,0) first.
#define VF_PACK16(acc, sc, relu, p0, p1) \
{ \
    uint _t0[4]; \
    uint _t1[4]; \
    [unroll] for (uint _g = 0; _g < 4; _g++) \
    { \
        float16_t2 _v0 = (acc)[_g * 4u + 0u] * (sc); \
        float16_t2 _v1 = (acc)[_g * 4u + 1u] * (sc); \
        float16_t2 _v2 = (acc)[_g * 4u + 2u] * (sc); \
        float16_t2 _v3 = (acc)[_g * 4u + 3u] * (sc); \
        if (relu) \
        { \
            _v0 = max(_v0, (float16_t2)0.0h); \
            _v1 = max(_v1, (float16_t2)0.0h); \
            _v2 = max(_v2, (float16_t2)0.0h); \
            _v3 = max(_v3, (float16_t2)0.0h); \
        } \
        int4 _q0 = int4((int)round(_v0.x), (int)round(_v1.x), (int)round(_v2.x), (int)round(_v3.x)); \
        int4 _q1 = int4((int)round(_v0.y), (int)round(_v1.y), (int)round(_v2.y), (int)round(_v3.y)); \
        _t0[_g] = (uint)pack_clamp_s8(_q0); \
        _t1[_g] = (uint)pack_clamp_s8(_q1); \
    } \
    (p0) = uint4(_t0[0], _t0[1], _t0[2], _t0[3]); \
    (p1) = uint4(_t1[0], _t1[1], _t1[2], _t1[3]); \
}

// Stage-1 3x3 partial conv on 16 int8 channels for 2 horizontally adjacent
// pixels. Streaming column loads share 6/9 loads. acc is initialized from the
// pre-scaled bias and accumulates (weights and bias pre-scaled by 1/64).
#define VF_STAGE1_3X3(sbuf, wbuf, in_base, stride16h, wbase, bbase, x2, y, acc) \
{ \
    VF_LOAD_BIAS16(wbuf, bbase, acc); \
    [loop] for (uint _ky = 0; _ky < 3; _ky++) \
    { \
        uint _row = (in_base) + ((y) + _ky) * (stride16h) + (x2) * 16u; \
        uint4 _d_prev = (sbuf).Load4(_row); \
        [unroll] for (uint _kx = 0; _kx < 3; _kx++) \
        { \
            uint4 _d_next = (sbuf).Load4(_row + (_kx + 1u) * 16u); \
            uint _tap_base = (wbase) + (_ky * 3u + _kx) * 512u; \
            [unroll] for (uint _w = 0; _w < 4; _w++) \
            { \
                uint _f0 = _d_prev[_w] ^ 0x80808080u; \
                uint _f1 = _d_next[_w] ^ 0x80808080u; \
                [unroll] for (uint _j = 0; _j < 4; _j++) \
                { \
                    float16_t2 _ak = vf_magic_pair(_f0, _f1, _j); \
                    uint _k = _w * 4u + _j; \
                    VF_FMA16(_ak, wbuf, _tap_base + _k * 32u, acc); \
                } \
            } \
            _d_prev = _d_next; \
        } \
    } \
}

// Streamed epilogue: 4 channels at constant acc base index -> one int8 word per
// pixel. out = mad(acc, am2, res * rm2), where res is unpacked from the int8
// words w0/w1 (pixel0/pixel1).
#define VF_PACK4_MAD(acc, base, w0, w1, am2, rm2, out0, out1) \
{ \
    uint _f0 = (w0) ^ 0x80808080u; \
    uint _f1 = (w1) ^ 0x80808080u; \
    float16_t2 _r0 = vf_magic_pair(_f0, _f1, 0u); \
    float16_t2 _r1 = vf_magic_pair(_f0, _f1, 1u); \
    float16_t2 _r2 = vf_magic_pair(_f0, _f1, 2u); \
    float16_t2 _r3 = vf_magic_pair(_f0, _f1, 3u); \
    float16_t2 _v0 = mad((acc)[(base) + 0u], am2, _r0 * rm2); \
    float16_t2 _v1 = mad((acc)[(base) + 1u], am2, _r1 * rm2); \
    float16_t2 _v2 = mad((acc)[(base) + 2u], am2, _r2 * rm2); \
    float16_t2 _v3 = mad((acc)[(base) + 3u], am2, _r3 * rm2); \
    (out0) = (uint)pack_clamp_s8(int4((int)round(_v0.x), (int)round(_v1.x), (int)round(_v2.x), (int)round(_v3.x))); \
    (out1) = (uint)pack_clamp_s8(int4((int)round(_v0.y), (int)round(_v1.y), (int)round(_v2.y), (int)round(_v3.y))); \
}

#endif // VEGA_FAST_COMMON_HLSLI
