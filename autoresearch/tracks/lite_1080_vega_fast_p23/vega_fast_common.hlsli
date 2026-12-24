// SPDX-License-Identifier: MIT
// Shared helpers for the Vega 8 (gfx902) Rapid Packed Math 2-pixel FP16
// Lite pass2/pass3a/pass3b track. Every float16_t2 holds two horizontally
// adjacent pixels; scalar uniform FP16 weights are broadcast to both halves so
// the driver emits 2x-rate v_pk_fma_f16.
//
// The FP16 weight tables store every weight as a duplicated dword (w, w) so
// the scalar operand can be used directly by v_pk_fma_f16 without the
// per-weight `s_bfe_u32` extraction that a packed (w0, w1) pair would need.
//
// NOTE: everything is a macro, not a function taking arrays, because DXC
// materializes array parameters as local-memory allocas (measured 2-3x slower).

#ifndef VEGA_FAST_COMMON_HLSLI
#define VEGA_FAST_COMMON_HLSLI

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

// t18_vega_dup.bin layout: duplicated (w, w) f16x2 dwords, [k][oc] order.
// Stage-1 weights carry the full requant scale (pass2 1/256, pass3 1/256),
// PW1 weights carry ReLU requant (pass2 1/256, pass3 1/128).
#define T18_P2_S1_W   32768u
#define T18_P2_PW1_W  41984u
#define T18_P2_PW2_W  50176u
#define T18_P3_S1_W   58368u
#define T18_P3_PW1_W  67584u
#define T18_P3_PW2_W  75776u
#define T18_P3_CT_W   83968u
#define T18_P2_S1_B   92160u
#define T18_P2_PW1_B  92224u
#define T18_P2_PW2_B  92480u
#define T18_P3_S1_B   92608u
#define T18_P3_PW1_B  92672u
#define T18_P3_PW2_B  92928u
#define T18_P3_CT_B   93056u

// Duplicated weight/bias dword -> splat float16_t2. Zero instructions: both
// halves of the dword are the same weight, so the SGPR is used directly.
float16_t2 vf_w(uint wd)
{
    float16_t w = asfloat16((uint16_t)(wd & 0xFFFFu));
    return float16_t2(w, w);
}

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

// Load 8 duplicated f16 biases at byte offset off into acc[0..7].
#define VF_LOAD_BIAS8(buf, off, acc) \
{ \
    uint4 _b0 = (buf).Load4(off); \
    uint4 _b1 = (buf).Load4((off) + 16u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        (acc)[_c] = vf_w(_b0[_c]); \
        (acc)[_c + 4u] = vf_w(_b1[_c]); \
    } \
}

// Load 16 duplicated f16 biases at byte offset off into acc[base..base+15].
#define VF_LOAD_BIAS16(buf, off, acc, base) \
{ \
    uint4 _b0 = (buf).Load4(off); \
    uint4 _b1 = (buf).Load4((off) + 16u); \
    uint4 _b2 = (buf).Load4((off) + 32u); \
    uint4 _b3 = (buf).Load4((off) + 48u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        (acc)[(base) + _c]       = vf_w(_b0[_c]); \
        (acc)[(base) + _c + 4u]  = vf_w(_b1[_c]); \
        (acc)[(base) + _c + 8u]  = vf_w(_b2[_c]); \
        (acc)[(base) + _c + 12u] = vf_w(_b3[_c]); \
    } \
}

// 8 output-channel FMA with duplicated weights (32 B contiguous at off).
#define VF_FMA8(ak, buf, off, acc) \
{ \
    uint4 _w0 = (buf).Load4(off); \
    uint4 _w1 = (buf).Load4((off) + 16u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        (acc)[_c]      = mad(ak, vf_w(_w0[_c]), (acc)[_c]); \
        (acc)[_c + 4u] = mad(ak, vf_w(_w1[_c]), (acc)[_c + 4u]); \
    } \
}

// 16 output-channel FMA with duplicated weights (64 B contiguous at off)
// into acc[base..base+15].
#define VF_FMA16(ak, buf, off, acc, base) \
{ \
    uint4 _w0 = (buf).Load4(off); \
    uint4 _w1 = (buf).Load4((off) + 16u); \
    uint4 _w2 = (buf).Load4((off) + 32u); \
    uint4 _w3 = (buf).Load4((off) + 48u); \
    [unroll] for (uint _c = 0; _c < 4; _c++) \
    { \
        (acc)[(base) + _c]       = mad(ak, vf_w(_w0[_c]), (acc)[(base) + _c]); \
        (acc)[(base) + _c + 4u]  = mad(ak, vf_w(_w1[_c]), (acc)[(base) + _c + 4u]); \
        (acc)[(base) + _c + 8u]  = mad(ak, vf_w(_w2[_c]), (acc)[(base) + _c + 8u]); \
        (acc)[(base) + _c + 12u] = mad(ak, vf_w(_w3[_c]), (acc)[(base) + _c + 12u]); \
    } \
}

// Stage-1 3x3 partial conv on 16 int8 channels for 2 vertically adjacent
// pixels (x, y2) and (x, y2+1). The 3x3 windows overlap in rows y2+1/y2+2, so
// only 3 columns x 4 rows are loaded. The center column (rows y2+1/y2+2) is
// also the residual for stage 3, so it is stashed in the groupshared residual
// buffer (sres[stid*4 + 0..1]) instead of being re-read from global memory. Fully unrolled so every weight offset is
// a compile-time constant (immediate s_buffer_load offset, no offset SGPR).
#define VF_STAGE1_3X3(sbuf, wbuf, in_base, stride16h, wbase, bbase, x, y2, acc, sres, stid) \
{ \
    VF_LOAD_BIAS16(wbuf, bbase, acc, 0u); \
    uint _col0 = (in_base) + (y2) * (stride16h) + (x) * 16u; \
    [unroll] for (uint _kx = 0; _kx < 3; _kx++) \
    { \
        uint _c = _col0 + _kx * 16u; \
        uint4 _d0 = (sbuf).Load4(_c); \
        uint4 _d1 = (sbuf).Load4(_c + (stride16h)); \
        uint4 _d2 = (sbuf).Load4(_c + 2u * (stride16h)); \
        uint4 _d3 = (sbuf).Load4(_c + 3u * (stride16h)); \
        if (_kx == 1u) \
        { \
            (sres)[(stid) * 4u + 0u] = _d1; \
            (sres)[(stid) * 4u + 1u] = _d2; \
        } \
        [unroll] for (uint _ky = 0; _ky < 3; _ky++) \
        { \
            uint4 _da = (_ky == 0u) ? _d0 : ((_ky == 1u) ? _d1 : _d2); \
            uint4 _db = (_ky == 0u) ? _d1 : ((_ky == 1u) ? _d2 : _d3); \
            uint _tap_base = (wbase) + (_ky * 3u + _kx) * 1024u; \
            [unroll] for (uint _w = 0; _w < 4; _w++) \
            { \
                uint _f0 = _da[_w] ^ 0x80808080u; \
                uint _f1 = _db[_w] ^ 0x80808080u; \
                [unroll] for (uint _j = 0; _j < 4; _j++) \
                { \
                    float16_t2 _ak = vf_magic_pair(_f0, _f1, _j); \
                    uint _k = _w * 4u + _j; \
                    VF_FMA16(_ak, wbuf, _tap_base + _k * 64u, acc, 0u); \
                } \
            } \
        } \
    } \
}

// Fused PW1 (32->64 + ReLU) -> PW2 (64->32) on float16_t2 hidden activations.
// Hidden channels are processed in 8 groups of 8 so the hidden vector never
// needs int8 pack/unpack and only 8 VGPRs are live at a time. pw2[0..31] are
// accumulated in registers. PW1 weights are pre-scaled by the ReLU requant.
// The group loop is fully unrolled: loop-carried float16_t2 arrays get
// scalarized by DXC on gfx9 (2 VGPRs per channel), while the unrolled form
// keeps everything packed and turns all weight offsets into constants.
#define VF_PW12_FUSED(ibuf, w_pw1, b_pw1, w_pw2, b_pw2, feat, pw2) \
{ \
    VF_LOAD_BIAS16(ibuf, b_pw2, pw2, 0u); \
    VF_LOAD_BIAS16(ibuf, (b_pw2) + 64u, pw2, 16u); \
    [unroll] for (uint _hg = 0; _hg < 8; _hg++) \
    { \
        float16_t2 _h[8]; \
        VF_LOAD_BIAS8(ibuf, (b_pw1) + _hg * 32u, _h); \
        [unroll] for (uint _k = 0; _k < 32; _k++) \
            VF_FMA8((feat)[_k], ibuf, (w_pw1) + _hg * 32u + _k * 256u, _h); \
        [unroll] for (uint _hc = 0; _hc < 8; _hc++) \
            _h[_hc] = min(max(round(_h[_hc]), (float16_t2)0.0h), (float16_t2)127.0h); \
        [unroll] for (uint _hc = 0; _hc < 8; _hc++) \
        { \
            VF_FMA16(_h[_hc], ibuf, (w_pw2) + _hg * 1024u + _hc * 128u, pw2, 0u); \
            VF_FMA16(_h[_hc], ibuf, (w_pw2) + _hg * 1024u + _hc * 128u + 64u, pw2, 16u); \
        } \
    } \
}

// Residual/skip epilogue: 16 channels x 2 pixels -> 4 int8 words per pixel.
// out = mad(acc, am, res * rm), packed with pack_clamp_s8.
// use_cvt selects vf_pair_cvt (true) or vf_magic_pair (false) for unpacking
// the residual words ra/rb (pixel0/pixel1, 16 int8 channels each).
#define VF_EPILOGUE16(acc, base, ra, rb, am, rm, use_cvt, ow0, ow1) \
{ \
    float16_t2 _am2 = float16_t2((am), (am)); \
    float16_t2 _rm2 = float16_t2((rm), (rm)); \
    int4 _q0, _q1; \
    [unroll] for (uint _i = 0; _i < 16; _i++) \
    { \
        uint _w0 = (_i < 8u) ? ((_i < 4u) ? (ra).x : (ra).y) : ((_i < 12u) ? (ra).z : (ra).w); \
        uint _w1 = (_i < 8u) ? ((_i < 4u) ? (rb).x : (rb).y) : ((_i < 12u) ? (rb).z : (rb).w); \
        float16_t2 _r; \
        if (use_cvt) \
            _r = vf_pair_cvt(_w0, _w1, _i & 3u); \
        else \
            _r = vf_magic_pair(_w0 ^ 0x80808080u, _w1 ^ 0x80808080u, _i & 3u); \
        float16_t2 _v = mad((acc)[(base) + _i], _am2, _r * _rm2); \
        int _ix = (int)round(_v.x); \
        int _iy = (int)round(_v.y); \
        uint _j = _i & 3u; \
        if (_j == 0u) { _q0.x = _ix; _q1.x = _iy; } \
        else if (_j == 1u) { _q0.y = _ix; _q1.y = _iy; } \
        else if (_j == 2u) { _q0.z = _ix; _q1.z = _iy; } \
        else \
        { \
            _q0.w = _ix; _q1.w = _iy; \
            (ow0)[_i >> 2] = (uint)pack_clamp_s8(_q0); \
            (ow1)[_i >> 2] = (uint)pack_clamp_s8(_q1); \
        } \
    } \
}

#endif // VEGA_FAST_COMMON_HLSLI
