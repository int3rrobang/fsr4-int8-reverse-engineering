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
#ifndef LITE_P2_HIDDEN_G
#define LITE_P2_HIDDEN_G 8
#endif
#ifndef LITE_P3_HIDDEN_G
#define LITE_P3_HIDDEN_G 8
#endif

#define LITE_STRIDE_16 ((960u * LITE_K + 2u) * 16u)
#define LITE_STRIDE_32 ((480u * LITE_K + 2u) * 32u)
#define LITE_STRIDE_16H ((480u * LITE_K + 2u) * 16u)
#define LITE_HALF_16 (LITE_STRIDE_16H * (270u * LITE_K + 2u))
#define LITE_OFF_S1 (LITE_STRIDE_16 * (540u * LITE_K + 2u))
#define LITE_OFF_S2 (2u * LITE_OFF_S1)
#define LITE_OFF_S3 (LITE_OFF_S2 + LITE_HALF_16)

// Unified 131,072 B vega_fast t18 layout: duplicated (w, w) f16x2 dwords.
#define T18_P2_S1_W   44032u
#define T18_P2_PW1_W  53248u
#define T18_P2_PW2_W  61440u
#define T18_P3_S1_W   69632u
#define T18_P3_PW1_W  78848u
#define T18_P3_PW2_W  87040u
#define T18_P3_CT_W   95232u
#define T18_P2_S1_B   103424u
#define T18_P2_PW1_B  103488u
#define T18_P2_PW2_B  103744u
#define T18_P3_S1_B   103872u
#define T18_P3_PW1_B  103936u
#define T18_P3_PW2_B  104192u
#define T18_P3_CT_B   104320u
// Runtime-loaded duplicated f16x2 constants: [1024h, -128h, 127h, 0h].
// Prevents DXC from fusing min/max into scalar v_med3_f16 (+10 VGPRs) or
// folding (x + 1024h) - 1024h -> keeps packed v_pk_min/max/add_f16!
#define T18_POST_CONSTS 118016u

// Duplicated weight/bias dword -> splat float16_t2. Zero instructions: both
// halves of the dword are the same weight, so the SGPR is used directly.
float16_t2 vf_w(uint wd)
{
    float16_t w = asfloat16((uint16_t)(wd & 0xFFFFu));
    return float16_t2(w, w);
}

// Runtime-constant packed round+clamp: clamp first so |x| <= 128 << 1024,
// then magic-add +/- 1024h rounds to nearest even in packed v_pk_add_f16!
#define VF_ROUND_CLAMP_I8(v, rmagic, cmin, cmax) \
    min(max(round((v)), (cmin)), (cmax))

#define VF_ROUND_RELU_I8(v, rmagic, czero, cmax) \
    min(max(round((v)), (czero)), (cmax))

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

// Stage-1 3x3 partial conv on 16 int8 channels for 2 vertically adjacent pixels.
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

// Fused PW1 (32 -> hidden_g*8 + ReLU) -> PW2 (hidden_g*8 -> 32) on float16_t2.
// Supports rdrop hidden-channel pruning (hidden_g = 8 -> 64, 7 -> 56, 6 -> 48)
// and runtime-loaded constants to eliminate scalar v_med3_f16 / v_rndne_f16.
#define VF_PW12_FUSED(ibuf, w_pw1, b_pw1, w_pw2, b_pw2, feat, pw2, hidden_g, rmagic, czero, cmax) \
{ \
    VF_LOAD_BIAS16(ibuf, b_pw2, pw2, 0u); \
    VF_LOAD_BIAS16(ibuf, (b_pw2) + 64u, pw2, 16u); \
    [unroll] for (uint _hg = 0; _hg < (hidden_g); _hg++) \
    { \
        float16_t2 _h[8]; \
        VF_LOAD_BIAS8(ibuf, (b_pw1) + _hg * 32u, _h); \
        [unroll] for (uint _k = 0; _k < 32; _k++) \
            VF_FMA8((feat)[_k], ibuf, (w_pw1) + _hg * 32u + _k * ((hidden_g) * 32u), _h); \
        [unroll] for (uint _hc = 0; _hc < 8; _hc++) \
            _h[_hc] = VF_ROUND_RELU_I8(_h[_hc], rmagic, czero, cmax); \
        [unroll] for (uint _hc = 0; _hc < 8; _hc++) \
        { \
            VF_FMA16(_h[_hc], ibuf, (w_pw2) + _hg * 1024u + _hc * 128u, pw2, 0u); \
            VF_FMA16(_h[_hc], ibuf, (w_pw2) + _hg * 1024u + _hc * 128u + 64u, pw2, 16u); \
        } \
    } \
}

// Residual/skip epilogue: 16 channels x 2 pixels -> 4 int8 words per pixel.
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
