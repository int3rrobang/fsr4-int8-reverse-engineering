#!/usr/bin/env python3
"""Build the FFX-compatible FSR 4.1.2 Lite (1080p Standard) INT8 provider DLL
from clean-room HLSL sources plus a user-supplied official AMD 4.1.2 Lite DLL.

Zero AMD shader/weight bytes are vendored in this repo:
  1. Carves the 27,392 B Lite Standard initializer (t21_lite_std, SHA-256
     4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e) from
     --dll and zero-pads it to 131,072 B for t18 upload.
  2. Compiles the 9 Lite 1080p clean-room kernels, their cs1/2/3 PRE/POST
     colour variants, AE (ae_ours.hlsl), and the 5 RCAS variants via dxc.
     With --vega-fix (bit-exact) or --vega-fp16 (experimental), compiles the
     Vega-safe dot4 paths and audits every dot4 DXBC (unsafe_calls=0).
  3. Generates the provider411 codegen headers/sources into --gen-dir.
  4. Invokes CMake with -DFSR411_LITE_1080=ON to build
     amd_fidelityfx_upscaler_dx12.dll (and optionally runs ffx411_smoke).

Usage:
    python provider/scripts/build_412_lite_dll.py --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK checkout> [--vega-fix] [--build-dir ...] [--smoke]
"""
import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import dxc_cache

PROVIDER_DIR = PUBLIC_ROOT / "provider/host"
SHADERS = PUBLIC_ROOT / "provider/shaders"
SHADER_SHIM_DIR = SHADERS / "sdk_shim"
MINGW_TOOLCHAIN = PUBLIC_ROOT / "cmake/mingw-w64-x86_64.cmake"
LITE_MANIFEST = SHADERS / "reimpl412_lite/manifest_412_lite_1080.json"
LITE_UP_SIZE = 27392
LITE_UP_SHA = "4c57292d9963e82dec86134060eef0c2b66214cd1a31a9e9bc73739b5fe2d1d7"
CAS_HLSL = PROVIDER_DIR / "cas_sharpen.hlsl"

AE_SYM = "shaders_ffx_fsr4_spd_autoexposure_pass"
CAS_VARIANTS = [("ae0", 0, 0), ("ae1", 0, 1), ("cs1", 1, 0), ("cs2", 2, 0), ("cs3", 3, 0)]
COLOR_CS = (1, 2, 3)
COLOR_CS_NAMES = {1: "NON_LINEAR", 2: "SRGB", 3: "PQ"}
EXPOSURE_NAMES = ("r_auto_exposure_texture", "r_input_exposure")
PREPOST_NO_SRV = 0xFFFFFFFF
SDK_EXPOSURE_SRV = 17
NO_AE_EXPOSURE_SRV = 6

PRE_CBV_SIZE = 35584
POST_CBV_SIZE = 24576
TENSOR_SLOTS = 17
INIT_BUF_SIZE = 131072
INIT_BUF_SIZE_VEGA_OPT = 294912
WORK_W, WORK_H = 960, 540
UP_W, UP_H = 1920, 1080
_SLOT_LEVELS = ["W", "U", "W", "W", "H", "H", "H", "Q", "Q", "Q",
                "H", "H", "W", "W", "U", "U", "U"]

# Unified 294,912 B t18 expansion tables for --target vega-opt (zero dot4):
#   [0,      27392)   original carved int8 initializer verbatim
#   [32768,  49152)   POST FP32 weights (DW/PW1/PW2/CT2D)
#   [131072, 262144)  pass1..3 FP32 weights at 131072 + 4 * X
#   [262144, 294912)  pass1..3 FP32 biases  at 262144 + X
_VEGA_T18_F32 = 131072
_VEGA_T18_B32 = 262144
_VEGA_POST_WEIGHT_MAP = (
    (23040, 2304, 32768),  # DW 3x3: 9*16*16 int8 -> 9216 B
    (25472,  512, 41984),  # PW1:    32*16   int8 -> 2048 B
    (26112,  512, 44032),  # PW2:    16*32   int8 -> 2048 B
    (26752,  512, 46080),  # CT2D:   4*8*16  int8 -> 2048 B
)
_VEGA_MID_WEIGHT_BLOCKS = (
    (1152, 3456), (3584, 4096), (4224, 4736), (4864, 6912),
    (7040, 9344), (9472, 11520), (11776, 13824),
    (13952, 16256), (16384, 18432), (18688, 20736), (20864, 22912),
)
_VEGA_MID_BIAS_BLOCKS = (
    (3456, 3520), (4096, 4224), (4736, 4800), (6912, 7040),
    (9344, 9408), (11520, 11776), (13824, 13952),
    (16256, 16320), (18432, 18688), (20736, 20864), (22912, 22976),
)


def expand_t18_vega_opt(raw: bytes) -> bytes:
    if len(raw) < 27392:
        raise ValueError(f"t18 source too small: {len(raw)} < 27392")
    out = bytearray(INIT_BUF_SIZE_VEGA_OPT)
    out[0:27392] = raw[:27392]
    for src_off, count, dst_off in _VEGA_POST_WEIGHT_MAP:
        vals = struct.unpack_from(f"<{count}b", raw, src_off)
        struct.pack_into(f"<{count}f", out, dst_off, *(float(v) for v in vals))
    for a, b in _VEGA_MID_WEIGHT_BLOCKS:
        count = b - a
        vals = struct.unpack_from(f"<{count}b", raw, a)
        struct.pack_into(f"<{count}f", out, _VEGA_T18_F32 + a * 4, *(float(v) for v in vals))
    for a, b in _VEGA_MID_BIAS_BLOCKS:
        count = (b - a) // 4
        vals = struct.unpack_from(f"<{count}i", raw, a)
        struct.pack_into(f"<{count}f", out, _VEGA_T18_B32 + a, *(float(v) for v in vals))
    return bytes(out)


def _pack_f16_le(val: float) -> bytes:
    return struct.pack("<e", val)


def _pack_dup_f16_le(val: float) -> bytes:
    h = struct.unpack("<H", struct.pack("<e", val))[0]
    return struct.pack("<I", h | (h << 16))


def _pack_f16x2_le(a: float, b: float) -> bytes:
    ha = struct.unpack("<H", struct.pack("<e", a))[0]
    hb = struct.unpack("<H", struct.pack("<e", b))[0]
    return struct.pack("<I", ha | (hb << 16))


def _compute_rdrop_order(raw: bytes, is_up: bool = False) -> tuple[list[int], list[int]]:
    """Compute activation-weighted robust channel rankings (rdrop) for pass2 & pass3.

    Deterministic calibration on both spatially-correlated natural-like and uniform
    synthetic 64x64 inputs through exact int8 pass1 -> pass2 -> pass3.
    """
    import numpy as np

    def i8(off, n): return np.frombuffer(raw, np.int8, n, off).copy()
    def i32(off, n): return np.frombuffer(raw, np.int32, n, off).astype(np.int64)
    def mm(x, w): return np.rint(x.astype(np.float32) @ w.astype(np.float32).T).astype(np.int64)
    def rq(v, s):
        hm1 = (1 << (s - 1)) - 1
        return np.clip((v + hm1 + ((v >> s) & 1)) >> s, -128, 127).astype(np.int8)
    def rqr(v, s):
        hm1 = (1 << (s - 1)) - 1
        return np.clip(np.maximum(((v + hm1 + ((v >> s) & 1)) >> s), 0), 0, 127).astype(np.int8)

    rng = np.random.default_rng(42)
    H, W = 64, 64
    H2, W2 = H // 2, W // 2

    z = rng.normal(0.0, 34.0, (H + 4, W + 4, 16))
    x_nat = np.clip(np.rint(0.5 * z[1:-1, 1:-1] + 0.125 * (
        z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:])), -128, 127).astype(np.int8)
    x_syn = rng.integers(-64, 65, (H + 2, W + 2, 16), dtype=np.int8)
    for arr in (x_nat, x_syn):
        arr[0, :, :] = 0; arr[-1, :, :] = 0; arr[:, 0, :] = 0; arr[:, -1, :] = 0

    w1_dw = i8(1152, 9 * 16 * 16).reshape(9, 16, 16); b1_dw = i32(3456, 16)
    w1_p1 = i8(3584, 32 * 16).reshape(32, 16); b1_p1 = i32(4096, 32)
    w1_p2 = i8(4224, 16 * 32).reshape(16, 32); b1_p2 = i32(4736, 16)
    w1_ds = i8(4864, 4 * 32 * 16).reshape(4, 32, 16); b1_ds = i32(6912, 32)
    w2_s1 = i8(7040, 9 * 16 * 16).reshape(9, 16, 16); b2_s1 = i32(9344, 16)
    w2_p1 = i8(9472, 64 * 32).reshape(64, 32); b2_p1 = i32(11520, 64)
    w2_p2 = i8(11776, 32 * 64).reshape(32, 64); b2_p2 = i32(13824, 32)
    w3_s1 = i8(13952, 9 * 16 * 16).reshape(9, 16, 16); b3_s1 = i32(16256, 16)
    w3_p1 = i8(16384, 64 * 32).reshape(64, 32); b3_p1 = i32(18432, 64)
    w3_p2 = i8(18688, 32 * 64).reshape(32, 64)

    p2_acts, p3_acts = [], []
    for p0 in (x_nat, x_syn):
        acc = np.zeros((H, W, 16), np.int64) + b1_dw
        for dy in range(3):
            for dx in range(3):
                acc += mm(p0[dy:dy + H, dx:dx + W].reshape(-1, 16), w1_dw[dy * 3 + dx]).reshape(H, W, 16)
        dw_o = rq(acc, 8 if is_up else 7)
        h1 = rqr(mm(dw_o.reshape(-1, 16), w1_p1).reshape(H, W, 32) + b1_p1, 8 if is_up else 9)
        c1 = mm(h1.reshape(-1, 32), w1_p2).reshape(H, W, 16) + b1_p2
        pw2_o = rq((p0[1:H + 1, 1:W + 1].astype(np.int64) << 5) + c1, 6)
        cols = [pw2_o[ty::2, tx::2].reshape(H2 * W2, 16) for ty in range(2) for tx in range(2)]
        acc = mm(np.concatenate(cols, axis=1), np.concatenate([w1_ds[t] for t in range(4)], axis=1)).reshape(H2, W2, 32) + b1_ds
        s2 = np.zeros((H2 + 2, W2 + 2, 16), np.int8)
        s3 = np.zeros((H2 + 2, W2 + 2, 16), np.int8)
        s2[1:H2 + 1, 1:W2 + 1] = rq(acc[..., :16] << 1, 7)
        s3[1:H2 + 1, 1:W2 + 1] = rq(acc[..., 16:], 7)

        acc = np.zeros((H2, W2, 16), np.int64) + b2_s1
        for dy in range(3):
            for dx in range(3):
                acc += mm(s2[dy:dy + H2, dx:dx + W2].reshape(-1, 16), w2_s1[dy * 3 + dx]).reshape(H2, W2, 16)
        f2 = np.concatenate([rq(acc, 8), s3[1:H2 + 1, 1:W2 + 1]], axis=2)
        h2 = rqr(mm(f2.reshape(-1, 32), w2_p1).reshape(H2, W2, 64) + b2_p1, 8)
        p2_acts.append(h2)
        c2 = mm(h2.reshape(-1, 64), w2_p2).reshape(H2, W2, 32) + b2_p2
        r2 = np.concatenate([s2[1:H2 + 1, 1:W2 + 1], s3[1:H2 + 1, 1:W2 + 1]], axis=2).astype(np.int64)
        p2_lo = np.zeros((H2 + 2, W2 + 2, 16), np.int8)
        p2_hi = np.zeros((H2 + 2, W2 + 2, 16), np.int8)
        p2_lo[1:H2 + 1, 1:W2 + 1] = rq((c2[..., :16] << 1) + (r2[..., :16] << 6), 7)
        p2_hi[1:H2 + 1, 1:W2 + 1] = rq(c2[..., 16:] + (r2[..., 16:] << 6), 7)

        acc = np.zeros((H2, W2, 16), np.int64) + b3_s1
        for dy in range(3):
            for dx in range(3):
                acc += mm(p2_lo[dy:dy + H2, dx:dx + W2].reshape(-1, 16), w3_s1[dy * 3 + dx]).reshape(H2, W2, 16)
        f3 = np.concatenate([rq(acc, 9 if is_up else 8), p2_hi[1:H2 + 1, 1:W2 + 1]], axis=2)
        h3 = rqr(mm(f3.reshape(-1, 32), w3_p1).reshape(H2, W2, 64) + b3_p1, 7)
        p3_acts.append(h3)

    def rank(w2_mat, acts):
        w2n = np.linalg.norm(w2_mat.astype(np.float64), axis=0)
        imps = []
        for a in acts:
            rms = np.sqrt((a.reshape(-1, 64).astype(np.float64) ** 2).mean(axis=0))
            im = w2n * rms
            imps.append(im / max(float(im.max()), 1e-12))
        return [int(i) for i in np.argsort(-np.maximum.reduce(imps))]

    return rank(w2_p2, p2_acts), rank(w3_p2, p3_acts)


def expand_t18_vega_fast(raw: bytes, p2_hidden: int = 64, p3_hidden: int = 64,
                         is_up: bool = False) -> bytes:
    """Expand 27,392 B Lite t18 into the unified 131,072 B vega-fast layout.

    Non-overlapping layout (118,032 B used, fits stock 131,072 B kInitializerSize):
      [0,       27392) original carved int8/fp16/int32 initializer verbatim
      [28672,   29728) PRE packed FP16 stem weights (x64) + biases (x64) -> 1,056 B
      [30720,   31760) POST_B packed FP16 CT2D weights (/64) + biases (/64) -> 1,040 B
      [32768,   43712) pass1 packed FP16 weights [tap][k][oc] + biases
      [44032,  104384) pass2/3a/3b duplicated (w, w) f16x2 weights + biases (rdrop-compacted)
      [104448, 118032) POST pass A duplicated (w, w) f16x2 weights + biases + shared consts
      [120096, 129312) pass1 3x3 duplicated (w, w) f16x2 weights [tap][k][oc]
    """
    if len(raw) < 27392:
        raise ValueError(f"t18 source too small: {len(raw)} < 27392")
    out = bytearray(INIT_BUF_SIZE)
    out[0:27392] = raw[:27392]

    # 1. PRE packed FP16 stem weights at 28672..29696: [t][g][pair(0=01,1=23)][j(0..7)], scale 64.0
    for t in range(4):
        for g in range(4):
            base = 28672 + (t * 4 + g) * 64
            for pair in range(2):
                ch0 = g * 4 + pair * 2
                ch1 = ch0 + 1
                for j in range(8):
                    h0 = j | ((t & 1) << 3) | (ch0 << 4) | (((t >> 1) & 1) << 8)
                    h1 = j | ((t & 1) << 3) | (ch1 << 4) | (((t >> 1) & 1) << 8)
                    w0 = float(struct.unpack_from("<e", raw, 2 * h0)[0]) * 64.0 if j < 7 else 0.0
                    w1 = float(struct.unpack_from("<e", raw, 2 * h1)[0]) * 64.0 if j < 7 else 0.0
                    pos = base + pair * 32 + j * 4
                    out[pos:pos + 4] = _pack_f16x2_le(w0, w1)
    # PRE packed FP16 stem biases at 29696..29728: 16 biases -> 8 f16x2 dwords, scale 64.0
    pre_b = struct.unpack_from("<16f", raw, 1024)
    for p_idx in range(8):
        pos = 29696 + p_idx * 4
        out[pos:pos + 4] = _pack_f16x2_le(pre_b[p_idx * 2] * 64.0, pre_b[p_idx * 2 + 1] * 64.0)

    # 2. POST_B packed FP16 CT2D weights at 30720..31744: [pk][pair(0..3)][k(0..15)], scale 1/64
    ct_vals = struct.unpack_from("<512b", raw, 26752)
    for pk in range(4):
        for pair in range(4):
            r0 = pair * 2
            r1 = r0 + 1
            base = 30720 + pk * 256 + pair * 64
            for k in range(16):
                v0 = float(ct_vals[pk * 128 + r0 * 16 + k]) / 64.0
                v1 = float(ct_vals[pk * 128 + r1 * 16 + k]) / 64.0
                out[base + k * 4:base + k * 4 + 4] = _pack_f16x2_le(v0, v1)
    # POST_B packed FP16 CT2D biases at 31744..31760: 8 int32 biases -> 4 f16x2 dwords, scale 1/64
    ct_b = struct.unpack_from("<8i", raw, 27264)
    for pair in range(4):
        pos = 31744 + pair * 4
        out[pos:pos + 4] = _pack_f16x2_le(float(ct_b[pair * 2]) / 64.0, float(ct_b[pair * 2 + 1]) / 64.0)

    # 3. pass1 packed FP16 weights [tap][k][oc] + biases
    p1_w_specs = (
        (1152, 9, 16, 16, 32768, 1.0 / 64.0),
        (3584, 1, 32, 16, 37376, 1.0 / 32.0),
        (4224, 1, 16, 32, 38400, 1.0 / 32.0),
        (4864, 4, 32, 16, 39424, 1.0 / 32.0),
    )
    for src, taps, oc, ic, dst, scale in p1_w_specs:
        w = struct.unpack_from(f"<{taps * oc * ic}b", raw, src)
        pos = dst
        for tap in range(taps):
            base_tap = tap * oc * ic
            for k in range(ic):
                for c in range(oc):
                    val = float(w[base_tap + c * ic + k]) * scale
                    out[pos:pos + 2] = _pack_f16_le(val)
                    pos += 2

    # 3b. pass1 3x3 duplicated (w, w) f16x2 weights [tap][k][oc] at 120096 (scale 1/64)
    dw = struct.unpack_from("<2304b", raw, 1152)
    for tap in range(9):
        base_tap = tap * 16 * 16
        for k in range(16):
            for oc in range(16):
                val = float(dw[base_tap + oc * 16 + k]) / 64.0
                pos = 120096 + ((tap * 16 + k) * 16 + oc) * 4
                out[pos:pos + 4] = _pack_dup_f16_le(val)

    p1_b_specs = (
        (3456, 16, 43520, 1.0 / 64.0),
        (4096, 32, 43552, 1.0 / 32.0),
        (4736, 16, 43616, 1.0 / 32.0),
        (6912, 32, 43648, 1.0 / 32.0),
    )
    for src, count, dst, scale in p1_b_specs:
        bi = struct.unpack_from(f"<{count}i", raw, src)
        pos = dst
        for v in bi:
            out[pos:pos + 2] = _pack_f16_le(float(v) * scale)
            pos += 2

    # 4. pass2 + pass3a + pass3b duplicated (w, w) f16x2 weights + biases (with optional rdrop pruning)
    if p2_hidden < 64 or p3_hidden < 64:
        r2_order, r3_order = _compute_rdrop_order(raw, is_up=is_up)
    else:
        r2_order = list(range(64))
        r3_order = list(range(64))
    p2_keep = r2_order[:p2_hidden] if p2_hidden < 64 else list(range(64))
    p3_keep = r3_order[:p3_hidden] if p3_hidden < 64 else list(range(64))

    def pack_dup_mat(src, taps, oc, ic, dst, scale, oc_idx=None, ic_idx=None):
        w = struct.unpack_from(f"<{taps * oc * ic}b", raw, src)
        ocs = oc_idx if oc_idx is not None else range(oc)
        ics = ic_idx if ic_idx is not None else range(ic)
        pos = dst
        for tap in range(taps):
            base_tap = tap * oc * ic
            for k in ics:
                for c in ocs:
                    val = float(w[base_tap + c * ic + k]) * scale
                    out[pos:pos + 4] = _pack_dup_f16_le(val)
                    pos += 4

    def pack_dup_bias(src, count, dst, scale, idx=None):
        bi = struct.unpack_from(f"<{count}i", raw, src)
        sel = idx if idx is not None else range(count)
        pos = dst
        for i in sel:
            out[pos:pos + 4] = _pack_dup_f16_le(float(bi[i]) * scale)
            pos += 4

    pack_dup_mat( 7040, 9, 16, 16,  44032, 1.0 / 256.0)
    pack_dup_mat( 9472, 1, 64, 32,  53248, 1.0 / 256.0, oc_idx=p2_keep)
    pack_dup_mat(11776, 1, 32, 64,  61440, 1.0 /  32.0, ic_idx=p2_keep)
    pack_dup_mat(13952, 9, 16, 16,  69632, 1.0 / 256.0)
    pack_dup_mat(16384, 1, 64, 32,  78848, 1.0 / 128.0, oc_idx=p3_keep)
    pack_dup_mat(18688, 1, 32, 64,  87040, 1.0 /  32.0, ic_idx=p3_keep)
    pack_dup_mat(20864, 4, 16, 32,  95232, 1.0 /  32.0)

    pack_dup_bias( 9344, 16, 103424, 1.0 / 256.0)
    pack_dup_bias(11520, 64, 103488, 1.0 / 256.0, idx=p2_keep)
    pack_dup_bias(13824, 32, 103744, 1.0 /  32.0)
    pack_dup_bias(16256, 16, 103872, 1.0 / 256.0)
    pack_dup_bias(18432, 64, 103936, 1.0 / 128.0, idx=p3_keep)
    pack_dup_bias(20736, 32, 104192, 1.0 /  32.0)
    pack_dup_bias(22912, 16, 104320, 1.0 /  32.0)

    # 5. POST pass A duplicated (w, w) f16x2 weights + biases + shared clamp constants
    pack_dup_mat(23040, 9, 16, 16, 104448, 1.0 / 64.0)
    pack_dup_mat(25472, 1, 32, 16, 113664, 1.0 / 32.0)
    pack_dup_mat(26112, 1, 16, 32, 115712, 1.0 / 32.0)

    pack_dup_bias(25344, 16, 117760, 1.0 / 64.0)
    pack_dup_bias(25984, 32, 117824, 1.0 / 32.0)
    pack_dup_bias(26624, 16, 117952, 1.0 / 32.0)

    # Shared runtime-loaded clamp/round constants at 118016 (16 B): [1024h, -128h, 127h, 0h]
    for idx, val in enumerate((1024.0, -128.0, 127.0, 0.0)):
        out[118016 + idx * 4:118016 + idx * 4 + 4] = _pack_dup_f16_le(val)

    # 6. Exact FP32 CT2D weights at 118048 (4*8*16 floats = 2048 B) for FP32-CT POST_B.
    ct_raw = struct.unpack_from("<512b", raw, 26752)
    for i, v in enumerate(ct_raw):
        out[118048 + i * 4:118048 + i * 4 + 4] = struct.pack("<f", float(v))

    return bytes(out)

ROOT_ENUM = {
    "pre (26176)": "FSR411_ROOT_PRE",
    "epi (26033)": "FSR411_ROOT_EPI",
    "compute (26039)": "FSR411_ROOT_COMPUTE",
    "nocbv (26044)": "FSR411_ROOT_NOCBV",
    "post (26065)": "FSR411_ROOT_POST",
}
CLASS_ENUM = {
    "UNVALIDATED_411": "FSR411_CLASS_UNVALIDATED",
    "EXACT_411_REPLAY": "FSR411_CLASS_EXACT_REPLAY",
    "EXACT_411": "FSR411_CLASS_EXACT_411",
}


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(str(c) for c in cmd)}\n{r.stderr[-3000:]}")
        sys.exit(2)
    return r


def tensor_slice_bytes(k=1):
    dims = {"W": (WORK_W * k, WORK_H * k), "U": (UP_W * k, UP_H * k),
            "H": (WORK_W * k // 2, WORK_H * k // 2), "Q": (WORK_W * k // 4, WORK_H * k // 4)}
    out = bytearray()
    for lv in _SLOT_LEVELS:
        w, h = dims[lv]
        out += struct.pack("<4I", w, h, 0, 0)
    assert len(out) == TENSOR_SLOTS * 16 == 272
    return bytes(out)


def sym_for(pix_pass):
    return "shaders_" + re.sub(r"[^a-z0-9]", "_", pix_pass.lower())


def emit_c_array(name, data, declare, out_lines, per_line=16):
    out_lines.append(f"{declare} {name}[] = {{")
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        out_lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    out_lines.append("};")


def carve_lite_t18(dll_path: Path, expected_size: int, expected_sha: str,
                   label: str, known_offset: int) -> bytes:
    data = dll_path.read_bytes()
    if known_offset + expected_size <= len(data):
        cand = data[known_offset:known_offset + expected_size]
        if hashlib.sha256(cand).hexdigest() == expected_sha:
            print(f"  carved {label} ({expected_size} B) @ 0x{known_offset:x}, sha256={expected_sha[:16]}... OK")
            return cand
    for step in (256, 16):
        for off in range(0, len(data) - expected_size + 1, step):
            if data[off:off + 4] == b"\x00\x00\x00\x00":
                continue
            cand = data[off:off + expected_size]
            if hashlib.sha256(cand).hexdigest() == expected_sha:
                print(f"  carved {label} ({expected_size} B) @ 0x{off:x}, sha256={expected_sha[:16]}... OK")
                return cand
    print(f"ERROR: could not find {label} ({expected_size} B, sha256 {expected_sha}) in {dll_path}")
    sys.exit(2)


def probe_exposure_srv(dxc, dxbc_path):
    ll = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    for line in ll.splitlines():
        if "r_auto_exposure_texture" in line or "r_input_exposure" in line:
            m = re.search(r"\bt(\d+)\s+\d+\s*$", line)
            if m:
                return int(m.group(1))
    return None


SPIRV_MAGIC = 0x07230203
_SPIRV_OP_NAME = 5
_SPIRV_OP_EXTENSION = 10
_SPIRV_OP_ENTRY_POINT = 15
_SPIRV_OP_CAPABILITY = 17
_SPIRV_OP_TYPE_IMAGE = 25
_SPIRV_OP_VARIABLE = 59
_SPIRV_OP_DECORATE = 71
_SPIRV_DEC_BINDING = 33
_SPIRV_DEC_DESCRIPTOR_SET = 34
_SPIRV_STORAGE_UNIFORM_CONSTANT = 0

_SPIRV_CAPABILITY_NAMES = {
    0: "Matrix", 1: "Shader", 2: "Geometry", 3: "Tessellation", 4: "Addresses",
    5: "Linkage", 6: "Kernel", 7: "Vector16", 8: "Float16Buffer", 9: "Float16",
    10: "Float64", 11: "Int64", 12: "Int64Atomics", 13: "ImageBasic",
    14: "ImageReadWrite", 15: "ImageMipmap", 17: "Pipes", 18: "Groups",
    19: "DeviceEnqueue", 20: "LiteralSampler", 21: "AtomicStorage", 22: "Int16",
    23: "TessellationPointSize", 24: "GeometryPointSize", 25: "ImageGatherExtended",
    27: "StorageImageMultisample", 28: "UniformBufferArrayDynamicIndexing",
    29: "SampledImageArrayDynamicIndexing", 30: "StorageBufferArrayDynamicIndexing",
    31: "StorageImageArrayDynamicIndexing", 32: "ClipDistance", 33: "CullDistance",
    34: "ImageCubeArray", 35: "SampleRateShading", 36: "ImageRect", 37: "SampledRect",
    38: "GenericPointer", 39: "Int8", 40: "InputAttachment", 41: "SparseResidency",
    42: "MinLod", 43: "Sampled1D", 44: "Image1D", 45: "SampledCubeArray",
    46: "SampledBuffer", 47: "ImageBuffer", 48: "ImageMSArray",
    49: "StorageImageExtendedFormats", 50: "ImageQuery", 51: "DerivativeControl",
    52: "InterpolationFunction", 53: "TransformFeedback", 54: "GeometryStreams",
    55: "StorageImageReadWithoutFormat", 56: "StorageImageWriteWithoutFormat",
    57: "MultiViewport", 58: "SubgroupDispatch", 59: "NamedBarrier",
    60: "PipeStorage", 61: "GroupNonUniform", 62: "GroupNonUniformVote",
    63: "GroupNonUniformArithmetic", 64: "GroupNonUniformBallot",
    65: "GroupNonUniformShuffle", 66: "GroupNonUniformShuffleRelative",
    67: "GroupNonUniformClustered", 68: "GroupNonUniformQuad",
    4433: "StorageBuffer16BitAccess", 4434: "UniformAndStorageBuffer16BitAccess",
    4437: "StorageInputOutput16", 4445: "StorageBuffer8BitAccess",
    4446: "UniformAndStorageBuffer8BitAccess",
    5350: "ComputeDerivativeGroupLinearKHR",
    6016: "DotProductInputAll", 6017: "DotProductInput4x8Bit",
    6018: "DotProductInput4x8BitPacked", 6019: "DotProduct",
}


def _spirv_string(words, start: int, end: int) -> str:
    if start >= end:
        return ""
    raw = struct.pack(f"<{end - start}I", *words[start:end])
    return raw.split(b"\0", 1)[0].decode("utf8", "replace")


def _spirv_string_word_count(words, start: int, end: int) -> int:
    if start >= end:
        return 0
    raw = struct.pack(f"<{end - start}I", *words[start:end])
    nul = raw.find(b"\0")
    if nul < 0:
        return end - start
    return nul // 4 + 1


def parse_spirv(spv_bytes: bytes) -> dict:
    """Parse the SPIR-V words needed for exposure-SRV probing and manifests."""
    if len(spv_bytes) < 20 or len(spv_bytes) % 4 != 0:
        raise ValueError(f"invalid SPIR-V byte length: {len(spv_bytes)}")
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    if words[0] != SPIRV_MAGIC:
        raise ValueError(f"bad SPIR-V magic: 0x{words[0]:08x}")
    info = {
        "version": words[1],
        "capabilities": [],
        "extensions": [],
        "names": {},
        "bindings": {},
        "sets": {},
        "storage": {},
        "interface": set(),
    }
    i = 5
    n = len(words)
    while i < n:
        w = words[i]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or i + wc > n:
            raise ValueError(f"malformed SPIR-V instruction at word {i} (opcode {op}, words {wc})")
        if op == _SPIRV_OP_CAPABILITY and wc >= 2:
            info["capabilities"].append(words[i + 1])
        elif op == _SPIRV_OP_EXTENSION and wc >= 2:
            info["extensions"].append(_spirv_string(words, i + 1, i + wc))
        elif op == _SPIRV_OP_ENTRY_POINT and wc >= 4:
            # ExecutionModel, EntryPoint id, literal name, then interface ids.
            name_words = _spirv_string_word_count(words, i + 3, i + wc)
            for vid in words[i + 3 + name_words:i + wc]:
                info["interface"].add(vid)
        elif op == _SPIRV_OP_NAME and wc >= 2:
            info["names"][words[i + 1]] = _spirv_string(words, i + 2, i + wc)
        elif op == _SPIRV_OP_DECORATE and wc >= 4:
            target, dec, literal = words[i + 1], words[i + 2], words[i + 3]
            if dec == _SPIRV_DEC_BINDING:
                info["bindings"][target] = literal
            elif dec == _SPIRV_DEC_DESCRIPTOR_SET:
                info["sets"][target] = literal
        elif op == _SPIRV_OP_VARIABLE and wc >= 4:
            info["storage"][words[i + 2]] = words[i + 3]
        i += wc
    return info


def probe_exposure_srv_spv(spv_bytes: bytes) -> int | None:
    """Find the exposure SRV binding (17 = AE, 6 = no-AE) in compiled SPIR-V."""
    try:
        info = parse_spirv(spv_bytes)
    except ValueError:
        return None
    uniform = [
        vid for vid, sc in info["storage"].items()
        if sc == _SPIRV_STORAGE_UNIFORM_CONSTANT
    ]
    major = (info["version"] >> 16) & 0xFF
    minor = (info["version"] >> 8) & 0xFF
    if major > 1 or (major == 1 and minor >= 4):
        # SPIR-V >= 1.4 lists every statically used global in OpEntryPoint.
        uniform = [vid for vid in uniform if vid in info["interface"]]
    named = [vid for vid in uniform if info["names"].get(vid) in EXPOSURE_NAMES]
    candidates = named if named else uniform
    for want in (SDK_EXPOSURE_SRV, NO_AE_EXPOSURE_SRV):
        for vid in candidates:
            if info["sets"].get(vid, 0) == 0 and info["bindings"].get(vid) == want:
                return want
    return None


def spirv_extra_args() -> list[str]:
    """DXC flags for Vulkan SPIR-V with the shared register-shift binding map.

    Uses an explicit legalization + SSA spirv-opt pass list instead of -O3:
    DXC's -O1/-O3 SPIR-V pipelines run --loop-unroll and aggressive
    --scalar-replacement across large unrolled ML loops, which blows up to
    10+ GB per shader. Leaving unrolling/regalloc to the Vulkan driver's
    LLVM/ACO compiler compiles in ~0.1s/shader with clean SSA SPIR-V.
    """
    return [
        "-spirv",
        "-fspv-target-env=vulkan1.3",
        "-fvk-use-dx-layout",
        "-Oconfig="
        "--wrap-opkill,"
        "--eliminate-dead-branches,"
        "--merge-return,"
        "--inline-entry-points-exhaustive,"
        "--eliminate-dead-functions,"
        "--eliminate-local-single-block,"
        "--eliminate-local-single-store,"
        "--eliminate-local-multi-store,"
        "--eliminate-dead-code-aggressive,"
        "--ccp,"
        "--simplify-instructions,"
        "--cfg-cleanup,"
        "--eliminate-dead-const",
        "-fvk-t-shift", "0", "0",
        "-fvk-u-shift", "32", "0",
        "-fvk-b-shift", "64", "0",
        "-fvk-s-shift", "80", "0",
    ]


def spirv_unroll_extra_args() -> list[str]:
    """DXC flags for target passes that opt in to post-SSA unrolling.

    Extends the explicit legalization/SSA pass list from spirv_extra_args()
    with loop unrolling, scalar replacement and dead-code cleanup. Never uses
    -O1/-O2/-O3, and omits --redundancy-elimination (which times out on large
    unrolled shaders).
    """
    return [
        "-spirv",
        "-fspv-target-env=vulkan1.3",
        "-fvk-use-dx-layout",
        "-Oconfig="
        "--wrap-opkill,"
        "--eliminate-dead-branches,"
        "--merge-return,"
        "--inline-entry-points-exhaustive,"
        "--eliminate-dead-functions,"
        "--eliminate-local-single-block,"
        "--eliminate-local-single-store,"
        "--eliminate-local-multi-store,"
        "--eliminate-dead-code-aggressive,"
        "--ccp,"
        "--simplify-instructions,"
        "--cfg-cleanup,"
        "--loop-unroll,"
        "--scalar-replacement=100,"
        "--eliminate-local-single-block,"
        "--eliminate-local-single-store,"
        "--eliminate-local-multi-store,"
        "--eliminate-dead-code-aggressive,"
        "--ccp,"
        "--simplify-instructions,"
        "--cfg-cleanup,"
        "--eliminate-dead-const,"
        "--merge-blocks,"
        "--combine-access-chains,"
        "--eliminate-dead-code-aggressive,"
        "--eliminate-dead-const,"
        "--compact-ids",
        "-fvk-t-shift", "0", "0",
        "-fvk-u-shift", "32", "0",
        "-fvk-b-shift", "64", "0",
        "-fvk-s-shift", "80", "0",
    ]


def should_unroll_spirv(job_key: tuple, target_spec: dict | None) -> bool:
    """Selective post-SSA unroll driven declaratively by target.json.

    A target opts in with "spirv_unroll_passes" (pix_pass names) and
    "spirv_unroll_scales" (k values; the default/base compile counts as k=1).
    Targets that omit either key stay on the base legalization pass list.
    """
    if not target_spec:
        return False
    passes = set(target_spec.get("spirv_unroll_passes") or ())
    scales = set(target_spec.get("spirv_unroll_scales") or ())
    if not passes or not scales:
        return False
    kind = job_key[0]
    if kind == "base":
        return 1 in scales and job_key[1] in passes
    if kind == "var":
        return job_key[1] in scales and job_key[2] in passes
    return False


def spirv_manifest_entry(spv_bytes: bytes) -> dict:
    """Capabilities/extensions summary for vk_shader_manifest.json."""
    info = parse_spirv(spv_bytes)
    caps = [_SPIRV_CAPABILITY_NAMES.get(c, str(c)) for c in info["capabilities"]]
    return {
        "capabilities": sorted(set(caps)),
        "extensions": sorted(set(info["extensions"])),
    }


def verify_vega_dxil(dxc, dxbc_path):
    ll_txt = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    ll_path = Path(dxbc_path).with_suffix(".ll")
    ll_path.write_text(ll_txt, encoding="utf8")
    r = subprocess.run(
        [sys.executable, str(HERE.parent / "vega_dot4_dyn_dxil.py"), "--verify", str(ll_path)],
        capture_output=True, text=True,
    )
    ll_path.unlink(missing_ok=True)
    if r.returncode != 0:
        print(f"VEGA DOT4 SAFETY AUDIT FAILED on {dxbc_path.name}:\n{r.stdout}{r.stderr}")
        sys.exit(2)


def neural_grid_enabled_for(target: str, vega_fast: bool) -> bool:
    """Whether the opt-in 0.5x neural grid (FSR411_NEURAL_GRID) is built."""
    return bool(vega_fast or target in ("generic", "fp32-exact"))


def grid_shader_sources(target: str, vega_fast: bool) -> tuple[Path, Path, Path]:
    """PRE / POST_A / POST_B grid shader sources for this target."""
    if vega_fast:
        return (
            SHADERS / "targets/vega_fast/pre_grid05_vega_fast.hlsl",
            SHADERS / "targets/vega_fast/lite_postpass_a_grid_vega_fast.hlsl",
            SHADERS / "targets/vega_fast/lite_postpass_b_grid_vega_fast.hlsl",
        )
    if target == "fp32-exact":
        return (
            SHADERS / "targets/fp32_exact/pre_grid05_vega.hlsl",
            SHADERS / "targets/fp32_exact/lite_postpass_a_grid_vega.hlsl",
            SHADERS / "reimpl412_lite/lite_postpass_b_grid.hlsl",
        )
    return (
        SHADERS / "reimpl412_lite/pre_grid05.hlsl",
        SHADERS / "reimpl412_lite/lite_postpass_a_grid.hlsl",
        SHADERS / "reimpl412_lite/lite_postpass_b_grid.hlsl",
    )


def grid_compile_jobs(dxbc_dir: Path, pre_defines_for, vega_flags, vega_fast: bool,
                      target: str = "generic"):
    """Compile jobs for the opt-in 0.5x strided neural grid (PRE/POST_A/POST_B).

    PRE (class row stride via FULL_K/FFX_MLSR_RESOLUTION) and POST_A
    (LITE_STRIDE_16 / LITE_OFF_S1/S2 via LITE_K) carry class-dependent scratch
    strides, so they are compiled per class k=1/2/4: 3x4 PRE cs + 3 POST_A +
    16 POST_B cs (bilinear/lap5 history filter x ghost-guard). POST_B reads
    grid/steer dims from b1 and is resolution-agnostic, so one shared set
    covers every class.
    """
    grid_pre_src, grid_posta_src, grid_postb_src = grid_shader_sources(target, vega_fast)
    jobs = []
    for k in (1, 2, 4):
        for cs in (0, 1, 2, 3):
            out = dxbc_dir / f"grid_pre_k{k}_cs{cs}.dxbc"
            cargs = ["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_prepass",
                     "-O3", "-no-warnings", "-enable-16bit-types",
                     f"-DFFX_MLSR_COLORSPACE={cs}",
                     *pre_defines_for(k)]
            if vega_fast:
                cargs += ["-DVEGA_FAST_DILATE_MODE=1",
                          "-DVEGA_FAST_HISTORY_MODE=2"]
            else:
                cargs += ["-I", str(SHADERS)]
            jobs.append(dxc_cache.CompileJob(
                key=("grid_pre", k, cs), src=grid_pre_src,
                args=tuple(cargs), out=out, verify_vega=False,
                label=f"grid_pre_k{k}_cs{cs}",
            ))
        out = dxbc_dir / f"grid_posta_k{k}.dxbc"
        cargs = ["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass",
                 "-O3", "-no-warnings", "-enable-16bit-types",
                 f"-DLITE_K={k}", "-DLITE_UP=0", "-I", str(SHADERS)]
        if not vega_fast:
            cargs += list(vega_flags)
        jobs.append(dxc_cache.CompileJob(
            key=("grid_posta", k), src=grid_posta_src,
            args=tuple(cargs), out=out, verify_vega=False, label=f"grid_posta_k{k}",
        ))
    for cs in (0, 1, 2, 3):
        for gg, lap5, tag, key_name in (
            (0, 0, "", "grid_postb"),
            (1, 0, "_gg", "grid_postb_gg"),
            (0, 1, "_lap5", "grid_postb_lap5"),
            (1, 1, "_gg_lap5", "grid_postb_gg_lap5"),
        ):
            out = dxbc_dir / f"grid_postb{tag}_cs{cs}.dxbc"
            cargs = ["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass",
                     "-O3", "-no-warnings", "-enable-16bit-types",
                     f"-DFFX_MLSR_COLORSPACE={cs}", "-DLITE_K=1", "-DLITE_UP=0"]
            if vega_fast:
                cargs += ["-DVEGA_FAST_DILATE_MODE=1",
                          "-DVEGA_FAST_POST_KERNEL=1",
                          f"-DVEGA_FAST_GHOST_GUARD={gg}",
                          f"-DVEGA_FAST_HIST_LAP5={lap5}"]
            else:
                cargs += [f"-DFSR4_GRID_GHOST_GUARD={gg}",
                          f"-DFSR4_GRID_HIST_LAP5={lap5}",
                          "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0"]
            cargs += ["-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_LOW_RES_MV=1",
                      "-I", str(SHADERS)]
            jobs.append(dxc_cache.CompileJob(
                key=(key_name, cs), src=grid_postb_src,
                args=tuple(cargs), out=out, verify_vega=False,
                label=f"grid_postb{tag}_cs{cs}",
            ))
    return jobs


def discover_targets() -> dict[str, dict]:
    """Discover plugin GPU targets from provider/shaders/targets/*/target.json."""
    targets: dict[str, dict] = {}
    targets_root = SHADERS / "targets"
    if not targets_root.is_dir():
        return targets
    for cfg_path in sorted(targets_root.glob("*/target.json")):
        data = json.loads(cfg_path.read_text(encoding="utf8"))
        if data.get("schema") != "fsr4_lite_target_v1":
            continue
        tdir = cfg_path.parent
        overrides = {}
        for pix, rel in data.get("overrides", {}).items():
            p = (tdir / rel).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"target {data['name']} missing override shader: {p}")
            overrides[pix] = p.relative_to(PUBLIC_ROOT).as_posix()
        spec = dict(data)
        spec["dir"] = tdir
        spec["overrides"] = overrides
        targets[data["name"]] = spec
        for alias in data.get("aliases", []):
            targets[alias] = spec
    return targets


def cmake_generator_args(generator: str | None, mingw: bool = False) -> list[str]:
    """Return CMake generator/architecture flags.

    Visual Studio generators are multi-config and need -A x64; Ninja,
    Unix Makefiles and MinGW Makefiles are single-config and must never get
    -A x64.
    """
    if mingw:
        gen = generator or ("Ninja" if shutil.which("ninja") else "Unix Makefiles")
        return ["-G", gen]
    if generator:
        args = ["-G", generator]
        if "Visual Studio" in generator:
            args += ["-A", "x64"]
        return args
    if os.name == "nt":
        # Omitting -G lets CMake auto-select the latest installed Visual Studio
        # on Windows (VS 2026 / 2022 / 2019) while enforcing x64.
        return ["-A", "x64"]
    return []


def is_multi_config_generator(generator: str | None, mingw: bool) -> bool:
    if mingw:
        return False
    if generator:
        return "Visual Studio" in generator or "Xcode" in generator
    return os.name == "nt"


def runner_prefix(args) -> list[str]:
    """Command prefix for running Windows test .exe files on a non-Windows host."""
    if args.runner:
        return shlex.split(args.runner)
    if os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if wine:
            return [wine]
    return []


def _prepare():
    plugin_targets = discover_targets()
    builtin_targets = ("generic", "vega-fix", "vega-fp16")
    all_target_names = list(builtin_targets) + [
        name for name in sorted(plugin_targets) if name not in builtin_targets
    ]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", help="Path to user-supplied official AMD FSR 4.1.2 Lite DLL")
    ap.add_argument("--ffx-sdk-root", help="Path to FidelityFX-SDK checkout")
    ap.add_argument("--dxc", default=None, help="Path to dxc.exe")
    ap.add_argument("--cmake", default=None, help="Path to cmake.exe")
    ap.add_argument("--generator", default=None, help="Optional CMake generator (default: auto-detect Visual Studio x64 or use Ninja/Makefiles with --mingw)")
    ap.add_argument("--toolchain", default=None, help="Path to a CMake toolchain file (e.g. cmake/mingw-w64-x86_64.cmake)")
    ap.add_argument("--mingw", action="store_true", help="Cross-compile with MinGW-w64 (uses cmake/mingw-w64-x86_64.cmake and a single-config generator)")
    ap.add_argument("--runner", default=None, help="Command prefix used to run Windows binaries under --smoke (e.g. wine or \"proton run\")")
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--gen-dir", default=None)
    ap.add_argument("--backend", choices=["dx12", "vk", "both"], default="dx12",
                    help="Graphics backend to compile/build: dx12 (default), vk, or both")
    ap.add_argument("--vk-build-dir", default=None,
                    help="Vulkan CMake build dir (default: <build-dir>/vk with --backend both, else <build-dir>)")
    ap.add_argument("--vk-gen-dir", default=None,
                    help="Vulkan codegen output dir (default: <vk-build-dir>/gen)")
    ap.add_argument("--vk-smoke", action="store_true",
                    help="Run ffx_vk_smoke.exe on the built Vulkan DLL")
    ap.add_argument("--vk-oracle", action="store_true",
                    help="Run ffx_vk_oracle.exe on the built Vulkan DLL")
    ap.add_argument("--target", choices=all_target_names, default=None,
                    help="Shader/backend target (builtin: generic, vega-fix, vega-fp16; "
                         "plugin targets from provider/shaders/targets/*/target.json). Use --list-targets to inspect.")
    ap.add_argument("--override-shader", action="append", default=[], metavar="PIX=PATH",
                    help="Override a pass shader source path (repeatable; absolute paths allowed; for testing)")
    ap.add_argument("--t18-std", default=None,
                    help="Optional custom 27,392 B Standard t18 weight buffer (overrides carving from --dll)")
    ap.add_argument("--t18-up", default=None,
                    help="Optional custom 27,392 B UltraPerformance t18 weight buffer (overrides carving from --dll)")
    ap.add_argument("--weight-slot", action="append", default=None, metavar="NAME=PATH",
                    help="Optional multi-slot weight table (repeatable): bake NAME=PATH raw 27,392 B t18 as "
                         "weight slot i; the first entry becomes slot 0 (kT18) and the default. "
                         "Used by the OptiScaler 'Weights' dropdown for instant in-game A/B toggling.")
    ap.add_argument("--grid-default-slot", default=None, metavar="NAME_OR_INDEX",
                    help="Weight slot used when neural_grid is active and `weights` is unset in ini/UI/env "
                         "(name from --weight-slot or integer index; default 0 = first slot / stock)")
    ap.add_argument("--list-targets", action="store_true", help="List available builtin and plugin targets and exit")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON (with --list-targets)")
    ap.add_argument("--vega-fix", action="store_true", help="Alias for --target vega-fix")
    ap.add_argument("--vega-fp16", action="store_true", help="Alias for --target vega-fp16")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel DXC compile workers")
    ap.add_argument("--no-cache", action="store_true", help="Disable content-hash DXBC cache")
    ap.add_argument("--cache-dir", default=str(PUBLIC_ROOT / ".dxbc_cache"), help="Content-hash DXBC cache directory")
    ap.add_argument("--codegen-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.list_targets:
        builtin_meta = [
            {
                "name": "generic",
                "builtin": True,
                "accuracy_tier": "exact",
                "t18_layout": "std",
                "aliases": [],
                "dir": None,
                "description": "Generic SM6.6 DP4a target (100% bit-exact).",
                "release_default": True,
            },
            {
                "name": "vega-fix",
                "builtin": True,
                "accuracy_tier": "exact",
                "t18_layout": "std",
                "aliases": [],
                "dir": None,
                "description": "Legacy Vega / RDNA 1 dot4AddPacked dynamic-XOR workaround (100% bit-exact; superseded by fp32-exact).",
                "release_default": False,
            },
            {
                "name": "vega-fp16",
                "builtin": True,
                "accuracy_tier": "approximate",
                "t18_layout": "std",
                "aliases": [],
                "dir": None,
                "description": "Experimental FP16-dot4 target (approximate; rounds products > 2048).",
                "release_default": False,
            },
        ]
        plugin_meta = []
        seen = set()
        for spec in plugin_targets.values():
            if spec["name"] in seen:
                continue
            seen.add(spec["name"])
            rel_dir = None
            if spec.get("dir") is not None:
                rel_dir = Path(spec["dir"]).resolve().relative_to(PUBLIC_ROOT).as_posix()
            plugin_meta.append({
                "name": spec["name"],
                "builtin": False,
                "accuracy_tier": spec.get("accuracy_tier", "exact"),
                "t18_layout": spec.get("t18_layout", "std"),
                "aliases": list(spec.get("aliases", [])),
                "dir": rel_dir,
                "description": spec.get("description", ""),
                "gpus": list(spec.get("gpus", [])),
                "has_dot4": spec.get("has_dot4", True),
                # Plugin targets are opt-in for releases: release_default must be
                # explicit in target.json (new_target.py scaffolds false).
                "release_default": bool(spec.get("release_default", False)),
            })
        if args.json:
            print(json.dumps({
                "schema": "fsr4_lite_targets_v1",
                "targets": builtin_meta + plugin_meta,
            }, indent=2))
            return {"exit": 0}
        print("Builtin targets:")
        for item in builtin_meta:
            rel = "release" if item["release_default"] else "non-release"
            print(f"  {item['name']:<12} [{item['accuracy_tier']}, {rel}] — {item['description']}")
        print("Plugin targets:")
        for item in plugin_meta:
            aliases = f" (aliases: {', '.join(item['aliases'])})" if item["aliases"] else ""
            rel = "release" if item["release_default"] else "non-release"
            print(f"  {item['name']:<12} [{item['accuracy_tier']}, {rel}]{aliases} — {item['description']}")
        return {"exit": 0}

    if not args.ffx_sdk_root:
        ap.error("--ffx-sdk-root is required unless --list-targets is set")
    if not args.dll and not (args.t18_std and args.t18_up):
        ap.error("--dll is required unless both --t18-std and --t18-up are supplied")

    if args.vega_fix and args.vega_fp16:
        print("Cannot combine --vega-fix and --vega-fp16")
        return {"exit": 2}
    if args.target and (args.vega_fix or args.vega_fp16):
        print("Cannot combine --target with legacy --vega-fix/--vega-fp16")
        return {"exit": 2}
    target = args.target or ("vega-fix" if args.vega_fix else ("vega-fp16" if args.vega_fp16 else "generic"))
    plugin_spec = plugin_targets.get(target)
    canonical_target = plugin_spec["name"] if plugin_spec else target
    t18_layout = plugin_spec.get("t18_layout", "std") if plugin_spec else "std"
    vega_opt = (t18_layout == "vega_fp32")
    vega_fast = (t18_layout == "vega_fast")
    vega_mode = "dyn" if target == "vega-fix" else ("fp16" if target == "vega-fp16" else None)
    # Opt-in checkerboard (mode 3) blobs are emitted for the tiled targets that
    # ship matching tile-mapped kernels: generic (std int8 t18), fp32-exact
    # (vega_fp32 t18, fp32_exact overrides), and vega-fast (packed-FP16 t18).
    # vega-fix / vega-fp16 / Full 4.1.1 stay without checker blobs and clamp
    # mode 3 to the full chain at runtime.
    checker_enabled = vega_fast or canonical_target in ("generic", "fp32-exact")
    # Opt-in 0.5x strided neural grid (fast_grid / FSR411_NEURAL_GRID=1) blobs
    # are emitted for generic (SM6.6 DP4A, standard t18) and vega-fast
    # (packed-FP16, expanded t18). Other targets clamp neural_grid=0.
    neural_grid_enabled = neural_grid_enabled_for(canonical_target, vega_fast)

    dxc = dxc_cache.find_dxc(args.dxc)
    if not dxc:
        print("dxc not found (looked for dxc / dxc.exe on PATH); pass --dxc")
        return {"exit": 2}
    cmake = dxc_cache.find_cmake(args.cmake)
    if not cmake and not args.codegen_only:
        print("cmake not found; pass --cmake")
        return {"exit": 2}
    if args.backend == "dx12" and (args.vk_smoke or args.vk_oracle):
        print("--vk-smoke/--vk-oracle require --backend vk or both")
        return {"exit": 2}

    ffx_sdk = Path(args.ffx_sdk_root).resolve()
    default_build_name = plugin_spec.get("default_build_dir", f"build_lite_{target.replace('-', '_')}") if plugin_spec else "build_lite_1080"
    default_build = PROVIDER_DIR / default_build_name
    build_dir = Path(args.build_dir).resolve() if args.build_dir else default_build.resolve()
    gen = Path(args.gen_dir).resolve() if args.gen_dir else (build_dir / "gen")
    if args.vk_build_dir:
        vk_build_dir = Path(args.vk_build_dir).resolve()
    elif args.backend == "both":
        vk_build_dir = build_dir / "vk"
    else:
        vk_build_dir = build_dir
    vk_gen = Path(args.vk_gen_dir).resolve() if args.vk_gen_dir else (vk_build_dir / "gen")
    cache_dir = None if args.no_cache else Path(args.cache_dir).resolve()

    manifest_path = (PUBLIC_ROOT / plugin_spec["manifest"]) if (plugin_spec and plugin_spec.get("manifest")) else LITE_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))

    # 1. Load or carve t21_lite_std / t21_lite_up (and expand regions if target requests vega_fp32 or vega_fast)
    print("== step 1/4: load/carve t21_lite_std and t21_lite_up ==")
    if args.t18_std:
        raw_t18 = Path(args.t18_std).read_bytes()[:manifest["t18_size"]]
        if len(raw_t18) != manifest["t18_size"]:
            raise ValueError(f"--t18-std must be at least {manifest['t18_size']} B, got {len(raw_t18)}")
        print(f"  loaded custom t21_lite_std ({len(raw_t18)} B) from {args.t18_std}, sha256={hashlib.sha256(raw_t18).hexdigest()[:16]}...")
    else:
        raw_t18 = carve_lite_t18(Path(args.dll), manifest["t18_size"], manifest["t18_sha256"],
                                 "t21_lite_std", 0xc04a00)
    if args.t18_up:
        raw_t18_up = Path(args.t18_up).read_bytes()[:LITE_UP_SIZE]
        if len(raw_t18_up) != LITE_UP_SIZE:
            raise ValueError(f"--t18-up must be at least {LITE_UP_SIZE} B, got {len(raw_t18_up)}")
        print(f"  loaded custom t21_lite_up ({len(raw_t18_up)} B) from {args.t18_up}, sha256={hashlib.sha256(raw_t18_up).hexdigest()[:16]}...")
    else:
        raw_t18_up = carve_lite_t18(Path(args.dll), LITE_UP_SIZE, LITE_UP_SHA,
                                    "t21_lite_up", 0xc24a00)
    rdrop = (plugin_spec or {}).get("rdrop_hidden", {})
    p2_h = int(rdrop.get("p2", 64))
    p3_h = int(rdrop.get("p3", 64))

    def _expand_std(raw: bytes) -> bytes:
        if t18_layout == "vega_fp32":
            return expand_t18_vega_opt(raw)
        if t18_layout == "vega_fast":
            return expand_t18_vega_fast(raw, p2_hidden=p2_h, p3_hidden=p3_h, is_up=False)
        return raw + bytes(INIT_BUF_SIZE - len(raw))

    if t18_layout == "vega_fp32":
        t18 = expand_t18_vega_opt(raw_t18)
        t18_up = expand_t18_vega_opt(raw_t18_up)
        print(f"  expanded {target} unified t18 buffers to {len(t18)} B (int8 + POST FP32 + pass1..3 FP32)")
    elif t18_layout == "vega_fast":
        t18 = expand_t18_vega_fast(raw_t18, p2_hidden=p2_h, p3_hidden=p3_h, is_up=False)
        t18_up = expand_t18_vega_fast(raw_t18_up, p2_hidden=p2_h, p3_hidden=p3_h, is_up=True)
        print(f"  expanded {target} unified t18 buffers to {len(t18)} B (FP16 PRE/CT + p1/p23/POST, rdrop p2={p2_h}/p3={p3_h})")
    else:
        t18 = raw_t18 + bytes(INIT_BUF_SIZE - len(raw_t18))
        t18_up = raw_t18_up + bytes(INIT_BUF_SIZE - len(raw_t18_up))

    # Optional multi-slot weight tables (OptiScaler "Weights" dropdown). Slot 0
    # is the primary std table (kT18); extra slots are expanded with the same
    # layout and selected per frame by the host.
    weight_slots: list[tuple[str, bytes, str]] = []
    if args.weight_slot:
        for spec in args.weight_slot:
            if "=" not in spec:
                ap.error("--weight-slot expects NAME=PATH")
            sname, spath = spec.split("=", 1)
            sname = sname.strip()
            if not sname:
                ap.error("--weight-slot name must be non-empty")
            raw_s = Path(spath).read_bytes()[:manifest["t18_size"]]
            if len(raw_s) != manifest["t18_size"]:
                raise ValueError(f"--weight-slot {sname} must be at least {manifest['t18_size']} B, got {len(raw_s)}")
            sha16 = hashlib.sha256(raw_s).hexdigest()[:16]
            weight_slots.append((sname, _expand_std(raw_s), sha16))
            print(f"  weight slot {len(weight_slots)-1}: {sname} <- {spath} (raw sha256={sha16}...)")
        t18 = weight_slots[0][1]
    else:
        weight_slots = [("stock", t18, hashlib.sha256(raw_t18).hexdigest()[:16])]

    # Resolve the build's grid-default weight slot: used at runtime when
    # neural_grid > 0 (0.5x fast grid) and no explicit weights override exists.
    grid_default_slot = 0
    if args.grid_default_slot is not None:
        slot_names = [n for n, _, _ in weight_slots]
        if args.grid_default_slot in slot_names:
            grid_default_slot = slot_names.index(args.grid_default_slot)
        else:
            try:
                grid_default_slot = int(args.grid_default_slot)
            except ValueError:
                ap.error(f"--grid-default-slot unknown name/index {args.grid_default_slot!r}; "
                         f"expected one of {slot_names} or 0..{len(weight_slots)-1}")
            if not (0 <= grid_default_slot < len(weight_slots)):
                ap.error(f"--grid-default-slot index {grid_default_slot} out of range; "
                         f"expected 0..{len(weight_slots)-1}")
    print(f"  grid-default weight slot: {grid_default_slot} ({weight_slots[grid_default_slot][0]})")

    return {
        "args": args,
        "manifest": manifest,
        "target": target,
        "vega_opt": vega_opt,
        "vega_fast": vega_fast,
        "vega_mode": vega_mode,
        "checker_enabled": checker_enabled,
        "neural_grid_enabled": neural_grid_enabled,
        "plugin_spec": plugin_spec,
        "dxc": dxc,
        "cmake": cmake,
        "build_dir": build_dir,
        "gen": gen,
        "vk_build_dir": vk_build_dir,
        "vk_gen": vk_gen,
        "cache_dir": cache_dir,
        "raw_t18": raw_t18,
        "raw_t18_up": raw_t18_up,
        "t18": t18,
        "t18_up": t18_up,
        "weight_slots": weight_slots,
        "grid_default_slot": grid_default_slot,
        "ffx_sdk": ffx_sdk,
    }


def _compile_and_codegen(ctx: dict, backend: str, gen: Path) -> int:
    args = ctx["args"]
    manifest = ctx["manifest"]
    target = ctx["target"]
    vega_opt = ctx["vega_opt"]
    vega_fast = ctx["vega_fast"]
    vega_mode = ctx["vega_mode"]
    checker_enabled = ctx["checker_enabled"]
    neural_grid_enabled = ctx["neural_grid_enabled"]
    plugin_spec = ctx["plugin_spec"]
    canonical_target = plugin_spec["name"] if plugin_spec else target
    dxc = ctx["dxc"]
    cache_dir = ctx["cache_dir"]
    raw_t18 = ctx["raw_t18"]
    raw_t18_up = ctx["raw_t18_up"]
    t18 = ctx["t18"]
    t18_up = ctx["t18_up"]
    weight_slots = ctx["weight_slots"]
    grid_default_slot = ctx["grid_default_slot"]
    ffx_sdk = ctx["ffx_sdk"]
    is_vk = backend == "vk"
    dxbc_dir = gen / ("spv" if is_vk else "dxbc")
    dxbc_dir.mkdir(parents=True, exist_ok=True)

    # 2. Compile Lite kernels + colour variants + RCAS (in parallel with content-hash cache)
    t_compile0 = time.perf_counter()
    print(f"== step 2/4: compile Lite kernels (target={target}, jobs={args.jobs}, cache={'off' if args.no_cache else 'on'}) ==")
    vega_flags = []
    if vega_mode == "dyn":
        vega_flags = ["-DFSR4_VEGA_DOT4_DYN=1", "-I", str(SHADERS)]
    elif vega_mode == "fp16":
        vega_flags = ["-DFSR4_VEGA_FP16_DOT4=1", "-enable-16bit-types", "-I", str(SHADERS)]

    scale_to_res = {1: 0, 2: 1, 4: 2}

    def pre_defines_for(scale: int):
        args = [
            "-HV", "2021", "-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1",
            "-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0",
            "-DFFX_MLSR_LOW_RES_MV=1", f"-DFFX_MLSR_RESOLUTION={scale_to_res[scale]}",
            f"-DFULL_K={scale}",
            "-I", str(SHADERS / "reimpl411"),
        ]
        fsr4_dx12 = ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12"
        if fsr4_dx12.is_dir():
            args += ["-I", str(fsr4_dx12)]
        # Last so a full FSR 4 SDK checkout still takes precedence.
        args += ["-I", str(SHADER_SHIM_DIR)]
        if plugin_spec and plugin_spec.get("pre_extra_defines"):
            args += list(plugin_spec["pre_extra_defines"])
        return args

    sdk_inc: list[str] = []
    for rel in (
        "Kits/FidelityFX/api/internal/gpu",
        "Kits/FidelityFX/upscalers/fsr4/include/gpu",
        "Kits/FidelityFX/upscalers/fsr4/internal/shaders",
        # Public FidelityFX-SDK keeps shared SPD / FSR1 GPU headers under fsr3.
        "Kits/FidelityFX/upscalers/fsr3/include/gpu",
    ):
        d = ffx_sdk / rel
        if d.is_dir():
            sdk_inc += ["-I", str(d)]
    # Last so a full FSR 4 SDK checkout still takes precedence.
    sdk_inc += ["-I", str(SHADER_SHIM_DIR)]

    target_overrides = dict(plugin_spec["overrides"]) if plugin_spec else {}
    for item in args.override_shader:
        if "=" not in item:
            print(f"invalid --override-shader (want PIX=PATH): {item}")
            return 2
        pix, path = item.split("=", 1)
        override_path = Path(path).resolve()
        if not override_path.is_file():
            print(f"override shader does not exist: {override_path}")
            return 2
        target_overrides[pix] = override_path.as_posix()
    target_has_dot4 = plugin_spec.get("has_dot4", True) if plugin_spec else True

    def kernel_for(pix: str, default_rel: str) -> str:
        return target_overrides.get(pix, default_rel)

    def has_dot4_for(p: dict) -> bool:
        return bool(p.get("has_dot4")) and target_has_dot4

    jobs = []
    for p in manifest["passes"]:
        pix = p["pix_pass"]
        rel_kernel = kernel_for(pix, p["kernel"])
        src = PUBLIC_ROOT / rel_kernel
        out = dxbc_dir / f"{sym_for(pix)}.dxbc"
        cargs = ["-T", p["profile"], "-E", p["entry"], "-O3"]
        if p.get("enable_16bit_types"):
            cargs.append("-enable-16bit-types")
        if "AUTOEXPOSURE" in pix:
            cargs += ["-HV", "2021", "-DFFX_GPU=1", "-DFFX_HLSL=1"] + sdk_inc
        elif pix == "FFX_FSR4_PASS_0":
            cargs += ["-no-warnings", "-DFFX_MLSR_COLORSPACE=0"] + pre_defines_for(1)
        elif pix == "FFX_FSR4_PASS_1":
            cargs += ["-DLITE_K=1"]
        elif pix in ("FFX_FSR4_PASS_2", "FFX_FSR4_PASS_4", "FFX_FSR4_PASS_6",
                     "FFX_FSR4_PASS_7", "FFX_FSR4_PASS_25", "FFX_FSR4_PASS_26"):
            cargs += ["-I", str(SHADERS)]
        if plugin_spec and plugin_spec.get("pass_extra_defines", {}).get(pix):
            cargs += list(plugin_spec["pass_extra_defines"][pix])
        if has_dot4_for(p):
            cargs += vega_flags
        jobs.append(dxc_cache.CompileJob(
            key=("base", pix), src=src, args=tuple(cargs), out=out,
            verify_vega=bool(has_dot4_for(p) and vega_mode), label=pix,
        ))

    if "FFX_FSR4_PASS_0" in target_overrides and (plugin_spec or {}).get("pre_supports_all_scales", True):
        pre_rel = target_overrides["FFX_FSR4_PASS_0"]
        pre_sources = {
            1: (pre_rel, "fsr4_model_v07_fp8_no_scale_prepass"),
            2: (pre_rel, "fsr4_model_v07_fp8_no_scale_prepass"),
            4: (pre_rel, "fsr4_model_v07_fp8_no_scale_prepass"),
        }
    else:
        pre_sources = {
            scale: (target_overrides.get("FFX_FSR4_PASS_0", "provider/shaders/reimpl411/pre_rev_411.hlsl"),
                    "fsr4_model_v07_fp8_no_scale_prepass")
            for scale in (1, 2, 4)
        }
    post_rel = kernel_for("FFX_FSR4_PASS_26", "provider/shaders/reimpl412_lite/lite_postpass.hlsl")
    lite_rows = {p["pix_pass"]: p for p in manifest["passes"]}
    custom_pix = [p["pix_pass"] for p in manifest["passes"] if p["pix_pass"].startswith("FFX_FSR4_PASS_")]
    up_pix_set = (
        {"FFX_FSR4_PASS_2", "FFX_FSR4_PASS_6", "FFX_FSR4_PASS_7", "FFX_FSR4_PASS_25", "FFX_FSR4_PASS_26"}
        if "FFX_FSR4_PASS_25" in lite_rows
        else {"FFX_FSR4_PASS_2", "FFX_FSR4_PASS_6", "FFX_FSR4_PASS_26"}
    )
    for scale in (1, 2, 4):
        for pix in custom_pix:
            p = lite_rows[pix]
            ups = (False, True) if pix in up_pix_set else (False,)
            for up in ups:
                if scale == 1 and not up:
                    continue
                if pix == "FFX_FSR4_PASS_0":
                    rel_src, entry = pre_sources[scale]
                    out = dxbc_dir / f"{sym_for(pix)}_k{scale}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", entry, "-O3", "-no-warnings",
                             "-enable-16bit-types", "-DFFX_MLSR_COLORSPACE=0", *pre_defines_for(scale)]
                    jobs.append(dxc_cache.CompileJob(
                        key=("var", scale, pix, up), src=PUBLIC_ROOT / rel_src,
                        args=tuple(cargs), out=out, verify_vega=False, label=f"k{scale}_{pix}",
                    ))
                elif pix == "FFX_FSR4_PASS_1":
                    src = PUBLIC_ROOT / kernel_for(pix, p["kernel"])
                    out = dxbc_dir / f"{sym_for(pix)}_k{scale}.dxbc"
                    cargs = ["-T", p["profile"], "-E", p["entry"], "-O3", f"-DLITE_K={scale}"]
                    jobs.append(dxc_cache.CompileJob(
                        key=("var", scale, pix, up), src=src,
                        args=tuple(cargs), out=out, verify_vega=False, label=f"k{scale}_{pix}",
                    ))
                else:
                    src = PUBLIC_ROOT / kernel_for(pix, p["kernel"])
                    out = dxbc_dir / f"{sym_for(pix)}_k{scale}{'_up' if up else ''}.dxbc"
                    cargs = ["-T", p["profile"], "-E", p["entry"], "-O3",
                             f"-DLITE_K={scale}", f"-DLITE_UP={1 if up else 0}"]
                    if pix in ("FFX_FSR4_PASS_2", "FFX_FSR4_PASS_4", "FFX_FSR4_PASS_6",
                               "FFX_FSR4_PASS_7", "FFX_FSR4_PASS_25", "FFX_FSR4_PASS_26"):
                        cargs += ["-I", str(SHADERS)]
                    if p.get("enable_16bit_types"):
                        cargs.append("-enable-16bit-types")
                    if plugin_spec and plugin_spec.get("pass_extra_defines", {}).get(pix):
                        cargs += list(plugin_spec["pass_extra_defines"][pix])
                    if has_dot4_for(p):
                        cargs += vega_flags
                    jobs.append(dxc_cache.CompileJob(
                        key=("var", scale, pix, up), src=src, args=tuple(cargs), out=out,
                        verify_vega=bool(has_dot4_for(p) and vega_mode),
                        label=f"k{scale}{'_up' if up else ''}_{pix}",
                    ))

    # Colour variants (cs1/2/3) of PRE (k=1,2,4) and each Lite POST variant (k=1,2,4 x Std/UP).
    post_has_dot4 = target_has_dot4
    color_families = [
        ("pre_lite", "shaders_ffx_fsr4_pass_0",
         PUBLIC_ROOT / pre_sources[1][0],
         "fsr4_model_v07_fp8_no_scale_prepass", "cs_6_6", True, False, 1, False),
        ("pre_lite_k2", "shaders_ffx_fsr4_pass_0_k2",
         PUBLIC_ROOT / pre_sources[2][0],
         "fsr4_model_v07_fp8_no_scale_prepass", "cs_6_6", True, False, 2, False),
        ("pre_lite_k4", "shaders_ffx_fsr4_pass_0_k4",
         PUBLIC_ROOT / pre_sources[4][0],
         "fsr4_model_v07_fp8_no_scale_prepass", "cs_6_6", True, False, 4, False),
        ("post_lite", "shaders_ffx_fsr4_pass_26",
         PUBLIC_ROOT / post_rel,
         "fsr4_model_v07_fp8_no_scale_postpass", "cs_6_6", True, post_has_dot4, 1, False),
    ]
    for scale in (2, 4):
        color_families.append(
            (f"post_lite_k{scale}", f"shaders_ffx_fsr4_pass_26_k{scale}",
             PUBLIC_ROOT / post_rel,
             "fsr4_model_v07_fp8_no_scale_postpass", "cs_6_6", True, post_has_dot4, scale, False))
    for scale in (1, 2, 4):
        color_families.append(
            (f"post_lite_up_k{scale}", f"shaders_ffx_fsr4_pass_26_k{scale}_up",
             PUBLIC_ROOT / post_rel,
             "fsr4_model_v07_fp8_no_scale_postpass", "cs_6_6", True, post_has_dot4, scale, True))
    for stem, _base_sym, src, entry, prof, f16, has_dot4, scale, up in color_families:
        for cs in COLOR_CS:
            out = dxbc_dir / f"{stem}_cs{cs}.dxbc"
            cargs = ["-T", prof, "-E", entry, "-O3", "-no-warnings", f"-DFFX_MLSR_COLORSPACE={cs}"]
            if f16:
                cargs.append("-enable-16bit-types")
            if stem.startswith("pre_lite"):
                cargs += pre_defines_for(scale)
            else:
                cargs += [f"-DLITE_K={scale}", f"-DLITE_UP={1 if up else 0}", "-I", str(SHADERS)]
                if plugin_spec and plugin_spec.get("pass_extra_defines", {}).get("FFX_FSR4_PASS_26"):
                    cargs += list(plugin_spec["pass_extra_defines"]["FFX_FSR4_PASS_26"])
            if has_dot4:
                cargs += vega_flags
            jobs.append(dxc_cache.CompileJob(
                key=("color", stem, cs), src=src, args=tuple(cargs), out=out,
                verify_vega=bool(has_dot4 and vega_mode), label=f"{stem}_cs{cs}",
            ))

    for name, cs, ae in CAS_VARIANTS:
        out = dxbc_dir / f"cas_{name}.dxbc"
        cas_inc = (["-I", str(SHADER_SHIM_DIR), *sdk_inc] if is_vk else sdk_inc)
        cargs = [
            "-T", "cs_6_4", "-E", "fsr_rcas_pass", "-O3", "-HV", "2021",
            "-enable-16bit-types", "-no-warnings",
            f"-DFFX_MLSR_COLORSPACE={cs}", f"-DFFX_MLSR_AUTOEXPOSURE_ENABLED={ae}",
            *cas_inc,
        ]
        jobs.append(dxc_cache.CompileJob(
            key=("cas", name), src=CAS_HLSL, args=tuple(cargs), out=out,
            verify_vega=False, label=f"cas_{name}",
        ))

    # V4 temporal-reuse pass (FSR411_REUSE_MODE=1): one blob per colorspace.
    for cs in (0, 1, 2, 3):
        out = dxbc_dir / f"reuse_cs{cs}.dxbc"
        cargs = ["-T", "cs_6_6", "-E", "fsr4_reuse_pass", "-O3", "-no-warnings",
                 f"-DFFX_MLSR_COLORSPACE={cs}", "-enable-16bit-types",
                 "-I", str(SHADERS)]
        jobs.append(dxc_cache.CompileJob(
            key=("reuse", cs), src=SHADERS / "targets/vega_fast/reuse_vega_fast.hlsl",
            args=tuple(cargs), out=out, verify_vega=False, label=f"reuse_cs{cs}",
        ))

    # V5 checkerboard (FSR411_REUSE_MODE=3, opt-in): tile-mapped passes on the
    # active 50% checkerboard tiles + the inactive-tile warp, two PSO parities
    # each. vega_fast compiles its packed-FP16 shaders with -DCHECKER_TILE;
    # generic / fp32-exact compile their own tile-mapped passes from the
    # target's real t18 layout. The warp/guard shaders are t18-layout
    # independent and shared (reimpl412_lite/checker_{warp,guard}.hlsl).
    checker_passes = []
    if checker_enabled:
        if vega_fast:
            checker_passes = [
                ("pass1", SHADERS / "targets/vega_fast/lite_pass1_vega_fast.hlsl",
                 "fsr4_model_v07_fp8_no_scale_pass1", ["-DLITE_K=1", "-DLITE_UP=0"]),
                ("pass2", SHADERS / "targets/vega_fast/lite_pass2_vega_fast.hlsl",
                 "fsr4_model_v07_fp8_no_scale_pass2",
                 ["-DLITE_K=1", "-DLITE_UP=0", "-DLITE_P2_HIDDEN_G=8"]),
                ("pass3a", SHADERS / "targets/vega_fast/lite_pass3a_vega_fast.hlsl",
                 "fsr4_model_v07_fp8_no_scale_pass3a",
                 ["-DLITE_K=1", "-DLITE_UP=0", "-DLITE_P3_HIDDEN_G=8"]),
                ("pass3b", SHADERS / "targets/vega_fast/lite_pass3b_vega_fast.hlsl",
                 "fsr4_model_v07_fp8_no_scale_pass3b", ["-DLITE_K=1", "-DLITE_UP=0"]),
                ("posta", SHADERS / "targets/vega_fast/lite_postpass_a_vega_fast.hlsl",
                 "fsr4_model_v07_fp8_no_scale_postpass", ["-DLITE_K=1", "-DLITE_UP=0"]),
            ]
            for cname, csrc, centry, cdefs in checker_passes:
                for par in (0, 1):
                    out = dxbc_dir / f"checker_{cname}_p{par}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", centry, "-O3", "-no-warnings",
                             "-enable-16bit-types", f"-DCHECKER_PARITY={par}",
                             "-DCHECKER_TILE", *cdefs, "-I", str(SHADERS)]
                    jobs.append(dxc_cache.CompileJob(
                        key=("checker", cname, par), src=csrc,
                        args=tuple(cargs), out=out, verify_vega=False,
                        label=f"checker_{cname}_p{par}",
                    ))
            for cs in (0, 1, 2, 3):
                for par in (0, 1):
                    out = dxbc_dir / f"checker_postb_cs{cs}_p{par}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass",
                             "-O3", "-no-warnings", "-enable-16bit-types",
                             f"-DFFX_MLSR_COLORSPACE={cs}", f"-DCHECKER_PARITY={par}",
                             "-DCHECKER_TILE", "-DLITE_K=1", "-DLITE_UP=0",
                             "-I", str(SHADERS)]
                    if plugin_spec and plugin_spec.get("pass_extra_defines", {}).get("FFX_FSR4_PASS_26"):
                        cargs += list(plugin_spec["pass_extra_defines"]["FFX_FSR4_PASS_26"])
                    jobs.append(dxc_cache.CompileJob(
                        key=("checker_postb", cs, par),
                        src=SHADERS / "targets/vega_fast/lite_postpass_b_ct32.hlsl",
                        args=tuple(cargs), out=out, verify_vega=False,
                        label=f"checker_postb_cs{cs}_p{par}",
                    ))
        else:
            checker_passes = [
                ("pass1",
                 PUBLIC_ROOT / kernel_for("FFX_FSR4_PASS_2",
                                          "provider/shaders/reimpl412_lite/lite_pass1.hlsl"),
                 "fsr4_model_v07_fp8_no_scale_pass1",
                 ["-DLITE_K=1", "-DLITE_UP=0", "-DCHECKER_TILE"]),
                ("pass2",
                 PUBLIC_ROOT / kernel_for("FFX_FSR4_PASS_4",
                                          "provider/shaders/reimpl412_lite/lite_pass2.hlsl"),
                 "fsr4_model_v07_fp8_no_scale_pass2",
                 ["-DLITE_K=1", "-DLITE_UP=0", "-DCHECKER_TILE"]),
                ("pass3",
                 PUBLIC_ROOT / kernel_for("FFX_FSR4_PASS_6",
                                          "provider/shaders/reimpl412_lite/lite_pass3.hlsl"),
                 "fsr4_model_v07_fp8_no_scale_pass3",
                 ["-DLITE_K=1", "-DLITE_UP=0", "-DCHECKER_TILE"]),
            ]
            for cname, csrc, centry, cdefs in checker_passes:
                for par in (0, 1):
                    out = dxbc_dir / f"checker_{cname}_p{par}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", centry, "-O3", "-no-warnings",
                             f"-DCHECKER_PARITY={par}", *cdefs, "-I", str(SHADERS)]
                    jobs.append(dxc_cache.CompileJob(
                        key=("checker", cname, par), src=csrc,
                        args=tuple(cargs), out=out, verify_vega=False,
                        label=f"checker_{cname}_p{par}",
                    ))
            post_src = PUBLIC_ROOT / kernel_for(
                "FFX_FSR4_PASS_26", "provider/shaders/reimpl412_lite/lite_postpass.hlsl")
            for cs in (0, 1, 2, 3):
                for par in (0, 1):
                    out = dxbc_dir / f"checker_post_cs{cs}_p{par}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass",
                             "-O3", "-no-warnings", "-enable-16bit-types",
                             f"-DFFX_MLSR_COLORSPACE={cs}", f"-DCHECKER_PARITY={par}",
                             "-DCHECKER_TILE", "-DLITE_K=1", "-DLITE_UP=0",
                             "-I", str(SHADERS)]
                    if plugin_spec and plugin_spec.get("pass_extra_defines", {}).get("FFX_FSR4_PASS_26"):
                        cargs += list(plugin_spec["pass_extra_defines"]["FFX_FSR4_PASS_26"])
                    jobs.append(dxc_cache.CompileJob(
                        key=("checker_post", cs, par), src=post_src,
                        args=tuple(cargs), out=out, verify_vega=False,
                        label=f"checker_post_cs{cs}_p{par}",
                    ))
        for cs in (0, 1, 2, 3):
            for par in (0, 1):
                for seam in (0, 1, 2, 3):
                    out = dxbc_dir / f"checker_warp_cs{cs}_p{par}_s{seam}.dxbc"
                    cargs = ["-T", "cs_6_6", "-E", "fsr4_reuse_pass", "-O3", "-no-warnings",
                             f"-DFFX_MLSR_COLORSPACE={cs}", f"-DCHECKER_PARITY={par}",
                             f"-DCHECKER_SEAM={seam}", "-enable-16bit-types",
                             "-I", str(SHADERS)]
                    jobs.append(dxc_cache.CompileJob(
                        key=("checker_warp", cs, par, seam),
                        src=SHADERS / "reimpl412_lite/checker_warp.hlsl",
                        args=tuple(cargs), out=out, verify_vega=False,
                        label=f"checker_warp_cs{cs}_p{par}_s{seam}",
                    ))
        # V6 P6 adaptive checker guard (mode 3 + FSR411_CHECKER_ADAPT=1): tiny
        # single-group MV-magnitude reduce, one blob.
        out = dxbc_dir / "checker_guard.dxbc"
        cargs = ["-T", "cs_6_6", "-E", "fsr4_checker_guard", "-O3", "-no-warnings",
                 "-enable-16bit-types", "-I", str(SHADERS)]
        jobs.append(dxc_cache.CompileJob(
            key=("checker_guard", 0),
            src=SHADERS / "reimpl412_lite/checker_guard.hlsl",
            args=tuple(cargs), out=out, verify_vega=False, label="checker_guard",
        ))

    # Opt-in 0.5x strided neural grid (fast_grid / FSR411_NEURAL_GRID=1):
    # generic (SM6.6 DP4A, standard t18) + vega-fast (packed FP16, expanded
    # t18). Class-dependent PRE/POST_A strides compiled per k=1/2/4;
    # resolution-agnostic POST_B shared.
    if neural_grid_enabled:
        jobs += grid_compile_jobs(dxbc_dir, pre_defines_for, vega_flags, vega_fast,
                                  canonical_target)

    if is_vk:
        # Same job set, compiled to SPIR-V with the register-shift binding map.
        # Drop -O3/-O2/-O1/-O0/-Od before appending -Oconfig=... (mutually exclusive in DXC).
        spirv_args = tuple(spirv_extra_args())
        spirv_unroll_args = tuple(spirv_unroll_extra_args())
        opt_flags = {"-O3", "-O2", "-O1", "-O0", "-Od"}
        jobs = [
            dataclasses.replace(
                job,
                args=tuple(a for a in job.args if a not in opt_flags)
                + (spirv_unroll_args if should_unroll_spirv(job.key, plugin_spec) else spirv_args),
                out=job.out.with_suffix(".spv"),
                verify_vega=False,
            )
            for job in jobs
        ]

    try:
        blobs_by_key, n_hits, n_compiled = dxc_cache.compile_batch(
            jobs, dxc=dxc, cache_dir=cache_dir, max_workers=args.jobs,
        )
    except RuntimeError as exc:
        print(exc)
        return 2

    compiled = {}
    ae_dxbc = None
    for p in manifest["passes"]:
        pix = p["pix_pass"]
        blob = blobs_by_key[("base", pix)]
        if "AUTOEXPOSURE" in pix:
            ae_dxbc = blob
        else:
            compiled[pix] = blob

    lite_variants = {}
    for scale in (1, 2, 4):
        for pix in custom_pix:
            ups = (False, True) if pix in up_pix_set else (False,)
            for up in ups:
                if scale == 1 and not up:
                    lite_variants[(scale, pix, up)] = compiled[pix]
                else:
                    lite_variants[(scale, pix, up)] = blobs_by_key[("var", scale, pix, up)]

    color_out = []
    for family in color_families:
        stem, base_sym = family[0], family[1]
        variants = {cs: blobs_by_key[("color", stem, cs)] for cs in COLOR_CS}
        color_out.append((stem, base_sym, variants))

    cas = {}
    for name, _cs, _ae in CAS_VARIANTS:
        if is_vk:
            srv = probe_exposure_srv_spv(blobs_by_key[("cas", name)])
        else:
            out = dxbc_dir / f"cas_{name}.dxbc"
            srv = probe_exposure_srv(dxc, out)
        cas[name] = (blobs_by_key[("cas", name)], srv)
    reuse = {cs: blobs_by_key[("reuse", cs)] for cs in (0, 1, 2, 3)}
    print(f"  compiled {len(jobs)} shaders in {time.perf_counter() - t_compile0:.2f}s "
          f"(cache hits: {n_hits}, freshly compiled: {n_compiled})")

    # 3. Codegen
    print("== step 3/4: emit provider411 codegen ==")
    blobs, decls, rows = [], [], []
    table_entries = []
    emitted = set()
    blob_count = 0

    def emit_blob(sym, data, comment):
        blobs.append(f"// {comment}")
        emit_c_array(sym, data, 'extern "C" const unsigned char', blobs)
        blobs.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        blobs.append("")
        decls.append(sym)
        emitted.add(sym)

    for p in manifest["passes"]:
        pix = p["pix_pass"]
        if "AUTOEXPOSURE" in pix:
            sym, data = AE_SYM, ae_dxbc
        else:
            sym, data = sym_for(pix), compiled[pix]
        sha = hashlib.sha256(data).hexdigest()
        rel_k = kernel_for(pix, p["kernel"])
        if sym not in emitted:
            emit_blob(sym, data, f"{pix}: {p['role']} (compiled at build time)")
            blob_count += 1
            blobs.append(f'extern "C" const char* kernel_{sym} = "{rel_k}";')
        d = p["dispatch"] or [0, 0, 0]
        table_entries.append((pix, p["role"], p["classification"], p.get("root"),
                              d, sym, hashlib.sha256(data).hexdigest(), rel_k))
        rows.append(
            f'    {{ "{pix}", "{p["role"]}", {CLASS_ENUM[p["classification"]]}, '
            f'{ROOT_ENUM[p["root"]] if p.get("root") else "FSR411_ROOT_EPI"}, '
            f'{{{d[0]}u, {d[1]}u, {d[2]}u}}, {sym}, fsr411_size_{sym}, '
            f'"{sha}", kernel_{sym} }},'
        )

    variant_symbols = {}
    for (scale, pix, up), data in lite_variants.items():
        base = sym_for(pix)
        sym = base if scale == 1 and not up else f"{base}_k{scale}{'_up' if up else ''}"
        p = lite_rows[pix]
        variant_symbols[(scale, pix, up)] = sym
        if sym not in emitted:
            emit_blob(sym, data, f"{pix} Lite k={scale} {'UP' if up else 'Standard'}")
            blob_count += 1
            blobs.append(f'extern "C" const char* kernel_{sym} = "{kernel_for(pix, p["kernel"])}";')

    (gen / "shader_blobs.cpp").write_text(
        "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.\n"
        '#include "shader_blobs.h"\n\n' + "\n".join(blobs) +
        f"\nconst unsigned int fsr411_blob_count = {blob_count};\n", encoding="utf8")

    hdr = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
           "#pragma once", '#include <stdint.h>', "",
           '#ifdef __cplusplus', 'extern "C" {', "#endif"]
    for sym in decls:
        hdr += [f'extern const unsigned char {sym}[];',
                f'extern const unsigned int fsr411_size_{sym};',
                f'extern const char* kernel_{sym};']
    hdr += ["#ifdef __cplusplus", "}", "#endif",
            "extern const unsigned int fsr411_blob_count;"]
    (gen / "shader_blobs.h").write_text("\n".join(hdr) + "\n", encoding="utf8")

    table_families = [
        ("", 1), ("_2160", 2), ("_4320", 4),
        ("_up", 1), ("_up_2160", 2), ("_up_4320", 4),
        ("_drs", 1), ("_drs_2160", 2), ("_drs_4320", 4),
    ]
    table_decls = []
    table_defs = []
    scratch_sizes = {1: 25027392, 2: 99820992, 4: 398707392}
    for suffix, scale in table_families:
        name = f"fsr411_pass_table{suffix}"
        count = f"fsr411_pass_count{suffix}"
        table_decls += [f"extern const struct fsr411_pass_entry {name}[];",
                        f"extern const int {count};"]
        if suffix in ("", "_2160", "_4320"):
            table_decls.append(f"extern const unsigned int fsr411_lite_scratch_size{suffix};")
            table_defs.append(
                f"const unsigned int fsr411_lite_scratch_size{suffix} = {scratch_sizes[scale]}u;")
        family_rows = []
        is_up = suffix.startswith("_up")
        for pix, role, classification, root, dispatch, sym, sha, kernel in table_entries:
            if pix in custom_pix:
                selected_up = is_up and pix in up_pix_set
                sym = variant_symbols[(scale, pix, selected_up)]
                sha = hashlib.sha256(lite_variants[(scale, pix, selected_up)]).hexdigest()
                if pix == "FFX_FSR4_PASS_0":
                    kernel = pre_sources[scale][0]
                elif pix in target_overrides:
                    kernel = target_overrides[pix]
            if root == "epi (26033)":
                d = [dispatch[0] * scale, dispatch[1], dispatch[2]]
            else:
                d = [dispatch[0] * scale, dispatch[1] * scale, dispatch[2]]
            family_rows.append(
                f'    {{ "{pix}", "{role}", {CLASS_ENUM[classification]}, '
                f'{ROOT_ENUM[root] if root else "FSR411_ROOT_EPI"}, '
                f'{{{d[0]}u, {d[1]}u, {d[2]}u}}, {sym}, fsr411_size_{sym}, '
                f'"{sha}", "{kernel}" }},')
        table_defs += [f"const struct fsr411_pass_entry {name}[] = {{",
                       *family_rows, "};",
                       f"const int {count} = {len(family_rows)};", ""]
    (gen / "pass_table.h").write_text(
        "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.\n"
        "#pragma once\n#include <stdint.h>\n#include \"shader_blobs.h\"\n\n"
        "enum fsr411_pass_class {\n"
        "    FSR411_CLASS_UNVALIDATED = 0,\n"
        "    FSR411_CLASS_EXACT_REPLAY = 1,\n"
        "    FSR411_CLASS_EXACT_411 = 2,\n};\n\n"
        "enum fsr411_root_sig {\n"
        "    FSR411_ROOT_PRE = 0,\n"
        "    FSR411_ROOT_EPI,\n"
        "    FSR411_ROOT_COMPUTE,\n"
        "    FSR411_ROOT_NOCBV,\n"
        "    FSR411_ROOT_POST,\n};\n\n"
        "struct fsr411_pass_entry {\n"
        "    const char* pix_pass;\n    const char* role;\n"
        "    enum fsr411_pass_class classification;\n"
        "    enum fsr411_root_sig root;\n    uint32_t dispatch[3];\n"
        "    const unsigned char* dxbc;\n    uint32_t dxbc_size;\n"
        "    const char* dxbc_sha256;\n    const char* kernel_path;\n};\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        + "\n".join(table_decls) + "\n"
        "#ifdef __cplusplus\n}\n#endif\n\n"
        "#ifdef FSR411_PASS_TABLE_IMPLEMENTATION\n#include <stddef.h>\n"
        + "\n".join(table_defs) + "#endif\n", encoding="utf8")

    # CAS
    cas_cpp = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
               '#include "cas_variants.h"', ""]
    for name, _, _ in CAS_VARIANTS:
        data, _srv = cas[name]
        emit_c_array(f"fsr411_cas_dxbc_{name}", data, 'extern "C" const unsigned char', cas_cpp)
        cas_cpp.append(f'extern "C" const unsigned int fsr411_cas_size_{name} = {len(data)};')
        cas_cpp.append("")

    def cas_entry(name):
        data, srv = cas[name]
        sha = hashlib.sha256(data).hexdigest()
        srv_lit = "FSR411_NO_SRV" if srv is None else f"{srv}u"
        return f'{{ fsr411_cas_dxbc_{name}, {len(data)}u, "{sha}", {srv_lit} }}'

    cas_cpp += [
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4] = {',
        "    { 0, 0, 0, 0 },",
        f"    {cas_entry('cs1')},", f"    {cas_entry('cs2')},", f"    {cas_entry('cs3')},",
        "};",
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2] = {',
        f"    {cas_entry('ae0')},", f"    {cas_entry('ae1')},",
        "};", ""]
    (gen / "cas_variants.cpp").write_text("\n".join(cas_cpp), encoding="utf8")
    (gen / "cas_variants.h").write_text(
        "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.\n"
        "#pragma once\n\n"
        "#define FSR411_NO_SRV 0xFFFFFFFFu\n"
        f"#define FSR411_EXPOSURE_SRV {SDK_EXPOSURE_SRV}u\n"
        f"#define FSR411_EXPOSURE_SRV_NO_AE {NO_AE_EXPOSURE_SRV}u\n"
        "struct fsr411_cas_blob { const unsigned char* dxbc; unsigned int size;\n"
        "                         const char* sha256; unsigned int exposure_srv; };\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4];\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2];\n"
        "#ifdef __cplusplus\n}\n#endif\n", encoding="utf8")

    cas_inc = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit."]
    emit_c_array("kCasDxbc", cas["ae0"][0], "static const unsigned char", cas_inc)
    cas_inc.append(f"static const unsigned kCasDxbcSize = {len(cas['ae0'][0])}u;")
    (gen / "cas_blob.inc").write_text("\n".join(cas_inc) + "\n", encoding="utf8")

    # V4 temporal-reuse blobs (per colorspace)
    reuse_cpp = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                 '#include "reuse_blobs.h"', ""]
    for cs in (0, 1, 2, 3):
        data = reuse[cs]
        emit_c_array(f"fsr411_reuse_dxbc_cs{cs}", data, 'extern "C" const unsigned char', reuse_cpp)
        reuse_cpp.append(f'extern "C" const unsigned int fsr411_reuse_size_cs{cs} = {len(data)};')
        reuse_cpp.append("")
    reuse_cpp += [
        'extern "C" const struct fsr411_reuse_blob fsr411_reuse_blobs[4] = {',
        *[f'    {{ fsr411_reuse_dxbc_cs{cs}, {len(reuse[cs])}u }},' for cs in (0, 1, 2, 3)],
        '};', ""]
    (gen / "reuse_blobs.cpp").write_text("\n".join(reuse_cpp), encoding="utf8")
    (gen / "reuse_blobs.h").write_text(
        "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.\n"
        "#pragma once\n"
        "struct fsr411_reuse_blob { const unsigned char* dxbc; unsigned int size; };\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const struct fsr411_reuse_blob fsr411_reuse_blobs[4];\n"
        "#ifdef __cplusplus\n}\n#endif\n", encoding="utf8")

    # V5 checkerboard blobs: emitted for every target with checker support
    # (generic / fp32-exact / vega-fast; see the compile gate above). vega_fast
    # keeps its split pass3a/3b + POST_A/POST_B symbols; generic / fp32-exact
    # emit pass1/pass2/pass3 + a single POST pass per coloursource.
    if checker_enabled:
        checker_cpp = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                       '#include "checker_blobs.h"', ""]
        def checker_entry(sym, data):
            emit_c_array(sym, data, 'extern "C" const unsigned char', checker_cpp)
            checker_cpp.append(f'extern "C" const unsigned int {sym}_size = {len(data)};')
            return f"{{ {sym}, {sym}_size }}"
        for cname, _cfn, _ce, _cd in checker_passes:
            rows = []
            for par in (0, 1):
                rows.append("    " + checker_entry(
                    f"fsr411_checker_{cname}_p{par}",
                    blobs_by_key[("checker", cname, par)]) + ",")
            checker_cpp.append(f'extern "C" const struct fsr411_checker_blob fsr411_checker_{cname}[2] = {{')
            checker_cpp += rows
            checker_cpp += ["};", ""]
        if vega_fast:
            post_kind, post_key, post_arr = "postb", "checker_postb", "fsr411_checker_postb_blobs"
        else:
            post_kind, post_key, post_arr = "post", "checker_post", "fsr411_checker_post_blobs"
        for kind, key_name, arr_name in ((post_kind, post_key, post_arr),):
            cs_rows = []
            for cs in (0, 1, 2, 3):
                rows = []
                for par in (0, 1):
                    rows.append("        " + checker_entry(
                        f"fsr411_checker_{kind}_cs{cs}_p{par}",
                        blobs_by_key[(key_name, cs, par)]) + ",")
                cs_rows.append(rows)
            checker_cpp.append(f'extern "C" const struct fsr411_checker_blob {arr_name}[4][2] = {{')
            for rows in cs_rows:
                checker_cpp.append("    {")
                checker_cpp += rows
                checker_cpp.append("    },")
            checker_cpp += ["};", ""]
        # warp: [cs][parity][seam 0..3]
        cs_rows = []
        for cs in (0, 1, 2, 3):
            par_rows = []
            for par in (0, 1):
                rows = []
                for seam in (0, 1, 2, 3):
                    rows.append("        " + checker_entry(
                        f"fsr411_checker_warp_cs{cs}_p{par}_s{seam}",
                        blobs_by_key[("checker_warp", cs, par, seam)]) + ",")
                par_rows.append(rows)
            cs_rows.append(par_rows)
        checker_cpp.append('extern "C" const struct fsr411_checker_blob fsr411_checker_warp_blobs[4][2][4] = {')
        for par_rows in cs_rows:
            checker_cpp.append("    {")
            for rows in par_rows:
                checker_cpp.append("        {")
                checker_cpp += ["    " + r for r in rows]
                checker_cpp.append("        },")
            checker_cpp.append("    },")
        checker_cpp += ["};", ""]
        checker_cpp.append("extern \"C\" const struct fsr411_checker_blob fsr411_checker_guard = " +
                           checker_entry("fsr411_checker_guard_dxbc",
                                         blobs_by_key[("checker_guard", 0)]) + ";")
        (gen / "checker_blobs.cpp").write_text("\n".join(checker_cpp), encoding="utf8")
        checker_hdr = [
            "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
            "#pragma once",
            "struct fsr411_checker_blob { const unsigned char* dxbc; unsigned int size; };",
            "#ifdef __cplusplus\nextern \"C\" {\n#endif",
            "extern const struct fsr411_checker_blob fsr411_checker_pass1[2];",
            "extern const struct fsr411_checker_blob fsr411_checker_pass2[2];",
        ]
        if vega_fast:
            checker_hdr += [
                "extern const struct fsr411_checker_blob fsr411_checker_pass3a[2];",
                "extern const struct fsr411_checker_blob fsr411_checker_pass3b[2];",
                "extern const struct fsr411_checker_blob fsr411_checker_posta[2];",
                "extern const struct fsr411_checker_blob fsr411_checker_postb_blobs[4][2];",
            ]
        else:
            checker_hdr += [
                "extern const struct fsr411_checker_blob fsr411_checker_pass3[2];",
                "extern const struct fsr411_checker_blob fsr411_checker_post_blobs[4][2];",
            ]
        checker_hdr += [
            "extern const struct fsr411_checker_blob fsr411_checker_warp_blobs[4][2][4];",
            "extern const struct fsr411_checker_blob fsr411_checker_guard;",
            "#ifdef __cplusplus\n}\n#endif", "",
        ]
        (gen / "checker_blobs.h").write_text("\n".join(checker_hdr), encoding="utf8")

    # Opt-in 0.5x strided neural grid blobs (fast_grid / FSR411_NEURAL_GRID=1,
    # generic + vega-fast). Index 0/1/2 = C1080/C2160/C4320 (k=1/2/4) for
    # PRE/POST_A; POST_B is shared.
    if neural_grid_enabled:
        grid_cpp = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                    '#include "grid_blobs.h"', ""]

        def emit_grid_array(sym, data):
            emit_c_array(sym, data, 'extern "C" const unsigned char', grid_cpp)
            grid_cpp.append(f'extern "C" const unsigned int {sym}_size = {len(data)};')
            grid_cpp.append("")

        grid_ks = (1, 2, 4)
        for k in grid_ks:
            for cs in (0, 1, 2, 3):
                emit_grid_array(f"fsr411_grid_pre_k{k}_cs{cs}", blobs_by_key[("grid_pre", k, cs)])
            emit_grid_array(f"fsr411_grid_posta_k{k}", blobs_by_key[("grid_posta", k)])
        for cs in (0, 1, 2, 3):
            emit_grid_array(f"fsr411_grid_postb_cs{cs}", blobs_by_key[("grid_postb", cs)])
        for cs in (0, 1, 2, 3):
            emit_grid_array(f"fsr411_grid_postb_gg_cs{cs}", blobs_by_key[("grid_postb_gg", cs)])
        for cs in (0, 1, 2, 3):
            emit_grid_array(f"fsr411_grid_postb_lap5_cs{cs}", blobs_by_key[("grid_postb_lap5", cs)])
        for cs in (0, 1, 2, 3):
            emit_grid_array(f"fsr411_grid_postb_gg_lap5_cs{cs}", blobs_by_key[("grid_postb_gg_lap5", cs)])

        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_pre_blobs[3][4] = {')
        for k in grid_ks:
            grid_cpp.append("    {")
            for cs in (0, 1, 2, 3):
                sym = f"fsr411_grid_pre_k{k}_cs{cs}"
                grid_cpp.append(f"        {{ {sym}, {sym}_size }},")
            grid_cpp.append("    },")
        grid_cpp.append("};")
        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_posta_blobs[3] = {')
        for k in grid_ks:
            sym = f"fsr411_grid_posta_k{k}"
            grid_cpp.append(f"    {{ {sym}, {sym}_size }},")
        grid_cpp.append("};")
        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_postb_blobs[4] = {')
        for cs in (0, 1, 2, 3):
            sym = f"fsr411_grid_postb_cs{cs}"
            grid_cpp.append(f"    {{ {sym}, {sym}_size }},")
        grid_cpp.append("};")
        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_postb_gg_blobs[4] = {')
        for cs in (0, 1, 2, 3):
            sym = f"fsr411_grid_postb_gg_cs{cs}"
            grid_cpp.append(f"    {{ {sym}, {sym}_size }},")
        grid_cpp.append("};")
        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_postb_lap5_blobs[4] = {')
        for cs in (0, 1, 2, 3):
            sym = f"fsr411_grid_postb_lap5_cs{cs}"
            grid_cpp.append(f"    {{ {sym}, {sym}_size }},")
        grid_cpp.append("};")
        grid_cpp.append('extern "C" const struct fsr411_grid_blob fsr411_grid_postb_gg_lap5_blobs[4] = {')
        for cs in (0, 1, 2, 3):
            sym = f"fsr411_grid_postb_gg_lap5_cs{cs}"
            grid_cpp.append(f"    {{ {sym}, {sym}_size }},")
        grid_cpp.append("};")
        (gen / "grid_blobs.cpp").write_text("\n".join(grid_cpp) + "\n", encoding="utf8")
        grid_hdr = [
            "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
            "#pragma once",
            "struct fsr411_grid_blob { const unsigned char* dxbc; unsigned int size; };",
            '#ifdef __cplusplus\nextern "C" {\n#endif',
            "extern const struct fsr411_grid_blob fsr411_grid_pre_blobs[3][4];",
            "extern const struct fsr411_grid_blob fsr411_grid_posta_blobs[3];",
            "extern const struct fsr411_grid_blob fsr411_grid_postb_blobs[4];",
            "extern const struct fsr411_grid_blob fsr411_grid_postb_gg_blobs[4];",
            "extern const struct fsr411_grid_blob fsr411_grid_postb_lap5_blobs[4];",
            "extern const struct fsr411_grid_blob fsr411_grid_postb_gg_lap5_blobs[4];",
            "#ifdef __cplusplus\n}\n#endif",
            "",
        ]
        (gen / "grid_blobs.h").write_text("\n".join(grid_hdr), encoding="utf8")

    # CBV + Tensor slices
    cbv = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit."]
    emit_c_array("kPreCbv1", bytes(PRE_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePreCbv1 = 35584u;")
    emit_c_array("kPostCbv1", bytes(POST_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePostCbv1 = 24576u;")
    for name, k in (("kTensorSlice", 1), ("kTensorSlice2160", 2), ("kTensorSlice4320", 4)):
        data = tensor_slice_bytes(k)
        emit_c_array(name, data, "static const unsigned char", cbv)
        cbv.append(f"static const unsigned kSize{name[1:]} = 272u;")
    (gen / "cbv_blobs.inc").write_text("\n".join(cbv) + "\n", encoding="utf8")

    # t18 (27,392 B zero-padded to 131,072 B)
    t18_lines = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                 f"// t21_lite_std ({len(raw_t18)} B) zero-padded to {len(t18)} B."]
    emit_c_array("kT18", t18, "static const unsigned char", t18_lines)
    t18_lines.append("static const size_t kSizeT18 = sizeof(kT18);")
    (gen / "t18_blob.inc").write_text("\n".join(t18_lines) + "\n", encoding="utf8")
    # Multi-slot weight table index (OptiScaler "Weights" dropdown). Slot 0 is
    # always kT18 (t18_blob.inc); extra slots are baked here with the same
    # expanded layout. Included by ffx_api_impl.cpp right after t18_blob.inc.
    slot_lines = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                  f"// {len(weight_slots)} embedded t18 weight table(s); slot 0 = kT18."]
    for i, (sname, data, sha16) in enumerate(weight_slots):
        if i == 0:
            continue
        slot_lines.append(f"// slot {i}: {sname} (raw sha256 {sha16}...)")
        emit_c_array(f"kT18Slot{i}", data, "static const unsigned char", slot_lines)
    slot_lines.append("static const unsigned char* const kT18Slots[] = {")
    for i in range(len(weight_slots)):
        slot_lines.append("    kT18," if i == 0 else f"    kT18Slot{i},")
    slot_lines.append("};")
    slot_lines.append("static const size_t kT18SlotSizes[] = { " + ", ".join(
        "kSizeT18" if i == 0 else f"sizeof(kT18Slot{i})" for i in range(len(weight_slots))) + " };")
    slot_lines.append("static const char* const kT18SlotNames[] = { " + ", ".join(
        json.dumps(n) for n, _, _ in weight_slots) + " };")
    slot_lines.append(f"static const int kT18SlotCount = {len(weight_slots)};")
    (gen / "t18_slots.inc").write_text("\n".join(slot_lines) + "\n", encoding="utf8")
    (gen / "t18_slot_roles.inc").write_text(
        "/* Generated by build_412_lite_dll.py (--grid-default-slot).\n"
        " * Weight slot used when no explicit weights override (ini/UI/env) is present\n"
        " * and neural_grid > 0 (0.5x fast grid); the 1x full grid defaults to slot 0. */\n"
        f"#define FSR411_T18_GRID_DEFAULT_SLOT {grid_default_slot}\n",
        encoding="utf8")
    t18_up_lines = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                    f"// t21_lite_up ({len(raw_t18_up)} B) zero-padded to {len(t18_up)} B."]
    emit_c_array("kT18_UP", t18_up, "static const unsigned char", t18_up_lines)
    t18_up_lines += ["static const size_t kSizeT18_UP = sizeof(kT18_UP);",
                     "static const int kT18_UP_PRESENT = 1;"]
    (gen / "t18_up_blob.inc").write_text("\n".join(t18_up_lines) + "\n", encoding="utf8")
    t18_drs_lines = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                     f"// t21_lite_std ({len(raw_t18)} B) also backs the DRS initializer."]
    emit_c_array("kT18_DRS", t18, "static const unsigned char", t18_drs_lines)
    t18_drs_lines += ["static const size_t kSizeT18_DRS = sizeof(kT18_DRS);",
                      "static const int kT18_DRS_PRESENT = 1;"]
    (gen / "t18_drs_blob.inc").write_text("\n".join(t18_drs_lines) + "\n", encoding="utf8")

    # AE
    ae_lines = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit."]
    emit_c_array("kAeDxbc", ae_dxbc, "static const unsigned char", ae_lines)
    ae_lines.append(f"static const unsigned kAeDxbcSize = {len(ae_dxbc)};")
    (gen / "ae_blob.inc").write_text("\n".join(ae_lines) + "\n", encoding="utf8")

    # Colour variants
    prep_h = [
        "// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
        "#pragma once", "#include <stdint.h>", "",
        f"#define FSR411_PREPOST_NO_SRV {PREPOST_NO_SRV}u",
        "struct fsr411_prepost_blob { const unsigned char* dxbc; unsigned int size;",
        "                            const char* sha256; unsigned int exposure_srv; };",
        "typedef struct fsr411_prepost_blob fsr411_prepost_blob;", "",
        '#ifdef __cplusplus\nextern "C" {\n#endif',
        "extern const struct fsr411_prepost_blob* fsr411_prepost_variant(",
        "    const unsigned char* linear_dxbc, unsigned int colorspace);",
        "#ifdef __cplusplus\n}\n#endif",
    ]
    prep_cpp = ["// GENERATED by provider/scripts/build_412_lite_dll.py - do not edit.",
                '#include "prepost_colorspace_blobs.h"',
                '#include "shader_blobs.h"', ""]
    lookups = []
    for stem, base_sym, variants in color_out:
        for cs in COLOR_CS:
            data = variants[cs]
            sym = f"shaders_fsr411_prepost_{stem}_cs{cs}"
            emit_c_array(sym, data, 'extern "C" const unsigned char', prep_cpp)
            prep_cpp.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        prep_cpp.append(f"static const struct fsr411_prepost_blob fsr411_prepost_{stem}[3] = {{")
        for cs in COLOR_CS:
            data = variants[cs]
            sym = f"shaders_fsr411_prepost_{stem}_cs{cs}"
            sha = hashlib.sha256(data).hexdigest()
            prep_cpp.append(f'  {{ {sym}, fsr411_size_{sym}, "{sha}", FSR411_PREPOST_NO_SRV }},')
        prep_cpp += ["};", ""]
        lookups.append((base_sym, stem))
    prep_cpp += ['extern "C" const struct fsr411_prepost_blob* fsr411_prepost_variant(',
                 "    const unsigned char* linear_dxbc, unsigned int colorspace) {",
                 "  if (linear_dxbc == 0 || colorspace < 1 || colorspace > 3) return 0;",
                 "  const unsigned int idx = colorspace - 1;"]
    for base_sym, stem in lookups:
        prep_cpp.append(f"  if (linear_dxbc == {base_sym}) return &fsr411_prepost_{stem}[idx];")
    prep_cpp += ["  return 0;", "}", ""]
    (gen / "prepost_colorspace_blobs.h").write_text("\n".join(prep_h) + "\n", encoding="utf8")
    (gen / "prepost_colorspace_blobs.cpp").write_text("\n".join(prep_cpp), encoding="utf8")
    print(f"  gen dir: {gen}")

    if is_vk:
        manifest_entries = []
        for job in jobs:
            blob = blobs_by_key[job.key]
            manifest_entries.append({
                "key": list(job.key) if isinstance(job.key, tuple) else str(job.key),
                "label": job.label,
                "file": job.out.relative_to(gen).as_posix(),
                "size": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                **spirv_manifest_entry(blob),
            })
        vk_manifest = {
            "schema": "fsr411_vk_shader_manifest_v1",
            "backend": "vk",
            "target": target,
            "dxc_version": dxc_cache.dxc_version_id(dxc),
            "spirv_args": spirv_extra_args(),
            **({"spirv_unroll_args": spirv_unroll_extra_args()}
               if (plugin_spec or {}).get("spirv_unroll_passes") else {}),
            "shader_count": len(manifest_entries),
            "shaders": manifest_entries,
        }
        manifest_file = gen / "vk_shader_manifest.json"
        manifest_file.write_text(json.dumps(vk_manifest, indent=2) + "\n", encoding="utf8")
        print(f"  vk shader manifest: {manifest_file} ({len(manifest_entries)} shaders)")
    return 0


def _build_dx12(ctx: dict) -> int:
    args = ctx["args"]
    cmake = ctx["cmake"]
    build_dir = ctx["build_dir"]
    gen = ctx["gen"]
    ffx_sdk = ctx["ffx_sdk"]
    target = ctx["target"]
    vega_opt = ctx["vega_opt"]
    checker_enabled = ctx["checker_enabled"]
    neural_grid_enabled = ctx["neural_grid_enabled"]
    plugin_spec = ctx["plugin_spec"]
    # 4. CMake build
    toolchain = Path(args.toolchain).resolve() if args.toolchain else (MINGW_TOOLCHAIN if args.mingw else None)
    mingw_mode = bool(args.mingw or (toolchain is not None and "mingw" in toolchain.name.lower()))
    if toolchain is not None and not toolchain.is_file():
        print(f"toolchain file not found: {toolchain}")
        return 2
    cmake_defs = {"FSR411_VEGA_OPT": "ON" if vega_opt else "OFF",
                  "FSR411_NEURAL_GRID": "ON" if neural_grid_enabled else "OFF",
                  "FSR411_CHECKER": "ON" if checker_enabled else "OFF"}
    if plugin_spec:
        cmake_defs.update(plugin_spec.get("cmake_defines", {}))
    print(f"== step 4/4: CMake build (target={target}, FSR411_LITE_1080=ON, {cmake_defs}) ==")
    gen_args = cmake_generator_args(args.generator, mingw=mingw_mode)
    multi_config = is_multi_config_generator(args.generator, mingw_mode)
    cfg = [cmake, "-S", str(PROVIDER_DIR.resolve()), "-B", str(build_dir), *gen_args]
    if toolchain is not None:
        cfg += [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    if not multi_config:
        cfg += ["-DCMAKE_BUILD_TYPE=Release"]
    cfg += [
        "-DFSR411_LITE_1080=ON",
        *[f"-D{k}={v}" for k, v in cmake_defs.items()],
        f"-DFSR411_GEN_DIR={gen}", f"-DFFX_SDK_ROOT={ffx_sdk}",
    ]
    run(cfg)
    build_cmd = [cmake, "--build", str(build_dir)]
    if multi_config:
        build_cmd += ["--config", "Release"]
    build_cmd += ["--parallel", "4"]
    run(build_cmd)
    cands = [p for p in (build_dir / "Release/amd_fidelityfx_upscaler_dx12.dll",
                         build_dir / "amd_fidelityfx_upscaler_dx12.dll") if p.is_file()]
    if not cands:
        cands = sorted(build_dir.rglob("*fidelityfx_upscaler_dx12.dll"))
    if not cands:
        print("built DLL not found under", build_dir)
        return 2
    dll = cands[0]
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()[:16]}...)")

    if args.smoke:
        smoke = next((p for p in (build_dir / "Release/ffx411_smoke.exe", build_dir / "ffx411_smoke.exe") if p.is_file()), None)
        if smoke is None:
            print("smoke executable not found under", build_dir)
            return 2
        prefix = runner_prefix(args)
        if os.name != "nt" and not prefix:
            print("note: running Windows smoke test on a non-Windows host requires --runner (e.g. --runner wine)")
            return 2
        r = run(prefix + [str(smoke), str(dll)], cwd=str(smoke.parent))
        if r.stdout:
            print(r.stdout.rstrip())
    return 0


def _find_built_binary(build_dir: Path, name: str) -> Path | None:
    for cand in (build_dir / "Release" / name, build_dir / name):
        if cand.is_file():
            return cand
    hits = sorted(build_dir.rglob(name))
    return hits[0] if hits else None


def _build_vk(ctx: dict) -> int:
    args = ctx["args"]
    cmake = ctx["cmake"]
    vk_build_dir = ctx["vk_build_dir"]
    vk_gen = ctx["vk_gen"]
    ffx_sdk = ctx["ffx_sdk"]
    target = ctx["target"]
    vega_opt = ctx["vega_opt"]
    vega_fast = ctx["vega_fast"]
    checker_enabled = ctx["checker_enabled"]
    neural_grid_enabled = ctx["neural_grid_enabled"]
    plugin_spec = ctx["plugin_spec"]
    toolchain = Path(args.toolchain).resolve() if args.toolchain else (MINGW_TOOLCHAIN if args.mingw else None)
    mingw_mode = bool(args.mingw or (toolchain is not None and "mingw" in toolchain.name.lower()))
    if toolchain is not None and not toolchain.is_file():
        print(f"toolchain file not found: {toolchain}")
        return 2
    vk_cmake_defs = dict(plugin_spec.get("cmake_defines", {})) if plugin_spec else {}
    vk_cmake_defs.update({
        "FSR411_LITE_1080": "ON",
        "FSR411_VEGA_FAST": "ON" if vega_fast else "OFF",
        "FSR411_NEURAL_GRID": "ON" if neural_grid_enabled else "OFF",
        "FSR411_VEGA_OPT": "ON" if vega_opt else "OFF",
        "FSR411_CHECKER": "ON" if checker_enabled else "OFF",
    })
    print(f"== step 4/4: CMake build (vk, target={target}, {vk_cmake_defs}) ==")
    gen_args = cmake_generator_args(args.generator, mingw=mingw_mode)
    multi_config = is_multi_config_generator(args.generator, mingw_mode)
    vk_source = (PUBLIC_ROOT / "provider/vk").resolve()
    cfg = [cmake, "-S", str(vk_source), "-B", str(vk_build_dir), *gen_args]
    if toolchain is not None:
        cfg += [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    if not multi_config:
        cfg += ["-DCMAKE_BUILD_TYPE=Release"]
    cfg += [
        *[f"-D{k}={v}" for k, v in vk_cmake_defs.items()],
        f"-DFSR411_GEN_DIR={vk_gen}", f"-DFFX_SDK_ROOT={ffx_sdk}",
    ]
    run(cfg)
    build_cmd = [cmake, "--build", str(vk_build_dir),
                 "--target", "fsr411_ffx_vk", "ffx_vk_smoke", "ffx_vk_oracle"]
    if multi_config:
        build_cmd += ["--config", "Release"]
    build_cmd += ["--parallel", "4"]
    run(build_cmd)
    dll = _find_built_binary(vk_build_dir, "amd_fidelityfx_upscaler_vk.dll")
    if dll is None:
        print("built Vulkan DLL not found under", vk_build_dir)
        return 2
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()})")
    alias_dll = _find_built_binary(vk_build_dir, "amd_fidelityfx_vk.dll")
    if alias_dll is not None:
        print(f"DLL: {alias_dll} ({alias_dll.stat().st_size} bytes, sha256 {hashlib.sha256(alias_dll.read_bytes()).hexdigest()})")

    def run_vk_tool(exe_name: str) -> int:
        exe = _find_built_binary(vk_build_dir, exe_name)
        if exe is None:
            print(f"{exe_name} not found under", vk_build_dir)
            return 2
        prefix = runner_prefix(args)
        if os.name != "nt" and not prefix:
            print(f"note: running {exe_name} on a non-Windows host requires --runner (e.g. --runner wine)")
            return 2
        r = run(prefix + [str(exe), str(dll)], cwd=str(exe.parent))
        if r.stdout:
            print(r.stdout.rstrip())
        return 0

    if args.vk_smoke:
        rc = run_vk_tool("ffx_vk_smoke.exe")
        if rc:
            return rc
    if args.vk_oracle:
        rc = run_vk_tool("ffx_vk_oracle.exe")
        if rc:
            return rc
    return 0


def main():
    ctx = _prepare()
    if "exit" in ctx:
        return ctx["exit"]
    args = ctx["args"]
    backends = ["dx12", "vk"] if args.backend == "both" else [args.backend]
    for backend in backends:
        gen = ctx["gen"] if backend == "dx12" else ctx["vk_gen"]
        rc = _compile_and_codegen(ctx, backend, gen)
        if rc:
            return rc
    if args.codegen_only:
        print("codegen-only: stopping before CMake.")
        return 0
    for backend in backends:
        rc = _build_dx12(ctx) if backend == "dx12" else _build_vk(ctx)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
