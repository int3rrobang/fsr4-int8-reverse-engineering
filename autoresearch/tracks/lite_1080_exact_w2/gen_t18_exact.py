#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Expand the FSR 4.1.2 Lite int8 initializer (t18) into one exact mixed fixture.

Every int8 weight in [-128, 127] is exactly representable in IEEE-754 float32
and in IEEE-754 binary16 (11-bit significand is integer-exact up to 2048).
The shaders accumulate int8*int8 dot products in float32; every partial sum is
an integer with |v| <= 144 * 128 * 128 = 2,359,296 < 2^24, so float32 FMA
accumulation is bit-exact for every int8 input.

Output: t18_lite_std_exact.bin, three regions so a single chain can mix int8,
f32 and f16 passes against one bound t18 SRV:

  [0,      131072)  original t18_lite_std.bin bytes (zero-padded), int8 layout
  [131072, 262144)  f32 weights: weight at original byte offset X is float32
                    at T18_F32 + 4 * X
  [262144, 294912)  f32 biases:  bias int32 at original byte offset X is
                    float32 at T18_B32 + X (consecutive biases contiguous)
  [294912, ...)     f16 weights: weight at original byte offset X is binary16
                    at T18_F16 + 2 * X (exact for all int8 in [-128, 127])

Constants (mirrored in the HLSL kernels):
  T18_F32 = 131072
  T18_B32 = 262144
  T18_F16 = 294912

Usage:
  python gen_t18_exact.py --in t18_lite_std.bin --out-dir <fixtures_dir>
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

T18_F32 = 131072
T18_B32 = 262144
T18_F16 = 294912
T18_SLOT_SIZE = 131072

# Block table (byte ranges) for the FSR 4.1.2 Lite 1080p standard initializer.
WEIGHT_BLOCKS = {
    "pass1_dw": (1152, 3456),      # [9 taps][16 oc][16 ic]
    "pass1_pw1": (3584, 4096),     # [32 oc][16 ic]
    "pass1_pw2": (4224, 4736),     # [16 oc][32 ic]
    "pass1_ds": (4864, 6912),      # [4 taps][32 oc][16 ic]
    "pass2_s1": (7040, 9344),      # [9 taps][16 oc][16 ic]
    "pass2_pw1": (9472, 11520),    # [64 oc][32 ic]
    "pass2_pw2": (11776, 13824),   # [32 oc][64 ic]
    "pass3_s1": (13952, 16256),    # [9 taps][16 oc][16 ic]
    "pass3_pw1": (16384, 18432),   # [64 oc][32 ic]
    "pass3_pw2": (18688, 20736),   # [32 oc][64 ic]
    "pass3_ct": (20864, 22912),    # [4 sub][16 oc][32 ic]
}
BIAS_BLOCKS = {
    "pass1_dw_b": (3456, 3520),
    "pass1_pw1_b": (4096, 4224),
    "pass1_pw2_b": (4736, 4800),
    "pass1_ds_b": (6912, 7040),
    "pass2_s1_b": (9344, 9408),
    "pass2_pw1_b": (11520, 11776),
    "pass2_pw2_b": (13824, 13952),
    "pass3_s1_b": (16256, 16320),
    "pass3_pw1_b": (18432, 18688),
    "pass3_pw2_b": (20736, 20864),
    "pass3_ct_b": (22912, 22976),
}
MAX_USED = max(max(b) for b in list(WEIGHT_BLOCKS.values()) + list(BIAS_BLOCKS.values()))


def build_f32_weights(src: bytes) -> bytes:
    out = bytearray(MAX_USED * 4)
    for a, b in WEIGHT_BLOCKS.values():
        for i in range(a, b):
            v = struct.unpack_from("<b", src, i)[0]
            struct.pack_into("<f", out, i * 4, float(v))
    return bytes(out)


def build_f32_biases(src: bytes) -> bytes:
    out = bytearray(MAX_USED)
    for a, b in BIAS_BLOCKS.values():
        for off in range(a, b, 4):
            v = struct.unpack_from("<i", src, off)[0]
            struct.pack_into("<f", out, off, float(v))
    return bytes(out)


def build_f16_weights(src: bytes) -> bytes:
    out = bytearray(MAX_USED * 2)
    for a, b in WEIGHT_BLOCKS.values():
        for i in range(a, b):
            v = struct.unpack_from("<b", src, i)[0]
            struct.pack_into("<e", out, i * 2, float(v))
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="t18_lite_std.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    src = args.src.read_bytes()
    if len(src) < MAX_USED:
        raise SystemExit(f"input too small: {len(src)} < {MAX_USED}")
    out = bytearray(T18_F16 + MAX_USED * 2)
    # Original int8 region (keep full 131072-byte padded fixture verbatim if given).
    orig = src[:T18_SLOT_SIZE] if len(src) >= T18_SLOT_SIZE else src + bytes(T18_SLOT_SIZE - len(src))
    out[0:T18_SLOT_SIZE] = orig
    w32 = build_f32_weights(src)
    out[T18_F32:T18_F32 + len(w32)] = w32
    b32 = build_f32_biases(src)
    out[T18_B32:T18_B32 + len(b32)] = b32
    w16 = build_f16_weights(src)
    out[T18_F16:T18_F16 + len(w16)] = w16
    name = "t18_lite_std_exact.bin"
    (args.out_dir / name).write_bytes(bytes(out))
    print(json.dumps({"out_dir": str(args.out_dir), "file": name, "size": len(out),
                      "t18_f32": T18_F32, "t18_b32": T18_B32, "t18_f16": T18_F16}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
