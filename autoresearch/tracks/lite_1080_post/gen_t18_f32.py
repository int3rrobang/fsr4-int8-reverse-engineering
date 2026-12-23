#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Expand the FSR 4.1.2 Lite t18 int8 initializer into the FP32 weight layout
used by lite_postpass_f32.hlsl.

The original 27,392-byte initializer is copied verbatim (biases stay int32 at
their original offsets), and every int8 weight tensor is expanded to float32 at
a new fixed offset:

  32768 (0x8000)  DW  3x3 weights: 9 taps x 16 out x 16 in floats (9216 B)
                  offset = 32768 + tap*1024 + out*64 + in*4, tap = ky*3+kx
  41984 (0xA400)  PW1 weights:     32 out x 16 in floats (2048 B)
                  offset = 41984 + out*64 + in*4
  44032 (0xAC00)  PW2 weights:     16 out x 32 in floats (2048 B)
                  offset = 44032 + out*128 + in*4
  46080 (0xB400)  CT2D weights:    4 pk x 8 rows x 16 in floats (2048 B)
                  offset = 46080 + pk*512 + row*64 + in*4
                  row 0..3 = filter ch 0..3, row 4..7 = recurrent ch 0..3

Every int8 x int8 product is <= 128*128 = 16384 and every dot-product sum in
the postpass is < 2^24, so FP32 accumulation is exact and bit-identical to the
integer dot4AddPacked result.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

DW_SRC = 23040
PW1_SRC = 25472
PW2_SRC = 26112
CT_SRC = 26752

W_DW_F32 = 32768
W_PW1_F32 = 41984
W_PW2_F32 = 44032
W_CT_F32 = 46080
OUT_SIZE = 49152


def _s8(blob: bytes, off: int, n: int) -> list[int]:
    return list(struct.unpack_from(f"{n}b", blob, off))


def expand(src: bytes) -> bytes:
    if len(src) < 27392:
        raise ValueError(f"t18 source too small: {len(src)} < 27392")
    out = bytearray(OUT_SIZE)
    out[0:27392] = src[:27392]

    def put_f32(off: int, vals: list[int]) -> None:
        struct.pack_into(f"<{len(vals)}f", out, off, *[float(v) for v in vals])

    for tap in range(9):
        for oc in range(16):
            w = _s8(src, DW_SRC + tap * 256 + oc * 16, 16)
            put_f32(W_DW_F32 + tap * 1024 + oc * 64, w)

    for oc in range(32):
        w = _s8(src, PW1_SRC + oc * 16, 16)
        put_f32(W_PW1_F32 + oc * 64, w)

    for oc in range(16):
        w = _s8(src, PW2_SRC + oc * 32, 32)
        put_f32(W_PW2_F32 + oc * 128, w)

    for pk in range(4):
        for row in range(8):
            w = _s8(src, CT_SRC + pk * 128 + row * 16, 16)
            put_f32(W_CT_F32 + pk * 512 + row * 64, w)

    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    blob = expand(args.src.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"wrote {args.out} ({len(blob)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
