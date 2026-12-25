#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build t18_pre_f32.bin for pre_rev_411_fast.hlsl.

Copies a 131,072-byte t18 buffer and writes the PRE stem weights (decoded from
the original FP16 t18[0..1023] layout) as pre-expanded FP32 at byte offset
81920..83968, layout [tap][channel][feature] (8 floats per (tap, channel) =
32 B, feature 7 unused/zero).

Original t18 weight layout (half index h):
    h = j | (t0 << 3) | (ch << 4) | (t1 << 8),  t = t0 + 2*t1
so byte = 2*h = j*2 + t0*16 + ch*32 + t1*512.

Offset 81920 is in the free gap of the 131,072-byte unified t18 layout
([81920, 98304) is unused), so this never touches the original weights/biases
or the other tables in t18_vega_fast.bin.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

WEIGHT_OFF = 81920
WEIGHT_BYTES = 4 * 16 * 8 * 4  # 2048


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()

    b = bytearray(args.src.read_bytes())
    if len(b) != 131072:
        raise SystemExit(f"expected 131072 B t18, got {len(b)}")
    if any(b[WEIGHT_OFF:WEIGHT_OFF + WEIGHT_BYTES]):
        raise SystemExit(f"t18[{WEIGHT_OFF}:{WEIGHT_OFF + WEIGHT_BYTES}) is not free")

    for t in range(4):
        for ch in range(16):
            off = WEIGHT_OFF + (t * 16 + ch) * 32
            for j in range(8):
                h = j | ((t & 1) << 3) | (ch << 4) | (((t >> 1) & 1) << 8)
                hf = struct.unpack_from("<e", b, 2 * h)[0]
                struct.pack_into("<f", b, off + j * 4, float(hf))

    args.dst.write_bytes(b)
    print(f"wrote {args.dst} ({len(b)} B, FP32 stem weights at {WEIGHT_OFF})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
