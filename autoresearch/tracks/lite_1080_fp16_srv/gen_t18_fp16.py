#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a pre-expanded initializer SRV (t18_lite_std_fp16.bin) for the
Lite 1080p FP16-SRV track.

The original 131,072-byte t18_lite_std.bin is preserved verbatim at offset 0
(so every int32 bias at its original offset still resolves). Two expanded
weight regions are appended:

  * FP16 region at byte offset 131,072: every int8 weight is stored as an
    IEEE-754 binary16 value scaled by 1/32 (exact: an int8 / 32 is a multiple
    of 1/32 in [-4, 4), which binary16 represents exactly). Used by the
    float16_t shaders.
  * FP32 region at byte offset 171,520: every int8 weight is stored as an
    exact IEEE-754 binary32 value. Used by the float shaders (int8 * int8
    products and their sums stay exact in binary32 for every stage of this
    chain, so the float path is bit-exact against the int8 dot4 reference).

Each weight matrix W[O][I] (row-major, O output channels x I input channels in
the original t18 layout) is emitted transposed as Wt[I][O]: for each input
channel k the O output weights are contiguous. That lets a shader pair
adjacent output channels into one `float16_t2` packed FMA (FP16 path) or load
4 output channels with one `Load4` (FP32 path) while broadcasting a single
activation scalar.

Never commit the generated .bin: pass --out-dir pointing outside the repo
(e.g. D:/fsr_work/fixtures/lite_1080).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

T18_SIZE = 131072
FP16_BASE = 131072
FP16_SCALE = 32.0
FP32_BASE = 171520

# (name, int8 byte offset, taps, O, I)
TENSORS = [
    ("p1_dw",   1152, 9, 16, 16),
    ("p1_pw1",  3584, 1, 32, 16),
    ("p1_pw2",  4224, 1, 16, 32),
    ("p1_ds",   4864, 4, 32, 16),
    ("p2_dw",   7040, 9, 16, 16),
    ("p2_pw1",  9472, 1, 64, 32),
    ("p2_pw2", 11776, 1, 32, 64),
    ("p3_dw",  13952, 9, 16, 16),
    ("p3_pw1", 16384, 1, 64, 32),
    ("p3_pw2", 18688, 1, 32, 64),
    ("p3_ct",  20864, 4, 16, 32),
]

# Known SHA-256 of the carved 27,392-byte t21_lite_std initializer.
T18_STD_CARVED_SHA = "4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e"
T18_STD_CARVED_SIZE = 27392


def _check_t18(t18: bytes) -> None:
    if len(t18) < T18_SIZE:
        raise ValueError(f"t18 input too small: {len(t18)} < {T18_SIZE}")
    sha = hashlib.sha256(t18[:T18_STD_CARVED_SIZE]).hexdigest()
    if sha != T18_STD_CARVED_SHA:
        raise ValueError(f"unexpected t18_lite_std carved sha256 {sha} != {T18_STD_CARVED_SHA}")


def _emit(t18: bytes, out: bytearray, fmt: str, scale: float) -> dict[str, dict[str, int]]:
    layout: dict[str, dict[str, int]] = {}
    for name, off, taps, o, i in TENSORS:
        if off + taps * o * i > T18_STD_CARVED_SIZE:
            raise ValueError(f"{name} extends past carved initializer")
        base = len(out)
        for t in range(taps):
            src = off + t * o * i
            for k in range(i):
                for oc in range(o):
                    v = struct.unpack_from("<b", t18, src + oc * i + k)[0]
                    out += struct.pack(fmt, v / scale if scale != 1.0 else v)
        layout[name] = {"offset": base, "taps": taps, "O": o, "I": i,
                        "row_bytes": o * struct.calcsize(fmt), "bytes": len(out) - base}
    return layout


def build(t18: bytes) -> tuple[bytes, dict[str, object]]:
    _check_t18(t18)
    out = bytearray(t18[:T18_SIZE])
    if len(out) != FP16_BASE:
        raise ValueError("FP16 base mismatch")
    fp16_layout = _emit(t18, out, "<e", FP16_SCALE)
    if len(out) != FP32_BASE:
        raise ValueError(f"FP32 base mismatch: {len(out)} != {FP32_BASE}")
    fp32_layout = _emit(t18, out, "<f", 1.0)
    manifest = {
        "schema": "lite_1080_t18_fp16_v1",
        "fp16_base": FP16_BASE,
        "fp16_scale": FP16_SCALE,
        "fp16_layout": fp16_layout,
        "fp32_base": FP32_BASE,
        "fp32_layout": fp32_layout,
        "output_size": len(out),
    }
    return bytes(out), manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="t18_lite_std.bin")
    ap.add_argument("--out-dir", type=Path, required=True, help="fixture dir outside the repo")
    ap.add_argument("--name", default="t18_lite_std_fp16.bin")
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    src_bytes = args.src.read_bytes()
    data, manifest = build(src_bytes)
    out_path = out_dir / args.name
    out_path.write_bytes(data)
    manifest.update({
        "source": args.src.name,
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "output": args.name,
        "output_sha256": hashlib.sha256(data).hexdigest(),
    })
    (out_dir / "t18_fp16_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"out": str(out_path), "size": len(data), "sha256": manifest["output_sha256"],
                      "fp16_base": FP16_BASE, "fp32_base": FP32_BASE}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
