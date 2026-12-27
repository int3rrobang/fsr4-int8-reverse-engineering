#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exact binary parser, packer, and carver for the 27,392-byte FSR 4.1.2 Lite t18 buffer.

Every weight and bias tensor in t21_lite_std / t21_lite_up is unpacked into named
NumPy arrays and packed back byte-identically:
    pack_t18(parse_t18(raw)) == raw
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np

T18_SIZE = 27392
T18_STD_SHA256 = "4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e"
T18_UP_SHA256 = "4c57292d9963e82dec86134060eef0c2b66214cd1a31a9e9bc73739b5fe2d1d7"
T18_STD_KNOWN_OFF = 0xC04A00
T18_UP_KNOWN_OFF = 0xC24A00


@dataclass(frozen=True)
class Int8LayerSpec:
    name: str
    w_off: int
    w_shape: tuple[int, ...]
    b_off: int
    b_count: int


# Canonical layout of all 15 int8 weight + int32 bias layers in the 27,392-byte t18.
INT8_LAYERS: tuple[Int8LayerSpec, ...] = (
    # Pass 1 (540x960 -> 270x480)
    Int8LayerSpec("p1_dw",     1152, (9, 16, 16),  3456, 16),
    Int8LayerSpec("p1_pw1",    3584, (32, 16),     4096, 32),
    Int8LayerSpec("p1_pw2",    4224, (16, 32),     4736, 16),
    Int8LayerSpec("p1_ds",     4864, (4, 32, 16),  6912, 32),
    # Pass 2 (270x480)
    Int8LayerSpec("p2_s1",     7040, (9, 16, 16),  9344, 16),
    Int8LayerSpec("p2_pw1",    9472, (64, 32),    11520, 64),
    Int8LayerSpec("p2_pw2",   11776, (32, 64),    13824, 32),
    # Pass 3 (270x480 -> 540x960)
    Int8LayerSpec("p3_s1",    13952, (9, 16, 16), 16256, 16),
    Int8LayerSpec("p3_pw1",   16384, (64, 32),    18432, 64),
    Int8LayerSpec("p3_pw2",   18688, (32, 64),    20736, 32),
    Int8LayerSpec("p3_ct2d",  20864, (4, 16, 32), 22912, 16),
    # Post (540x960 -> 1080x1920 steering + recurrent)
    Int8LayerSpec("post_dw",  23040, (9, 16, 16), 25344, 16),
    Int8LayerSpec("post_pw1", 25472, (32, 16),    25984, 32),
    Int8LayerSpec("post_pw2", 26112, (16, 32),    26624, 16),
    # post_ct2d: 4 subpixels x 8 out (0..3=filt [corr,sfx,sfy,bf], 4..7=rec[0..3]) x 16 in
    Int8LayerSpec("post_ct2d", 26752, (4, 8, 16), 27264, 8),
)


def parse_t18(raw: bytes) -> Dict[str, np.ndarray]:
    """Unpack the 27,392-byte t18 initializer into named NumPy tensors.

    Keys returned:
      - `pre_stem_w`: float16 array of shape (4, 16, 8) where q = y*2 + x in [0..3],
                      channel 7 is unused padding.
      - `pre_stem_b`: float32 array of shape (16,).
      - For each spec in INT8_LAYERS:
          `<name>_w`: int8 array of shape spec.w_shape
          `<name>_b`: int32 array of shape (spec.b_count,)
    """
    if len(raw) < T18_SIZE:
        raise ValueError(f"t18 buffer too small: {len(raw)} < {T18_SIZE}")
    buf = raw[:T18_SIZE]
    out: Dict[str, np.ndarray] = {}

    # PRE stem FP16 weights at [0..1024): byte offset = 32*f + 512*y + 16*x
    pre_w = np.zeros((4, 16, 8), dtype=np.float16)
    for q in range(4):
        x, y = q & 1, q >> 1
        for f in range(16):
            off = 32 * f + 512 * y + 16 * x
            pre_w[q, f, :] = np.frombuffer(buf, dtype="<f2", count=8, offset=off)
    out["pre_stem_w"] = pre_w
    out["pre_stem_b"] = np.frombuffer(buf, dtype="<f4", count=16, offset=1024).copy()

    for spec in INT8_LAYERS:
        n_w = int(np.prod(spec.w_shape))
        out[f"{spec.name}_w"] = np.frombuffer(
            buf, dtype=np.int8, count=n_w, offset=spec.w_off
        ).reshape(spec.w_shape).copy()
        out[f"{spec.name}_b"] = np.frombuffer(
            buf, dtype="<i4", count=spec.b_count, offset=spec.b_off
        ).copy()

    return out


def pack_t18(tensors: Dict[str, np.ndarray]) -> bytes:
    """Pack named weight/bias tensors into the canonical 27,392-byte t18 layout."""
    out = bytearray(T18_SIZE)

    pre_w = np.asarray(tensors["pre_stem_w"], dtype="<f2")
    if pre_w.shape != (4, 16, 8):
        raise ValueError(f"pre_stem_w expected shape (4, 16, 8), got {pre_w.shape}")
    for q in range(4):
        x, y = q & 1, q >> 1
        for f in range(16):
            off = 32 * f + 512 * y + 16 * x
            out[off:off + 16] = pre_w[q, f, :].tobytes()

    pre_b = np.asarray(tensors["pre_stem_b"], dtype="<f4")
    if pre_b.shape != (16,):
        raise ValueError(f"pre_stem_b expected shape (16,), got {pre_b.shape}")
    out[1024:1088] = pre_b.tobytes()

    for spec in INT8_LAYERS:
        w = np.asarray(tensors[f"{spec.name}_w"])
        if w.shape != spec.w_shape:
            raise ValueError(f"{spec.name}_w expected {spec.w_shape}, got {w.shape}")
        w_i8 = np.clip(np.rint(w), -128, 127).astype(np.int8) if np.issubdtype(w.dtype, np.floating) else np.clip(w, -128, 127).astype(np.int8)
        w_bytes = w_i8.tobytes()
        out[spec.w_off:spec.w_off + len(w_bytes)] = w_bytes

        b = np.asarray(tensors[f"{spec.name}_b"])
        if b.shape != (spec.b_count,):
            raise ValueError(f"{spec.name}_b expected ({spec.b_count},), got {b.shape}")
        b_i32 = np.rint(b).astype("<i4") if np.issubdtype(b.dtype, np.floating) else b.astype("<i4")
        b_bytes = b_i32.tobytes()
        out[spec.b_off:spec.b_off + len(b_bytes)] = b_bytes

    return bytes(out)


def carve_t18_from_dll(dll_path: Path, is_up: bool = False) -> bytes:
    """Carve the canonical 27,392-byte Lite initializer from an official 4.1.2 Lite DLL."""
    data = Path(dll_path).read_bytes()
    expected_sha = T18_UP_SHA256 if is_up else T18_STD_SHA256
    known_off = T18_UP_KNOWN_OFF if is_up else T18_STD_KNOWN_OFF
    if len(data) >= known_off + T18_SIZE:
        cand = data[known_off:known_off + T18_SIZE]
        if hashlib.sha256(cand).hexdigest() == expected_sha:
            return cand
    # Fallback scan at 16-byte alignment (same contract as build_412_lite_dll.py)
    for off in range(0, len(data) - T18_SIZE + 1, 16):
        if data[off + 1088:off + 1152] != b"\x00" * 64:
            continue
        cand = data[off:off + T18_SIZE]
        if hashlib.sha256(cand).hexdigest() == expected_sha:
            return cand
    raise RuntimeError(f"Could not locate Lite {'UP' if is_up else 'STD'} t18 ({expected_sha[:16]}) in {dll_path}")


def load_t18_bytes(path: Path, is_up: bool = False) -> bytes:
    """Load 27,392-byte t18 either from a raw .bin file or by carving from an official DLL."""
    p = Path(path)
    if p.suffix.lower() == ".dll":
        return carve_t18_from_dll(p, is_up=is_up)
    raw = p.read_bytes()
    if len(raw) < T18_SIZE:
        raise ValueError(f"{p}: expected at least {T18_SIZE} bytes, got {len(raw)}")
    return raw[:T18_SIZE]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Verify t18 parse/pack round-trip or carve t18.bin from a 4.1.2 Lite DLL.")
    ap.add_argument("src", type=Path, help="Raw t18.bin or official 4.1.2 Lite DLL")
    ap.add_argument("--up", action="store_true", help="Carve UltraPerformance t21_lite_up instead of Standard")
    ap.add_argument("--out", type=Path, help="Optional output path to save carved/repacked 27,392 B t18.bin")
    args = ap.parse_args()
    raw = load_t18_bytes(args.src, is_up=args.up)
    tensors = parse_t18(raw)
    repacked = pack_t18(tensors)
    assert repacked == raw, "Round-trip pack_t18(parse_t18(raw)) mismatch!"
    sha = hashlib.sha256(raw).hexdigest()
    print(f"OK: {len(raw)} B, sha256={sha}, round-trip byte-identical across {len(tensors)} tensors")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(repacked)
        print(f"Wrote {args.out}")
