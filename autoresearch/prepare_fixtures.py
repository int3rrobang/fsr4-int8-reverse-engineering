#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare local, disposable fixtures for the FSR 4 autoresearch chain."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parent.parent
sys.path.insert(0, str(PUBLIC_ROOT / "provider" / "scripts"))
from build_412_lite_dll import (  # noqa: E402
    LITE_UP_SHA,
    LITE_UP_SIZE,
    carve_lite_t18,
    expand_t18_vega_opt,
    tensor_slice_bytes,
)

T18_SIZE = 131072
T18_STD_SIZE = 27392
T18_STD_SHA = "4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e"
T18_STD_OFFSET = 0xC04A00
T18_UP_OFFSET = 0xC24A00
SCRATCH_SIZE = 25027392
VALID_PLANE_SIZE = 8342464


def _put_fixture(out_dir: Path, name: str, data: bytes, records: dict[str, dict[str, object]]) -> None:
    path = out_dir / name
    path.write_bytes(data)
    records[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _padded_source(path: Path, size: int, label: str) -> bytes:
    data = path.read_bytes()
    if len(data) > size:
        raise ValueError(f"{label} is larger than the target buffer ({len(data)} > {size} bytes)")
    return data + bytes(size - len(data))


def _sb(value: int) -> int:
    """Clamp an integer feature to int8 and return its unsigned byte."""
    return max(-128, min(127, value)) & 0xFF


def _structured_plane() -> bytes:
    """Deterministic 960x540x16 int8 feature plane with a 1-pixel zero border.

    Combines smooth gradients, step edges, checkerboard high-frequency blocks
    and clamped extremes so synthetic runs exercise a meaningful, non-noise
    input on machines without a captured frame.
    """
    width, height, channels = 960, 540, 16
    stride = (width + 2) * channels
    buf = bytearray(VALID_PLANE_SIZE)
    for y in range(height):
        gy = (y * 255) // (height - 1) - 128
        row_off = (y + 1) * stride + channels
        row = bytearray(width * channels)
        for x in range(width):
            gx = (x * 255) // (width - 1) - 128
            step = 100 if ((x // 64) & 1) else -100
            checker = 100 if (((x // 8) + (y // 8)) & 1) else -100
            extreme = 127 if (((x // 32) + (y // 32)) & 1) else -128
            off = x * channels
            row[off + 0] = _sb(gx)
            row[off + 1] = _sb(gy)
            row[off + 2] = _sb((gx + gy) // 2)
            row[off + 3] = _sb(gx - gy)
            for k in range(4):
                row[off + 4 + k] = _sb(step + k * 12 - 18)
                row[off + 8 + k] = _sb(checker + k * 8 - 12)
                row[off + 12 + k] = _sb(extreme)
        buf[row_off:row_off + width * channels] = row
    return bytes(buf)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, help="User-supplied official FSR 4.1.2 Lite DLL")
    parser.add_argument("--cbv0-bin", type=Path, help="Optional exact 272-byte tensor-size CBV")
    parser.add_argument("--pre-u11", type=Path, help="Optional captured post-PRE u11 data")
    parser.add_argument("--expand-fp32", action="store_true",
                        help="Also write FP32-expanded Vega-opt t18 buffers")
    parser.add_argument("--out-dir", type=Path, required=True, help="Disposable output directory, outside the repository")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    repo_root = PUBLIC_ROOT.parent.resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise ValueError("--out-dir must be outside the repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, object]] = {}

    carved_std = None
    carved_up = None
    if args.dll:
        carved_std = carve_lite_t18(args.dll, T18_STD_SIZE, T18_STD_SHA, "t21_lite_std", T18_STD_OFFSET)
        _put_fixture(out_dir, "t18_lite_std.bin", carved_std + bytes(T18_SIZE - len(carved_std)), records)
        try:
            carved_up = carve_lite_t18(args.dll, LITE_UP_SIZE, LITE_UP_SHA, "t21_lite_up", T18_UP_OFFSET)
        except SystemExit:
            carved_up = None
        if carved_up is not None:
            _put_fixture(out_dir, "t18_lite_up.bin", carved_up + bytes(T18_SIZE - len(carved_up)), records)

    if args.expand_fp32:
        std_src = carved_std
        if std_src is None and (out_dir / "t18_lite_std.bin").is_file():
            std_src = (out_dir / "t18_lite_std.bin").read_bytes()
        if std_src is None:
            raise ValueError("--expand-fp32 requires --dll or an existing t18_lite_std.bin")
        _put_fixture(out_dir, "t18_lite_std_vega_opt.bin", expand_t18_vega_opt(std_src), records)
        up_src = carved_up
        if up_src is None and (out_dir / "t18_lite_up.bin").is_file():
            up_src = (out_dir / "t18_lite_up.bin").read_bytes()
        if up_src is not None:
            _put_fixture(out_dir, "t18_lite_up_vega_opt.bin", expand_t18_vega_opt(up_src), records)

    cbv = args.cbv0_bin.read_bytes() if args.cbv0_bin else tensor_slice_bytes(k=1)
    if len(cbv) != 272:
        raise ValueError(f"CBV0 must be exactly 272 bytes, got {len(cbv)}")
    _put_fixture(out_dir, "cbv0_1080.bin", cbv, records)

    if args.pre_u11:
        _put_fixture(out_dir, "u11_real_pre.bin", _padded_source(args.pre_u11, SCRATCH_SIZE, "--pre-u11"), records)

    _put_fixture(out_dir, "u11_synth_zero.bin", bytes(SCRATCH_SIZE), records)
    rng = random.Random(42)
    plane = rng.randbytes(VALID_PLANE_SIZE)
    seeded = plane + bytes(SCRATCH_SIZE - VALID_PLANE_SIZE)
    _put_fixture(out_dir, "u11_synth_seed42.bin", seeded, records)
    structured = _structured_plane() + bytes(SCRATCH_SIZE - VALID_PLANE_SIZE)
    _put_fixture(out_dir, "u11_synth_structured.bin", structured, records)

    manifest = {
        "schema": "autoresearch_fixtures_v1",
        "scratch_size": SCRATCH_SIZE,
        "valid_synthetic_plane_size": VALID_PLANE_SIZE,
        "fixtures": records,
    }
    (out_dir / "fixtures_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"out_dir": str(out_dir), "fixtures": len(records), "manifest": str(out_dir / "fixtures_manifest.json")}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        raise SystemExit(2)
