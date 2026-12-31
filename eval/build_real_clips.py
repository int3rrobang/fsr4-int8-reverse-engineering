#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build real-content `ffx_oracle --clip-dir` clips from the Cyberpunk 2077 PIX captures.

The Lite v2 OOD matrix (`ood_matrix_v1`) is entirely synthetic / Blender / sample-demo
content. The TU117-era PIX captures hold the only real AAA-game frame tensors in the
workspace: the FSR input bindings exported by PIX (color R11G11B10F, depth R32F
reversed-Z / inverted, velocity R16G16F) plus the capture's pre-pass frame constants
(jitter, preExposure) in the pre CBV. This script packs them into the exact
`ffx_oracle --clip-dir` format that `eval_ood_matrix.py` / `verify_dll.py` consume:

  <case>/fNN_color.bin   R11G11B10F packed uint32 LE (render res)
  <case>/fNN_depth.bin   float32 LE inverted depth in [0,1] (1=near, 0=far)
  <case>/fNN_mv.bin      float16x2 LE (u, v) in [0,1] UV units, v down
  <case>/frame_params.txt  "jx jy preExposure" per frame (capture CBV jitter @+24, preExposure @+84)
  <case>/provenance.json

The PIX captures are single paused frames; the frame is repeated `--frames` times so the
static real-content clip runs through the same 8-frame matrix path as the OOD cases
(frames 1..N-1 simply re-accumulate history on identical input).

Capture sources (defaults; override with --quality-src / --balanced-src / --low-src):
  real_411_quality_720p       D:/fsr/4.1.1_quality/pix_grabs/5093_pass0_pre  (1280x720 -> 1920x1080)
  real_402_balanced_1129x635  D:/fsr/4.0.2_balanced/pix_grabs                 (1129x635 -> 1920x1080)
  real_402_low_720p           D:/fsr_work/local/pix_reference                 (1280x720 -> 1920x1080)

Writes `<out-dir>/<case>/...` + `<out-dir>/matrix.json` (eval_ood_matrix matrix schema).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# (name, source dir, render (w,h), output (w,h), color dds, depth dds, mv dds, cbv file, desc)
CASES = [
    dict(
        name="real_411_quality_720p",
        src="D:/fsr/4.1.1_quality/pix_grabs/5093_pass0_pre",
        render=(1280, 720),
        output=(1920, 1080),
        color="t3_before_pre_5093.dds",
        depth="t2_before_pre_5093.dds",
        mv="t1_before_pre_5093.dds",
        cbv="cbv1_before_pre_5093.bin",
        desc="Cyberpunk 2077 4.1.1 Quality real frame (PIX global 5093 pre-pass, 1280x720 -> 1920x1080)",
    ),
    dict(
        name="real_402_balanced_1129x635",
        src="D:/fsr/4.0.2_balanced/pix_grabs",
        render=(1129, 635),
        output=(1920, 1080),
        color="t3_pre_4664.dds",
        depth="t2_pre_4664.dds",
        mv="t1_pre_4664.dds",
        cbv="cbv1_pre_4664.bin",
        desc="Cyberpunk 2077 4.0.2 Balanced real frame (PIX global 4664 pre-pass, 1129x635 -> 1920x1080)",
    ),
    dict(
        name="real_402_low_720p",
        src="D:/fsr_work/local/pix_reference",
        render=(1280, 720),
        output=(1920, 1080),
        color="input_color.dds",
        depth="depth.dds",
        mv="velocity.dds",
        cbv="b0.bin",
        desc="Cyberpunk 2077 4.0.2 low-settings real frame (PIX global 4882 PRE_PASS, 1280x720 -> 1920x1080)",
    ),
]

# DDS DXGI formats for the 4-byte-per-pixel tensors we accept
DXGI_R11G11B10_FLOAT = 26
DXGI_R16G16_FLOAT = 34
DXGI_R32_FLOAT = 41


def _u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def read_dds(path: Path, expect_format: str, expect_w: int, expect_h: int) -> Tuple[bytes, Dict]:
    """Return (raw data bytes, header info) for a 4-bytes-per-pixel DDS tensor."""
    raw = path.read_bytes()
    if raw[:4] != b"DDS ":
        raise ValueError(f"{path}: not a DDS file")
    h, w = _u32(raw, 12), _u32(raw, 16)
    fourcc = raw[84:88]
    if fourcc == b"DX10":
        dxgi = _u32(raw, 128)
        data_off = 148
    else:
        dxgi = None
        data_off = 128
    data = raw[data_off:]
    if (w, h) != (expect_w, expect_h):
        raise ValueError(f"{path}: dims {w}x{h} != expected {expect_w}x{expect_h}")
    if len(data) != w * h * 4:
        raise ValueError(f"{path}: data {len(data)} B != {w}x{h}x4")
    if expect_format == "r11g11b10":
        if dxgi != DXGI_R11G11B10_FLOAT:
            raise ValueError(f"{path}: DXGI format {dxgi} != R11G11B10_FLOAT ({DXGI_R11G11B10_FLOAT})")
    elif expect_format == "r16g16f":
        # legacy fourcc 'p' (D3DFMT_G16R16F) or DX10 R16G16_FLOAT
        if dxgi is None and fourcc[:1] != b"p":
            raise ValueError(f"{path}: fourcc {fourcc!r} != G16R16F")
        if dxgi is not None and dxgi != DXGI_R16G16_FLOAT:
            raise ValueError(f"{path}: DXGI format {dxgi} != R16G16_FLOAT")
    elif expect_format == "r32f":
        # legacy fourcc 'r' (D3DFMT_R32F) or DX10 R32_FLOAT
        if dxgi is None and fourcc[:1] != b"r":
            raise ValueError(f"{path}: fourcc {fourcc!r} != R32F")
        if dxgi is not None and dxgi != DXGI_R32_FLOAT:
            raise ValueError(f"{path}: DXGI format {dxgi} != R32_FLOAT")
    else:
        raise ValueError(f"unknown expect_format {expect_format}")
    info = {
        "path": str(path),
        "width": w,
        "height": h,
        "data_offset": data_off,
        "dxgi_format": dxgi,
        "fourcc": fourcc.decode("latin1"),
        "data_bytes": len(data),
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    return data, info


def read_cbv_frame_constants(path: Path, ow: int, oh: int) -> Dict:
    """Locate the FSR pre CBV slice inside a captured CBV/ring-buffer blob and return jitter/preExposure.

    Layout (matches public/provider/shaders/reimpl411/ffx_fsr4_upscale_resources.h cbuffer
    MLSR_Optimized_Constants): +0 inv_size (1/ow, 1/oh), +8 scale, +16 inv_scale, +24 jitter,
    +32 mv_scale, +40 tex_size, +48 max_renderSize, +64 width/height/reset/width_lr uints,
    +84 preExposure, +88 previous_preExposure.
    """
    raw = path.read_bytes()
    floats = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
    want = (np.float32(1.0 / ow), np.float32(1.0 / oh))
    hits = [
        i
        for i in range(len(floats) - 24)
        if abs(float(floats[i]) - float(want[0])) < 1e-7 and abs(float(floats[i + 1]) - float(want[1])) < 1e-7
    ]
    for i in hits:
        off = i * 4
        width, height = struct.unpack_from("<II", raw, off + 64)
        pre = float(struct.unpack_from("<f", raw, off + 84)[0])
        if (width, height) == (ow, oh) and 0.0 < pre < 1e6:
            jx, jy = struct.unpack_from("<ff", raw, off + 24)
            return {
                "cbv_offset": off,
                "jitter": [float(jx), float(jy)],
                "preExposure": pre,
                "width": width,
                "height": height,
            }
    raise ValueError(f"{path}: no CBV slice found for {ow}x{oh} (inv_size hits at {hits[:4]})")


def build_case(case: Dict, out_dir: Path, frames: int, src_override: Path | None) -> Dict:
    src = Path(src_override) if src_override else Path(case["src"])
    rw, rh = case["render"]
    ow, oh = case["output"]
    color, color_info = read_dds(src / case["color"], "r11g11b10", rw, rh)
    depth, depth_info = read_dds(src / case["depth"], "r32f", rw, rh)
    mv, mv_info = read_dds(src / case["mv"], "r16g16f", rw, rh)

    # sanity checks on the captured tensors
    d = np.frombuffer(depth, dtype="<f4")
    if not np.all(np.isfinite(d)) or d.min() < 0.0 or d.max() > 1.0:
        raise ValueError(f"{case['name']}: depth out of [0,1] (min {d.min()} max {d.max()})")
    v = np.frombuffer(mv, dtype="<f2")
    if not np.all(np.isfinite(v)) or np.abs(v.astype(np.float32)).max() > 4.0:
        raise ValueError(f"{case['name']}: velocity out of range")
    c = np.frombuffer(color, dtype="<u4")
    if c.max() == 0:
        raise ValueError(f"{case['name']}: color is all zero")

    consts = read_cbv_frame_constants(src / case["cbv"], ow, oh)

    clip_dir = out_dir / case["name"]
    clip_dir.mkdir(parents=True, exist_ok=True)
    for f in range(frames):
        (clip_dir / f"f{f:02d}_color.bin").write_bytes(color)
        (clip_dir / f"f{f:02d}_depth.bin").write_bytes(depth)
        (clip_dir / f"f{f:02d}_mv.bin").write_bytes(mv)
    fp_lines = [
        f"{consts['jitter'][0]:.6f} {consts['jitter'][1]:.6f} {consts['preExposure']:.6f}"
        for _ in range(frames)
    ]
    (clip_dir / "frame_params.txt").write_text("\n".join(fp_lines) + "\n", encoding="utf8")

    prov = {
        "schema": "fsr4_real_clip_v1",
        "name": case["name"],
        "desc": case["desc"],
        "render": [rw, rh],
        "output": [ow, oh],
        "frames": frames,
        "repeated_single_frame": True,
        "source_dir": str(src),
        "cbv": {"file": case["cbv"], **consts},
        "tensors": {"color": color_info, "depth": depth_info, "mv": mv_info},
        "depth_stats": {"min": float(d.min()), "max": float(d.max()), "mean": float(d.mean())},
        "mv_stats": {"abs_mean": float(np.abs(v.astype(np.float32)).mean())},
        "note": "single paused PIX capture frame repeated across frames; depth is the captured "
        "reversed-Z buffer (1=near), matching FFX_MLSR_DEPTH_INVERTED=1",
    }
    (clip_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf8")
    print(
        f"{case['name']}: {rw}x{rh}->{ow}x{oh} frames={frames} "
        f"jitter=({consts['jitter'][0]:.4f},{consts['jitter'][1]:.4f}) preExposure={consts['preExposure']:.4f} "
        f"depth[{d.min():.4f}..{d.max():.4f}] -> {clip_dir}"
    )
    return {
        "name": case["name"],
        "dir": case["name"],
        "render": f"{rw}x{rh}",
        "output": f"{ow}x{oh}",
        "flags": [],
        "gt_dir": None,
        "desc": case["desc"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "downloads/real_clips")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--quality-src", type=Path, default=None)
    ap.add_argument("--balanced-src", type=Path, default=None)
    ap.add_argument("--low-src", type=Path, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of case names")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = {
        "real_411_quality_720p": args.quality_src,
        "real_402_balanced_1129x635": args.balanced_src,
        "real_402_low_720p": args.low_src,
    }
    matrix_cases: List[Dict] = []
    for case in CASES:
        if args.only and case["name"] not in args.only:
            continue
        src = overrides.get(case["name"])
        if not (Path(src) if src else Path(case["src"])).is_dir():
            print(f"[skip] {case['name']}: source dir missing ({(src or case['src'])})")
            continue
        matrix_cases.append(build_case(case, out_dir, args.frames, src))

    matrix = {
        "schema": "fsr4_real_content_matrix_v1",
        "frames": args.frames,
        "cases": matrix_cases,
    }
    (out_dir / "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf8")
    print(f"wrote {out_dir / 'matrix.json'} ({len(matrix_cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
