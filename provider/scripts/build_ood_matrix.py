#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build & run an expanded multi-mode + cross-engine locked OOD test matrix on Vega 8.

Covers the edge cases not tested by the 1080p-Quality Linear baseline (`ood_clips_s2rhdr_v1`):
  1. `720p_q`          : 853x480 -> 1280x720 (1.5x Quality, lower output res)
  2. `1080p_perf`      : 960x540 -> 1920x1080 (2.0x Performance, heavy HDR + shake)
  3. `1080p_naa`       : 1920x1080 -> 1920x1080 (1.0x Native AA)
  4. `1055p_odd`       : 1280x703 -> 1920x1055 (1.5x odd / non-mod-16 windowed dims)
  5. `1440p_q`         : 1706x960 -> 2560x1440 (1.5x higher res / 2160 class)
  6. `sdr_srgb`        : 1280x720 -> 1920x1080, `--colorspace 2` (ACES-tonemapped SDR sRGB)
  7. `hdr_pq`          : 1280x720 -> 1920x1080, `--colorspace 3` (ST.2084 HDR10 PQ)
  8. `rcas_on`         : 1280x720 -> 1920x1080, `--sharpen 0.8` (Linear HDR + RCAS ON)
  9. `dyn_exp`         : 1280x720 -> 1920x1080, dynamic `preExposure` ramp 0.35 -> 2.80
 10. `arm_bistro_perf` : 960x540 -> 1920x1080 (2.0x Performance, TRUE CROSS-ENGINE OOD:
                         Arm NSS Amazon Lumberyard Bistro Exterior, real hardware rasterizer
                         jitter + 8K-SSAA 1080p GT via HTTP Range from Hugging Face)
 11. `ultra_perf_1080` : 640x360 -> 1920x1080 (3.0x Ultra Performance, 1080 class, with GT)
 12. `ultra_perf_1440` : 853x480 -> 2560x1440 (3.0x Ultra Performance, 2160 class)
 13. `ultra_perf_4k`   : 1280x720 -> 3840x2160 (3.0x Ultra Performance, 4K output)
 
All S2R-HDR derived clips reuse `D:/fsr_work/ood_clips_s2rhdr_v1` (zero extra S2R-HDR downloads).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = THIS_DIR.parents[1] / "training"
for p in (THIS_DIR, TRAINING_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_ood_clips import encode_r11g11b10, _sample_jittered_nearest  # noqa: E402
from lite_numpy_ref import halton, unpack_r11g11b10f  # noqa: E402

NFRAMES = 8
ARM_NSS_URL = (
    "https://huggingface.co/datasets/Arm/neural-graphics-dataset/"
    "resolve/main/nss/test/test_full_resolution_sample.safetensors"
)


def _aces_tonemap(x: np.ndarray) -> np.ndarray:
    """Narkowicz ACES filmic tonemap mapping linear HDR >= 0 -> [0, 1] SDR linear."""
    x = np.maximum(x, 0.0)
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0).astype(np.float32)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def _linear_to_pq(x: np.ndarray, ref_white_nits: float = 200.0) -> np.ndarray:
    """Encode scene-referred linear HDR -> ST.2084 PQ [0, 1] (1.0 linear = ref_white_nits)."""
    y = np.clip(np.maximum(x, 0.0) * (ref_white_nits / 10000.0), 0.0, 1.0)
    m1 = 0.1593017578125
    m2 = 78.84375
    c1 = 0.8359375
    c2 = 18.8515625
    c3 = 18.6875
    ym = np.power(y, m1)
    return np.clip(np.power((c1 + c2 * ym) / (1.0 + c3 * ym), m2), 0.0, 1.0).astype(np.float32)


def _resize_bilinear(img: np.ndarray, dst_hw: Tuple[int, int]) -> np.ndarray:
    h_in, w_in = img.shape[0], img.shape[1]
    h_out, w_out = dst_hw
    if (h_in, w_in) == (h_out, w_out):
        return img.astype(np.float32, copy=False)
    xs = (np.arange(w_out, dtype=np.float32) + 0.5) * (w_in / float(w_out)) - 0.5
    ys = (np.arange(h_out, dtype=np.float32) + 0.5) * (h_in / float(h_out)) - 0.5
    xs = np.clip(xs, 0.0, w_in - 1.0)
    ys = np.clip(ys, 0.0, h_in - 1.0)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w_in - 1)
    y1 = np.clip(y0 + 1, 0, h_in - 1)
    fx = (xs - x0)[None, :]
    fy = (ys - y0)[:, None]
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    return (
        img[y0[:, None], x0[None, :]] * (1.0 - fx) * (1.0 - fy)
        + img[y0[:, None], x1[None, :]] * fx * (1.0 - fy)
        + img[y1[:, None], x0[None, :]] * (1.0 - fx) * fy
        + img[y1[:, None], x1[None, :]] * fx * fy
    ).astype(np.float32)


def _load_src_clip(src_dir: Path) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Load 8 frames of 1080p GT + 720p depth + 720p MV from an existing OOD clip."""
    gts, deps, mvs = [], [], []
    for f in range(NFRAMES):
        gt = np.fromfile(src_dir / f"f{f:02d}_gt.bin", dtype=np.float16).reshape(1080, 1920, 3).astype(np.float32)
        dep = np.fromfile(src_dir / f"f{f:02d}_depth.bin", dtype=np.float32).reshape(720, 1280)
        mv = np.fromfile(src_dir / f"f{f:02d}_mv.bin", dtype=np.float16).reshape(720, 1280, 2).astype(np.float32)
        gts.append(gt)
        deps.append(dep)
        mvs.append(mv)
    return gts, deps, mvs


def _write_derived_clip(
    dst_dir: Path,
    gts: List[np.ndarray],
    deps_720: List[np.ndarray],
    mvs_720: List[np.ndarray],
    render_wh: Tuple[int, int],
    output_wh: Tuple[int, int],
    color_transform=None,
    pre_exposures: List[float] | None = None,
    write_gt: bool = False,
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    rw, rh = render_wh
    ow, oh = output_wh
    frame_lines: List[str] = []

    for f in range(NFRAMES):
        gt_src = gts[f]
        if (oh, ow) == (1055, 1920):
            # Exact top crop for 1920x1055 windowed mode (matches Cauldron sample geometry)
            gt_out = gt_src[:1055, :1920]
        elif (oh, ow) != (1080, 1920):
            gt_out = _resize_bilinear(gt_src, (oh, ow))
        else:
            gt_out = gt_src

        pe = pre_exposures[f] if pre_exposures is not None else 1.0
        jx = -(halton(f + 1, 2) - 0.5)
        jy = -(halton(f + 1, 3) - 0.5)
        if pre_exposures is not None:
            frame_lines.append(f"{jx:.8f} {jy:.8f} {pe:.6f}")

        # Sample LR color at exact jittered coordinates
        if (rh, rw) == (oh, ow):
            lr_rgb = gt_out.copy()
        else:
            lr_rgb = _sample_jittered_nearest(gt_out, (rh, rw), (jx, jy))

        if color_transform is not None:
            lr_rgb = color_transform(lr_rgb)
            gt_save = color_transform(gt_out) if write_gt else None
        else:
            if pe != 1.0:
                lr_rgb = np.clip(lr_rgb * pe, 0.0, 60000.0)
            gt_save = gt_out if write_gt else None

        # Depth & MV resampled to (rh, rw)
        dep_src = deps_720[f]
        mv_src = mvs_720[f]
        if (oh, ow) == (1055, 1920):
            # Crop depth/mv proportionally (703/720 ~= 1055/1080)
            dep_lr = dep_src[:703, :1280].astype(np.float32)
            mv_lr = mv_src[:703, :1280].copy()
            mv_lr[..., 1] *= (720.0 / 703.0)
            mv_lr = mv_lr.astype(np.float16)
        else:
            dep_lr = _sample_jittered_nearest(dep_src, (rh, rw), (0.0, 0.0)).astype(np.float32)
            mv_lr = _sample_jittered_nearest(mv_src, (rh, rw), (0.0, 0.0)).astype(np.float16)

        (dst_dir / f"f{f:02d}_color.bin").write_bytes(encode_r11g11b10(lr_rgb).tobytes())
        (dst_dir / f"f{f:02d}_depth.bin").write_bytes(dep_lr.tobytes())
        (dst_dir / f"f{f:02d}_mv.bin").write_bytes(mv_lr.tobytes())
        if write_gt and gt_save is not None:
            (dst_dir / f"f{f:02d}_gt.bin").write_bytes(gt_save.astype(np.float16).tobytes())

    if frame_lines:
        (dst_dir / "frame_params.txt").write_text(
            "# jx jy preExposure\n" + "\n".join(frame_lines) + "\n", encoding="utf-8"
        )


def _fetch_arm_bistro_clip(dst_dir: Path, start_frame: int = 10) -> dict:
    """Stream 8 consecutive frames of Arm NSS Bistro Exterior (540p -> 1080p 2.0x) via HTTP Range."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    def fetch_range(start: int, end: int) -> bytes:
        req = urllib.request.Request(
            ARM_NSS_URL,
            headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "fsr4-ood-matrix/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    b0 = fetch_range(0, 16384)
    hlen = struct.unpack_from("<Q", b0, 0)[0]
    if hlen + 8 > len(b0):
        b0 = fetch_range(0, hlen + 8)
    hdr = json.loads(b0[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen

    def fetch_frames(key: str, dtype: str, sf: int, nf: int) -> np.ndarray:
        shape = hdr[key]["shape"]
        s, _ = hdr[key]["data_offsets"]
        eb = np.dtype(dtype).itemsize
        fe = int(np.prod(shape[1:]))
        raw = fetch_range(base + s + sf * fe * eb, base + s + (sf + nf) * fe * eb)
        return np.frombuffer(raw, dtype=dtype).reshape((nf, *shape[1:]))

    col = fetch_frames("colour_linear", "<f2", start_frame, NFRAMES).astype(np.float32)       # (T, 3, 540, 960)
    gt = fetch_frames("ground_truth_linear", "<f2", start_frame, NFRAMES).astype(np.float32)  # (T, 3, 1080, 1920)
    dep = fetch_frames("depth", "<f4", start_frame, NFRAMES)                                   # (T, 1, 540, 960)
    mv = fetch_frames("motion_lr", "<f2", start_frame, NFRAMES).astype(np.float32)             # (T, 2, 540, 960)
    jit = fetch_frames("jitter", "<f4", start_frame, NFRAMES).reshape(NFRAMES, 2)
    exp = fetch_frames("exposure", "<f4", start_frame, NFRAMES).reshape(NFRAMES)

    # Verified empirically on Arm NSS Bistro:
    #   - motion_lr is (dy, dx) in 540p pixels, negated -> mv_u = -mv[:,1]/960, mv_v = -mv[:,0]/540
    #   - jitter is (jy, jx), negated -> fsr_jx = -jit[:,1], fsr_jy = -jit[:,0]
    #   - depth is forward-Z -> inv_depth = clip(1.0 - depth, 0.0, 1.0)
    frame_lines: List[str] = []
    for f in range(NFRAMES):
        c_hwc = np.clip(np.nan_to_num(col[f].transpose(1, 2, 0), nan=0.0, posinf=60000.0, neginf=0.0), 0.0, 60000.0)
        g_hwc = np.clip(np.nan_to_num(gt[f].transpose(1, 2, 0), nan=0.0, posinf=60000.0, neginf=0.0), 0.0, 60000.0)
        d_hw = np.clip(1.0 - dep[f, 0], 0.0, 1.0).astype(np.float32)
        if f == 0:
            mv_uv = np.zeros((540, 960, 2), dtype=np.float16)
        else:
            mv_uv = np.stack([-mv[f, 1] / 960.0, -mv[f, 0] / 540.0], axis=-1).astype(np.float16)

        jx = float(-jit[f, 1])
        jy = float(-jit[f, 0])
        pe = float(exp[f]) if float(exp[f]) > 0.0 else 1.0
        # Bake preExposure=1.0 into color & GT OR pass pe directly via frame_params.txt:
        # Arm NSS `colour_linear` & `ground_truth_linear` are already pre-exposed with `exposure` (~0.8755),
        # so passing preExposure=1.0 keeps output in exact same linear scale as ground_truth_linear!
        frame_lines.append(f"{jx:.8f} {jy:.8f} 1.000000")

        (dst_dir / f"f{f:02d}_color.bin").write_bytes(encode_r11g11b10(c_hwc).tobytes())
        (dst_dir / f"f{f:02d}_depth.bin").write_bytes(d_hw.tobytes())
        (dst_dir / f"f{f:02d}_mv.bin").write_bytes(mv_uv.tobytes())
        (dst_dir / f"f{f:02d}_gt.bin").write_bytes(g_hwc.astype(np.float16).tobytes())

    (dst_dir / "frame_params.txt").write_text(
        "# jx jy preExposure (Arm NSS native jitter, order=yx negated)\n" + "\n".join(frame_lines) + "\n",
        encoding="utf-8",
    )
    return {
        "source": "Arm/neural-graphics-dataset (Bistro Exterior, 8K-SSAA 1080p GT, real rasterizer 540p)",
        "start_frame": start_frame,
        "frames": NFRAMES,
        "col_p50": round(float(np.median(col[0])), 4),
        "col_p99": round(float(np.percentile(col[0], 99)), 3),
        "col_max": round(float(col[0].max()), 2),
        "arm_exposure_meta": round(float(exp[0]), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build expanded multi-mode + cross-engine locked OOD test matrix.")
    ap.add_argument("--s2r-ood-dir", type=Path, default=Path("D:/fsr_work/ood_clips_s2rhdr_v1"))
    ap.add_argument("--out", type=Path, default=Path("D:/fsr_work/ood_matrix_v1"))
    ap.add_argument("--only", default=None,
                    help="Comma-separated subset of case names to build and merge into the existing matrix.json")
    args = ap.parse_args()

    all_names = [
        "720p_q", "1080p_perf", "1080p_naa", "1055p_odd", "1440p_q",
        "sdr_srgb", "hdr_pq", "rcas_on", "dyn_exp", "arm_bistro_perf",
        "ultra_perf_1080", "ultra_perf_1440", "ultra_perf_4k",
    ]
    if args.only:
        only = [s.strip() for s in args.only.split(",") if s.strip()]
        bad = [n for n in only if n not in all_names]
        if bad:
            ap.error(f"unknown --only case(s): {', '.join(bad)} (known: {', '.join(all_names)})")
        want = lambda n: n in only  # noqa: E731
    else:
        want = lambda n: True  # noqa: E731

    args.out.mkdir(parents=True, exist_ok=True)
    gts0, deps0, mvs0 = _load_src_clip(args.s2r_ood_dir / "clip0")  # scene_90_FM
    gts3, deps3, mvs3 = _load_src_clip(args.s2r_ood_dir / "clip3")  # scene_317_LM_Shake (max=404.7 HDR)

    cases: List[Dict[str, Any]] = []

    if want("720p_q"):
        print("1/13 Building 720p_q (853x480 -> 1280x720, 1.5x)...", flush=True)
        _write_derived_clip(args.out / "720p_q", gts0, deps0, mvs0, (853, 480), (1280, 720), write_gt=True)
        cases.append({"name": "720p_q", "dir": "720p_q", "render": "853x480", "output": "1280x720", "flags": [], "gt_dir": "720p_q", "desc": "Lower res 720p Quality (1.5x) on scene_90_FM"})

    if want("1080p_perf"):
        print("2/13 Building 1080p_perf (960x540 -> 1920x1080, 2.0x)...", flush=True)
        _write_derived_clip(args.out / "1080p_perf", gts3, deps3, mvs3, (960, 540), (1920, 1080), write_gt=False)
        cases.append({"name": "1080p_perf", "dir": "1080p_perf", "render": "960x540", "output": "1920x1080", "flags": [], "gt_dir": str(args.s2r_ood_dir / "clip3"), "desc": "2.0x Performance on heavy-HDR fast-shake scene_317_LM_Shake"})

    if want("1080p_naa"):
        print("3/13 Building 1080p_naa (1920x1080 -> 1920x1080, 1.0x)...", flush=True)
        _write_derived_clip(args.out / "1080p_naa", gts0, deps0, mvs0, (1920, 1080), (1920, 1080), write_gt=False)
        cases.append({"name": "1080p_naa", "dir": "1080p_naa", "render": "1920x1080", "output": "1920x1080", "flags": [], "gt_dir": str(args.s2r_ood_dir / "clip0"), "desc": "1.0x Native AA on scene_90_FM"})

    if want("1055p_odd"):
        print("4/13 Building 1055p_odd (1280x703 -> 1920x1055, odd dims)...", flush=True)
        _write_derived_clip(args.out / "1055p_odd", gts0, deps0, mvs0, (1280, 703), (1920, 1055), write_gt=False)
        cases.append({"name": "1055p_odd", "dir": "1055p_odd", "render": "1280x703", "output": "1920x1055", "flags": [], "gt_dir": None, "desc": "Odd non-mod-16 windowed geometry (1280x703 -> 1920x1055)"})

    if want("1440p_q"):
        print("5/13 Building 1440p_q (1706x960 -> 2560x1440, higher res)...", flush=True)
        _write_derived_clip(args.out / "1440p_q", gts0, deps0, mvs0, (1706, 960), (2560, 1440), write_gt=False)
        cases.append({"name": "1440p_q", "dir": "1440p_q", "render": "1706x960", "output": "2560x1440", "flags": [], "gt_dir": None, "desc": "Higher res 1440p Quality (2160 shader class)"})

    if want("sdr_srgb"):
        print("6/13 Building sdr_srgb (colorspace=2, ACES sRGB)...", flush=True)
        _write_derived_clip(
            args.out / "sdr_srgb", gts0, deps0, mvs0, (1280, 720), (1920, 1080),
            color_transform=lambda x: _linear_to_srgb(_aces_tonemap(x)), write_gt=True,
        )
        cases.append({"name": "sdr_srgb", "dir": "sdr_srgb", "render": "1280x720", "output": "1920x1080", "flags": ["--colorspace", "2"], "gt_dir": "sdr_srgb", "desc": "SDR sRGB (FFX_MLSR_COLORSPACE=2, ACES-tonemapped)"})

    if want("hdr_pq"):
        print("7/13 Building hdr_pq (colorspace=3, ST.2084 HDR10 PQ)...", flush=True)
        _write_derived_clip(
            args.out / "hdr_pq", gts3, deps3, mvs3, (1280, 720), (1920, 1080),
            color_transform=lambda x: _linear_to_pq(x, 200.0), write_gt=True,
        )
        cases.append({"name": "hdr_pq", "dir": "hdr_pq", "render": "1280x720", "output": "1920x1080", "flags": ["--colorspace", "3"], "gt_dir": "hdr_pq", "desc": "HDR10 PQ (FFX_MLSR_COLORSPACE=3, ST.2084 200-nit ref white)"})

    if want("rcas_on"):
        print("8/13 Registering rcas_on (sharpen=0.8, reusing clip0 inputs)...", flush=True)
        cases.append({"name": "rcas_on", "dir": str(args.s2r_ood_dir / "clip0"), "render": "1280x720", "output": "1920x1080", "flags": ["--sharpen", "0.8"], "gt_dir": str(args.s2r_ood_dir / "clip0"), "desc": "Linear HDR + RCAS sharpening 0.8 on scene_90_FM"})

    if want("dyn_exp"):
        print("9/13 Building dyn_exp (dynamic preExposure ramp 0.35 -> 2.80)...", flush=True)
        pe_ramp = np.geomspace(0.35, 2.80, NFRAMES).tolist()
        _write_derived_clip(args.out / "dyn_exp", gts0, deps0, mvs0, (1280, 720), (1920, 1080), pre_exposures=pe_ramp, write_gt=False)
        cases.append({"name": "dyn_exp", "dir": "dyn_exp", "render": "1280x720", "output": "1920x1080", "flags": [], "gt_dir": None, "desc": "Dynamic preExposure ramp 0.35->2.80 stressing expRatio history rescale"})

    if want("arm_bistro_perf"):
        print("10/13 Streaming arm_bistro_perf (Arm NSS Bistro Exterior 540p -> 1080p 2.0x, 8K-SSAA GT)...", flush=True)
        bistro_meta = _fetch_arm_bistro_clip(args.out / "arm_bistro_perf", start_frame=10)
        cases.append({"name": "arm_bistro_perf", "dir": "arm_bistro_perf", "render": "960x540", "output": "1920x1080", "flags": [], "gt_dir": "arm_bistro_perf", "desc": bistro_meta["source"], "meta": bistro_meta})

    if want("ultra_perf_1080"):
        print("11/13 Building ultra_perf_1080 (640x360 -> 1920x1080, 3.0x Ultra Performance)...", flush=True)
        _write_derived_clip(args.out / "ultra_perf_1080", gts0, deps0, mvs0, (640, 360), (1920, 1080), write_gt=False)
        cases.append({"name": "ultra_perf_1080", "dir": "ultra_perf_1080", "render": "640x360", "output": "1920x1080", "flags": [], "gt_dir": str(args.s2r_ood_dir / "clip0"), "desc": "3.0x Ultra Performance (1080 class) on scene_90_FM"})

    if want("ultra_perf_1440"):
        print("12/13 Building ultra_perf_1440 (853x480 -> 2560x1440, 3.0x Ultra Performance, 2160 class)...", flush=True)
        _write_derived_clip(args.out / "ultra_perf_1440", gts0, deps0, mvs0, (853, 480), (2560, 1440), write_gt=False)
        cases.append({"name": "ultra_perf_1440", "dir": "ultra_perf_1440", "render": "853x480", "output": "2560x1440", "flags": [], "gt_dir": None, "desc": "3.0x Ultra Performance (2160 class) on scene_90_FM"})

    if want("ultra_perf_4k"):
        print("13/13 Building ultra_perf_4k (1280x720 -> 3840x2160, 3.0x Ultra Performance, 4K)...", flush=True)
        _write_derived_clip(args.out / "ultra_perf_4k", gts0, deps0, mvs0, (1280, 720), (3840, 2160), write_gt=False)
        cases.append({"name": "ultra_perf_4k", "dir": "ultra_perf_4k", "render": "1280x720", "output": "3840x2160", "flags": [], "gt_dir": None, "desc": "3.0x Ultra Performance (4K output, 2160 class) on scene_90_FM"})

    manifest_path = args.out / "matrix.json"
    if args.only and manifest_path.is_file():
        prev_cases = json.loads(manifest_path.read_text(encoding="utf-8")).get("cases", [])
        by_name = {c["name"]: c for c in prev_cases}
        for c in cases:
            by_name[c["name"]] = c
        ordered = [c["name"] for c in prev_cases]
        for c in cases:
            if c["name"] not in ordered:
                ordered.append(c["name"])
        cases = [by_name[n] for n in ordered]

    manifest = {
        "schema": "fsr4_ood_matrix_v1",
        "frames": NFRAMES,
        "cases": cases,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Built {len(cases)} multi-mode + cross-engine OOD matrix cases -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
