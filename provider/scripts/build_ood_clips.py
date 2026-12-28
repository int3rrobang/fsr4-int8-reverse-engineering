#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a locked out-of-distribution (OOD) `ffx_oracle` clip set from untouched S2R-HDR UE5 scenes.

Selects scenes deterministically from the 466 S2R-HDR (`iimmortall/S2R-HDR`, CC-BY 4.0)
sequences strictly disjoint from the 30 train + 4 val split used by `prepare_s2r_hdr.py`.
Downloads only the first 8 frames per scene (`img/`, `flow/`, `depth/`), verifies backward
optical-flow warp alignment, and packs each scene into `ffx_oracle.exe` + `verify_dll.py`
binary format with exact Halton-jittered 1280x720 inputs and clean native 1920x1080 RGB16F GT:

  clipN/fNN_color.bin  R11G11B10F packed uint32 LE (1280x720, Halton-jittered 1-spp)
  clipN/fNN_depth.bin  float32 LE inverted depth in [0, 1] (1=near, 0=far)
  clipN/fNN_mv.bin     float16x2 LE (prev_uv - curr_uv) in [0, 1] UV units (v down)
  clipN/fNN_gt.bin     RGB16F (float16x3 LE, 1920x1080) clean native UE5 linear HDR GT

Raw EXRs are deleted immediately after packing each scene to keep peak temporary disk low.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = THIS_DIR.parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from lite_numpy_ref import halton  # noqa: E402
from prepare_s2r_hdr import (  # noqa: E402
    CATEGORIES,
    HF_API_TREE,
    HF_REPO_ID,
    convert_s2r_depth_to_inv,
    convert_s2r_flow_to_px,
    read_exr_rgb,
    select_stratified_scenes,
    verify_scene_warp,
)

RW, RH = 1280, 720
OW, OH = 1920, 1080
NFRAMES = 8


def encode_r11g11b10(rgb: np.ndarray) -> np.ndarray:
    """Pack float32 `(..., 3)` linear RGB into uint32 LE R11G11B10F."""
    out = np.zeros(rgb.shape[:-1], dtype=np.uint32)
    specs = ((0, 11), (11, 11), (22, 10))
    for ch, (shift, nbits) in enumerate(specs):
        mant_bits = nbits - 5
        v = np.nan_to_num(rgb[..., ch], nan=0.0, posinf=60000.0, neginf=0.0)
        v = np.clip(v, 0.0, 60000.0).astype(np.float32)
        u = v.view(np.uint32).astype(np.uint64)
        rb = np.uint64(1 << (22 - mant_bits))
        u_r = u + rb
        exp_r = ((u_r >> 23) & 0xFF).astype(np.int64)
        mant_r = ((u_r >> (23 - mant_bits)) & ((1 << mant_bits) - 1)).astype(np.int64)
        ef = np.clip(exp_r - 112, 0, 30)
        tiny = (exp_r - 112) <= 0
        if np.any(tiny):
            m = np.rint(v[tiny].astype(np.float64) * (2.0 ** 14) * (1 << mant_bits)).astype(np.int64)
            carry = m >= (1 << mant_bits)
            m = np.clip(m, 0, (1 << mant_bits) - 1)
            ef[tiny] = 0
            mant_r[tiny] = m
            if np.any(carry):
                tiny_idx = np.nonzero(tiny)
                ci_ = tuple(idx[carry] for idx in tiny_idx)
                ef[ci_] = 1
                mant_r[ci_] = 0
        ef = np.where(exp_r == 0, 0, ef)
        mant_r = np.where(exp_r == 0, 0, mant_r)
        packed = (ef << mant_bits) | mant_r
        out |= packed.astype(np.uint32) << np.uint32(shift)
    return out


def _sample_jittered_nearest(img: np.ndarray, lr_hw: Tuple[int, int], jitter_xy: Tuple[float, float]) -> np.ndarray:
    """Sample `(H, W, ...)` at exact `ffx_oracle` LR pixel centers with Halton jitter (nearest 1-spp)."""
    h_out, w_out = img.shape[0], img.shape[1]
    h_lr, w_lr = lr_hw
    sx = float(w_out) / float(w_lr)
    sy = float(h_out) / float(h_lr)
    ix = np.arange(w_lr, dtype=np.float32)
    iy = np.arange(h_lr, dtype=np.float32)
    ox = (ix - float(jitter_xy[0]) + 0.5) * sx - 0.5
    oy = (iy - float(jitter_xy[1]) + 0.5) * sy - 0.5
    px = np.clip(np.rint(ox).astype(np.int32), 0, w_out - 1)
    py = np.clip(np.rint(oy).astype(np.int32), 0, h_out - 1)
    return img[py[:, None], px[None, :]]


def select_locked_ood_scenes(
    all_scenes: List[str],
    exclude_train: int = 30,
    exclude_val: int = 4,
) -> List[Tuple[str, str]]:
    """Deterministically pick 6 untouched scenes strictly disjoint from train+val.

    Returns `(scene_name, mode)` tuples where `mode` is `"dynamic"` or `"static"`.
    """
    tr, va = select_stratified_scenes(all_scenes, exclude_train, exclude_val)
    used = set(tr) | set(va)
    by_cat: Dict[str, List[str]] = {c: [] for c in CATEGORIES}
    for s in sorted(all_scenes, key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0):
        if s in used:
            continue
        cat = "_".join(s.split("_")[2:])
        if cat in by_cat:
            by_cat[cat].append(s)

    # Fixed deterministic quantile slots (chosen before seeing any model output):
    #   clip0: FM (20% quantile)        - outdoor/full camera motion
    #   clip1: FM_Shake (40% quantile)  - full camera motion + shake
    #   clip2: LM (30% quantile)        - local object motion
    #   clip3: LM_Shake (60% quantile)  - local motion + handheld shake
    #   clip4: FM (80% quantile)        - second environment/lighting full motion
    #   clip5: LM (75% quantile, static)- static-camera Halton-jittered real UE5 shimmer test
    spec = [
        ("FM", 0.20, "dynamic"),
        ("FM_Shake", 0.40, "dynamic"),
        ("LM", 0.30, "dynamic"),
        ("LM_Shake", 0.60, "dynamic"),
        ("FM", 0.80, "dynamic"),
        ("LM", 0.75, "static"),
    ]
    picked: List[Tuple[str, str]] = []
    seen = set(used)
    for cat, q, mode in spec:
        pool = [s for s in by_cat[cat] if s not in seen]
        if not pool:
            raise RuntimeError(f"No untouched S2R-HDR scenes available for category {cat}")
        idx = int(round(q * (len(pool) - 1)))
        sc = pool[idx]
        seen.add(sc)
        picked.append((sc, mode))
    return picked


def _list_scene_exr_paths(scene: str, subdir: str, limit: int) -> List[str]:
    url = f"{HF_API_TREE}/{scene}/{subdir}"
    items = json.loads(urllib.request.urlopen(url, timeout=30).read())
    exrs = sorted(x["path"] for x in items if x.get("type") == "file" and x["path"].endswith(".exr"))
    if len(exrs) < limit:
        raise RuntimeError(f"{scene}/{subdir} has only {len(exrs)} EXRs (need {limit})")
    return exrs[:limit]


def _download_file(repo_path: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{repo_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "fsr4-ood-builder/1.0"})
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dst)


def pack_ood_clip(
    clip_idx: int,
    scene: str,
    mode: str,
    out_dir: Path,
    tmp_dir: Path,
    write_gt: bool = True,
) -> dict:
    clip_dir = out_dir / f"clip{clip_idx}"
    clip_dir.mkdir(parents=True, exist_ok=True)
    n_fetch = 1 if mode == "static" else NFRAMES

    img_paths = _list_scene_exr_paths(scene, "img", n_fetch)
    flow_paths = _list_scene_exr_paths(scene, "flow", n_fetch)
    depth_paths = _list_scene_exr_paths(scene, "depth", n_fetch)

    raw_scene = tmp_dir / scene
    try:
        rgbs: List[np.ndarray] = []
        mvs: List[np.ndarray] = []
        deps: List[np.ndarray] = []
        for i in range(n_fetch):
            lp_img = raw_scene / "img" / Path(img_paths[i]).name
            lp_flw = raw_scene / "flow" / Path(flow_paths[i]).name
            lp_dep = raw_scene / "depth" / Path(depth_paths[i]).name
            _download_file(img_paths[i], lp_img)
            _download_file(flow_paths[i], lp_flw)
            _download_file(depth_paths[i], lp_dep)

            c = np.clip(np.nan_to_num(read_exr_rgb(lp_img), nan=0.0, posinf=60000.0, neginf=0.0), 0.0, 60000.0)
            fl = convert_s2r_flow_to_px(read_exr_rgb(lp_flw))
            dp = convert_s2r_depth_to_inv(read_exr_rgb(lp_dep))
            if c.shape[:2] != (OH, OW):
                raise RuntimeError(f"Expected {(OH, OW)} EXR in {scene}, got {c.shape[:2]}")
            rgbs.append(c)
            mvs.append(fl)
            deps.append(dp)

        if mode == "static":
            rgbs = [rgbs[0]] * NFRAMES
            deps = [deps[0]] * NFRAMES
            mvs = [np.zeros((OH, OW, 2), dtype=np.float32)] * NFRAMES
            warp_info = {"no_warp_mulaw_mae": 0.0, "warp_mulaw_mae": 0.0}
        else:
            nw, ww = verify_scene_warp(
                np.stack(rgbs[:2], axis=0).astype(np.float16),
                np.stack(mvs[:2], axis=0).astype(np.float16),
            )
            warp_info = {"no_warp_mulaw_mae": round(nw, 5), "warp_mulaw_mae": round(ww, 5)}
            if nw > 0.005 and ww >= nw * 0.85:
                raise RuntimeError(f"Warp check failed on {scene}: no_warp={nw:.5f} vs warp={ww:.5f}")

        # Expose realistically around 0.18 scene median luminance (matching preExposure=1.0 in ffx_oracle)
        lum0 = 0.2126 * rgbs[0][..., 0] + 0.7152 * rgbs[0][..., 1] + 0.0722 * rgbs[0][..., 2]
        med_lum = float(np.median(lum0))
        exposure = float(np.clip(0.18 / max(med_lum, 0.015), 0.35, 5.0))

        sha = hashlib.sha256()
        for f in range(NFRAMES):
            gt_rgb = np.clip(rgbs[f] * exposure, 0.0, 60000.0).astype(np.float32)
            # Match ffx_oracle.cpp:1249-1250 exact Halton jitter (jitterIndex = f + 1)
            jx = -(halton(f + 1, 2) - 0.5)
            jy = -(halton(f + 1, 3) - 0.5)

            lr_rgb = _sample_jittered_nearest(gt_rgb, (RH, RW), (jx, jy))
            lr_dep = _sample_jittered_nearest(deps[f], (RH, RW), (jx, jy)).astype(np.float32)
            if f == 0 or mode == "static":
                lr_mv = np.zeros((RH, RW, 2), dtype=np.float16)
            else:
                mv_uv = np.stack([mvs[f][..., 0] / float(OW), mvs[f][..., 1] / float(OH)], axis=-1)
                lr_mv = _sample_jittered_nearest(mv_uv, (RH, RW), (0.0, 0.0)).astype(np.float16)

            col_u32 = encode_r11g11b10(lr_rgb)
            col_bytes = col_u32.tobytes()
            dep_bytes = lr_dep.tobytes()
            mv_bytes = lr_mv.tobytes()
            (clip_dir / f"f{f:02d}_color.bin").write_bytes(col_bytes)
            (clip_dir / f"f{f:02d}_depth.bin").write_bytes(dep_bytes)
            (clip_dir / f"f{f:02d}_mv.bin").write_bytes(mv_bytes)
            sha.update(col_bytes)
            sha.update(dep_bytes)
            sha.update(mv_bytes)

            if write_gt:
                gt_f16 = gt_rgb.astype(np.float16)
                (clip_dir / f"f{f:02d}_gt.bin").write_bytes(gt_f16.tobytes())

        exp_lum0 = lum0 * exposure
        mv_mag = np.hypot(mvs[1][..., 0], mvs[1][..., 1]) if mode != "static" else np.zeros((1,), dtype=np.float32)
        return {
            "index": clip_idx,
            "name": f"ood{clip_idx}_{scene}_{mode}",
            "dir": f"clip{clip_idx}",
            "scene": scene,
            "category": "_".join(scene.split("_")[2:]),
            "mode": mode,
            "frames": NFRAMES,
            "render_size": [RW, RH],
            "output_size": [OW, OH],
            "exposure_baked": round(exposure, 5),
            "gt_included": write_gt,
            "lum_p50": round(float(np.median(exp_lum0)), 4),
            "lum_p99": round(float(np.percentile(exp_lum0, 99)), 4),
            "lum_max": round(float(exp_lum0.max()), 3),
            "exact_zero_pct": round(float((exp_lum0 == 0.0).mean() * 100.0), 3),
            "mv_px_1080_mean": round(float(mv_mag.mean()), 2),
            "mv_px_1080_p95": round(float(np.percentile(mv_mag, 95)), 2),
            "input_sha256": sha.hexdigest()[:16],
            **warp_info,
        }
    finally:
        if raw_scene.is_dir():
            shutil.rmtree(raw_scene, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build locked OOD ffx_oracle clips from untouched S2R-HDR UE5 scenes.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for clip0..clip5 + clips.json")
    ap.add_argument("--no-gt", action="store_true", help="Skip writing 1920x1080 RGB16F fNN_gt.bin (~100 MB/clip)")
    args = ap.parse_args()

    top = json.loads(urllib.request.urlopen(HF_API_TREE, timeout=30).read())
    all_scenes = [x["path"] for x in top if x.get("type") == "directory" and x["path"].startswith("scene_")]
    tr, va = select_stratified_scenes(all_scenes, 30, 4)
    picked = select_locked_ood_scenes(all_scenes, 30, 4)
    assert set(s for s, _ in picked).isdisjoint(set(tr) | set(va)), "OOD overlap with train/val!"

    print(f"Building {len(picked)} locked OOD clips -> {args.out} (strictly disjoint from 30 train + 4 val):", flush=True)
    for i, (sc, mode) in enumerate(picked):
        print(f"  clip{i}: {sc} ({mode})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out / "_tmp_exr"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    clips_meta = []
    try:
        for i, (sc, mode) in enumerate(picked):
            meta = pack_ood_clip(i, sc, mode, args.out, tmp_dir, write_gt=(not args.no_gt))
            clips_meta.append(meta)
            print(
                f"  [ok] clip{i} {sc:18s} ({mode:7s}) | exp={meta['exposure_baked']:.2f} "
                f"p50={meta['lum_p50']:.3f} p99={meta['lum_p99']:.2f} max={meta['lum_max']:.1f} "
                f"zero={meta['exact_zero_pct']:.2f}% mv_mean={meta['mv_px_1080_mean']:.1f}px "
                f"warp={meta['no_warp_mulaw_mae']}->{meta['warp_mulaw_mae']}",
                flush=True,
            )
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "schema": "fsr4_locked_ood_clips_v1",
        "source": f"https://huggingface.co/datasets/{HF_REPO_ID}",
        "license": "CC-BY-4.0",
        "disjoint_from": {
            "train_scenes_count": len(tr),
            "val_scenes_count": len(va),
            "train_scenes": tr,
            "val_scenes": va,
        },
        "render": {
            "engine": "Unreal Engine 5 (S2R-HDR linear HDR EXR)",
            "render_size": [RW, RH],
            "output_size": [OW, OH],
            "jitter": "exact Halton(f+1, 2/3) matching ffx_oracle.cpp (1-spp nearest point sample)",
            "color_format": "R11G11B10F packed uint32 LE",
            "depth_format": "float32 LE inverted depth in [0,1] (1=near, 0=far)",
            "mv_format": "float16x2 LE (prev_uv - curr_uv) in [0,1] UV units, v down",
            "gt_format": "RGB16F (float16x3 LE, 1920x1080)" if not args.no_gt else "omitted",
        },
        "clips": clips_meta,
    }
    (args.out / "clips.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Locked OOD manifest written -> {args.out / 'clips.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
