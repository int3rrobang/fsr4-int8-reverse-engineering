#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download & pack Arm Neural Super Sampling (NSS) Bistro clips for FSR4.1.2 Lite.

Arm/neural-graphics-dataset (`Arm/neural-graphics-dataset` on Hugging Face,
Arm AI Model Community License v1.0) provides UE5-captured NSS sequences of the
Amazon Lumberyard Bistro scene as per-sequence safetensors files:
  nss/train/bistro/0002/<seq>/0002.safetensors  (37 sequences, ~87 MB each)
  nss/val/bistro/0002/<seq>/0002.safetensors    (3 sequences)
Each file holds 99 frames of pre-cropped 2x data (LR 128x128 crop of a 960x540
render, GT 256x256 crop of 1920x1080):
  colour_linear        f16 (T,3,128,128)  jittered linear HDR LR (aliased 1spp)
  ground_truth_linear  f16 (T,3,256,256)  unjittered linear HDR GT
  depth                f32 (T,1,128,128)  forward-Z normalized depth
  depth_params         f32 (T,4)          [a, b, 1/tan(FovX/2), 1/tan(FovY/2)]
  motion_lr            f16 (T,2,128,128)  forward motion in LR pixels, (y,x)
  motion               f16 (T,2,256,256)  forward motion in GT pixels, (y,x)
  jitter               f32 (T,2,1,1)      raw LR-pixel jitter, (y,x)
  exposure, zNear, zFar, infinite_zFar, viewProj, render_size, outDims, scale

The 2.8 GB `nss/test/test_full_resolution_sample.safetensors` is skipped.

Verified Arm NSS -> FSR4 Lite conversions (empirically tested on 0002/0080,
plus every packed clip is checked fail-closed):
  - depth: Arm stores forward-order normalized depth (the capture writer
    inverts ReverseZ depth; `depth_params` is built with `inverted=False`).
    View-space depth is `z = depth_params[1] / (depth - depth_params[0])`,
    i.e. `z = zNear / (1 - depth)` for `infinite_zFar=True` (verified:
    depth_params=[1,-10,0.594,0.334] == zNear=10, tan(FovX/2), tan(FovY/2);
    viewProj+depth reprojection matches `motion_lr` to ~1e-4 px with
    corr=1.0000). Loader depth is inverted linear depth in [0,1] (larger =
    closer), matching render_dataset.py:
      `inv_depth = clip(1 - (z - zNear) / (zFar - zNear), 0, 1)`
    (`zFar` is the stored 5000 sentinel when `infinite_zFar=True`; z >= zFar
    clips to 0).
  - motion_lr: channel order is (v=y, u=x) and values are forward (curr - prev)
    displacement in LR pixels (Arm preprocess computes
    `reprojection_uv = uv - motion / input_size`; `motion_lr == 0.5 *
    avgpool2x2(motion)` with corr 0.9996). Verified by GT warp (previous frame
    sampled at `x - motion`): MAE 0.00752 vs no-warp 0.01074 vs opposite sign
    0.01620. Loader `lr_mv` is backward (prev - curr) UV displacement relative
    to the LR clip dims: `lr_mv = (-motion_lr[y], -motion_lr[x]) / (lr_h, lr_w)`
    (channel 0 = u, channel 1 = v). Frame 0 MV is zeroed (unused by model).
  - jitter: channel order is (y, x), raw jitter in LR pixels in [-0.5, 0.5]
    (writer: `NormalizedPerRatioJitter * render_size`). Arm unjitters via
    `sample(color, uv - jitter/size)`, so LR pixel i samples the unjittered
    image at `i + j_arm`; loader semantics (`_downsample_jittered`) is
    `i - j_loader`, so `jitter_loader = (-jitter_y, -jitter_x)` in (x, y)
    order. Verified with the loader's downsample formula: synthesized LR vs
    colour MAE 0.0233 with the flipped sign vs 0.0489 unflipped vs 0.0346
    unjittered avgpool.
  - colour_linear / ground_truth_linear: CHW -> HWC f16, linear (no gamma),
    clipped to [0, 65504].

Output layout (one RenderedClipDataset root per split, each with its own
manifest.json):
  <out>/train/manifest.json + clip_NNNN/fNN.npz
  <out>/val/manifest.json   + clip_NNNN/fNN.npz
  <out>/provenance.json, LICENSE, README.md
Each `fNN.npz` holds: lr_color (H,W,3) f16, lr_depth (H,W) f32 (2D, matching
render_dataset.py / RenderedClipDataset), lr_mv (H,W,2) f16, gt_color (H,W,3)
f16, jitter (2,) f32.

The packed dataset is cached on Google Drive as a single tar so a fresh VM
restores it in seconds without re-downloading 3.3 GB from HF:
  /content/drive/MyDrive/fsr4_cache/arm_nss.tar
  /content/drive/MyDrive/fsr4_cache/arm_nss.tar.sha256
  /content/drive/MyDrive/fsr4_cache/arm_nss.provenance.json

Example (Colab T4):
  # Fast restore on a fresh VM (verifies sha256, no HF download):
  python training/prepare_arm_nss.py --out /content/data/arm_nss \\
      --restore-archive /content/drive/MyDrive/fsr4_cache/arm_nss.tar
  # Rebuild from HF and cache the tar + sidecars on Drive:
  python training/prepare_arm_nss.py --out /content/data/arm_nss \\
      --workers 2 --delete-raw \\
      --archive /content/drive/MyDrive/fsr4_cache/arm_nss.tar
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HF_REPO_ID = "Arm/neural-graphics-dataset"
HF_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}"
LICENSE_NAME = "Arm AI Model Community License v1.0"
SPLITS = ("train", "val")
# Fail-closed GT warp thresholds: backward-sign warp must beat both no-warp
# and the opposite sign by at least 2% in mean absolute linear-RGB error.
WARP_MARGIN = 0.98


def _warp_bilinear(img_hwc: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `img_hwc (H,W,C)` at `(x + dx, y + dy)`; return warped image and interior mask."""
    h, w = img_hwc.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    mx = xx + dx.astype(np.float32)
    my = yy + dy.astype(np.float32)
    x0f = np.floor(mx)
    y0f = np.floor(my)
    fx = (mx - x0f)[..., None]
    fy = (my - y0f)[..., None]
    x0 = np.clip(x0f.astype(np.int32), 0, w - 1)
    y0 = np.clip(y0f.astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    warped = (
        img_hwc[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + img_hwc[y0, x1] * fx * (1.0 - fy)
        + img_hwc[y1, x0] * (1.0 - fx) * fy
        + img_hwc[y1, x1] * fx * fy
    )
    valid = (mx >= 8) & (mx < w - 8) & (my >= 8) & (my < h - 8)
    return warped.astype(np.float32), valid


def verify_clip_warp(gt_hwc: np.ndarray, motion_yx_fwd: np.ndarray, max_frames: int = 16) -> dict:
    """Verify Arm forward (y,x) pixel motion -> backward warp of GT (fails closed on sign).

    `gt_hwc`: (T,H,W,3) float32 linear HDR; `motion_yx_fwd`: (T,2,H,W) float32
    forward (curr - prev) motion in GT pixels with channel order (y, x).
    Returns mean absolute linear-RGB warp errors over a deterministic subset of
    frames: no-warp, backward-sign (`sample prev at x - motion`), wrong sign.
    """
    t_total = gt_hwc.shape[0]
    if t_total < 2:
        raise RuntimeError(f"Need >=2 frames for warp verification, got {t_total}")
    frame_ids = np.unique(np.linspace(1, t_total - 1, min(t_total - 1, max_frames), dtype=np.int32))
    no_warp_l: List[float] = []
    warp_l: List[float] = []
    wrong_l: List[float] = []
    for t in frame_ids:
        prev = gt_hwc[t - 1]
        curr = gt_hwc[t]
        # Arm motion is forward (curr - prev); backward displacement is -motion.
        bwd_x = -motion_yx_fwd[t, 1]
        bwd_y = -motion_yx_fwd[t, 0]
        w_bwd, valid = _warp_bilinear(prev, bwd_x, bwd_y)
        w_fwd, _ = _warp_bilinear(prev, -bwd_x, -bwd_y)
        if not bool(valid.any()):
            continue
        no_warp_l.append(float(np.abs(curr[valid] - prev[valid]).mean()))
        warp_l.append(float(np.abs(curr[valid] - w_bwd[valid]).mean()))
        wrong_l.append(float(np.abs(curr[valid] - w_fwd[valid]).mean()))
    if not no_warp_l:
        raise RuntimeError("Warp verification produced no valid pixels")
    no_warp = float(np.mean(no_warp_l))
    with_warp = float(np.mean(warp_l))
    wrong_sign = float(np.mean(wrong_l))
    if with_warp > no_warp * WARP_MARGIN or with_warp > wrong_sign * WARP_MARGIN:
        raise RuntimeError(
            "Warp verification failed: backward-sign MAE must beat no-warp and "
            f"opposite-sign by >=2% (no_warp={no_warp:.5f}, warp={with_warp:.5f}, "
            f"wrong_sign={wrong_sign:.5f})"
        )
    return {
        "no_warp_mae": round(no_warp, 5),
        "warp_mae": round(with_warp, 5),
        "wrong_sign_mae": round(wrong_sign, 5),
    }


def convert_arm_depth(
    depth: np.ndarray,
    depth_params: np.ndarray,
    z_near: np.ndarray,
    z_far: np.ndarray,
    infinite_far: np.ndarray,
) -> np.ndarray:
    """Arm forward-order normalized depth -> loader inverted depth in [0,1] (larger = closer).

    Arm `depth` is forward-Z normalized (`0` near, `1` far) with
    `depth_params = [a, b, 1/tan(FovX/2), 1/tan(FovY/2)]`; view-space depth is
    `z = b / (depth - a)` (for infinite far: `z = zNear / (1 - depth)`).
    Then apply render_dataset.py's inverted-depth formula
    `clip(1 - (z - zNear)/(zFar - zNear), 0, 1)`.
    """
    t, c, h, w = depth.shape
    if c != 1:
        raise RuntimeError(f"Expected single-channel depth, got shape {depth.shape}")
    dp = depth_params.astype(np.float64).reshape(t, 4)
    near = z_near.astype(np.float64).reshape(t)
    far = z_far.astype(np.float64).reshape(t)
    inf = infinite_far.astype(bool).reshape(t)
    a = dp[:, 0]
    b = dp[:, 1]
    # Validate depth_params encode this sequence's near/far convention.
    z_at_0 = np.where(np.abs(a) > 1e-12, -b / np.where(np.abs(a) > 1e-12, a, 1.0), np.inf)
    denom1 = 1.0 - a
    z_at_1 = np.where(np.abs(denom1) > 1e-12, b / np.where(np.abs(denom1) > 1e-12, denom1, 1.0), np.inf)
    for i in range(t):
        if not (np.isfinite(near[i]) and near[i] > 0.0 and np.isfinite(far[i]) and far[i] > near[i]):
            raise RuntimeError(f"Invalid near/far planes: zNear={near[i]} zFar={far[i]}")
        if not (np.isfinite(z_at_0[i]) and abs(z_at_0[i] - near[i]) <= max(1e-3 * near[i], 1e-3)):
            raise RuntimeError(
                f"depth_params inconsistent with zNear at frame {i}: z(0)={z_at_0[i]} vs zNear={near[i]}"
            )
        if inf[i]:
            if not (not np.isfinite(z_at_1[i]) or z_at_1[i] > far[i]):
                raise RuntimeError(
                    f"depth_params inconsistent with infinite_zFar at frame {i}: z(1)={z_at_1[i]} zFar={far[i]}"
                )
        else:
            if not (np.isfinite(z_at_1[i]) and abs(z_at_1[i] - far[i]) <= 1e-3 * far[i]):
                raise RuntimeError(
                    f"depth_params inconsistent with zFar at frame {i}: z(1)={z_at_1[i]} vs zFar={far[i]}"
                )
    d = depth[:, 0].astype(np.float64)
    aa = a[:, None, None]
    bb = b[:, None, None]
    denom = d - aa
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    z = np.where(np.abs(denom) > 1e-12, bb / safe_denom, np.inf)
    z = np.where(z > 0.0, z, np.inf)
    nn = near[:, None, None]
    ff = far[:, None, None]
    inv = 1.0 - (z - nn) / (ff - nn)
    inv = np.where(np.isfinite(inv), np.clip(inv, 0.0, 1.0), 0.0)
    return inv.astype(np.float32)


def convert_arm_motion(motion_lr_yx: np.ndarray, lr_h: int, lr_w: int) -> np.ndarray:
    """Arm forward (y,x) LR-pixel motion -> loader backward (x,y) UV motion (f16)."""
    t = motion_lr_yx.shape[0]
    out = np.empty((t, lr_h, lr_w, 2), dtype=np.float16)
    # Arm channels: 0 = v (row/y), 1 = u (col/x); forward = curr - prev.
    # Loader wants backward (prev - curr) UV relative to clip dims: (x, y).
    out[:, :, :, 0] = (-motion_lr_yx[:, 1] / float(lr_w)).astype(np.float16)
    out[:, :, :, 1] = (-motion_lr_yx[:, 0] / float(lr_h)).astype(np.float16)
    out[0] = 0.0  # frame 0 has no previous frame; matches render_dataset.py
    return out


def convert_arm_jitter(jitter_yx: np.ndarray) -> np.ndarray:
    """Arm raw jitter (T,2,1,1) in (y,x) LR pixels -> loader jitter (T,2) in (x,y) LR pixels."""
    jit = jitter_yx.astype(np.float32).reshape(jitter_yx.shape[0], 2)
    if not np.isfinite(jit).all():
        raise RuntimeError("Non-finite jitter values")
    if float(np.abs(jit).max()) > 0.5 + 1e-3:
        raise RuntimeError(f"Jitter out of expected [-0.5, 0.5] LR-pixel range: max_abs={np.abs(jit).max()}")
    # Arm: LR pixel i samples unjittered at (i + j_arm); loader: (i - j_loader).
    return np.stack([-jit[:, 1], -jit[:, 0]], axis=-1).astype(np.float32)


def _clip_complete(clip_dir: Path, source_rel: str) -> Optional[dict]:
    """Return clip meta if meta.json matches source and all frame npz files exist."""
    meta_p = clip_dir / "meta.json"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("source") != source_rel:
            return None
        nframes = int(meta.get("frames", 0))
        if nframes <= 0:
            return None
        for fi in range(nframes):
            fp = clip_dir / f"f{fi:02d}.npz"
            if not fp.is_file() or fp.stat().st_size <= 0:
                return None
        return meta
    except Exception:
        return None


def _convert_sequence(
    src_path: str,
    clip_dir: str,
    clip_idx: int,
    split: str,
    source_rel: str,
) -> dict:
    """Read one Arm NSS safetensors sequence, verify conventions, write RenderedClipDataset frames."""
    from safetensors import safe_open

    src = Path(src_path)
    cdir = Path(clip_dir)
    with safe_open(str(src), framework="numpy") as f:
        keys = set(f.keys())
        required = {
            "colour_linear",
            "ground_truth_linear",
            "depth",
            "depth_params",
            "motion_lr",
            "motion",
            "jitter",
            "zNear",
            "zFar",
            "infinite_zFar",
        }
        missing = required - keys
        if missing:
            raise RuntimeError(f"{source_rel}: missing tensors {sorted(missing)}")
        col = f.get_tensor("colour_linear")
        gt = f.get_tensor("ground_truth_linear")
        depth = f.get_tensor("depth")
        depth_params = f.get_tensor("depth_params")
        motion_lr = f.get_tensor("motion_lr")
        motion = f.get_tensor("motion")
        jitter = f.get_tensor("jitter")
        z_near = f.get_tensor("zNear")
        z_far = f.get_tensor("zFar")
        inf_far = f.get_tensor("infinite_zFar")
        exposure = f.get_tensor("exposure") if "exposure" in keys else None

    if col.ndim != 4 or col.shape[1] != 3 or gt.ndim != 4 or gt.shape[1] != 3:
        raise RuntimeError(f"{source_rel}: unexpected colour/gt shapes {col.shape} / {gt.shape}")
    t = int(col.shape[0])
    if t < 2 or int(gt.shape[0]) != t:
        raise RuntimeError(f"{source_rel}: frame count mismatch {col.shape} / {gt.shape}")
    lr_h, lr_w = int(col.shape[2]), int(col.shape[3])
    gt_h, gt_w = int(gt.shape[2]), int(gt.shape[3])
    if depth.shape != (t, 1, lr_h, lr_w):
        raise RuntimeError(f"{source_rel}: depth shape {depth.shape} != {(t, 1, lr_h, lr_w)}")
    if motion_lr.shape != (t, 2, lr_h, lr_w):
        raise RuntimeError(f"{source_rel}: motion_lr shape {motion_lr.shape} != {(t, 2, lr_h, lr_w)}")
    if motion.shape != (t, 2, gt_h, gt_w):
        raise RuntimeError(f"{source_rel}: motion shape {motion.shape} != {(t, 2, gt_h, gt_w)}")
    if jitter.shape != (t, 2, 1, 1):
        raise RuntimeError(f"{source_rel}: jitter shape {jitter.shape} != {(t, 2, 1, 1)}")
    if depth_params.reshape(t, -1).shape[1] != 4:
        raise RuntimeError(f"{source_rel}: depth_params shape {depth_params.shape}")
    if z_near.reshape(t).shape[0] != t or z_far.reshape(t).shape[0] != t or inf_far.reshape(t).shape[0] != t:
        raise RuntimeError(f"{source_rel}: per-frame plane tensors shape mismatch")
    ratio = float(gt_h) / float(lr_h)
    if abs(float(gt_w) / float(lr_w) - ratio) > 1e-6:
        raise RuntimeError(f"{source_rel}: non-uniform scale lr=({lr_h},{lr_w}) gt=({gt_h},{gt_w})")

    for name, arr in (
        ("colour_linear", col),
        ("ground_truth_linear", gt),
        ("depth", depth),
        ("motion_lr", motion_lr),
        ("motion", motion),
        ("jitter", jitter),
        ("depth_params", depth_params),
    ):
        if not np.isfinite(arr.astype(np.float32)).all():
            raise RuntimeError(f"{source_rel}: non-finite values in {name}")

    # Colour: CHW -> HWC f16, linear HDR (no gamma).
    col_f = np.clip(col.astype(np.float32), 0.0, 65504.0).transpose(0, 2, 3, 1)
    gt_f = np.clip(gt.astype(np.float32), 0.0, 65504.0).transpose(0, 2, 3, 1)
    lr_color = np.ascontiguousarray(col_f.astype(np.float16))
    gt_color = np.ascontiguousarray(gt_f.astype(np.float16))

    # Depth: forward-Z -> inverted linear depth in [0,1] (larger = closer).
    inv_depth = convert_arm_depth(depth, depth_params, z_near, z_far, inf_far)
    if inv_depth.shape != (t, lr_h, lr_w):
        raise RuntimeError(f"{source_rel}: converted depth shape {inv_depth.shape}")
    if not np.isfinite(inv_depth).all():
        raise RuntimeError(f"{source_rel}: non-finite converted depth")
    if float(inv_depth.min()) < 0.0 or float(inv_depth.max()) > 1.0:
        raise RuntimeError(f"{source_rel}: converted depth out of [0,1]")
    d_p01, d_p50, d_p99 = (float(x) for x in np.percentile(inv_depth, [1.0, 50.0, 99.0]))
    if d_p99 <= 1e-5 or d_p01 >= 1.0 - 1e-5 or (d_p99 - d_p01) <= 1e-5:
        raise RuntimeError(
            f"{source_rel}: degenerate depth distribution p01={d_p01:.5f} p50={d_p50:.5f} p99={d_p99:.5f}"
        )

    # Motion: Arm forward (y,x) LR pixels -> loader backward (x,y) UV.
    lr_mv = convert_arm_motion(motion_lr.astype(np.float32), lr_h, lr_w)

    # Jitter: Arm raw (y,x) LR pixels -> loader (x,y) LR pixels (sign flipped).
    jitter_xy = convert_arm_jitter(jitter)

    # Fail-closed convention verification on GT motion warp (Arm motion shares
    # the same channel order/sign as motion_lr).
    warp_info = verify_clip_warp(gt_f, motion.astype(np.float32))

    jit_max = float(np.abs(jitter_xy).max())
    jit_mean = float(np.abs(jitter_xy).mean())
    mv_lr_absmean = float(np.abs(motion_lr.astype(np.float32)).mean())

    cdir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    for fi in range(t):
        final_p = cdir / f"f{fi:02d}.npz"
        tmp_p = cdir / f"f{fi:02d}.npz.{pid}.tmp"
        with open(tmp_p, "wb") as fh:
            np.savez_compressed(
                fh,
                lr_color=lr_color[fi],
                lr_depth=inv_depth[fi],
                lr_mv=lr_mv[fi],
                gt_color=gt_color[fi],
                jitter=jitter_xy[fi],
            )
        os.replace(tmp_p, final_p)

    meta = {
        "clip": clip_idx,
        "dir": cdir.name,
        "split": split,
        "source": source_rel,
        "frames": t,
        "lr_hw": [lr_h, lr_w],
        "gt_hw": [gt_h, gt_w],
        "ratio": round(ratio, 4),
        "exp_scale": 1.0,
        "warp": warp_info,
        "depth_stats": {
            "min": round(float(inv_depth.min()), 5),
            "p01": round(d_p01, 5),
            "p50": round(d_p50, 5),
            "p99": round(d_p99, 5),
            "max": round(float(inv_depth.max()), 5),
            "mean": round(float(inv_depth.mean()), 5),
        },
        "jitter_stats": {"max_abs": round(jit_max, 5), "mean_abs": round(jit_mean, 5)},
        "motion_lr_absmean_px": round(mv_lr_absmean, 5),
        "exposure_mean": round(float(exposure.astype(np.float32).mean()), 5) if exposure is not None else None,
    }
    meta_tmp = cdir / f"meta.json.{pid}.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, cdir / "meta.json")
    return meta


def _process_one(job: Tuple[str, str, int, str, str]) -> dict:
    return _convert_sequence(*job)


def _write_manifest(split_dir: Path, split: str, clips_meta: List[dict]) -> None:
    clips_meta = sorted(clips_meta, key=lambda m: int(m["clip"]))
    manifest = {
        "schema": "fsr4_lite_rendered_dataset_v1",
        "license": LICENSE_NAME,
        "source": HF_URL,
        "split": split,
        "clips": clips_meta,
    }
    tmp = split_dir / f"manifest.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, split_dir / "manifest.json")


def _conventions() -> Dict[str, str]:
    return {
        "lr_color": "colour_linear CHW->HWC f16, linear HDR, clipped [0, 65504]",
        "gt_color": "ground_truth_linear CHW->HWC f16, linear HDR, clipped [0, 65504]",
        "lr_depth": "Arm forward-Z depth -> view_z = depth_params[1]/(depth - depth_params[0]); inverted = clip(1 - (view_z - zNear)/(zFar - zNear), 0, 1), 2D (H,W) f32",
        "lr_mv": "Arm motion_lr (y,x) forward LR-pixel -> (-u, -v) backward UV relative to LR dims, (H,W,2) f16; frame 0 zeroed",
        "jitter": "Arm jitter (y,x) LR pixels -> (-x, -y) loader jitter (x,y) LR pixels; |j| <= 0.5",
        "motion_source": "motion_lr (Arm low-res non-jittered motion, consistent with 0.5*avgpool2x2(motion))",
    }


def _write_provenance(out_root: Path, raw_cache: Path, split_summaries: Dict[str, dict]) -> None:
    provenance = {
        "source": HF_URL,
        "repo_id": HF_REPO_ID,
        "license": LICENSE_NAME,
        "license_url": "https://huggingface.co/datasets/Arm/neural-graphics-dataset/blob/main/Arm_AI_Model_Community_License_v1_0_PRE-1154.pdf",
        "splits": split_summaries,
        "conventions": _conventions(),
    }
    (out_root / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    for name in ("README.md", "LICENSE"):
        src = raw_cache / name
        if src.is_file():
            shutil.copyfile(src, out_root / name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_archive_sidecars(archive_path: Path, split_summaries: Dict[str, dict]) -> None:
    """Write `<tar>.sha256` and `<stem>.provenance.json` next to the archive."""
    digest = _sha256_file(archive_path)
    sha_path = archive_path.with_name(archive_path.name + ".sha256")
    sha_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    total_clips = int(sum(int(s["clips"]) for s in split_summaries.values()))
    total_frames = int(sum(int(s["frames_total"]) for s in split_summaries.values()))
    meta = {
        "source": HF_URL,
        "repo_id": HF_REPO_ID,
        "license": LICENSE_NAME,
        "archive": archive_path.name,
        "archive_sha256": digest,
        "archive_bytes": int(archive_path.stat().st_size),
        "clips_total": total_clips,
        "frames_total": total_frames,
        "splits": split_summaries,
        "conventions": _conventions(),
    }
    prov_path = archive_path.with_name(f"{archive_path.stem}.provenance.json")
    prov_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {sha_path} and {prov_path}", flush=True)


def _restore_archive(out_root: Path, archive_path: Path) -> None:
    """Restore a packed dataset tar into `out_root` (strips leading archive root dir)."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    sha_path = archive_path.with_name(archive_path.name + ".sha256")
    if sha_path.is_file():
        expected = sha_path.read_text(encoding="utf-8").split()[0].strip()
        actual = _sha256_file(archive_path)
        if actual != expected:
            raise RuntimeError(f"SHA256 mismatch for {archive_path}: expected {expected}, got {actual}")
        print(f"Verified sha256 {actual[:16]}... for {archive_path}", flush=True)
    out_root.mkdir(parents=True, exist_ok=True)
    n_files = 0
    with tarfile.open(archive_path, "r") as tf:
        for member in tf.getmembers():
            parts = Path(member.name).parts
            if len(parts) <= 1:
                continue
            rel = Path(*parts[1:])
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe archive member path: {member.name}")
            target = out_root / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimeError(f"Could not read archive member: {member.name}")
                with open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n_files += 1
    print(f"Restored {n_files} files from {archive_path} -> {out_root}", flush=True)


def _split_manifest_complete(split_dir: Path) -> Optional[dict]:
    """Return manifest if it lists clips whose frame npz files all exist and are non-empty."""
    mp = split_dir / "manifest.json"
    if not mp.is_file():
        return None
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        clips = manifest.get("clips", [])
        if not clips:
            return None
        for c in clips:
            cdir = split_dir / c["dir"]
            for fi in range(int(c["frames"])):
                fp = cdir / f"f{fi:02d}.npz"
                if not fp.is_file() or fp.stat().st_size <= 0:
                    return None
        return manifest
    except Exception:
        return None


def _archive_tree(out_root: Path, archive_path: Path, raw_cache: Path) -> None:
    """Tar the packed dataset tree (excluding raw cache) with top-level `out_root.name/` prefix."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_name(archive_path.name + f".{os.getpid()}.tmp")
    root_name = out_root.resolve().name
    with tarfile.open(tmp_path, "w") as tf:
        for dirpath, dirnames, filenames in os.walk(out_root):
            dirnames[:] = sorted(d for d in dirnames if (Path(dirpath) / d).resolve() != raw_cache.resolve())
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.resolve() == archive_path.resolve() or fp.resolve() == tmp_path.resolve():
                    continue
                arcname = f"{root_name}/{fp.relative_to(out_root).as_posix()}"
                tf.add(fp, arcname=arcname, recursive=False)
    os.replace(tmp_path, archive_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and pack Arm NSS Bistro sequences for FSR4 Lite.")
    ap.add_argument("--out", type=Path, required=True, help="Output root for packed train/ and val/ dataset roots")
    ap.add_argument("--raw-cache", type=Path, default=None, help="Raw safetensors cache (default: <out>/_raw_safetensors)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel workers for download and clip packing")
    ap.add_argument("--delete-raw", action="store_true", help="Delete raw safetensors cache after packing")
    ap.add_argument("--skip-download", action="store_true", help="Use existing raw cache without contacting HF")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS), help="Splits to pack")
    ap.add_argument("--archive", type=Path, default=None, help="Optional path to write a tar archive of the packed tree + sha256/provenance sidecars")
    ap.add_argument("--restore-archive", type=Path, default=None, help="Restore packed dataset from a tar archive (verifies .sha256 if present) and skip download/packing if complete")
    ap.add_argument("--force-repack", action="store_true", help="Repack even if complete split manifests already exist")
    args = ap.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    raw_cache: Path = args.raw_cache if args.raw_cache is not None else (out_root / "_raw_safetensors")

    if args.restore_archive is not None:
        _restore_archive(out_root, args.restore_archive)

    existing_manifests: Dict[str, dict] = {}
    for split in args.splits:
        if args.force_repack:
            break
        m = _split_manifest_complete(out_root / split)
        if m is not None:
            existing_manifests[split] = m

    if len(existing_manifests) == len(args.splits) and not args.force_repack:
        split_summaries = {}
        for split in args.splits:
            m = existing_manifests[split]
            clips = m["clips"]
            split_summaries[split] = {
                "dir": split,
                "clips": len(clips),
                "frames_total": int(sum(int(c["frames"]) for c in clips)),
                "lr_hw": clips[0]["lr_hw"],
                "gt_hw": clips[0]["gt_hw"],
                "ratio": clips[0]["ratio"],
            }
        if not (out_root / "provenance.json").is_file():
            _write_provenance(out_root, raw_cache, split_summaries)
        print(f"Dataset already complete at {out_root}; skipping download/packing", flush=True)
        if args.archive is not None:
            print(f"Archiving {out_root} -> {args.archive}", flush=True)
            _archive_tree(out_root, args.archive, raw_cache)
            _write_archive_sidecars(args.archive, split_summaries)
            print(f"Archive written: {args.archive} ({args.archive.stat().st_size / 1e9:.2f} GB)", flush=True)
        print("Done: " + json.dumps(split_summaries), flush=True)
        return 0

    if not args.skip_download:
        from huggingface_hub import snapshot_download

        patterns = [f"nss/{sp}/bistro/*" for sp in args.splits] + ["README.md", "LICENSE"]
        print(f"Downloading {HF_REPO_ID} ({', '.join(patterns)}) -> {raw_cache}", flush=True)
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(raw_cache),
            max_workers=max(1, args.workers),
        )

    split_summaries: Dict[str, dict] = {}
    for split in args.splits:
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        if split in existing_manifests:
            metas = existing_manifests[split]["clips"]
            split_summaries[split] = {
                "dir": split,
                "clips": len(metas),
                "frames_total": int(sum(int(m["frames"]) for m in metas)),
                "lr_hw": metas[0]["lr_hw"],
                "gt_hw": metas[0]["gt_hw"],
                "ratio": metas[0]["ratio"],
            }
            print(f"[{split}] skip complete manifest ({len(metas)} clips)", flush=True)
            continue
        seq_files = sorted(raw_cache.glob(f"nss/{split}/bistro/*/*/*.safetensors"))
        if not seq_files:
            raise RuntimeError(f"No safetensors sequences found for split '{split}' under {raw_cache / 'nss' / split}")
        print(f"[{split}] {len(seq_files)} sequences", flush=True)

        metas: List[dict] = []
        jobs: List[Tuple[str, str, int, str, str]] = []
        for idx, src in enumerate(seq_files):
            source_rel = src.parent.relative_to(raw_cache).as_posix()
            clip_dir = split_dir / f"clip_{idx:04d}"
            done = _clip_complete(clip_dir, source_rel)
            if done is not None:
                metas.append(done)
                print(f"  [{split} {idx:04d}] skip complete {source_rel}", flush=True)
            else:
                jobs.append((str(src), str(clip_dir), idx, split, source_rel))

        if jobs:
            if args.workers <= 1:
                for job in jobs:
                    meta = _process_one(job)
                    metas.append(meta)
                    print(
                        f"  [{split} {meta['clip']:04d}] {meta['source']} f={meta['frames']} "
                        f"warp {meta['warp']['no_warp_mae']}->{meta['warp']['warp_mae']} "
                        f"(wrong {meta['warp']['wrong_sign_mae']}) depth p50={meta['depth_stats']['p50']} "
                        f"jit max={meta['jitter_stats']['max_abs']}",
                        flush=True,
                    )
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                    futs = {ex.submit(_process_one, job): job for job in jobs}
                    for fut in concurrent.futures.as_completed(futs):
                        meta = fut.result()
                        metas.append(meta)
                        print(
                            f"  [{split} {meta['clip']:04d}] {meta['source']} f={meta['frames']} "
                            f"warp {meta['warp']['no_warp_mae']}->{meta['warp']['warp_mae']} "
                            f"(wrong {meta['warp']['wrong_sign_mae']}) depth p50={meta['depth_stats']['p50']} "
                            f"jit max={meta['jitter_stats']['max_abs']}",
                            flush=True,
                        )

        if len(metas) != len(seq_files):
            raise RuntimeError(f"[{split}] expected {len(seq_files)} clips, got {len(metas)}")
        _write_manifest(split_dir, split, metas)
        split_summaries[split] = {
            "dir": split,
            "clips": len(metas),
            "frames_total": int(sum(int(m["frames"]) for m in metas)),
            "lr_hw": metas[0]["lr_hw"],
            "gt_hw": metas[0]["gt_hw"],
            "ratio": metas[0]["ratio"],
        }
        print(f"[{split}] packed {len(metas)} clips -> {split_dir / 'manifest.json'}", flush=True)

    _write_provenance(out_root, raw_cache, split_summaries)

    if args.delete_raw and raw_cache.is_dir():
        shutil.rmtree(raw_cache, ignore_errors=True)
        print(f"Deleted raw cache {raw_cache}", flush=True)

    if args.archive is not None:
        print(f"Archiving {out_root} -> {args.archive}", flush=True)
        _archive_tree(out_root, args.archive, raw_cache)
        _write_archive_sidecars(args.archive, split_summaries)
        print(f"Archive written: {args.archive} ({args.archive.stat().st_size / 1e9:.2f} GB)", flush=True)

    print("Done: " + json.dumps(split_summaries), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
