#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic zero-MV animated-texture & translucent-smoke ghosting probe.

Generates a synthetic 12-frame 1280x720 -> 1920x1080 sequence where motion
vectors are identically ZERO (mimicking scrolling signs/UI textures and
alpha-blended smoke/sparks that omit MVs in game engines), runs one or more
FFX provider DLLs via `ffx_oracle.exe`, and scores against analytic GT:

  - `text_ghost_mae`:   MAE on newly-vacated background pixels 1-3 frames
                        behind a moving high-contrast scrolling glyph bar.
  - `text_body_hf_rat`: Laplacian sharpness on the moving text vs analytic GT.
  - `smoke_ghost_mae`:  MAE on newly-vacated pixels behind a drifting
                        semi-transparent smoke puff + bright sparks.
  - `smoke_body_mae`:   MAE on the active translucent smoke + sparks pixels.
  - `bg_idle_shim`:     Frame-to-frame shimmer on static textured background.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import verify_dll  # noqa: E402


def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    while index > 0:
        f /= float(base)
        r += f * float(index % base)
        index //= base
    return r


def encode_r11g11b10(rgb: np.ndarray) -> np.ndarray:
    """Vectorized float32 (H, W, 3) -> uint32 R11G11B10_FLOAT."""
    rgb = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=65000.0, neginf=0.0), 0.0, 65000.0).astype(np.float32)

    def pack_ch(x: np.ndarray, mant_bits: int) -> np.ndarray:
        bits = x.view(np.uint32)
        exp32 = ((bits >> 23) & 0xFF).astype(np.int32)
        mant32 = bits & 0x7FFFFF
        exp = exp32 - 127 + 15
        out = np.zeros_like(bits)
        # Normal range: 1 <= exp <= 30
        norm = (exp >= 1) & (exp <= 30)
        shift = 23 - mant_bits
        m_round = (mant32 + (1 << (shift - 1))) >> shift
        carry = m_round >= (1 << mant_bits)
        exp_n = np.where(carry, exp + 1, exp)
        m_n = np.where(carry, 0, m_round)
        norm_ok = norm & (exp_n <= 30)
        out = np.where(norm_ok, (exp_n.astype(np.uint32) << mant_bits) | m_n.astype(np.uint32), out)
        # Clamp overflow to max finite (exp=30, all-1 mantissa)
        ovf = (exp >= 31) | (norm & (exp_n >= 31))
        max_fin = (30 << mant_bits) | ((1 << mant_bits) - 1)
        out = np.where(ovf, np.uint32(max_fin), out)
        # Subnormal range
        sub = (exp <= 0) & (x > 0.0)
        if np.any(sub):
            sm = np.round(x * (2.0 ** 14) * float(1 << mant_bits)).astype(np.uint32)
            sm = np.minimum(sm, np.uint32((1 << mant_bits) - 1))
            out = np.where(sub, sm, out)
        return out

    r = pack_ch(rgb[..., 0], 6)
    g = pack_ch(rgb[..., 1], 6)
    b = pack_ch(rgb[..., 2], 5)
    return (r | (g << np.uint32(11)) | (b << np.uint32(22))).astype(np.uint32)


def _eval_scene(x: np.ndarray, y: np.ndarray, frame: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Analytic HDR linear scene at arbitrary continuous pixel coordinates (in 1080p space)."""
    # Textured static stone/plaster background with crisp mortar lines
    base = 0.22 + 0.06 * np.sin(x * 0.055) * np.cos(y * 0.048) + 0.03 * np.sin((x + y) * 0.21)
    mortar = ((np.mod(x, 64.0) < 2.0) | (np.mod(y, 48.0) < 2.0)).astype(np.float32)
    bg_l = np.clip(base - 0.08 * mortar, 0.04, 0.8)
    rgb = np.stack([bg_l * 1.05, bg_l * 0.98, bg_l * 0.88], axis=-1).astype(np.float32)

    # Region A (left half): high-contrast scrolling sign bar with crisp vertical glyph stripes (MV=0)
    # Moves +18 output pixels/frame rightward across x in [120, 860], y in [220, 440]
    tx0 = 140.0 + 24.0 * float(frame)
    tx1 = tx0 + 180.0
    in_text_box = (x >= tx0) & (x < tx1) & (y >= 240.0) & (y < 420.0)
    local_x = x - tx0
    local_y = y - 240.0
    stripe = ((np.mod(local_x, 18.0) < 7.0) & (local_y >= 18.0) & (local_y < 162.0)) | (
        (np.mod(local_y, 36.0) < 8.0) & (local_x >= 12.0) & (local_x < 168.0)
    )
    if np.any(in_text_box):
        # Dark sign plate + bright crisp lettering (high contrast HDR)
        plate = np.array([0.04, 0.04, 0.05], dtype=np.float32)
        glyph = np.array([1.45, 1.35, 1.10], dtype=np.float32)
        rgb = np.where(in_text_box[..., None], plate, rgb)
        rgb = np.where((in_text_box & stripe)[..., None], glyph, rgb)

    # Region B (right half): drifting semi-transparent smoke puff + bright sparks (MV=0)
    sx = 1080.0 + 28.0 * float(frame)
    sy = 640.0 - 10.0 * float(frame)
    r2 = ((x - sx) / 85.0) ** 2 + ((y - sy) / 65.0) ** 2
    smoke_alpha = (0.48 * np.exp(-0.5 * r2)).astype(np.float32)
    smoke_alpha = np.where(r2 < 5.0, smoke_alpha, 0.0)
    smoke_col = np.array([0.92, 0.95, 1.02], dtype=np.float32)
    rgb = rgb * (1.0 - smoke_alpha[..., None]) + smoke_col * smoke_alpha[..., None]

    # 3 bright drifting sparks around the smoke plume
    spark_mask = np.zeros_like(in_text_box)
    for k, (ox, oy, vx, vy) in enumerate([(-40, 20, 32, -18), (15, -30, 26, -14), (55, 10, 36, -22)]):
        px = 1080.0 + ox + vx * float(frame)
        py = 640.0 + oy + vy * float(frame)
        sm = ((x - px) ** 2 + (y - py) ** 2) <= (4.5 ** 2)
        spark_mask |= sm
        rgb = np.where(sm[..., None], np.array([2.2, 1.6, 0.6], dtype=np.float32), rgb)

    # Static background evaluation box (bottom-left, far from text & smoke)
    bg_roi = (x >= 120.0) & (x < 680.0) & (y >= 640.0) & (y < 960.0)
    masks = {
        "text_body": in_text_box,
        "smoke_body": (smoke_alpha > 0.12) | spark_mask,
        "bg_roi": bg_roi,
    }
    return rgb, masks


def generate_clip(clip_dir: Path, frames: int = 12, rw: int = 1280, rh: int = 720, ow: int = 1920, oh: int = 1080):
    """Write fNN_{color,depth,mv}.bin at render res + return analytic GT & masks at output res."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    # Output pixel centers
    ox = np.arange(ow, dtype=np.float32) + 0.5
    oy = np.arange(oh, dtype=np.float32) + 0.5
    oxg, oyg = np.meshgrid(ox, oy)

    # Render pixel grid mapped to output space
    sx = float(ow) / float(rw)
    sy = float(oh) / float(rh)
    rx = (np.arange(rw, dtype=np.float32) + 0.5) * sx
    ry = (np.arange(rh, dtype=np.float32) + 0.5) * sy
    rxg, ryg = np.meshgrid(rx, ry)

    depth_const = np.full((rh, rw), 0.5, dtype=np.float32)
    mv_zero = np.zeros((rh, rw, 2), dtype=np.float16)

    gt_frames: list[np.ndarray] = []
    mask_frames: list[dict[str, np.ndarray]] = []

    for f in range(frames):
        # Match ffx_oracle Halton jitter sign: jx = -(Halton(f+1,2)-0.5) in LR pixels
        jx = -(_halton(f + 1, 2) - 0.5) * sx
        jy = -(_halton(f + 1, 3) - 0.5) * sy
        lr_rgb, _ = _eval_scene(rxg + jx, ryg + jy, f)
        gt_rgb, masks = _eval_scene(oxg, oyg, f)

        encode_r11g11b10(lr_rgb).tofile(clip_dir / f"f{f:02d}_color.bin")
        depth_const.tofile(clip_dir / f"f{f:02d}_depth.bin")
        mv_zero.tofile(clip_dir / f"f{f:02d}_mv.bin")
        gt_frames.append(gt_rgb)
        mask_frames.append(masks)

    return gt_frames, mask_frames


def _mulaw(x: np.ndarray) -> np.ndarray:
    return np.log1p(150.0 * np.maximum(x, 0.0)) * (1.0 / np.log(151.0))


def _hf(luma: np.ndarray, mask: np.ndarray) -> float:
    lap = np.abs(
        4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    )
    m = mask[1:-1, 1:-1]
    if not np.any(m):
        return 0.0
    return float(lap[m].mean())


def score_outputs(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    mask_frames: list[dict[str, np.ndarray]],
    eval_start: int = 5,
) -> dict[str, float]:
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    text_ghost_maes: list[float] = []
    text_hf_ratios: list[float] = []
    smoke_ghost_maes: list[float] = []
    smoke_body_maes: list[float] = []
    bg_shims: list[float] = []

    for f in range(eval_start, len(pred_frames)):
        p_mu = _mulaw(pred_frames[f])
        g_mu = _mulaw(gt_frames[f])
        diff = np.abs(p_mu - g_mu).mean(axis=-1)

        # Vacated trail = occupied 1..3 frames ago, NOT occupied now
        tb_now = mask_frames[f]["text_body"]
        tb_prev = mask_frames[f - 1]["text_body"] | mask_frames[f - 2]["text_body"] | mask_frames[f - 3]["text_body"]
        text_trail = tb_prev & (~tb_now)

        sb_now = mask_frames[f]["smoke_body"]
        sb_prev = mask_frames[f - 1]["smoke_body"] | mask_frames[f - 2]["smoke_body"] | mask_frames[f - 3]["smoke_body"]
        smoke_trail = sb_prev & (~sb_now)

        if np.any(text_trail):
            text_ghost_maes.append(float(diff[text_trail].mean()))
        if np.any(smoke_trail):
            smoke_ghost_maes.append(float(diff[smoke_trail].mean()))
        if np.any(sb_now):
            smoke_body_maes.append(float(diff[sb_now].mean()))

        p_luma = p_mu @ luma_w
        g_luma = g_mu @ luma_w
        gt_hf = _hf(g_luma, tb_now)
        if gt_hf > 1e-6:
            text_hf_ratios.append(_hf(p_luma, tb_now) / gt_hf)

        if f > eval_start:
            prev_mu = _mulaw(pred_frames[f - 1])
            bg = mask_frames[f]["bg_roi"]
            bg_shims.append(float(np.abs(p_mu - prev_mu).mean(axis=-1)[bg].mean()))

    return {
        "text_ghost_mae": round(float(np.mean(text_ghost_maes)), 6),
        "text_body_hf_ratio": round(float(np.mean(text_hf_ratios)), 4),
        "smoke_ghost_mae": round(float(np.mean(smoke_ghost_maes)), 6),
        "smoke_body_mae": round(float(np.mean(smoke_body_maes)), 6),
        "bg_idle_shim": round(float(np.mean(bg_shims)), 6),
    }


def run_dll(
    oracle: Path,
    dll: Path,
    clip_dir: Path,
    frames: int,
    env_overrides: dict[str, str],
    gt_frames: list[np.ndarray],
    mask_frames: list[dict[str, np.ndarray]],
    lock_file: Path | None,
) -> dict[str, Any]:
    tmp_dump = Path(tempfile.mkdtemp(prefix="zmv_dump_"))
    try:
        env = dict(os.environ)
        env.update(env_overrides)
        cmd = [
            str(oracle), "--dll", str(dll),
            "--render", "1280x720", "--output", "1920x1080",
            "--frames", str(frames), "--clip-dir", str(clip_dir),
            "--dump-dir", str(tmp_dump), "--json",
        ]
        if lock_file is not None:
            with verify_dll.FileLock(lock_file):
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        else:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0 or not r.stdout.strip().startswith("{"):
            raise RuntimeError(f"ffx_oracle failed (rc={r.returncode}): {r.stderr[:300]}")
        j = json.loads(r.stdout)
        preds = [
            verify_dll.decode_r11g11b10((tmp_dump / f"primary_f{f:02d}.bin").read_bytes(), 1920, 1080)
            for f in range(frames)
        ]
        badexp = sum(int(fr.get("badexp") or 0) for fr in (j.get("frames") or []))
        metrics = score_outputs(preds, gt_frames, mask_frames)
        metrics["badexp"] = badexp
        return metrics
    finally:
        shutil.rmtree(tmp_dump, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic zero-MV animated-text & translucent-smoke ghosting probe.")
    ap.add_argument("--oracle", type=Path, required=True, help="Path to ffx_oracle.exe")
    ap.add_argument(
        "--leg", action="append", required=True,
        help="Leg spec: NAME=DLL_PATH[:KEY=VAL,KEY=VAL] (repeatable)",
    )
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--lock-file", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    tmp_clip = Path(tempfile.mkdtemp(prefix="zmv_clip_"))
    try:
        gt_frames, mask_frames = generate_clip(tmp_clip, frames=args.frames)
        results: dict[str, Any] = {}
        print(f"{'leg':<20} {'text_ghost↓':>12} {'text_hf_rat↑':>13} {'smoke_ghost↓':>13} {'smoke_body↓':>12} {'bg_shim↓':>10} {'badexp':>6}")
        for spec in args.leg:
            name, rest = spec.split("=", 1)
            # Split optional trailing :K=V,K=V while preserving Windows drive letters like D:/...
            env_map: dict[str, str] = {}
            parts = rest.split("::")
            dll_path = Path(parts[0])
            if len(parts) > 1 and parts[1]:
                for kv in parts[1].split(","):
                    k, v = kv.split("=", 1)
                    env_map[k.strip()] = v.strip()
            res = run_dll(args.oracle, dll_path, tmp_clip, args.frames, env_map, gt_frames, mask_frames, args.lock_file)
            results[name] = res
            print(
                f"{name:<20} {res['text_ghost_mae']:>12.6f} {res['text_body_hf_ratio']:>13.4f} "
                f"{res['smoke_ghost_mae']:>13.6f} {res['smoke_body_mae']:>12.6f} "
                f"{res['bg_idle_shim']:>10.6f} {res['badexp']:>6d}"
            )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps({"schema": "fsr4_zero_mv_ghost_probe_v1", "legs": results}, indent=2) + "\n")
    finally:
        shutil.rmtree(tmp_clip, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
