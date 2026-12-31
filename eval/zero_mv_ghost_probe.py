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
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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


# Default (seed 0) scene constants — `_eval_scene(..., params=None)` uses these, so the
# pre-seed probe scene is reproduced exactly. `scene_params(seed)` jitters them while
# keeping the three eval regions disjoint (text stays left of the smoke, bg_roi below).
_DEFAULT_GHOST_PARAMS: dict[str, Any] = {
    "bg_base": 0.22, "bg_a1": 0.06, "bg_f1x": 0.055, "bg_f1y": 0.048,
    "bg_a2": 0.03, "bg_f2": 0.21,
    "mortar_x": 64.0, "mortar_y": 48.0, "mortar_on": 2.0, "mortar_dark": 0.08,
    "clip_lo": 0.04, "clip_hi": 0.8,
    "bg_rgb": (1.05, 0.98, 0.88),
    "text_x0": 140.0, "text_vx": 24.0, "text_y0": 240.0, "text_w": 180.0, "text_h": 180.0,
    "text_margin_v": 18.0, "text_margin_h": 12.0,
    "glyph_pitch": 18.0, "glyph_on": 7.0, "hbar_pitch": 36.0, "hbar_on": 8.0,
    "text_plate": (0.04, 0.04, 0.05), "text_glyph": (1.45, 1.35, 1.10),
    "smoke_x0": 1080.0, "smoke_y0": 640.0, "smoke_vx": 28.0, "smoke_vy": -10.0,
    "smoke_rx": 85.0, "smoke_ry": 65.0, "smoke_alpha": 0.48, "smoke_cut": 5.0,
    "smoke_col": (0.92, 0.95, 1.02),
    "sparks": ((-40.0, 20.0, 32.0, -18.0), (15.0, -30.0, 26.0, -14.0), (55.0, 10.0, 36.0, -22.0)),
    "spark_base_x": 1080.0, "spark_base_y": 640.0, "spark_r": 4.5, "spark_col": (2.2, 1.6, 0.6),
    "bg_roi": (120.0, 680.0, 640.0, 960.0),
}


def scene_params(seed: int) -> dict[str, Any]:
    """Seeded ghost-probe scene parameters (seed 0 = the fixed default scene)."""
    rng = np.random.default_rng(int(seed))

    def _scale(col: tuple[float, float, float], lo: float, hi: float) -> tuple[float, float, float]:
        s = float(rng.uniform(lo, hi))
        return (float(col[0] * s), float(col[1] * s), float(col[2] * s))

    bg_scale = rng.uniform(-0.06, 0.06, 3).astype(np.float32)
    bg_rgb = np.array([1.05, 0.98, 0.88], np.float32) * (1.0 + bg_scale)

    tx0 = float(rng.uniform(80.0, 200.0))
    tvx = float(rng.uniform(14.0, 30.0))
    ty0 = float(rng.uniform(180.0, 300.0))
    tw = float(rng.uniform(150.0, 230.0))
    th = float(rng.uniform(150.0, 230.0))
    glyph_pitch = float(rng.uniform(12.0, 24.0))
    hbar_pitch = float(rng.uniform(26.0, 48.0))

    sx0 = float(rng.uniform(1020.0, 1250.0))
    sy0 = float(rng.uniform(540.0, 720.0))
    svx = float(rng.uniform(20.0, 36.0))
    svy = float(rng.uniform(6.0, 16.0)) * float(rng.choice([-1.0, 1.0]))
    srx = float(rng.uniform(65.0, 100.0))
    sry = float(rng.uniform(50.0, 85.0))
    scur = float(rng.uniform(4.2, 5.0))

    sparks = tuple(
        (
            float(rng.uniform(-60.0, 40.0)),
            float(rng.uniform(-40.0, 30.0)),
            float(rng.uniform(22.0, 40.0)),
            float(rng.uniform(10.0, 24.0)) * float(rng.choice([-1.0, 1.0])),
        )
        for _ in range(3)
    )
    brx0 = float(rng.uniform(100.0, 160.0))
    bry0 = float(rng.uniform(620.0, 660.0))
    return {
        "bg_base": float(rng.uniform(0.16, 0.28)),
        "bg_a1": float(rng.uniform(0.04, 0.08)),
        "bg_f1x": float(rng.uniform(0.04, 0.08)),
        "bg_f1y": float(rng.uniform(0.035, 0.07)),
        "bg_a2": float(rng.uniform(0.02, 0.045)),
        "bg_f2": float(rng.uniform(0.15, 0.28)),
        "mortar_x": float(rng.uniform(44.0, 88.0)),
        "mortar_y": float(rng.uniform(36.0, 80.0)),
        "mortar_on": float(rng.uniform(1.5, 3.0)),
        "mortar_dark": float(rng.uniform(0.05, 0.12)),
        "clip_lo": 0.03, "clip_hi": 0.85,
        "bg_rgb": (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])),
        "text_x0": tx0, "text_vx": tvx, "text_y0": ty0, "text_w": tw, "text_h": th,
        "text_margin_v": 0.1 * th, "text_margin_h": 0.1 * tw,
        "glyph_pitch": glyph_pitch, "glyph_on": glyph_pitch * float(rng.uniform(0.33, 0.47)),
        "hbar_pitch": hbar_pitch, "hbar_on": hbar_pitch * float(rng.uniform(0.18, 0.30)),
        "text_plate": _scale((0.04, 0.04, 0.05), 0.7, 1.8),
        "text_glyph": _scale((1.45, 1.35, 1.10), 0.75, 1.35),
        "smoke_x0": sx0, "smoke_y0": sy0, "smoke_vx": svx, "smoke_vy": svy,
        "smoke_rx": srx, "smoke_ry": sry,
        "smoke_alpha": float(rng.uniform(0.36, 0.58)), "smoke_cut": scur,
        "smoke_col": _scale((0.92, 0.95, 1.02), 0.9, 1.1),
        "sparks": sparks, "spark_base_x": sx0, "spark_base_y": sy0,
        "spark_r": float(rng.uniform(3.5, 5.5)),
        "spark_col": _scale((2.2, 1.6, 0.6), 0.75, 1.3),
        "bg_roi": (brx0, brx0 + float(rng.uniform(480.0, 560.0)), bry0, bry0 + float(rng.uniform(280.0, 330.0))),
    }


def _eval_scene(
    x: np.ndarray, y: np.ndarray, frame: int, params: dict[str, Any] | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Analytic HDR linear scene at arbitrary continuous pixel coordinates (in 1080p space)."""
    p = _DEFAULT_GHOST_PARAMS if params is None else params
    # Textured static stone/plaster background with crisp mortar lines
    base = (
        p["bg_base"]
        + p["bg_a1"] * np.sin(x * p["bg_f1x"]) * np.cos(y * p["bg_f1y"])
        + p["bg_a2"] * np.sin((x + y) * p["bg_f2"])
    )
    mortar = (
        (np.mod(x, p["mortar_x"]) < p["mortar_on"]) | (np.mod(y, p["mortar_y"]) < p["mortar_on"])
    ).astype(np.float32)
    bg_l = np.clip(base - p["mortar_dark"] * mortar, p["clip_lo"], p["clip_hi"])
    bg_rgb = p["bg_rgb"]
    rgb = np.stack([bg_l * bg_rgb[0], bg_l * bg_rgb[1], bg_l * bg_rgb[2]], axis=-1).astype(np.float32)

    # Region A (left half): high-contrast scrolling sign bar with crisp vertical glyph stripes (MV=0)
    tx0 = p["text_x0"] + p["text_vx"] * float(frame)
    tx1 = tx0 + p["text_w"]
    ty0 = p["text_y0"]
    ty1 = ty0 + p["text_h"]
    in_text_box = (x >= tx0) & (x < tx1) & (y >= ty0) & (y < ty1)
    local_x = x - tx0
    local_y = y - ty0
    stripe = (
        (np.mod(local_x, p["glyph_pitch"]) < p["glyph_on"])
        & (local_y >= p["text_margin_v"]) & (local_y < p["text_h"] - p["text_margin_v"])
    ) | (
        (np.mod(local_y, p["hbar_pitch"]) < p["hbar_on"])
        & (local_x >= p["text_margin_h"]) & (local_x < p["text_w"] - p["text_margin_h"])
    )
    if np.any(in_text_box):
        # Dark sign plate + bright crisp lettering (high contrast HDR)
        plate = np.array(p["text_plate"], dtype=np.float32)
        glyph = np.array(p["text_glyph"], dtype=np.float32)
        rgb = np.where(in_text_box[..., None], plate, rgb)
        rgb = np.where((in_text_box & stripe)[..., None], glyph, rgb)

    # Region B (right half): drifting semi-transparent smoke puff + bright sparks (MV=0)
    sx = p["smoke_x0"] + p["smoke_vx"] * float(frame)
    sy = p["smoke_y0"] + p["smoke_vy"] * float(frame)
    r2 = ((x - sx) / p["smoke_rx"]) ** 2 + ((y - sy) / p["smoke_ry"]) ** 2
    smoke_alpha = (p["smoke_alpha"] * np.exp(-0.5 * r2)).astype(np.float32)
    smoke_alpha = np.where(r2 < p["smoke_cut"], smoke_alpha, 0.0)
    smoke_col = np.array(p["smoke_col"], dtype=np.float32)
    rgb = rgb * (1.0 - smoke_alpha[..., None]) + smoke_col * smoke_alpha[..., None]

    # 3 bright drifting sparks around the smoke plume
    spark_mask = np.zeros_like(in_text_box)
    spark_col = np.array(p["spark_col"], dtype=np.float32)
    for ox, oy, vx, vy in p["sparks"]:
        px = p["spark_base_x"] + ox + vx * float(frame)
        py = p["spark_base_y"] + oy + vy * float(frame)
        sm = ((x - px) ** 2 + (y - py) ** 2) <= (p["spark_r"] ** 2)
        spark_mask |= sm
        rgb = np.where(sm[..., None], spark_col, rgb)

    # Static background evaluation box (bottom-left, far from text & smoke)
    bx0, bx1, by0, by1 = p["bg_roi"]
    bg_roi = (x >= bx0) & (x < bx1) & (y >= by0) & (y < by1)
    masks = {
        "text_body": in_text_box,
        "smoke_body": (smoke_alpha > 0.12) | spark_mask,
        "bg_roi": bg_roi,
    }
    return rgb, masks


def generate_clip(
    clip_dir: Path, frames: int = 12, rw: int = 1280, rh: int = 720, ow: int = 1920, oh: int = 1080,
    params: dict[str, Any] | None = None,
):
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
        lr_rgb, _ = _eval_scene(rxg + jx, ryg + jy, f, params=params)
        gt_rgb, masks = _eval_scene(oxg, oyg, f, params=params)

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
            with verify_dll.FileLock(lock_file, timeout_s=3600.0):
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _zmv_cache_key(dll_sha: str, env_map: dict[str, str], frames: int, scene_seed: int = 0) -> str:
    payload = {
        "schema": "fsr4_zero_mv_ghost_probe_v1",
        "dll_sha256": dll_sha,
        "env": {k: env_map[k] for k in sorted(env_map)},
        "frames": int(frames),
        "scene_seed": int(scene_seed),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic zero-MV animated-text & translucent-smoke ghosting probe.")
    ap.add_argument("--oracle", type=Path, required=True, help="Path to ffx_oracle.exe")
    ap.add_argument(
        "--leg", action="append", required=True,
        help="Leg spec: NAME=DLL_PATH[::KEY=VAL,KEY=VAL] (repeatable)",
    )
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument(
        "--scene-seed", type=int, default=0,
        help="Seeded probe-scene parameters via scene_params (0 = fixed default scene)",
    )
    ap.add_argument(
        "--lock-file", type=Path, default=verify_dll.default_gpu_lock_path(),
        help="GPU lock held around each oracle run (default: FSR411_GPU_LOCK or %%TEMP%%/fsr4-gpu-benchmark.lock; pass an absolute shared path to serialize across checkouts)",
    )
    ap.add_argument("--cache", type=Path, default=Path("D:/fsr_work/eval_reports/zero_mv_cache.json"))
    ap.add_argument("--cache-mirror", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    cache_path = None if args.no_cache else args.cache
    cache_mirror = None if args.no_cache else args.cache_mirror
    cache: dict[str, Any] = {"schema": "fsr4_zero_mv_cache_v1", "entries": {}}
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                cache = loaded
        except Exception:
            pass
    elif cache_mirror is not None and cache_mirror.is_file():
        try:
            loaded = json.loads(cache_mirror.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                cache = loaded
        except Exception:
            pass

    parsed_legs: list[tuple[str, Path, dict[str, str], str, str]] = []
    sha_memo: dict[str, str] = {}
    for spec in args.leg:
        name, rest = spec.split("=", 1)
        env_map: dict[str, str] = {}
        parts = rest.split("::")
        dll_path = Path(parts[0])
        if len(parts) > 1 and parts[1]:
            for kv in parts[1].split(","):
                k, v = kv.split("=", 1)
                env_map[k.strip()] = v.strip()
        rp = str(dll_path.resolve())
        if rp not in sha_memo:
            sha_memo[rp] = _sha256_file(dll_path)
        ckey = _zmv_cache_key(sha_memo[rp], env_map, args.frames, scene_seed=int(args.scene_seed))
        parsed_legs.append((name, dll_path, env_map, sha_memo[rp], ckey))

    need_gpu = any(
        args.no_cache or args.refresh_cache or (ckey not in cache["entries"])
        for _, _, _, _, ckey in parsed_legs
    )

    tmp_clip: Path | None = None
    gt_frames = None
    mask_frames = None
    try:
        if need_gpu:
            tmp_clip = Path(tempfile.mkdtemp(prefix="zmv_clip_"))
            ghost_params = None if int(args.scene_seed) == 0 else scene_params(int(args.scene_seed))
            gt_frames, mask_frames = generate_clip(tmp_clip, frames=args.frames, params=ghost_params)
        results: dict[str, Any] = {}
        print(f"{'leg':<20} {'text_ghost↓':>12} {'text_hf_rat↑':>13} {'smoke_ghost↓':>13} {'smoke_body↓':>12} {'bg_shim↓':>10} {'badexp':>6}")
        for name, dll_path, env_map, dll_sha, ckey in parsed_legs:
            cached = None if (args.no_cache or args.refresh_cache) else cache["entries"].get(ckey)
            if cached is not None:
                res = cached["metrics"]
                tag = " [cached]"
            else:
                assert tmp_clip is not None and gt_frames is not None and mask_frames is not None
                res = run_dll(args.oracle, dll_path, tmp_clip, args.frames, env_map, gt_frames, mask_frames, args.lock_file)
                tag = ""
                if cache_path is not None:
                    cache["entries"][ckey] = {
                        "leg_name": name,
                        "dll_sha256": dll_sha,
                        "env": {k: env_map[k] for k in sorted(env_map)},
                        "frames": args.frames,
                        "metrics": res,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    _atomic_write_json(cache_path, cache)
                    if cache_mirror is not None:
                        _atomic_write_json(cache_mirror, cache)
            results[name] = res
            print(
                f"{name:<20} {res['text_ghost_mae']:>12.6f} {res['text_body_hf_ratio']:>13.4f} "
                f"{res['smoke_ghost_mae']:>13.6f} {res['smoke_body_mae']:>12.6f} "
                f"{res['bg_idle_shim']:>10.6f} {res['badexp']:>6d}{tag}"
            )
        if args.json_out is not None:
            _atomic_write_json(args.json_out, {
                "schema": "fsr4_zero_mv_ghost_probe_v1",
                "config": {"frames": args.frames, "scene_seed": int(args.scene_seed)},
                "legs": results,
            })
    finally:
        if tmp_clip is not None:
            shutil.rmtree(tmp_clip, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
