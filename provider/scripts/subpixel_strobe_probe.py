#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic 0.5x-render sub-pixel aliasing / strobing probe.

Generates a synthetic sequence of thin HDR stripes, an LED dot-matrix, a
perspective floor grate, and angled louvers rendered at half resolution
(default 960x540 -> 1920x1080) with Halton sub-pixel jitter, runs one or more
FFX provider DLLs via `ffx_oracle.exe`, and scores temporal strobe / aliasing
against analytic ground truth in MuLaw domain:

  - `dt`:   frame-to-frame temporal error (motion-compensated in pan mode).
  - `alt`:  second temporal difference, `0.5*|p_f - 2*p_{f-1} + p_{f-2}|`,
            which is ~1.0 for alternating strobe and ~0.0 for a smooth ramp.
  - `gt`:   MuLaw error and HF sharpness ratio against analytic GT.

Two modes are supported: `static` (zero MV) and `pan` (uniform sub-pixel
camera pan with exact FFX motion vectors).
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
from zero_mv_ghost_probe import (  # noqa: E402
    _atomic_write_json,
    _halton,
    _hf,
    _mulaw,
    _sha256_file,
    encode_r11g11b10,
)

PROBE_SCHEMA = "fsr4_subpixel_strobe_probe_v1"
CACHE_SCHEMA = "fsr4_subpixel_strobe_cache_v1"
HARD_ROIS = ("thin_stripes", "led_matrix", "floor_grate", "angled_louvers")
ALL_ROIS = HARD_ROIS + ("bg_flat",)


def _parse_size(s: str) -> tuple[int, int]:
    try:
        w_s, h_s = s.lower().split("x", 1)
        w, h = int(w_s), int(h_s)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"invalid size {s!r}; expected WxH") from exc
    if w <= 0 or h <= 0 or w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"size {s!r} must be positive even integers")
    return w, h


def _validate_dims(rw: int, rh: int, ow: int, oh: int) -> None:
    for name, val in (("rw", rw), ("rh", rh), ("ow", ow), ("oh", oh)):
        if not isinstance(val, (int, np.integer)) or int(val) <= 0 or int(val) % 2 != 0:
            raise ValueError(f"{name} must be a positive even integer, got {val!r}")


def _validate_timeline(frames: int, eval_start: int) -> None:
    if eval_start < 2:
        raise ValueError(f"eval_start must be >= 2, got {eval_start}")
    if frames <= eval_start:
        raise ValueError(f"frames ({frames}) must be > eval_start ({eval_start})")


def _eval_scene(
    x: np.ndarray,
    y: np.ndarray,
    frame: int,
    ow: int,
    oh: int,
    vx: float = 0.0,
    vy: float = 0.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Analytic HDR linear scene + ROI masks at continuous output-space coords."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    u = x - np.float32(vx * frame)
    v = y - np.float32(vy * frame)

    # Background: calm matte textured plaster.
    base = 0.16 + 0.03 * np.sin(u * 0.04) * np.cos(v * 0.035)
    rgb = np.stack([base * 1.02, base * 0.98, base * 0.92], axis=-1).astype(np.float32)

    # 1. thin_stripes: top-left box, dark plate + thin HDR yellow horizontal bars.
    ts_u0, ts_u1 = 0.06 * ow, 0.44 * ow
    ts_v0, ts_v1 = 0.10 * oh, 0.38 * oh
    in_ts = (u >= ts_u0) & (u < ts_u1) & (v >= ts_v0) & (v < ts_v1)
    rgb = np.where(in_ts[..., None], np.array([0.03, 0.03, 0.04], dtype=np.float32), rgb)
    ts_stripe = np.mod(v, 4.0) < 1.2
    rgb = np.where(
        (in_ts & ts_stripe)[..., None],
        np.array([2.8, 2.2, 0.2], dtype=np.float32),
        rgb,
    )

    # 2. led_matrix: top-right box, green dot-matrix left + red scanline bars right.
    led_u0, led_u1 = 0.56 * ow, 0.94 * ow
    led_v0, led_v1 = 0.10 * oh, 0.38 * oh
    in_led = (u >= led_u0) & (u < led_u1) & (v >= led_v0) & (v < led_v1)
    rgb = np.where(in_led[..., None], np.array([0.02, 0.02, 0.025], dtype=np.float32), rgb)
    u_mid_led = 0.5 * (led_u0 + led_u1)
    in_led_left = in_led & (u < u_mid_led)
    in_led_right = in_led & (u >= u_mid_led)
    dot = (np.mod(u, 3.0) < 1.2) & (np.mod(v, 3.0) < 1.2)
    rgb = np.where(
        (in_led_left & dot)[..., None],
        np.array([0.15, 3.2, 1.4], dtype=np.float32),
        rgb,
    )
    bars = (np.mod(v, 3.5) < 1.2) & (np.mod(u, 24.0) < 20.0)
    rgb = np.where(
        (in_led_right & bars)[..., None],
        np.array([3.5, 0.25, 0.15], dtype=np.float32),
        rgb,
    )

    # 3. floor_grate: bottom-left box, perspective-foreshortened metallic grid.
    fg_u0, fg_u1 = 0.06 * ow, 0.44 * ow
    fg_v0, fg_v1 = 0.54 * oh, 0.88 * oh
    in_fg = (u >= fg_u0) & (u < fg_u1) & (v >= fg_v0) & (v < fg_v1)
    rgb = np.where(in_fg[..., None], np.array([0.04, 0.045, 0.055], dtype=np.float32), rgb)
    t = np.clip((v - fg_v0) / max(fg_v1 - fg_v0, 1e-6), 0.0, 1.0)
    p_v = 1.0 / (0.18 + 0.82 * t)
    u_mid_fg = 0.5 * (fg_u0 + fg_u1)
    h_bars = np.mod(p_v * 4.5, 1.0) < 0.35
    v_bars = np.mod((u - u_mid_fg) * (0.15 + 0.35 * (1.0 - t)), 1.0) < 0.28
    ribs = h_bars | v_bars
    bu = (u - fg_u0) / max(fg_u1 - fg_u0, 1e-6)
    refl = np.where(
        (bu < 1.0 / 3.0)[..., None],
        np.array([0.3, 2.8, 3.2], dtype=np.float32),
        np.where(
            (bu < 2.0 / 3.0)[..., None],
            np.array([3.2, 0.4, 0.3], dtype=np.float32),
            np.array([3.0, 3.0, 3.0], dtype=np.float32),
        ),
    )
    atten = (1.0 - 0.3 * t)[..., None]
    rgb = np.where((in_fg & ribs)[..., None], refl * atten, rgb)

    # 4. angled_louvers: bottom-right box, ~20 deg off horizontal slats.
    al_u0, al_u1 = 0.56 * ow, 0.94 * ow
    al_v0, al_v1 = 0.54 * oh, 0.88 * oh
    in_al = (u >= al_u0) & (u < al_u1) & (v >= al_v0) & (v < al_v1)
    rgb = np.where(in_al[..., None], np.array([0.03, 0.09, 0.06], dtype=np.float32), rgb)
    ang = np.deg2rad(20.0)
    cos_a = np.float32(np.cos(ang))
    sin_a = np.float32(np.sin(ang))
    s = v * cos_a - u * sin_a
    rgb = np.where(
        (in_al & (np.mod(s, 4.2) < 1.1))[..., None],
        np.array([0.25, 1.3, 0.85], dtype=np.float32),
        rgb,
    )

    # 5. bg_flat: unmodified plaster control strip between top and bottom rows.
    bg_u0, bg_u1 = 0.15 * ow, 0.85 * ow
    bg_v0, bg_v1 = 0.42 * oh, 0.50 * oh
    in_bg = (u >= bg_u0) & (u < bg_u1) & (v >= bg_v0) & (v < bg_v1)

    screen_ok = (x >= 4.0) & (x <= ow - 5.0) & (y >= 4.0) & (y <= oh - 5.0)
    masks = {
        "thin_stripes": in_ts & screen_ok,
        "led_matrix": in_led & screen_ok,
        "floor_grate": in_fg & screen_ok,
        "angled_louvers": in_al & screen_ok,
        "bg_flat": in_bg & screen_ok,
    }
    return rgb, masks


def generate_clip(
    clip_dir: Path,
    frames: int = 24,
    rw: int = 960,
    rh: int = 540,
    ow: int = 1920,
    oh: int = 1080,
    vx: float = 0.0,
    vy: float = 0.0,
) -> tuple[list[np.ndarray], list[dict[str, np.ndarray]]]:
    """Write fNN_{color,depth,mv}.bin at render res + return analytic GT & masks."""
    _validate_dims(rw, rh, ow, oh)
    if frames <= 0:
        raise ValueError(f"frames must be positive, got {frames}")
    clip_dir.mkdir(parents=True, exist_ok=True)

    ox = np.arange(ow, dtype=np.float32) + 0.5
    oy = np.arange(oh, dtype=np.float32) + 0.5
    oxg, oyg = np.meshgrid(ox, oy)

    sx = float(ow) / float(rw)
    sy = float(oh) / float(rh)
    rx = (np.arange(rw, dtype=np.float32) + 0.5) * sx
    ry = (np.arange(rh, dtype=np.float32) + 0.5) * sy
    rxg, ryg = np.meshgrid(rx, ry)

    depth_const = np.full((rh, rw), 0.5, dtype=np.float32)
    if vx == 0.0 and vy == 0.0:
        mv = np.zeros((rh, rw, 2), dtype=np.float16)
    else:
        mv_u = -float(vx) / float(ow)
        mv_v = -float(vy) / float(oh)
        mv = np.full((rh, rw, 2), [mv_u, mv_v], dtype=np.float16)

    gt_frames: list[np.ndarray] = []
    mask_frames: list[dict[str, np.ndarray]] = []
    for f in range(frames):
        jx = -(_halton(f + 1, 2) - 0.5) * sx
        jy = -(_halton(f + 1, 3) - 0.5) * sy
        lr_rgb, _ = _eval_scene(rxg + jx, ryg + jy, f, ow, oh, vx, vy)
        gt_rgb, masks = _eval_scene(oxg, oyg, f, ow, oh, vx, vy)

        encode_r11g11b10(lr_rgb).tofile(clip_dir / f"f{f:02d}_color.bin")
        depth_const.tofile(clip_dir / f"f{f:02d}_depth.bin")
        mv.tofile(clip_dir / f"f{f:02d}_mv.bin")
        gt_frames.append(gt_rgb)
        mask_frames.append(masks)

    return gt_frames, mask_frames


def _pan_mv_uv(oh: int, ow: int, vx: float, vy: float) -> np.ndarray:
    mv_u = -float(vx) / float(ow)
    mv_v = -float(vy) / float(oh)
    return np.full((oh, ow, 2), [mv_u, mv_v], dtype=np.float16).astype(np.float32)


def score_outputs(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    mask_frames: list[dict[str, np.ndarray]],
    eval_start: int = 8,
    mv_uv: np.ndarray | None = None,
) -> dict[str, Any]:
    n = len(pred_frames)
    if len(gt_frames) != n or len(mask_frames) != n:
        raise ValueError("pred_frames, gt_frames, mask_frames must have equal length")
    _validate_timeline(n, eval_start)

    p_mu = [_mulaw(np.asarray(p, dtype=np.float32)) for p in pred_frames]
    g_mu = [_mulaw(np.asarray(g, dtype=np.float32)) for g in gt_frames]
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    oh, ow = p_mu[0].shape[:2]
    use_pan = mv_uv is not None
    if use_pan:
        mv = np.asarray(mv_uv, dtype=np.float32)
        if mv.shape != (oh, ow, 2):
            raise ValueError("mv_uv must have shape (oh, ow, 2)")

    keys = ("dt_mean", "dt_p99", "alt_mean", "alt_p99", "gt_mae", "hf_ratio")
    stats: dict[str, dict[str, list[float]]] = {
        r: {k: [] for k in keys} for r in ALL_ROIS
    }

    for f in range(eval_start, n):
        if use_pan:
            p1, valid1 = verify_dll.warp_bilinear(p_mu[f - 1], mv)
            p0, valid0 = verify_dll.warp_bilinear(p_mu[f - 2], 2.0 * mv)
            valid = valid1 & valid0
        else:
            p1 = p_mu[f - 1]
            p0 = p_mu[f - 2]
            valid = np.ones((oh, ow), dtype=bool)

        dt = np.abs(p_mu[f] - p1).mean(axis=-1)
        alt = (0.5 * np.abs(p_mu[f] - 2.0 * p1 + p0)).mean(axis=-1)
        gt_err = np.abs(p_mu[f] - g_mu[f]).mean(axis=-1)

        p_luma = p_mu[f] @ luma_w
        g_luma = g_mu[f] @ luma_w

        for r in ALL_ROIS:
            mask = mask_frames[f][r] & valid
            if not np.any(mask):
                continue
            st = stats[r]
            st["dt_mean"].append(float(dt[mask].mean()))
            st["dt_p99"].append(float(np.percentile(dt[mask], 99)))
            st["alt_mean"].append(float(alt[mask].mean()))
            st["alt_p99"].append(float(np.percentile(alt[mask], 99)))
            st["gt_mae"].append(float(gt_err[mask].mean()))
            gt_hf = _hf(g_luma, mask)
            if gt_hf > 1e-6:
                st["hf_ratio"].append(_hf(p_luma, mask) / gt_hf)

    def _avg(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    rois: dict[str, dict[str, float]] = {}
    for r in ALL_ROIS:
        st = stats[r]
        rois[r] = {
            "dt_mean": round(_avg(st["dt_mean"]), 6),
            "dt_p99": round(_avg(st["dt_p99"]), 6),
            "alt_strobe_mean": round(_avg(st["alt_mean"]), 6),
            "alt_strobe_p99": round(_avg(st["alt_p99"]), 6),
            "gt_mae": round(_avg(st["gt_mae"]), 6),
            "gt_hf_ratio": round(_avg(st["hf_ratio"]), 4),
        }

    hard = [rois[r] for r in HARD_ROIS]
    return {
        "rois": rois,
        "worst_alt_p99": round(max(x["alt_strobe_p99"] for x in hard), 6),
        "hard_alt_p99_mean": round(_avg([x["alt_strobe_p99"] for x in hard]), 6),
        "hard_dt_p99_mean": round(_avg([x["dt_p99"] for x in hard]), 6),
        "hard_gt_mae_mean": round(_avg([x["gt_mae"] for x in hard]), 6),
        "hard_gt_hf_ratio": round(_avg([x["gt_hf_ratio"] for x in hard]), 4),
        "bg_dt_mean": rois["bg_flat"]["dt_mean"],
    }


def run_dll(
    oracle: Path,
    dll: Path,
    clip_dir: Path,
    rw: int,
    rh: int,
    ow: int,
    oh: int,
    frames: int,
    eval_start: int,
    env_overrides: dict[str, str],
    gt_frames: list[np.ndarray],
    mask_frames: list[dict[str, np.ndarray]],
    mv_uv: np.ndarray | None,
    lock_file: Path | None,
) -> dict[str, Any]:
    tmp_dump = Path(tempfile.mkdtemp(prefix="ssp_dump_"))
    try:
        env = dict(os.environ)
        env.update(env_overrides)
        cmd = [
            str(oracle), "--dll", str(dll),
            "--render", f"{rw}x{rh}", "--output", f"{ow}x{oh}",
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
            verify_dll.decode_r11g11b10((tmp_dump / f"primary_f{f:02d}.bin").read_bytes(), ow, oh)
            for f in range(frames)
        ]
        badexp = sum(int(fr.get("badexp") or 0) for fr in (j.get("frames") or []))
        metrics = score_outputs(preds, gt_frames, mask_frames, eval_start=eval_start, mv_uv=mv_uv)
        metrics["badexp"] = badexp
        return metrics
    finally:
        shutil.rmtree(tmp_dump, ignore_errors=True)


def _cache_key(
    dll_sha: str,
    env_map: dict[str, str],
    render: tuple[int, int],
    output: tuple[int, int],
    frames: int,
    eval_start: int,
    mode: str,
    pan_vx: float,
    pan_vy: float,
) -> str:
    payload = {
        "schema": PROBE_SCHEMA,
        "dll_sha256": dll_sha,
        "env": {k: env_map[k] for k in sorted(env_map)},
        "render": [int(render[0]), int(render[1])],
        "output": [int(output[0]), int(output[1])],
        "frames": int(frames),
        "eval_start": int(eval_start),
        "mode": mode,
        "pan_vx": float(pan_vx),
        "pan_vy": float(pan_vy),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic 0.5x-render sub-pixel aliasing / strobing probe.")
    ap.add_argument("--oracle", type=Path, required=True, help="Path to ffx_oracle.exe")
    ap.add_argument(
        "--leg", action="append", required=True,
        help="Leg spec: NAME=DLL_PATH[::KEY=VAL,KEY=VAL] (repeatable)",
    )
    ap.add_argument("--render", default="960x540", help="Render resolution WxH (default 960x540)")
    ap.add_argument("--output", default="1920x1080", help="Output resolution WxH (default 1920x1080)")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--eval-start", type=int, default=8)
    ap.add_argument("--mode", choices=("both", "static", "pan"), default="both")
    ap.add_argument("--pan-vx", type=float, default=0.35, help="Pan velocity X (output px/frame)")
    ap.add_argument("--pan-vy", type=float, default=0.0, help="Pan velocity Y (output px/frame)")
    ap.add_argument("--lock-file", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path("D:/fsr_work/eval_reports/subpixel_strobe_cache.json"))
    ap.add_argument("--cache-mirror", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    rw, rh = _parse_size(args.render)
    ow, oh = _parse_size(args.output)
    _validate_timeline(args.frames, args.eval_start)
    modes = ["static", "pan"] if args.mode == "both" else [args.mode]

    cache_path = None if args.no_cache else args.cache
    cache_mirror = None if args.no_cache else args.cache_mirror
    cache: dict[str, Any] = {"schema": CACHE_SCHEMA, "entries": {}}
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
        ckey = _cache_key(
            sha_memo[rp], env_map,
            (rw, rh), (ow, oh),
            args.frames, args.eval_start,
            args.mode, args.pan_vx, args.pan_vy,
        )
        parsed_legs.append((name, dll_path, env_map, sha_memo[rp], ckey))

    def _cached_for(ckey: str) -> dict[str, Any] | None:
        if args.no_cache or args.refresh_cache:
            return None
        entry = cache["entries"].get(ckey)
        if not isinstance(entry, dict):
            return None
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict) or any(m not in metrics for m in modes):
            return None
        return metrics

    need_gpu = any(_cached_for(ckey) is None for _, _, _, _, ckey in parsed_legs)

    tmp_clips: list[Path] = []
    clips: dict[str, tuple[Path, list[np.ndarray], list[dict[str, np.ndarray]], np.ndarray | None]] = {}
    try:
        if need_gpu:
            for mode_name in modes:
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"ssp_clip_{mode_name}_"))
                tmp_clips.append(tmp_dir)
                vx, vy = (0.0, 0.0) if mode_name == "static" else (args.pan_vx, args.pan_vy)
                gt, masks = generate_clip(
                    tmp_dir, frames=args.frames, rw=rw, rh=rh, ow=ow, oh=oh, vx=vx, vy=vy
                )
                mv_uv = None if mode_name == "static" else _pan_mv_uv(oh, ow, vx, vy)
                clips[mode_name] = (tmp_dir, gt, masks, mv_uv)

        results: dict[str, Any] = {}
        print(
            f"{'leg':<20} {'mode':<6} {'worst_alt99↓':>12} {'stripes_a99↓':>13} "
            f"{'led_a99↓':>9} {'grate_a99↓':>11} {'louver_a99↓':>12} {'bg_dt↓':>9} "
            f"{'hard_hf':>8} {'gt_mae↓':>9} {'badexp':>6}",
            flush=True,
        )
        for name, dll_path, env_map, dll_sha, ckey in parsed_legs:
            cached = _cached_for(ckey)
            if cached is not None:
                res_by_mode = cached
                tag = " [cached]"
            else:
                res_by_mode = {}
                for mode_name in modes:
                    tmp_dir, gt, masks, mv_uv = clips[mode_name]
                    res_by_mode[mode_name] = run_dll(
                        args.oracle, dll_path, tmp_dir, rw, rh, ow, oh,
                        args.frames, args.eval_start, env_map, gt, masks, mv_uv,
                        args.lock_file,
                    )
                tag = ""
                if cache_path is not None:
                    cache["entries"][ckey] = {
                        "leg_name": name,
                        "dll_sha256": dll_sha,
                        "env": {k: env_map[k] for k in sorted(env_map)},
                        "config": {
                            "render": [rw, rh],
                            "output": [ow, oh],
                            "frames": args.frames,
                            "eval_start": args.eval_start,
                            "mode": args.mode,
                            "pan_vx": args.pan_vx,
                            "pan_vy": args.pan_vy,
                        },
                        "metrics": res_by_mode,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    _atomic_write_json(cache_path, cache)
                    if cache_mirror is not None:
                        _atomic_write_json(cache_mirror, cache)
            results[name] = res_by_mode
            for mode_name in modes:
                m = res_by_mode[mode_name]
                rois = m["rois"]
                print(
                    f"{name:<20} {mode_name:<6} {m['worst_alt_p99']:>12.6f} "
                    f"{rois['thin_stripes']['alt_strobe_p99']:>13.6f} "
                    f"{rois['led_matrix']['alt_strobe_p99']:>9.6f} "
                    f"{rois['floor_grate']['alt_strobe_p99']:>11.6f} "
                    f"{rois['angled_louvers']['alt_strobe_p99']:>12.6f} "
                    f"{m['bg_dt_mean']:>9.6f} {m['hard_gt_hf_ratio']:>8.4f} "
                    f"{m['hard_gt_mae_mean']:>9.6f} {m['badexp']:>6d}{tag}",
                    flush=True,
                )

        if args.json_out is not None:
            _atomic_write_json(args.json_out, {
                "schema": PROBE_SCHEMA,
                "config": {
                    "render": [rw, rh],
                    "output": [ow, oh],
                    "frames": args.frames,
                    "eval_start": args.eval_start,
                    "mode": args.mode,
                    "pan_vx": args.pan_vx,
                    "pan_vy": args.pan_vy,
                },
                "legs": results,
            })
    finally:
        for tmp_dir in tmp_clips:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
