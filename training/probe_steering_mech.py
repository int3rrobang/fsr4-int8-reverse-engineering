#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Mechanistic steering-head probe + causal block-transplant diagnostics for FSR 4.1.2 Lite.

Answers two questions on the v2 subpixel-strobe probe ROIs (static mode):
  1. Which `post_ct2d` head(s) (`corr, sfx, sfy, bf, rec0..3`) oscillate in
     run12/run13 on `thin_stripes` / `led_matrix`, and which semantic block gives
     run13 its `floor_grate` win over run9/run10/run11.
  2. Which layer blocks causally drive each axis, via single-block transplants
     between the FP32 EMA checkpoints (`run13`, `run11`, `run9`, `run10`), plus
     the raw FP32 50/50 `run9+run10` reference.

Scene/metric semantics match `public/provider/scripts/subpixel_strobe_probe.py`:
  - `edge_patterns.eval_probe_scene` at 0.5x render res with Halton(2,3) jitter,
    LR quantized to R11G11B10, GT supersampled `ss=4`;
  - MuLaw `dt`, `alt_strobe` (`0.5*|p_t - 2*p_{t-1} + p_{t-2}|`), `gt_mae`,
    `gt_hf_ratio`, `hard_joint_p99` on the 4 hard ROIs (+ `bg_flat`).

`edge_patterns.py` defines all pattern pitches in *output pixels* and ROI boxes
as fractions of `(ow, oh)`, so a compact 384x216 canvas preserves exact pixel-pitch
geometry while running in seconds on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve()
TRAINING_DIR = HERE.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import edge_patterns as EP  # noqa: E402
from lite_model import LiteArchConfig, LiteUpscaler  # noqa: E402
from t18_io import load_t18_bytes  # noqa: E402

# --- shared-contract paths ---------------------------------------------------------
STOCK_DLL = Path("D:/fsr_work/v2_fastgrid2160/amd_fidelityfx_upscaler_dx12.dll")
REF_DLL = Path("G:/My Drive/fsr4_cache/models/v011_fp32/amd_fidelityfx_upscaler_dx12.dll")
RUN_DIRS: Dict[str, Path] = {
    "run9": Path("G:/My Drive/fsr4_checkpoints/v2_run9_s2rhdr_sharp_t12"),
    "run10": Path("G:/My Drive/fsr4_checkpoints/v2_run10_teacher_hfe_t12"),
    "run11": Path("D:/fsr_work/training_runs/v2_run11_exactreset_t12"),
    "run12": Path("D:/fsr_work/training_runs/v2_run12_teacher_distill"),
    "run13": Path("G:/My Drive/fsr4_checkpoints/v2_run13_teacher_distill"),
}

HARD_ROIS = ("thin_stripes", "led_matrix", "floor_grate", "angled_louvers")
ALL_ROIS = HARD_ROIS + ("bg_flat",)
HEADS = ("corr", "sfx", "sfy", "bf", "rec0", "rec1", "rec2", "rec3")
LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# `post_ct2d` output-channel layout: (4 subpixels, 8 out, 16 in)
POST_HEAD_CHANNELS: Dict[str, Tuple[int, ...]] = {
    "bf": (3,),
    "sfx_sfy": (1, 2),
    "rec": (4, 5, 6, 7),
}
POST_TRUNK_NAMES = ("post_dw", "post_pw1", "post_pw2")
FINE_NAMES = ("pre_stem", "p1_dw", "p1_pw1", "p1_pw2", "p1_ds")
COARSE_NAMES = ("p2_s1", "p2_pw1", "p2_pw2", "p3_s1", "p3_pw1", "p3_pw2", "p3_ct2d")


# --- probe scene + metric helpers (verbatim probe semantics) -----------------------
def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    while index > 0:
        f /= float(base)
        r += f * float(index % base)
        index //= base
    return r


def _mulaw(x: np.ndarray) -> np.ndarray:
    return np.log1p(150.0 * np.maximum(x, 0.0)) * (1.0 / np.log(151.0))


def _hf(luma: np.ndarray, mask: np.ndarray) -> float:
    lap = np.abs(
        4.0 * luma[1:-1, 1:-1]
        - luma[:-2, 1:-1]
        - luma[2:, 1:-1]
        - luma[1:-1, :-2]
        - luma[1:-1, 2:]
    )
    m = mask[1:-1, 1:-1]
    if not np.any(m):
        return 0.0
    return float(lap[m].mean())


def _encode_r11g11b10(rgb: np.ndarray) -> np.ndarray:
    """Vectorized float32 (H, W, 3) -> uint32 R11G11B10_FLOAT (probe input format)."""
    rgb = np.clip(
        np.nan_to_num(rgb, nan=0.0, posinf=65000.0, neginf=0.0), 0.0, 65000.0
    ).astype(np.float32)

    def pack_ch(x: np.ndarray, mant_bits: int) -> np.ndarray:
        bits = x.view(np.uint32)
        exp32 = ((bits >> 23) & 0xFF).astype(np.int32)
        mant32 = bits & 0x7FFFFF
        exp = exp32 - 127 + 15
        out = np.zeros_like(bits)
        norm = (exp >= 1) & (exp <= 30)
        shift = 23 - mant_bits
        m_round = (mant32 + (1 << (shift - 1))) >> shift
        carry = m_round >= (1 << mant_bits)
        exp_n = np.where(carry, exp + 1, exp)
        m_n = np.where(carry, 0, m_round)
        norm_ok = norm & (exp_n <= 30)
        out = np.where(
            norm_ok,
            (exp_n.astype(np.uint32) << np.uint32(mant_bits)) | m_n.astype(np.uint32),
            out,
        )
        ovf = (exp >= 31) | (norm & (exp_n >= 31))
        max_fin = (30 << mant_bits) | ((1 << mant_bits) - 1)
        out = np.where(ovf, np.uint32(max_fin), out)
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


def _decode_r11g11b10(u32: np.ndarray) -> np.ndarray:
    """Decode packed DXGI_FORMAT_R11G11B10_FLOAT uint32 -> float32 (..., 3)."""

    def decode_chan(bits: np.ndarray, mbits: int) -> np.ndarray:
        exp = (bits >> np.uint32(mbits)) & np.uint32(0x1F)
        mant = bits & np.uint32((1 << mbits) - 1)
        out = np.empty(bits.shape, dtype=np.float32)
        sub = exp == 0
        out[sub] = (mant[sub].astype(np.float32) / float(1 << mbits)) * (2.0 ** -14)
        norm = ~sub
        out[norm] = (
            1.0 + mant[norm].astype(np.float32) / float(1 << mbits)
        ) * np.exp2(exp[norm].astype(np.float32) - 15.0)
        return out

    r = decode_chan(u32 & np.uint32(0x7FF), 6)
    g = decode_chan((u32 >> np.uint32(11)) & np.uint32(0x7FF), 6)
    b = decode_chan((u32 >> np.uint32(22)) & np.uint32(0x3FF), 5)
    return np.stack([r, g, b], axis=-1)


def build_probe_clip(
    ow: int, oh: int, frames: int
) -> Tuple[torch.Tensor, List[np.ndarray], List[Dict[str, np.ndarray]], torch.Tensor]:
    """Build static-mode probe clip matching `subpixel_strobe_probe.generate_clip`.

    LR frames are sampled analytically at `(ix+0.5)*scale + jx` with
    `jx = -(halton(f+1, 2)-0.5)*scale_x`, then quantized to R11G11B10 (the format
    the probe oracle reads). GT/masks are supersampled `ss=4`; static-mode GT is
    frame-independent, so it is evaluated once.
    """
    rw, rh = ow // 2, oh // 2
    sx = float(ow) / float(rw)
    sy = float(oh) / float(rh)
    ox = np.arange(ow, dtype=np.float32) + 0.5
    oy = np.arange(oh, dtype=np.float32) + 0.5
    rx = (np.arange(rw, dtype=np.float32) + 0.5) * sx
    ry = (np.arange(rh, dtype=np.float32) + 0.5) * sy

    gt0, masks0 = EP.eval_probe_scene(ox, oy, ow=ow, oh=oh, frame=0, ss=4)
    gt_frames = [gt0] * frames
    mask_frames = [masks0] * frames

    lr_frames: List[np.ndarray] = []
    jitters: List[Tuple[float, float]] = []
    for f in range(frames):
        h2 = _halton(f + 1, 2) - 0.5
        h3 = _halton(f + 1, 3) - 0.5
        jx_out = -h2 * sx
        jy_out = -h3 * sy
        lr_rgb, _ = EP.eval_probe_scene(
            rx + jx_out, ry + jy_out, ow=ow, oh=oh, frame=f, ss=1
        )
        lr_q = _decode_r11g11b10(_encode_r11g11b10(lr_rgb))
        lr_frames.append(lr_q)
        # Model PRE/POST jitter is in LR pixels and aligns the LR grid rendered at
        # `(ix+0.5)*scale + jx_out`: jit = -jx_out/scale = +(halton-0.5).
        jitters.append((-jx_out / sx, -jy_out / sy))

    lr_t = torch.from_numpy(np.stack(lr_frames)).permute(0, 3, 1, 2).contiguous()
    jit_t = torch.tensor(jitters, dtype=torch.float32)
    return lr_t, gt_frames, mask_frames, jit_t


# --- metrics ----------------------------------------------------------------------
def _avg(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _score_outputs(
    preds: List[np.ndarray],
    gt_frames: List[np.ndarray],
    mask_frames: List[Dict[str, np.ndarray]],
    eval_start: int,
) -> Dict[str, Any]:
    """Static-mode scoring identical to `subpixel_strobe_probe.score_outputs`."""
    n = len(preds)
    p_mu = [_mulaw(np.asarray(p, dtype=np.float32)) for p in preds]
    g_mu = [_mulaw(np.asarray(g, dtype=np.float32)) for g in gt_frames]
    keys = ("dt_mean", "dt_p99", "alt_mean", "alt_p99", "gt_mae", "hf_ratio")
    stats: Dict[str, Dict[str, List[float]]] = {
        r: {k: [] for k in keys} for r in ALL_ROIS
    }
    for f in range(eval_start, n):
        p1, p0 = p_mu[f - 1], p_mu[f - 2]
        dt = np.abs(p_mu[f] - p1).mean(axis=-1)
        alt = 0.5 * np.abs(p_mu[f] - 2.0 * p1 + p0).mean(axis=-1)
        gt_err = np.abs(p_mu[f] - g_mu[f]).mean(axis=-1)
        p_luma = p_mu[f] @ LUMA_W
        g_luma = g_mu[f] @ LUMA_W
        for r in ALL_ROIS:
            mask = mask_frames[f][r]
            if not np.any(mask):
                continue
            st = stats[r]
            st["dt_mean"].append(float(dt[mask].mean()))
            st["dt_p99"].append(float(np.percentile(dt[mask], 99)))
            st["alt_mean"].append(float(alt[mask].mean()))
            st["alt_p99"].append(float(np.percentile(alt[mask], 99)))
            st["gt_mae"].append(float(gt_err[mask].mean()))
            gt_hf = _hf(g_luma, mask)
            if gt_hf > 1e-4:
                st["hf_ratio"].append(_hf(p_luma, mask) / gt_hf)

    rois: Dict[str, Dict[str, float]] = {}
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
        rois[r]["alt_hf_ratio"] = round(
            rois[r]["alt_strobe_p99"] / max(rois[r]["gt_hf_ratio"], 0.25), 6
        )

    hard = [rois[r] for r in HARD_ROIS]
    joint = [x["alt_hf_ratio"] for x in hard]
    return {
        "rois": rois,
        "worst_alt_p99": round(max(x["alt_strobe_p99"] for x in hard), 6),
        "hard_joint_p99": round(max(joint), 6),
        "hard_alt_p99_mean": round(_avg([x["alt_strobe_p99"] for x in hard]), 6),
        "hard_dt_p99_mean": round(_avg([x["dt_p99"] for x in hard]), 6),
        "hard_gt_mae_mean": round(_avg([x["gt_mae"] for x in hard]), 6),
        "hard_gt_hf_ratio": round(_avg([x["gt_hf_ratio"] for x in hard]), 4),
        "bg_dt_mean": rois["bg_flat"]["dt_mean"],
    }


def _mask_at(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask
    h, w = shape
    if mask.shape == (h * 2, w * 2):
        # `rec_grid` runs at half output res in stride05 + rec_grid=half.
        return mask[0::2, 0::2]
    if mask.shape == (h * 2 + 1, w * 2) or mask.shape == (h * 2, w * 2 + 1):
        # Odd output dims lose one row/col in the stride05 stem crop; nearest
        # resample keeps ROI membership aligned without assuming exact 2x.
        ys = np.minimum((np.arange(h) * mask.shape[0]) // h, mask.shape[0] - 1)
        xs = np.minimum((np.arange(w) * mask.shape[1]) // w, mask.shape[1] - 1)
        return mask[np.ix_(ys, xs)]
    raise ValueError(f"mask shape {mask.shape} incompatible with head shape {shape}")


def _head_telemetry(
    steer_list: List[np.ndarray],
    rec_list: List[np.ndarray],
    mask_frames: List[Dict[str, np.ndarray]],
    eval_start: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Spatial + temporal telemetry for all 8 `post_ct2d` heads, per ROI.

    `steer` supplies corr/sfx/sfy/bf (full output res); `recurrent` supplies
    rec0..3 (half res in fast_grid_v2, full res in default_1x). All stats use
    settled frames `f >= eval_start`:
      - spatial mean/std: mean over settled frames of per-frame ROI stats;
      - dt: `|x_t - x_{t-1}|`, alt: `0.5*|x_t - 2*x_{t-1} + x_{t-2}|`;
        per-frame ROI mean / p99, averaged over settled frames.
    """
    steer = np.stack(steer_list, axis=0)  # (T, 4, oh, ow)
    rec = np.stack(rec_list, axis=0)      # (T, 4, rec_h, rec_w)
    arrays = [steer[:, i] for i in range(4)] + [rec[:, i] for i in range(4)]
    n = steer.shape[0]

    out: Dict[str, Dict[str, Dict[str, float]]] = {
        roi: {h: {} for h in HEADS} for roi in ALL_ROIS
    }
    for head, arr in zip(HEADS, arrays):
        h_c, w_c = arr.shape[1], arr.shape[2]
        acc = {
            roi: {
                "mean": [], "std": [], "dt_mean": [], "dt_p99": [],
                "alt_mean": [], "alt_p99": [],
            }
            for roi in ALL_ROIS
        }
        for f in range(eval_start, n):
            x = arr[f]
            dt = np.abs(x - arr[f - 1])
            alt = 0.5 * np.abs(x - 2.0 * arr[f - 1] + arr[f - 2])
            for roi in ALL_ROIS:
                m = _mask_at(mask_frames[f][roi], (h_c, w_c))
                if not np.any(m):
                    continue
                v = x[m]
                dtv = dt[m]
                altv = alt[m]
                a = acc[roi]
                a["mean"].append(float(v.mean()))
                a["std"].append(float(v.std()))
                a["dt_mean"].append(float(dtv.mean()))
                a["dt_p99"].append(float(np.percentile(dtv, 99)))
                a["alt_mean"].append(float(altv.mean()))
                a["alt_p99"].append(float(np.percentile(altv, 99)))
        for roi in ALL_ROIS:
            a = acc[roi]
            out[roi][head] = {
                "mean": round(_avg(a["mean"]), 6),
                "std": round(_avg(a["std"]), 6),
                "dt_mean": round(_avg(a["dt_mean"]), 6),
                "dt_p99": round(_avg(a["dt_p99"]), 6),
                "alt_mean": round(_avg(a["alt_mean"]), 6),
                "alt_p99": round(_avg(a["alt_p99"]), 6),
            }
    return out


# --- model evaluation -------------------------------------------------------------
def evaluate_model(
    model: LiteUpscaler,
    cfg: LiteArchConfig,
    lr_t: torch.Tensor,
    gt_frames: List[np.ndarray],
    mask_frames: List[Dict[str, np.ndarray]],
    jit_t: torch.Tensor,
    out_hw: Tuple[int, int],
    eval_start: int,
) -> Dict[str, Any]:
    oh, ow = out_hw
    n, _, rh, rw = lr_t.shape
    rec_h = oh // 2 if (cfg.rec_grid == "half" and cfg.grid_mode == "stride05") else oh
    rec_w = ow // 2 if (cfg.rec_grid == "half" and cfg.grid_mode == "stride05") else ow
    history = torch.zeros(1, 3, oh, ow, dtype=torch.float32)
    recurrent = torch.zeros(1, 4, rec_h, rec_w, dtype=torch.float32)
    depth = torch.full((1, 1, rh, rw), 0.5, dtype=torch.float32)
    mv = torch.zeros((1, 2, rh, rw), dtype=torch.float32)

    model.eval()
    preds: List[np.ndarray] = []
    steers: List[np.ndarray] = []
    recs: List[np.ndarray] = []
    with torch.no_grad():
        for f in range(n):
            out = model.forward_frame(
                lr_t[f : f + 1],
                depth,
                mv,
                history,
                recurrent,
                out_hw=out_hw,
                jitter=jit_t[f : f + 1],
                reset=(f == 0),
            )
            history = out["history"]
            recurrent = out["recurrent"]
            preds.append(out["out_linear"][0].permute(1, 2, 0).cpu().numpy())
            steers.append(out["steer"][0].cpu().numpy())
            recs.append(out["recurrent"][0].cpu().numpy())

    metrics = _score_outputs(preds, gt_frames, mask_frames, eval_start)
    heads = _head_telemetry(steers, recs, mask_frames, eval_start)
    for roi in ALL_ROIS:
        metrics["rois"][roi]["heads"] = heads[roi]
    return metrics


# --- checkpoint / block-transplant helpers ----------------------------------------
def _load_ema_state(run_dir: Path) -> Tuple[Dict[str, torch.Tensor], int | None]:
    ckpt = torch.load(run_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    state = ckpt.get("ema")
    if state is None:
        state = ckpt.get("model")
    if state is None:
        raise KeyError(f"{run_dir}/ckpt_latest.pt has neither 'ema' nor 'model'")
    return {k: v.detach().float().clone() for k, v in state.items()}, ckpt.get("step")


def _model_from_t18(preset: str, raw: bytes) -> Tuple[LiteUpscaler, LiteArchConfig]:
    cfg = LiteArchConfig.from_preset(preset)
    model = LiteUpscaler(cfg)
    model.load_from_t18(raw)
    model.eval()
    return model, cfg


def _model_from_state(
    state: Dict[str, torch.Tensor], preset: str = "fast_grid_v2"
) -> Tuple[LiteUpscaler, LiteArchConfig]:
    cfg = LiteArchConfig.from_preset(preset)
    model = LiteUpscaler(cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg


def _layer_keys(names: Tuple[str, ...]) -> List[str]:
    keys: List[str] = []
    for name in names:
        keys.extend([f"{name}_w", f"{name}_b"])
    return keys


def _transplant(
    base: Dict[str, torch.Tensor],
    donor: Dict[str, torch.Tensor],
    block: str,
) -> Dict[str, torch.Tensor]:
    """Copy one semantic block (or `post_ct2d` head subset) from donor into base."""
    out = {k: v.clone() for k, v in base.items()}
    if block in POST_HEAD_CHANNELS:
        ch = list(POST_HEAD_CHANNELS[block])
        w = out["post_ct2d_w"].clone()
        w[:, ch, :] = donor["post_ct2d_w"][:, ch, :]
        out["post_ct2d_w"] = w
        b = out["post_ct2d_b"].clone()
        b[ch] = donor["post_ct2d_b"][ch]
        out["post_ct2d_b"] = b
        return out
    if block in ("post_head_all", "post_head"):
        keys = ["post_ct2d_w", "post_ct2d_b"]
    elif block == "post_trunk":
        keys = _layer_keys(POST_TRUNK_NAMES)
    elif block == "fine":
        keys = _layer_keys(FINE_NAMES)
    elif block == "coarse":
        keys = _layer_keys(COARSE_NAMES)
    else:
        raise ValueError(f"unknown transplant block: {block!r}")
    for k in keys:
        out[k] = donor[k].clone()
    return out


def _average_states(
    a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    return {k: 0.5 * (a[k] + b[k]) for k in a}


# --- main -------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--json-out",
        type=Path,
        default=Path("bench/results/steering_mech_probe_20261229.json"),
    )
    ap.add_argument("--out-w", type=int, default=768, help="Output canvas width (even)")
    ap.add_argument("--out-h", type=int, default=432, help="Output canvas height (even)")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--eval-start", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ow, oh = int(args.out_w), int(args.out_h)
    if ow % 2 or oh % 2 or ow <= 0 or oh <= 0:
        raise ValueError("--out-w/--out-h must be positive even integers")
    if args.eval_start < 2:
        raise ValueError("--eval-start must be >= 2")
    if args.frames <= args.eval_start:
        raise ValueError("--frames must be > --eval-start")

    torch.set_num_threads(max(1, int(args.threads)))
    t_start = time.time()

    if not args.quiet:
        print(f"[scene] {ow}x{oh}, {args.frames} frames, eval_start={args.eval_start}", flush=True)
    lr_t, gt_frames, mask_frames, jit_t = build_probe_clip(ow, oh, args.frames)
    if not args.quiet:
        print(f"[scene] built in {time.time() - t_start:.2f}s", flush=True)

    evaluated: Dict[str, Dict[str, Any]] = {}

    def record(
        model_id: str,
        model: LiteUpscaler,
        cfg: LiteArchConfig,
        arch: str,
        source: str,
        step: int | None = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        res = evaluate_model(
            model, cfg, lr_t, gt_frames, mask_frames, jit_t, (oh, ow), args.eval_start
        )
        res["arch"] = arch
        res["source"] = source
        if step is not None:
            res["step"] = int(step)
        evaluated[model_id] = res
        if not args.quiet:
            r = res["rois"]
            print(
                f"[eval] {model_id:<28} {time.time() - t0:5.2f}s "
                f"alt_p99 ts={r['thin_stripes']['alt_strobe_p99']:.4f} "
                f"led={r['led_matrix']['alt_strobe_p99']:.4f} "
                f"fg={r['floor_grate']['alt_strobe_p99']:.4f} "
                f"al={r['angled_louvers']['alt_strobe_p99']:.4f} "
                f"joint={res['hard_joint_p99']:.4f}",
                flush=True,
            )
        return res

    # --- main model table ---------------------------------------------------------
    stock_raw = load_t18_bytes(STOCK_DLL, is_up=False)
    ref_raw = load_t18_bytes(REF_DLL, is_up=False)

    models_out: Dict[str, Any] = {}
    m_ref, cfg_ref = _model_from_t18("default_1x", ref_raw)
    models_out["ref_fp32"] = record(
        "ref_fp32", m_ref, cfg_ref, "default_1x", f"stock t18 carved from {REF_DLL}"
    )

    m_stock, cfg_fg = _model_from_t18("fast_grid_v2", stock_raw)
    models_out["stock"] = record(
        "stock", m_stock, cfg_fg, "fast_grid_v2", f"stock t18 carved from {STOCK_DLL}"
    )

    ema_states: Dict[str, Dict[str, torch.Tensor]] = {}
    for run in ("run9", "run10", "run11", "run12", "run13"):
        raw = load_t18_bytes(RUN_DIRS[run] / "t18_latest.bin")
        m, cfg = _model_from_t18("fast_grid_v2", raw)
        models_out[run] = record(
            run, m, cfg, "fast_grid_v2", str(RUN_DIRS[run] / "t18_latest.bin")
        )

    for run in ("run9", "run10", "run11", "run12", "run13"):
        state, step = _load_ema_state(RUN_DIRS[run])
        ema_states[run] = state
        m, cfg = _model_from_state(state)
        models_out[f"{run}_ema"] = record(
            f"{run}_ema",
            m,
            cfg,
            "fast_grid_v2",
            str(RUN_DIRS[run] / "ckpt_latest.pt") + ":ema",
            step=step,
        )

    # --- causal block/head transplants --------------------------------------------
    counterfactuals: Dict[str, Any] = {}
    # Baselines (reuse already-evaluated FP32 EMA runs).
    for run in ("run13", "run11", "run9", "run10"):
        counterfactuals[f"{run}_ema"] = evaluated[f"{run}_ema"]

    swap_plan: List[Tuple[str, str, str, str]] = []
    for donor_run in ("r11", "r9"):
        donor = ema_states["run11" if donor_run == "r11" else "run9"]
        for block in ("bf", "sfx_sfy", "rec", "post_head_all", "post_trunk", "fine", "coarse"):
            swap_plan.append((f"run13_{donor_run}_{block}", "run13", donor_run, block))

    for vid, base_run, donor_run, block in swap_plan:
        donor = ema_states["run11" if donor_run == "r11" else "run9"]
        merged = _transplant(ema_states[base_run], donor, block)
        m, cfg = _model_from_state(merged)
        counterfactuals[vid] = record(
            vid,
            m,
            cfg,
            "fast_grid_v2",
            f"{base_run}_ema + {donor_run}[{block}]",
        )

    # run9 + run10 semantic swaps vs raw FP32 50/50.
    for block, vid in (
        ("sfx_sfy", "run9_r10_sfx_sfy"),
        ("post_head_all", "run9_r10_post_head"),
    ):
        merged = _transplant(ema_states["run9"], ema_states["run10"], block)
        m, cfg = _model_from_state(merged)
        counterfactuals[vid] = record(
            vid, m, cfg, "fast_grid_v2", f"run9_ema + run10[{block}]"
        )
    avg910 = _average_states(ema_states["run9"], ema_states["run10"])
    m, cfg = _model_from_state(avg910)
    counterfactuals["run9_r10_5050_fp32"] = record(
        "run9_r10_5050_fp32", m, cfg, "fast_grid_v2", "0.5*(run9_ema + run10_ema) all params"
    )

    # --- compact automatic summary -------------------------------------------------
    def _ratio(a: float, b: float) -> float:
        return round(a / b, 4) if abs(b) > 1e-12 else 0.0

    def _ratio_summary(a_id: str, b_id: str) -> Dict[str, Any]:
        return {
            roi: {
                "alt_strobe_p99_ratio": _ratio(
                    evaluated[a_id]["rois"][roi]["alt_strobe_p99"],
                    evaluated[b_id]["rois"][roi]["alt_strobe_p99"],
                ),
                "dt_p99_ratio": _ratio(
                    evaluated[a_id]["rois"][roi]["dt_p99"],
                    evaluated[b_id]["rois"][roi]["dt_p99"],
                ),
                "gt_mae_ratio": _ratio(
                    evaluated[a_id]["rois"][roi]["gt_mae"],
                    evaluated[b_id]["rois"][roi]["gt_mae"],
                ),
                "gt_hf_ratio_ratio": _ratio(
                    evaluated[a_id]["rois"][roi]["gt_hf_ratio"],
                    evaluated[b_id]["rois"][roi]["gt_hf_ratio"],
                ),
            }
            for roi in HARD_ROIS
        }

    run13_vs_run9 = _ratio_summary("run13_ema", "run9_ema")
    run13_vs_run11 = _ratio_summary("run13_ema", "run11_ema")

    oscillating_heads = {}
    for roi in HARD_ROIS:
        heads13 = evaluated["run13_ema"]["rois"][roi]["heads"]
        heads9 = evaluated["run9_ema"]["rois"][roi]["heads"]
        oscillating_heads[roi] = {
            h: {
                "run13_alt_p99": heads13[h]["alt_p99"],
                "run9_alt_p99": heads9[h]["alt_p99"],
                "run13_over_run9_alt_p99": _ratio(
                    heads13[h]["alt_p99"], heads9[h]["alt_p99"]
                ),
                "run13_dt_p99": heads13[h]["dt_p99"],
                "run13_std": heads13[h]["std"],
            }
            for h in HEADS
        }

    cf_deltas = {}
    base13 = evaluated["run13_ema"]
    for vid, res in counterfactuals.items():
        if vid == "run13_ema":
            continue
        cf_deltas[vid] = {
            roi: {
                "alt_strobe_p99": res["rois"][roi]["alt_strobe_p99"],
                "alt_strobe_p99_delta_vs_run13": round(
                    res["rois"][roi]["alt_strobe_p99"]
                    - base13["rois"][roi]["alt_strobe_p99"],
                    6,
                ),
                "dt_p99": res["rois"][roi]["dt_p99"],
                "gt_mae": res["rois"][roi]["gt_mae"],
                "gt_hf_ratio": res["rois"][roi]["gt_hf_ratio"],
                "alt_hf_ratio": res["rois"][roi]["alt_hf_ratio"],
            }
            for roi in HARD_ROIS
        }

    summary = {
        "run13_ema_vs_run9_ema": run13_vs_run9,
        "run13_ema_vs_run11_ema": run13_vs_run11,
        "run12_ema_vs_run9_ema": {
            roi: _ratio(
                evaluated["run12_ema"]["rois"][roi]["alt_strobe_p99"],
                evaluated["run9_ema"]["rois"][roi]["alt_strobe_p99"],
            )
            for roi in HARD_ROIS
        },
        "oscillating_heads": oscillating_heads,
        "counterfactual_deltas_vs_run13_ema": cf_deltas,
    }

    payload: Dict[str, Any] = {
        "schema": "fsr4_lite_steering_mech_probe_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "out_w": ow,
            "out_h": oh,
            "render_w": ow // 2,
            "render_h": oh // 2,
            "frames": args.frames,
            "eval_start": args.eval_start,
            "mode": "static",
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "notes": (
                "Canvas preserves edge_patterns output-pixel pitches verbatim (ROI boxes are "
                "fractional, patterns are defined in output px); LR R11G11B10 + Halton(2,3) "
                "jitter; MuLaw metrics match v2 strobe probe. 768x432 keeps ROI interiors large "
                "enough to reproduce the full-res run13 floor_grate win and thin_stripes regression."
            ),
            "roi_pixels": {
                roi: int(mask_frames[0][roi].sum()) for roi in ALL_ROIS
            },
            "runs": {k: str(v) for k, v in RUN_DIRS.items()},
            "stock_dll": str(STOCK_DLL),
            "ref_dll": str(REF_DLL),
            "eval_seconds": round(time.time() - t_start, 2),
        },
        "models": models_out,
        "counterfactuals": counterfactuals,
        "summary": summary,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.quiet:
        print(f"\nWrote {args.json_out} in {time.time() - t_start:.1f}s", flush=True)
        print("\n== run13_ema vs run9_ema (alt_strobe_p99 ratio) ==")
        for roi in HARD_ROIS:
            print(
                f"  {roi:<15} run13={evaluated['run13_ema']['rois'][roi]['alt_strobe_p99']:.4f} "
                f"run9={evaluated['run9_ema']['rois'][roi]['alt_strobe_p99']:.4f} "
                f"ratio={run13_vs_run9[roi]['alt_strobe_p99_ratio']:.3f}"
            )
        print("\n== run13_ema head alt_p99 / run9_ema head alt_p99 ==")
        for roi in HARD_ROIS:
            ranked = sorted(
                (
                    (
                        h,
                        evaluated["run13_ema"]["rois"][roi]["heads"][h]["alt_p99"],
                        evaluated["run9_ema"]["rois"][roi]["heads"][h]["alt_p99"],
                    )
                    for h in HEADS
                ),
                key=lambda t: t[1],
                reverse=True,
            )
            print(
                f"  [{roi}] "
                + ", ".join(f"{h}={a:.3f}({a / max(b, 1e-9):.2f}x)" for h, a, b in ranked[:4])
            )
        print("\n== top counterfactual deltas vs run13_ema (alt_strobe_p99) ==")
        for roi in HARD_ROIS:
            ranked = sorted(
                (
                    (
                        vid,
                        d[roi]["alt_strobe_p99_delta_vs_run13"],
                        d[roi]["alt_strobe_p99"],
                    )
                    for vid, d in cf_deltas.items()
                ),
                key=lambda t: t[1],
            )
            print(f"  [{roi}]")
            for vid, delta, val in ranked[:5]:
                print(f"    {vid:<26} alt_p99={val:.4f} delta={delta:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
