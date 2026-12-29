#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""FP32-EMA semantic and diagonal-Fisher merger for FSR 4.1.2 Lite (t18.bin).

Merging happens in full FP32 parameter space and is quantized exactly once by
`LiteUpscaler.export_to_t18()` (single-pass INT8 rounding, no double rounding).
Three modes:

  inspect   Compare 2+ checkpoints against `--stock`: per-layer ||dW||_2,
            pairwise cosine / sign-conflict counts, per-head `post_ct2d`
            deltas + cosines, and exact INT8 half-integer tie rescue counts.
  semantic  Merge 2+ checkpoints with 7 physically meaningful parameter groups
            (`fine`, `coarse`, `post_trunk`, `corr`, `sharp`, `bf`, `rec`),
            optionally TIES-style sign election on stock task vectors.
  fisher    Diagonal Fisher-weighted merge. Each model can be calibrated on a
            probe objective (`strobe_static`, `strobe_pan`, `s2r_clip`, `all`)
            and a loss focus (`stability`, `sharpness`, `balanced`), then
            merged per parameter as
              W = sum_k lam_k * (F_k^pow + eps) * W_k / sum_k lam_k * (F_k^pow + eps)
            with effective-share reporting per layer and per head.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from edge_patterns import eval_probe_scene
from lite_model import LiteArchConfig, LiteUpscaler
from lite_numpy_ref import halton, unpack_r11g11b10f
from losses import LiteCompositeLoss
from t18_io import INT8_LAYERS, T18_SIZE, load_t18_bytes, parse_t18

# ---------------------------------------------------------------------------
# Parameter layout and semantic groups
# ---------------------------------------------------------------------------

LAYER_PARAMS: Dict[str, Tuple[str, str]] = {"pre_stem": ("pre_stem_w", "pre_stem_b")}
for _spec in INT8_LAYERS:
    LAYER_PARAMS[_spec.name] = (f"{_spec.name}_w", f"{_spec.name}_b")

PARAM_KEYS: Tuple[str, ...] = tuple(k for wb in LAYER_PARAMS.values() for k in wb)
WEIGHT_LAYERS: Tuple[str, ...] = tuple(LAYER_PARAMS)
INT8_NAMES: Tuple[str, ...] = tuple(spec.name for spec in INT8_LAYERS)

HEAD_NAMES: Tuple[str, ...] = ("corr", "sfx", "sfy", "bf", "rec0", "rec1", "rec2", "rec3")
POST_CT2D_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("corr", (0,)),
    ("sharp", (1, 2)),
    ("bf", (3,)),
    ("rec", (4, 5, 6, 7)),
)

SEMANTIC_GROUPS: Tuple[str, ...] = ("fine", "coarse", "post_trunk", "corr", "sharp", "bf", "rec")

_PARAM_GROUP: Dict[str, str] = {}
for _name in ("pre_stem", "p1_dw", "p1_pw1", "p1_pw2", "p1_ds"):
    _PARAM_GROUP[f"{_name}_w"] = "fine"
    _PARAM_GROUP[f"{_name}_b"] = "fine"
for _name in ("p2_s1", "p2_pw1", "p2_pw2", "p3_s1", "p3_pw1", "p3_pw2", "p3_ct2d"):
    _PARAM_GROUP[f"{_name}_w"] = "coarse"
    _PARAM_GROUP[f"{_name}_b"] = "coarse"
for _name in ("post_dw", "post_pw1", "post_pw2"):
    _PARAM_GROUP[f"{_name}_w"] = "post_trunk"
    _PARAM_GROUP[f"{_name}_b"] = "post_trunk"


# ---------------------------------------------------------------------------
# Checkpoint / t18 loading and export
# ---------------------------------------------------------------------------


def t18_to_state(raw: bytes) -> Dict[str, torch.Tensor]:
    """Unpack a 27,392-byte t18 buffer into a float32 state dict for `LiteUpscaler`."""
    t = parse_t18(raw)
    state: Dict[str, torch.Tensor] = {
        "pre_stem_w": torch.from_numpy(t["pre_stem_w"].astype(np.float32)),
        "pre_stem_b": torch.from_numpy(t["pre_stem_b"].astype(np.float32)),
    }
    for spec in INT8_LAYERS:
        state[f"{spec.name}_w"] = torch.from_numpy(t[f"{spec.name}_w"].astype(np.float32))
        state[f"{spec.name}_b"] = torch.from_numpy(t[f"{spec.name}_b"].astype(np.float32))
    return {k: state[k].contiguous() for k in PARAM_KEYS}


def _normalize_state(sd: Dict[str, object], source: str) -> Dict[str, torch.Tensor]:
    missing = [k for k in PARAM_KEYS if k not in sd]
    if missing:
        raise KeyError(f"{source}: missing parameter keys {missing}")
    out: Dict[str, torch.Tensor] = {}
    for k in PARAM_KEYS:
        v = sd[k]
        if not isinstance(v, torch.Tensor):
            v = torch.as_tensor(v)
        out[k] = v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    return out


def load_model_state(path: Path, use_raw_model: bool = False) -> Dict[str, torch.Tensor]:
    """Load FP32 parameters from a `.pt` checkpoint, `.bin` t18, or official DLL."""
    p = Path(path)
    if p.suffix.lower() == ".pt":
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"{p}: expected a checkpoint dict, got {type(ckpt).__name__}")
        if all(k in ckpt for k in PARAM_KEYS):
            sd = ckpt
        elif use_raw_model:
            sd = ckpt.get("model")
            if not sd:
                raise KeyError(f"{p}: --use-raw-model requested but checkpoint has no 'model' state")
        else:
            sd = ckpt.get("ema") or ckpt.get("model")
            if not sd:
                raise KeyError(f"{p}: checkpoint has neither 'ema' nor 'model' state")
        return _normalize_state(sd, str(p))
    raw = load_t18_bytes(p, is_up=False)
    return t18_to_state(raw)


def state_to_t18(state: Dict[str, torch.Tensor], preset: str = "fast_grid_v2") -> bytes:
    """Quantize a float32 state dict exactly once to the canonical 27,392-byte t18."""
    model = LiteUpscaler(LiteArchConfig.from_preset(preset))
    model.load_state_dict(state, strict=True)
    return model.export_to_t18()


# ---------------------------------------------------------------------------
# Weight parsing / semantic merge
# ---------------------------------------------------------------------------


def parse_weights(text: Optional[str], n: int) -> np.ndarray:
    """Parse comma-separated non-negative weights for `n` models, auto-normalized."""
    if text is None or str(text).strip() == "":
        return np.full(n, 1.0 / n, dtype=np.float64)
    vals = [float(x) for x in str(text).split(",") if x.strip() != ""]
    if len(vals) != n:
        raise ValueError(f"expected {n} comma-separated weights, got {len(vals)}: {text!r}")
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"weights must be finite: {text!r}")
    if np.any(arr < 0.0):
        raise ValueError(f"weights must be non-negative: {text!r}")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError(f"weights must sum to > 0: {text!r}")
    return arr / total


def _as_np(state: Dict[str, torch.Tensor], key: str) -> np.ndarray:
    return state[key].detach().cpu().numpy().astype(np.float32, copy=False)


def _merge_arrays(
    arrays: Sequence[np.ndarray],
    weights: np.ndarray,
    stock: Optional[np.ndarray],
    ties: bool,
) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if not ties:
        out = np.zeros_like(arrays[0], dtype=np.float64)
        for wk, a in zip(w, arrays):
            if wk != 0.0:
                out += wk * a.astype(np.float64)
        return out.astype(np.float32)

    if stock is None:
        raise ValueError("TIES merge requires a stock state")
    s = stock.astype(np.float64)
    deltas = [a.astype(np.float64) - s for a in arrays]
    elected = np.zeros_like(s)
    for wk, d in zip(w, deltas):
        elected += wk * d
    sign = np.sign(elected)
    num = np.zeros_like(s)
    den = np.zeros_like(s)
    for wk, d in zip(w, deltas):
        agree = (sign != 0.0) & (np.sign(d) == sign)
        w_agree = wk * agree
        num += w_agree * d
        den += w_agree
    merged = s + np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
    return merged.astype(np.float32)


def _checked_group_weights(group_weights: Dict[str, Sequence[float]], n: int) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for g in SEMANTIC_GROUPS:
        if g not in group_weights:
            raise KeyError(f"missing semantic group weights for {g!r}")
        w = np.asarray(group_weights[g], dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"group {g!r}: expected {n} weights, got shape {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError(f"group {g!r}: weights must be finite, non-negative, sum > 0")
        out[g] = w / w.sum()
    return out


def semantic_merge(
    states: Sequence[Dict[str, torch.Tensor]],
    group_weights: Dict[str, Sequence[float]],
    stock: Optional[Dict[str, torch.Tensor]] = None,
    ties: bool = False,
) -> Dict[str, torch.Tensor]:
    """Merge float32 states per semantic group, optionally with TIES sign election."""
    n = len(states)
    gw = _checked_group_weights(group_weights, n)
    if ties and stock is None:
        raise ValueError("TIES merge requires a stock state")

    merged: Dict[str, torch.Tensor] = {}
    for key in PARAM_KEYS:
        arrs = [_as_np(s, key) for s in states]
        stock_arr = _as_np(stock, key) if stock is not None else None
        if key == "post_ct2d_w":
            out = np.empty_like(arrs[0], dtype=np.float32)
            for grp, chans in POST_CT2D_GROUPS:
                sub = [a[:, chans, :] for a in arrs]
                sub_stock = stock_arr[:, chans, :] if stock_arr is not None else None
                out[:, chans, :] = _merge_arrays(sub, gw[grp], sub_stock, ties)
        elif key == "post_ct2d_b":
            out = np.empty_like(arrs[0], dtype=np.float32)
            for grp, chans in POST_CT2D_GROUPS:
                sub = [a[list(chans)] for a in arrs]
                sub_stock = stock_arr[list(chans)] if stock_arr is not None else None
                out[list(chans)] = _merge_arrays(sub, gw[grp], sub_stock, ties)
        else:
            out = _merge_arrays(arrs, gw[_PARAM_GROUP[key]], stock_arr, ties)
        merged[key] = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))
    return merged


# ---------------------------------------------------------------------------
# Inspect: deltas, cosines, sign conflicts, per-head, INT8 half-tie rescue
# ---------------------------------------------------------------------------


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _sign_conflicts(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum((a * b) < 0.0))


def count_half_tie_rescue(
    wa: np.ndarray, wb: np.ndarray, ws: np.ndarray
) -> Tuple[int, int, int]:
    """Count INT8 half-integer ties and how many FP32 EMA averaging rescues.

    `dA = round(wa) - round(ws)`, `dB = round(wb) - round(ws)`. When
    `|dA + dB| == 1`, a naive quantized equal-weight average lands exactly on a
    half-integer (`... .5`) and loses to banker's rounding. Merging in FP32
    before a single rounding lands off the boundary whenever the FP32 mean is
    not itself an exact half-integer.

    Returns `(ties, rescued_fp32, changed_vs_int8_avg)`.
    """
    qa = np.clip(np.rint(wa), -128, 127).astype(np.int64)
    qb = np.clip(np.rint(wb), -128, 127).astype(np.int64)
    qs = np.clip(np.rint(ws), -128, 127).astype(np.int64)
    da = qa - qs
    db = qb - qs
    tie = np.abs(da + db) == 1
    if not np.any(tie):
        return 0, 0, 0
    mean = 0.5 * (wa.astype(np.float64) + wb.astype(np.float64))
    frac = mean - np.floor(mean)
    fp_tie = np.abs(frac - 0.5) <= 1e-7
    rescued = tie & (~fp_tie)
    q_fp = np.clip(np.rint(mean), -128, 127).astype(np.int64)
    q_naive = np.clip(np.rint(0.5 * (qa + qb)), -128, 127).astype(np.int64)
    changed = rescued & (q_fp != q_naive)
    return int(tie.sum()), int(rescued.sum()), int(changed.sum())


def inspect_models(
    states: Sequence[Dict[str, torch.Tensor]],
    stock: Dict[str, torch.Tensor],
    labels: Optional[Sequence[str]] = None,
) -> dict:
    """Compute all `--mode inspect` diagnostics against `stock`."""
    n = len(states)
    labels = list(labels) if labels is not None else [f"m{i}" for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    layer_stats: Dict[str, dict] = {}
    all_deltas: List[List[np.ndarray]] = [[] for _ in range(n)]
    for layer in WEIGHT_LAYERS:
        w_key = LAYER_PARAMS[layer][0]
        sw = _as_np(stock, w_key).astype(np.float64)
        deltas = [_as_np(s, w_key).astype(np.float64) - sw for s in states]
        for k in range(n):
            all_deltas[k].append(deltas[k].ravel())
        layer_stats[layer] = {
            "norm": [float(np.linalg.norm(d)) for d in deltas],
            "cos": {f"{i},{j}": _cos(deltas[i], deltas[j]) for i, j in pairs},
            "conflicts": {f"{i},{j}": _sign_conflicts(deltas[i], deltas[j]) for i, j in pairs},
        }

    flat = [np.concatenate(all_deltas[k]) for k in range(n)]
    overall = {
        "norm": [float(np.linalg.norm(d)) for d in flat],
        "cos": {f"{i},{j}": _cos(flat[i], flat[j]) for i, j in pairs},
        "conflicts": {f"{i},{j}": _sign_conflicts(flat[i], flat[j]) for i, j in pairs},
    }

    sw_post = _as_np(stock, "post_ct2d_w").astype(np.float64)
    sb_post = _as_np(stock, "post_ct2d_b").astype(np.float64)
    pw = [_as_np(s, "post_ct2d_w").astype(np.float64) for s in states]
    pb = [_as_np(s, "post_ct2d_b").astype(np.float64) for s in states]
    heads: Dict[str, dict] = {}
    for ch, hname in enumerate(HEAD_NAMES):
        wd = [pw[k][:, ch, :] - sw_post[:, ch, :] for k in range(n)]
        bd = [float(pb[k][ch] - sb_post[ch]) for k in range(n)]
        heads[hname] = {
            "w_norm": [float(np.linalg.norm(d)) for d in wd],
            "b_delta": bd,
            "w_cos": {f"{i},{j}": _cos(wd[i], wd[j]) for i, j in pairs},
        }

    tie_pairs: Dict[str, dict] = {}
    tie_total = {"ties": 0, "rescued": 0, "changed": 0}
    per_layer_totals = {name: {"ties": 0, "rescued": 0, "changed": 0} for name in INT8_NAMES}
    for i, j in pairs:
        per_layer = {}
        for name in INT8_NAMES:
            wk = f"{name}_w"
            ties, rescued, changed = count_half_tie_rescue(
                _as_np(states[i], wk), _as_np(states[j], wk), _as_np(stock, wk)
            )
            per_layer[name] = {"ties": ties, "rescued": rescued, "changed": changed}
            per_layer_totals[name]["ties"] += ties
            per_layer_totals[name]["rescued"] += rescued
            per_layer_totals[name]["changed"] += changed
        totals = {
            key: sum(v[key] for v in per_layer.values()) for key in ("ties", "rescued", "changed")
        }
        tie_pairs[f"{i},{j}"] = {"layers": per_layer, "total": totals}
        for key in tie_total:
            tie_total[key] += totals[key]

    return {
        "labels": labels,
        "pairs": pairs,
        "layers": layer_stats,
        "overall": overall,
        "heads": heads,
        "ties": {"pairs": tie_pairs, "total": tie_total, "layers": per_layer_totals},
    }


def format_inspect(report: dict, stock_label: str = "") -> str:
    labels = report["labels"]
    pairs = report["pairs"]
    n = len(labels)
    lines: List[str] = ["=== inspect ==="]
    for i, lab in enumerate(labels):
        lines.append(f"  m{i}: {lab}")
    if stock_label:
        lines.append(f"  stock: {stock_label}")
    pair_tags = [f"m{i}-m{j}" for i, j in pairs]

    lines.append("")
    lines.append("Layer weight deltas vs stock (||dW||_2 | cos(dW) | sign_conflicts):")
    lines.append(
        f"  {'layer':<10s} {'||dW||_2 (' + ', '.join(f'm{i}' for i in range(n)) + ')':<34s} "
        f"{'cos ' + ', '.join(pair_tags):<40s} {'conflicts ' + ', '.join(pair_tags)}"
    )
    for layer in WEIGHT_LAYERS:
        st = report["layers"][layer]
        norms = ", ".join(f"{x:.4g}" for x in st["norm"])
        cos_s = ", ".join(f"{tag}={st['cos'][f'{i},{j}']:.4f}" for (i, j), tag in zip(pairs, pair_tags))
        conf_s = ", ".join(f"{tag}={st['conflicts'][f'{i},{j}']}" for (i, j), tag in zip(pairs, pair_tags))
        lines.append(f"  {layer:<10s} {norms:<34s} {cos_s:<40s} {conf_s}")
    ov = report["overall"]
    norms = ", ".join(f"{x:.4g}" for x in ov["norm"])
    cos_s = ", ".join(f"{tag}={ov['cos'][f'{i},{j}']:.4f}" for (i, j), tag in zip(pairs, pair_tags))
    conf_s = ", ".join(f"{tag}={ov['conflicts'][f'{i},{j}']}" for (i, j), tag in zip(pairs, pair_tags))
    lines.append(f"  {'ALL':<10s} {norms:<34s} {cos_s:<40s} {conf_s}")

    lines.append("")
    lines.append("post_ct2d per-head deltas vs stock (||dW||_2 | bias delta | cos(dW)):")
    lines.append(
        f"  {'head':<6s} {'||dW||_2':<30s} {'db':<30s} {'cos ' + ', '.join(pair_tags)}"
    )
    for hname in HEAD_NAMES:
        h = report["heads"][hname]
        wn = ", ".join(f"{x:.4g}" for x in h["w_norm"])
        bd = ", ".join(f"{x:+.4g}" for x in h["b_delta"])
        cs = ", ".join(f"{tag}={h['w_cos'][f'{i},{j}']:.4f}" for (i, j), tag in zip(pairs, pair_tags))
        lines.append(f"  {hname:<6s} {wn:<30s} {bd:<30s} {cs}")

    lines.append("")
    lines.append(
        "INT8 half-integer ties (|dA+dB|==1 vs stock, equal-weight pair merge) "
        "and FP32 EMA rescue:"
    )
    for (i, j), tag in zip(pairs, pair_tags):
        t = report["ties"]["pairs"][f"{i},{j}"]["total"]
        lines.append(
            f"  {tag}: ties={t['ties']} rescued_fp32={t['rescued']} "
            f"changed_vs_int8_avg={t['changed']}"
        )
    tt = report["ties"]["total"]
    lines.append(
        f"  TOTAL: ties={tt['ties']} rescued_fp32={tt['rescued']} "
        f"changed_vs_int8_avg={tt['changed']}"
    )
    per_layer = ", ".join(
        f"{name}={report['ties']['layers'][name]['rescued']}"
        for name in INT8_NAMES
        if report["ties"]["layers"][name]["ties"] > 0
    )
    if per_layer:
        lines.append(f"  rescued per layer (all pairs): {per_layer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fisher calibration probes and merge
# ---------------------------------------------------------------------------

PROBE_RW, PROBE_RH = 128, 72
PROBE_OW, PROBE_OH = 256, 144
VALID_PROBES = ("strobe_static", "strobe_pan", "s2r_clip", "all")

FOCUS_KWARGS: Dict[str, dict] = {
    "stability": dict(
        gt_weight=1.0,
        teacher_weight=0.0,
        temporal_weight=1.0,
        alt_strobe_weight=1.0,
        edge_weight=0.0,
        hf_weight=0.0,
    ),
    "sharpness": dict(
        gt_weight=1.0,
        teacher_weight=0.0,
        temporal_weight=0.0,
        alt_strobe_weight=0.0,
        edge_weight=1.0,
        hf_weight=1.0,
    ),
    "balanced": dict(
        gt_weight=1.0,
        teacher_weight=0.0,
        temporal_weight=0.5,
        alt_strobe_weight=0.5,
        edge_weight=0.5,
        hf_weight=0.5,
    ),
}


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unknown device: {device!r}")
    return torch.device(device)


def _sequence_from_arrays(
    lr_rgb: Sequence[np.ndarray],
    gt_rgb: Sequence[np.ndarray],
    jitters: Sequence[Tuple[float, float]],
    lr_depth: np.ndarray,
    lr_mv: np.ndarray,
    out_hw: Tuple[int, int],
) -> dict:
    """Build NCHW/NCTHW calibration tensors.

    `lr_depth`: `(T, H_lr, W_lr)`; `lr_mv`: `(T, H_lr, W_lr, 2)` in UV units.
    """
    lr_c = torch.from_numpy(np.stack(lr_rgb, axis=0)).permute(0, 3, 1, 2).unsqueeze(0)
    gt_c = torch.from_numpy(np.stack(gt_rgb, axis=0)).permute(0, 3, 1, 2).unsqueeze(0)
    depth_t = torch.from_numpy(np.ascontiguousarray(lr_depth, dtype=np.float32)).unsqueeze(0).unsqueeze(2)
    mv_t = (
        torch.from_numpy(np.ascontiguousarray(lr_mv, dtype=np.float32))
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
    )
    t_len = len(lr_rgb)
    return {
        "lr_color": lr_c.contiguous(),
        "gt_color": gt_c.contiguous(),
        "lr_depth": depth_t.contiguous(),
        "lr_mv": mv_t.contiguous(),
        "jitter": torch.tensor(jitters, dtype=torch.float32).unsqueeze(0),
        "exposure": torch.ones(1, t_len, dtype=torch.float32),
        "out_hw": (int(out_hw[0]), int(out_hw[1])),
    }


def build_probe_sequence(vx: float, vy: float, frames: int) -> dict:
    """Compact analytic edge_patterns probe scene (render 128x72 -> output 256x144)."""
    sx = float(PROBE_OW) / float(PROBE_RW)
    sy = float(PROBE_OH) / float(PROBE_RH)
    ox = np.arange(PROBE_OW, dtype=np.float32) + 0.5
    oy = np.arange(PROBE_OH, dtype=np.float32) + 0.5
    rx = (np.arange(PROBE_RW, dtype=np.float32) + 0.5) * sx
    ry = (np.arange(PROBE_RH, dtype=np.float32) + 0.5) * sy
    lr_frames: List[np.ndarray] = []
    gt_frames: List[np.ndarray] = []
    jitters: List[Tuple[float, float]] = []
    for f in range(frames):
        jx = -(halton(f + 1, 2) - 0.5)
        jy = -(halton(f + 1, 3) - 0.5)
        jitters.append((float(jx), float(jy)))
        lr_rgb, _ = eval_probe_scene(
            rx + jx * sx, ry + jy * sy, PROBE_OW, PROBE_OH, vx=vx, vy=vy, frame=f, ss=1
        )
        gt_rgb, _ = eval_probe_scene(ox, oy, PROBE_OW, PROBE_OH, vx=vx, vy=vy, frame=f, ss=4)
        lr_frames.append(lr_rgb.astype(np.float32))
        gt_frames.append(gt_rgb.astype(np.float32))
    depth = np.full((frames, PROBE_RH, PROBE_RW), 0.5, dtype=np.float32)
    mv = np.full((frames, PROBE_RH, PROBE_RW, 2), [-vx / PROBE_OW, -vy / PROBE_OH], dtype=np.float32)
    return _sequence_from_arrays(lr_frames, gt_frames, jitters, depth, mv, (PROBE_OH, PROBE_OW))


def _clip_metadata(clip_dir: Path) -> dict:
    p = clip_dir.resolve()
    for meta_path in (p.parent / "clips.json", p / "clip.json"):
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clips = meta.get("clips")
        if isinstance(clips, list):
            for c in clips:
                if c.get("dir") == p.name or c.get("name") == p.name:
                    return c
        elif "render_size" in meta and "output_size" in meta:
            return meta
    raise ValueError(
        f"{clip_dir}: cannot determine render/output size; expected clips.json in parent dir"
    )


def load_s2r_clip_sequence(clip_dir: Path, frames: int) -> dict:
    """Load up to `frames` frames from an OOD S2R-HDR clip dir (color/depth/mv/gt)."""
    cdir = Path(clip_dir)
    meta = _clip_metadata(cdir)
    rw, rh = (int(x) for x in meta["render_size"])
    ow, oh = (int(x) for x in meta["output_size"])
    total = int(meta.get("frames", frames))
    n = min(frames, total)
    lr_frames: List[np.ndarray] = []
    gt_frames: List[np.ndarray] = []
    jitters: List[Tuple[float, float]] = []
    depths: List[np.ndarray] = []
    mvs: List[np.ndarray] = []
    for f in range(n):
        col_u32 = np.fromfile(cdir / f"f{f:02d}_color.bin", dtype="<u4").reshape(rh, rw)
        color = unpack_r11g11b10f(col_u32)
        dep = np.fromfile(cdir / f"f{f:02d}_depth.bin", dtype="<f4").reshape(rh, rw)
        mv = np.fromfile(cdir / f"f{f:02d}_mv.bin", dtype="<f2").reshape(rh, rw, 2).astype(np.float32)
        gt_path = cdir / f"f{f:02d}_gt.bin"
        if not gt_path.is_file():
            raise FileNotFoundError(f"{gt_path}: s2r_clip Fisher calibration requires GT")
        gt = np.fromfile(gt_path, dtype="<f2").reshape(oh, ow, 3).astype(np.float32)
        jidx = (f % 16) + 1
        jitters.append((-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5)))
        lr_frames.append(color.astype(np.float32))
        gt_frames.append(gt)
        depths.append(dep.astype(np.float32))
        mvs.append(mv)
    return _sequence_from_arrays(
        lr_frames, gt_frames, jitters, np.stack(depths, axis=0), np.stack(mvs, axis=0), (oh, ow)
    )


def _calibrate_fisher(
    state: Dict[str, torch.Tensor],
    sequences: Sequence[dict],
    focus: str,
    device: torch.device,
    preset: str,
) -> Dict[str, torch.Tensor]:
    model = LiteUpscaler(LiteArchConfig.from_preset(preset))
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.train()
    criterion = LiteCompositeLoss(**FOCUS_KWARGS[focus])
    fisher = {k: torch.zeros(state[k].shape, dtype=torch.float32) for k in PARAM_KEYS}
    for seq in sequences:
        lr_c = seq["lr_color"].to(device)
        lr_d = seq["lr_depth"].to(device)
        lr_m = seq["lr_mv"].to(device)
        jitter = seq["jitter"].to(device)
        exp = seq["exposure"].to(device)
        gt_c = seq["gt_color"].to(device)
        model.zero_grad(set_to_none=True)
        out = model.forward_sequence(lr_c, lr_d, lr_m, jitter, seq["out_hw"], exp)
        loss = criterion(
            out, lr_m, exp, gt_linear=gt_c, lr_depth=lr_d, lr_color=lr_c
        )["loss"]
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite Fisher loss (focus={focus})")
        loss.backward()
        for name, p in model.named_parameters():
            if name in fisher and p.grad is not None:
                fisher[name] += (p.grad.detach().float() ** 2).cpu()
    inv = 1.0 / max(len(sequences), 1)
    return {k: fisher[k] * inv for k in PARAM_KEYS}


def _fisher_combine(
    w_stack: np.ndarray,
    f_stack: np.ndarray,
    lam: np.ndarray,
    eps: float,
    power: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-element Fisher-weighted merge; returns `(merged, elementwise_shares)`."""
    n = w_stack.shape[0]
    f_pos = np.maximum(f_stack, 0.0)
    f_pow = np.where(f_pos > 0.0, np.power(f_pos, power), 0.0) + eps
    lam_b = lam.reshape((n,) + (1,) * (w_stack.ndim - 1))
    weights = lam_b * f_pow
    den = weights.sum(axis=0)
    base = (lam_b * w_stack).sum(axis=0)
    safe = den > 0.0
    den_safe = np.where(safe, den, 1.0)
    merged = np.where(safe, (weights * w_stack).sum(axis=0) / den_safe, base)
    shares = np.where(safe, weights / den_safe, lam_b)
    return merged.astype(np.float32), shares


def fisher_merge(
    states: Sequence[Dict[str, torch.Tensor]],
    probes: Sequence[str],
    focuses: Sequence[str],
    lam: Optional[Sequence[float]] = None,
    *,
    clip_dir: Optional[Path] = None,
    eps: float = 1e-14,
    power: float = 1.0,
    device: str = "cpu",
    seed: int = 0,
    probe_frames: int = 4,
    preset: str = "fast_grid_v2",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """Calibrate per-model diagonal Fisher and merge float32 states.

    Returns `(merged_state, shares, head_shares)` where `shares[param]` is the
    mean effective weight assigned to each model for that parameter tensor and
    `head_shares[head]` has `"w"` and `"b"` effective shares for `post_ct2d`.
    """
    n = len(states)
    if len(probes) != n or len(focuses) != n:
        raise ValueError("probes and focuses must have one entry per model")
    for f in focuses:
        if f not in FOCUS_KWARGS:
            raise ValueError(f"unknown loss focus {f!r}; choices: {tuple(FOCUS_KWARGS)}")
    for p in probes:
        if p not in VALID_PROBES:
            raise ValueError(f"unknown fisher probe {p!r}; choices: {VALID_PROBES}")
    lam_arr = np.asarray(lam if lam is not None else np.ones(n) / n, dtype=np.float64)
    if lam_arr.shape != (n,) or not np.all(np.isfinite(lam_arr)) or np.any(lam_arr < 0.0) or lam_arr.sum() <= 0.0:
        raise ValueError("model weights must be finite, non-negative and sum > 0")
    lam_arr = lam_arr / lam_arr.sum()

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _resolve_device(device)

    resolved: List[List[str]] = []
    for p in probes:
        if p == "all":
            ps = ["strobe_static", "strobe_pan"]
            if clip_dir is not None:
                ps.append("s2r_clip")
        else:
            ps = [p]
        if "s2r_clip" in ps and clip_dir is None:
            raise ValueError("--fisher-probe s2r_clip requires --clip-dir")
        resolved.append(ps)

    seq_cache: Dict[str, dict] = {}
    for p in sorted({p for ps in resolved for p in ps}):
        if p == "s2r_clip":
            seq_cache[p] = load_s2r_clip_sequence(Path(clip_dir), probe_frames)
        elif p == "strobe_static":
            seq_cache[p] = build_probe_sequence(0.0, 0.0, probe_frames)
        elif p == "strobe_pan":
            # Diagonal pan (matches v2 strobe probe so horizontal stripes aren't static).
            seq_cache[p] = build_probe_sequence(0.35, 0.2, probe_frames)

    raw_fishers: List[Dict[str, torch.Tensor]] = []
    for k in range(n):
        seqs = [seq_cache[p] for p in resolved[k]]
        raw_fishers.append(_calibrate_fisher(states[k], seqs, focuses[k], dev, preset))

    # Two-step scale-invariant normalization:
    # 1) Put every tensor (FP16 pre_stem, INT8 weights with different requant shifts,
    #    INT32 biases) on unit scale using the across-model mean of that tensor's Fisher,
    #    preserving which model cares more about each layer/head/weight.
    # 2) Normalize each model's global mean across all params to 1.0 so different
    #    loss-focus gradient magnitudes cannot hijack the global --weights balance.
    scaled_fishers: List[Dict[str, torch.Tensor]] = [{} for _ in range(n)]
    for name in PARAM_KEYS:
        tensor_scale = sum(float(raw_fishers[k][name].mean().item()) for k in range(n)) / max(n, 1)
        if tensor_scale > 0.0:
            for k in range(n):
                scaled_fishers[k][name] = raw_fishers[k][name] / tensor_scale
        else:
            for k in range(n):
                scaled_fishers[k][name] = raw_fishers[k][name]

    fishers: List[Dict[str, torch.Tensor]] = []
    for k in range(n):
        fk = scaled_fishers[k]
        total_sum = sum(float(v.sum().item()) for v in fk.values())
        total_cnt = sum(int(v.numel()) for v in fk.values())
        mean_f = total_sum / max(total_cnt, 1)
        if mean_f > 0.0:
            fk = {name: v / mean_f for name, v in fk.items()}
        fishers.append(fk)

    merged: Dict[str, torch.Tensor] = {}
    shares: Dict[str, np.ndarray] = {}
    elem_shares: Dict[str, np.ndarray] = {}
    for key in PARAM_KEYS:
        w_stack = np.stack([_as_np(s, key).astype(np.float64) for s in states], axis=0)
        f_stack = np.stack([f[key].numpy().astype(np.float64) for f in fishers], axis=0)
        out, sh = _fisher_combine(w_stack, f_stack, lam_arr, eps, power)
        merged[key] = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))
        elem_shares[key] = sh
        shares[key] = sh.reshape(n, -1).mean(axis=1)

    pw_sh = elem_shares["post_ct2d_w"]  # (n, 4, 8, 16)
    pb_sh = elem_shares["post_ct2d_b"]  # (n, 8)
    head_shares: Dict[str, Dict[str, np.ndarray]] = {}
    for ch, hname in enumerate(HEAD_NAMES):
        head_shares[hname] = {
            "w": pw_sh[:, :, ch, :].reshape(n, -1).mean(axis=1),
            "b": pb_sh[:, ch],
        }
    return merged, shares, head_shares


def format_fisher_shares(
    shares: Dict[str, np.ndarray],
    head_shares: Dict[str, Dict[str, np.ndarray]],
    labels: Sequence[str],
) -> str:
    lines = ["=== Fisher effective shares (mean weight assigned to each model) ==="]
    for i, lab in enumerate(labels):
        lines.append(f"  m{i}: {lab}")
    lines.append("")
    lines.append("Per layer:")
    for layer in WEIGHT_LAYERS:
        w_key, b_key = LAYER_PARAMS[layer]
        ws = ", ".join(f"m{i}={x:.4f}" for i, x in enumerate(shares[w_key]))
        bs = ", ".join(f"m{i}={x:.4f}" for i, x in enumerate(shares[b_key]))
        lines.append(f"  {layer:<10s} weight[{ws}]  bias[{bs}]")
    lines.append("")
    lines.append("post_ct2d per head:")
    for hname in HEAD_NAMES:
        h = head_shares[hname]
        ws = ", ".join(f"m{i}={x:.4f}" for i, x in enumerate(h["w"]))
        bs = ", ".join(f"m{i}={x:.4f}" for i, x in enumerate(h["b"]))
        lines.append(f"  {hname:<6s} weight[{ws}]  bias[{bs}]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _model_label(path: Path) -> str:
    p = Path(path)
    if p.name in ("ckpt_latest.pt", "t18_latest.bin", "t18.bin"):
        return p.parent.name or p.stem
    return p.stem


def _expand_per_model(spec: str, n: int, flag: str) -> List[str]:
    items = [s.strip() for s in str(spec).split(",") if s.strip()]
    if len(items) == 1:
        return items * n
    if len(items) != n:
        raise ValueError(f"{flag}: expected 1 or {n} comma-separated values, got {len(items)}")
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="FP32-EMA semantic / diagonal-Fisher merger for FSR 4.1.2 Lite t18 models."
    )
    ap.add_argument("--mode", choices=("inspect", "semantic", "fisher"), required=True)
    ap.add_argument("--model", dest="models", action="append", required=True,
                    help="Checkpoint .pt, t18 .bin, or official DLL (repeat 2+ times)")
    ap.add_argument("--stock", type=Path, default=None,
                    help="Stock t18 .bin or DLL (required for inspect / TIES; optional diagnostics base)")
    ap.add_argument("--use-raw-model", action="store_true",
                    help="Load ckpt['model'] instead of ckpt['ema'] for .pt inputs")
    ap.add_argument("--preset", choices=("fast_grid_v2", "default_1x"), default="fast_grid_v2")
    ap.add_argument("--weights", default=None,
                    help="Base comma-separated per-model weights (auto-normalized; default uniform)")
    ap.add_argument("--fine", default=None, help="Semantic weights for fine group (pre_stem + p1)")
    ap.add_argument("--coarse", default=None, help="Semantic weights for coarse group (p2 + p3)")
    ap.add_argument("--post-trunk", dest="post_trunk", default=None,
                    help="Semantic weights for post_trunk group (post_dw/pw1/pw2)")
    ap.add_argument("--corr", default=None, help="Semantic weights for post_ct2d corr channel")
    ap.add_argument("--sharp", default=None, help="Semantic weights for post_ct2d sfx+sfy channels")
    ap.add_argument("--bf", default=None, help="Semantic weights for post_ct2d bf channel")
    ap.add_argument("--rec", default=None, help="Semantic weights for post_ct2d rec0..3 channels")
    ap.add_argument("--ties", action="store_true",
                    help="TIES sign election on stock task vectors before weighted averaging")
    ap.add_argument("--out", type=Path, default=None, help="Output 27,392-byte t18.bin path")
    ap.add_argument("--pt-out", dest="pt_out", type=Path, default=None,
                    help="Optional FP32 merged .pt path ({ema, model, merge_meta})")
    ap.add_argument("--fisher-probe", dest="fisher_probe", default="strobe_static",
                    help="Per-model probe: strobe_static, strobe_pan, s2r_clip, or all "
                         "(comma-separated per model or one value for all)")
    ap.add_argument("--loss-focus", dest="loss_focus", default="balanced",
                    help="Per-model focus: stability, sharpness, balanced "
                         "(comma-separated per model or one value for all)")
    ap.add_argument("--clip-dir", dest="clip_dir", type=Path, default=None,
                    help="Clip dir for s2r_clip probe (e.g. .../ood_clips_s2rhdr_v1/clip0)")
    ap.add_argument("--prior", type=float, default=0.05,
                    help="Dimensionless Fisher damping eps added to normalized F^power (mean F = 1.0)")
    ap.add_argument("--fisher-power", dest="fisher_power", type=float, default=1.0,
                    help="Exponent on Fisher (1.0 = Fisher, 0.5 = sqrt-Fisher)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-frames", dest="probe_frames", type=int, default=4)
    return ap


def _write_merged(args: argparse.Namespace, merged: Dict[str, torch.Tensor], meta: dict) -> None:
    raw = state_to_t18(merged, args.preset)
    if len(raw) != T18_SIZE:
        raise RuntimeError(f"exported t18 has {len(raw)} bytes, expected {T18_SIZE}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    print(f"Wrote {out} ({len(raw)} B)")
    if args.pt_out is not None:
        pt = Path(args.pt_out)
        pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ema": merged, "model": merged, "merge_meta": meta}, pt)
        print(f"Wrote {pt}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if len(args.models) < 2:
        ap.error("--model must be supplied at least twice")
    if args.mode == "inspect" and args.stock is None:
        ap.error("--mode inspect requires --stock")
    if args.mode == "semantic":
        if args.out is None:
            ap.error("--mode semantic requires --out")
        if args.ties and args.stock is None:
            ap.error("--ties requires --stock")
    if args.mode == "fisher":
        if args.out is None:
            ap.error("--mode fisher requires --out")
        if args.probe_frames < 3:
            ap.error("--probe-frames must be >= 3")
        if args.prior < 0.0:
            ap.error("--prior must be >= 0")
        if args.fisher_power < 0.0:
            ap.error("--fisher-power must be >= 0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model_paths = [Path(p) for p in args.models]
    labels = [_model_label(p) for p in model_paths]
    states = [load_model_state(p, args.use_raw_model) for p in model_paths]
    stock = load_model_state(args.stock, False) if args.stock is not None else None
    stock_label = str(args.stock) if args.stock is not None else ""

    if args.mode == "inspect":
        assert stock is not None
        report = inspect_models(states, stock, labels)
        print(format_inspect(report, stock_label))
        return 0

    if args.mode == "semantic":
        n = len(states)
        base = parse_weights(args.weights, n)
        flags = {
            "fine": args.fine,
            "coarse": args.coarse,
            "post_trunk": args.post_trunk,
            "corr": args.corr,
            "sharp": args.sharp,
            "bf": args.bf,
            "rec": args.rec,
        }
        group_weights = {
            g: (parse_weights(flags[g], n) if flags[g] is not None else base)
            for g in SEMANTIC_GROUPS
        }
        merged = semantic_merge(states, group_weights, stock, ties=args.ties)
        meta = {
            "mode": "semantic",
            "preset": args.preset,
            "models": [str(p) for p in model_paths],
            "labels": labels,
            "stock": str(args.stock) if args.stock is not None else None,
            "use_raw_model": bool(args.use_raw_model),
            "weights": [float(x) for x in base],
            "group_weights": {g: [float(x) for x in w] for g, w in group_weights.items()},
            "ties": bool(args.ties),
        }
        _write_merged(args, merged, meta)
        return 0

    # fisher
    n = len(states)
    probes = _expand_per_model(args.fisher_probe, n, "--fisher-probe")
    focuses = _expand_per_model(args.loss_focus, n, "--loss-focus")
    lam = parse_weights(args.weights, n)
    merged, shares, head_shares = fisher_merge(
        states,
        probes,
        focuses,
        lam,
        clip_dir=args.clip_dir,
        eps=args.prior,
        power=args.fisher_power,
        device=args.device,
        seed=args.seed,
        probe_frames=args.probe_frames,
        preset=args.preset,
    )
    print(format_fisher_shares(shares, head_shares, labels))
    print("")
    meta = {
        "mode": "fisher",
        "preset": args.preset,
        "models": [str(p) for p in model_paths],
        "labels": labels,
        "stock": str(args.stock) if args.stock is not None else None,
        "use_raw_model": bool(args.use_raw_model),
        "weights": [float(x) for x in lam],
        "fisher_probes": probes,
        "loss_focus": focuses,
        "clip_dir": str(args.clip_dir) if args.clip_dir is not None else None,
        "prior": float(args.prior),
        "fisher_power": float(args.fisher_power),
        "seed": int(args.seed),
        "probe_frames": int(args.probe_frames),
        "device": str(args.device),
        "effective_shares": {k: [float(x) for x in v] for k, v in shares.items()},
        "head_shares": {
            h: {"weight": [float(x) for x in d["w"]], "bias": [float(x) for x in d["b"]]}
            for h, d in head_shares.items()
        },
    }
    _write_merged(args, merged, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
