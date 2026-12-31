#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-NumPy perceptual, exposure-locking, attribution, and statistical helpers.

Shared by `eval/verify_dll.py` and `eval/eval_ood_matrix.py`. Only NumPy is
required so CPU CI runs without optional perceptual backends (torch, pyfvvdp,
pycvvdp, flip_evaluator).

Contents:
  - PU21 perceptual encoding (Mantiuk & Azimi 2021, `banding_glare` variant)
    and signed luminance/chroma bias statistics.
  - Clip-level HDR-FLIP exposure-stop locking (`estimate_clip_hdr_exposures`),
    matching FLIP's auto-exposure derivation from reference max/median
    luminance but computed once for the whole clip instead of per frame.
  - Engine-buffer attribution masks: static / motion / disocclusion (existing
    semantics), depth-edge (thin-geometry shimmer) and HDR highlight tails.
  - Deterministic seeded paired bootstrap for per-clip candidate-vs-baseline
    deltas.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# PU21 perceptual encoding (Mantiuk & Azimi, PCS 2021)
# ---------------------------------------------------------------------------

PU21_L_MIN = 0.005
PU21_L_MAX = 10000.0

# Official gfxdisp/pu21 parameters for the `banding_glare` variant (the only
# variant recommended by the authors for quality metrics).
_PU21_PARAMS = (
    0.353487901,
    0.3734658629,
    8.277049286e-05,
    0.9062562627,
    0.09150303166,
    0.9099517204,
    596.3148142,
)

_LUMA_COEFFS = (0.2126, 0.7152, 0.0722)
_CHROMA_LOG_EPS_NITS = 1e-3


def pu21_encode(luminance_nits: Any) -> Any:
    """Encode absolute luminance (cd/m^2) to PU21 (~0..595.4).

    Luminance is clamped to the published valid domain `[0.005, 10000]`.
    Scalar input returns a Python float; array input returns a float64 ndarray.
    """
    scalar = np.ndim(luminance_nits) == 0
    y = np.clip(
        np.asarray(luminance_nits, dtype=np.float64),
        PU21_L_MIN,
        PU21_L_MAX,
    )
    p0, p1, p2, p3, p4, p5, p6 = _PU21_PARAMS
    yp = np.power(y, p3)
    ratio = (p0 + p1 * yp) / (1.0 + p2 * yp)
    v = np.maximum(p6 * (np.power(ratio, p4) - p5), 0.0)
    if scalar:
        return float(v)
    return v


# Peak code value spanned by PU21 over the valid luminance range.
PU21_PEAK = float(pu21_encode(PU21_L_MAX) - pu21_encode(PU21_L_MIN))


def _as_rgb_linear(rgb: Any, name: str = "rgb") -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3), got {arr.shape}")
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.maximum(arr, 0.0)


def rgb_to_pu21_luma(rgb_linear: Any, ref_white_nits: float = 200.0) -> np.ndarray:
    """Convert scene-linear RGB (1.0 == `ref_white_nits` cd/m^2) to PU21 luma.

    Uses Rec.709 linear luminance weights and encodes absolute cd/m^2 through
    the PU21 `banding_glare` curve. Non-finite and negative inputs clamp to 0.
    """
    rgb = _as_rgb_linear(rgb_linear)
    y_rel = (
        _LUMA_COEFFS[0] * rgb[..., 0]
        + _LUMA_COEFFS[1] * rgb[..., 1]
        + _LUMA_COEFFS[2] * rgb[..., 2]
    )
    return np.asarray(pu21_encode(y_rel * float(ref_white_nits)), dtype=np.float64)


def _log_opponent(rgb_linear: np.ndarray, ref_white_nits: float) -> tuple[np.ndarray, np.ndarray]:
    """Signed log-opponent chroma (rg, yb) in log2(cd/m^2) domain."""
    abs_nits = rgb_linear * float(ref_white_nits)
    lr = np.log2(abs_nits[..., 0] + _CHROMA_LOG_EPS_NITS)
    lg = np.log2(abs_nits[..., 1] + _CHROMA_LOG_EPS_NITS)
    lb = np.log2(abs_nits[..., 2] + _CHROMA_LOG_EPS_NITS)
    rg = lr - lg
    yb = 0.5 * (lr + lg) - lb
    return rg, yb


def pu21_error_map(cand_rgb: Any, ref_rgb: Any, ref_white_nits: float = 200.0) -> np.ndarray:
    """Absolute per-pixel PU21 luma error map (float32)."""
    pc = rgb_to_pu21_luma(cand_rgb, ref_white_nits)
    pr = rgb_to_pu21_luma(ref_rgb, ref_white_nits)
    return np.abs(pc - pr).astype(np.float32)


def compute_pu21_stats(
    cand_rgb: Any,
    ref_rgb: Any,
    ref_white_nits: float = 200.0,
) -> dict[str, float]:
    """Perceptual PU21 statistics between candidate and reference RGB frames.

    Returns:
      - `pu21_psnr_db`: PSNR on PU21 luma with peak `PU21_PEAK`.
      - `pu21_mae`: mean unsigned PU21 luma error.
      - `pu21_bias_mean`: **signed** mean `PU21(cand) - PU21(ref)`; negative
        values flag systemic darkening / highlight clamping.
      - `pu21_bias_p95`: signed 95th percentile of the bias (positive tail).
      - `pu21_bias_abs_p95`: 95th percentile of `|bias|` (unsigned tail).
      - `chroma_bias_rg`, `chroma_bias_yb`: signed mean opponent chroma bias
        in the log2 luminance domain; catches hue shifts and tint drift.
    """
    cand = _as_rgb_linear(cand_rgb, "cand_rgb")
    ref = _as_rgb_linear(ref_rgb, "ref_rgb")
    if cand.shape != ref.shape:
        raise ValueError(f"cand_rgb shape {cand.shape} != ref_rgb shape {ref.shape}")
    pc = rgb_to_pu21_luma(cand, ref_white_nits)
    pr = rgb_to_pu21_luma(ref, ref_white_nits)
    diff = pc - pr
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10((PU21_PEAK * PU21_PEAK) / mse))
    rg_c, yb_c = _log_opponent(cand, ref_white_nits)
    rg_r, yb_r = _log_opponent(ref, ref_white_nits)
    return {
        "pu21_psnr_db": psnr,
        "pu21_mae": float(np.mean(np.abs(diff))),
        "pu21_bias_mean": float(np.mean(diff)),
        "pu21_bias_p95": float(np.percentile(diff, 95)),
        "pu21_bias_abs_p95": float(np.percentile(np.abs(diff), 95)),
        "chroma_bias_rg": float(np.mean(rg_c - rg_r)),
        "chroma_bias_yb": float(np.mean(yb_c - yb_r)),
    }


# ---------------------------------------------------------------------------
# HDR-FLIP exposure-stop locking
# ---------------------------------------------------------------------------

# FLIP's default ACES approximation with the 0.6 pre-exposure cancelled:
#   y(x) = (k0 x^2 + k1 x + k2) / (k3 x^2 + k4 x + k5)
_ACES_K = (
    0.6 * 0.6 * 2.51,
    0.6 * 0.03,
    0.0,
    0.6 * 0.6 * 2.43,
    0.6 * 0.59,
    0.14,
)
HDR_FLIP_TARGET_LDR = 0.85


def _aces_x_at_target(t: float) -> float:
    """Positive root of ACES(x) == t (FLIP's start/stop exposure xMax)."""
    k0, k1, k2, k3, k4, k5 = _ACES_K
    a = t * k3 - k0
    b = t * k4 - k1
    c = t * k5 - k2
    if abs(a) < 1e-12:
        return -c / b
    disc = b * b - 4.0 * a * c
    # Root with the positive sign reproduces FLIP's xMax (~2.119 at t=0.85).
    r1 = (-b + math.sqrt(max(disc, 0.0))) / (2.0 * a)
    r2 = (-b - math.sqrt(max(disc, 0.0))) / (2.0 * a)
    return r1 if r1 > 0.0 else r2


HDR_FLIP_X_MAX = _aces_x_at_target(HDR_FLIP_TARGET_LDR)
HDR_FLIP_MIN_LUMA = 1e-4  # cd/m^2 guard against degenerate dark clips
HDR_FLIP_EMPTY_RANGE = (0.0, 0.0)
HDR_FLIP_EXPOSURE_BOUNDS = (-16.0, 24.0)


def _frame_luminance(frame: Any) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim >= 3 and arr.shape[-1] >= 3:
        y = (
            _LUMA_COEFFS[0] * arr[..., 0]
            + _LUMA_COEFFS[1] * arr[..., 1]
            + _LUMA_COEFFS[2] * arr[..., 2]
        )
    else:
        y = arr
    y = np.where(np.isfinite(y), y, 0.0)
    return np.maximum(y, 0.0)


def estimate_clip_hdr_exposures(
    ref_frames: Sequence[Any] | Any,
) -> tuple[float, float]:
    """Deterministic clip-level HDR-FLIP `(startExposure, stopExposure)` stops.

    Follows FLIP's own automatic exposure bounds:
      startExposure = log2(xMax / Y_max),  stopExposure = log2(xMax / Y_median)
    where `xMax = ACES^{-1}(0.85)` and `Y_max` / `Y_median` are computed once
    over all finite, positive reference luminance pixels across the clip, so
    every frame shares one locked exposure ramp (no per-frame exposure drift).

    Guards: all-zero/empty clips return `(0.0, 0.0)`; dark pixels clamp to a
    tiny positive floor (`1e-4` cd/m^2); both stops clamp to `[-16, 24]` and
    satisfy `start <= stop`.
    """
    if ref_frames is None:
        return HDR_FLIP_EMPTY_RANGE
    frames = ref_frames if isinstance(ref_frames, (list, tuple)) else list(ref_frames)
    chunks: list[np.ndarray] = []
    for frame in frames:
        y = _frame_luminance(frame)
        pos = y[y > 0.0]
        if pos.size:
            chunks.append(pos.reshape(-1))
    if not chunks:
        return HDR_FLIP_EMPTY_RANGE
    values = np.concatenate(chunks)
    y_max = float(np.max(values))
    y_median = float(np.median(values))
    y_max = max(y_max, HDR_FLIP_MIN_LUMA)
    y_median = max(y_median, HDR_FLIP_MIN_LUMA)
    start = math.log2(HDR_FLIP_X_MAX / y_max)
    stop = math.log2(HDR_FLIP_X_MAX / y_median)
    lo, hi = HDR_FLIP_EXPOSURE_BOUNDS
    start = min(max(start, lo), hi)
    stop = min(max(stop, lo), hi)
    if stop < start:
        stop = start
    return (float(start), float(stop))


def hdr_flip_parameters(exposures: tuple[float, float] | Sequence[float] | None) -> dict[str, float] | None:
    """Convert a `(start, stop)` tuple to FLIP `parameters` dict (or None)."""
    if exposures is None:
        return None
    start, stop = float(exposures[0]), float(exposures[1])
    return {"startExposure": start, "stopExposure": stop}


def flip_evaluate(
    fe: Any,
    ref_img: Any,
    cand_img: Any,
    mode: str,
    parameters: Mapping[str, Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Call `flip_evaluator.evaluate` with optional locked exposure parameters.

    Passes `parameters` only when the evaluator signature accepts it; older
    `flip_evaluator` builds (or simple test doubles) fall back cleanly to the
    positional `applyMagma=False` call.
    """
    if parameters is not None:
        accepts = True
        try:
            sig = inspect.signature(fe.evaluate)
            params = sig.parameters.values()
            accepts = "parameters" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params
            )
        except (TypeError, ValueError):
            accepts = True
        if accepts:
            try:
                return fe.evaluate(
                    ref_img, cand_img, mode,
                    applyMagma=False,
                    parameters=dict(parameters),
                )
            except TypeError:
                pass
    return fe.evaluate(ref_img, cand_img, mode, applyMagma=False)


# ---------------------------------------------------------------------------
# Motion / depth warping and disocclusion masks
# ---------------------------------------------------------------------------

def motion_coords(oh: int, ow: int, mv_uv: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sampling coords (px, py) and in-bounds mask for UV motion."""
    mv = np.asarray(mv_uv, dtype=np.float32)
    ys, xs = np.mgrid[0:oh, 0:ow].astype(np.float32)
    px = xs + mv[..., 0] * np.float32(ow)
    py = ys + mv[..., 1] * np.float32(oh)
    in_bounds = (
        np.isfinite(px) & np.isfinite(py)
        & (px >= 0.0) & (px <= np.float32(ow - 1))
        & (py >= 0.0) & (py <= np.float32(oh - 1))
    )
    return px, py, in_bounds


def warp_bilinear(prev_img: np.ndarray, mv_uv: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear backward warp of prev_img by UV motion; returns (warped, in_bounds)."""
    img = np.asarray(prev_img, dtype=np.float32)
    mv = np.asarray(mv_uv, dtype=np.float32)
    if img.ndim not in (2, 3):
        raise ValueError("prev_img must be 2D or 3D")
    if mv.ndim != 3 or mv.shape[2] != 2:
        raise ValueError("mv_uv must have shape (oh, ow, 2)")
    oh, ow = img.shape[:2]
    if mv.shape[:2] != (oh, ow):
        raise ValueError("mv_uv spatial shape must match prev_img")
    px, py, in_bounds = motion_coords(oh, ow, mv)
    safe_px = np.clip(
        np.where(np.isfinite(px), px, np.float32(0.0)),
        np.float32(0.0), np.float32(ow - 1),
    )
    safe_py = np.clip(
        np.where(np.isfinite(py), py, np.float32(0.0)),
        np.float32(0.0), np.float32(oh - 1),
    )
    x0 = np.floor(safe_px).astype(np.int64)
    y0 = np.floor(safe_py).astype(np.int64)
    x1 = np.minimum(x0 + 1, ow - 1)
    y1 = np.minimum(y0 + 1, oh - 1)
    wx = safe_px - x0.astype(np.float32)
    wy = safe_py - y0.astype(np.float32)
    if img.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    tl = img[y0, x0]
    tr = img[y0, x1]
    bl = img[y1, x0]
    br = img[y1, x1]
    warped = (
        (np.float32(1.0) - wy) * ((np.float32(1.0) - wx) * tl + wx * tr)
        + wy * ((np.float32(1.0) - wx) * bl + wx * br)
    )
    return warped.astype(np.float32, copy=False), in_bounds


def compute_disocclusion_mask(depth_curr: np.ndarray, depth_prev: np.ndarray | None,
                              mv_uv: np.ndarray, depth_thr: float = 0.05
                              ) -> tuple[np.ndarray, np.ndarray]:
    """Mark out-of-bounds and depth-inconsistent pixels as disoccluded."""
    mv = np.asarray(mv_uv, dtype=np.float32)
    oh, ow = mv.shape[:2]
    disocc: np.ndarray
    if depth_prev is not None:
        warped_depth, in_bounds = warp_bilinear(
            np.asarray(depth_prev, dtype=np.float32), mv
        )
        disocc = ~in_bounds
        if depth_curr is not None:
            dcurr = np.asarray(depth_curr, dtype=np.float32)
            disocc = disocc | ~np.isfinite(dcurr) | ~np.isfinite(warped_depth) | (
                np.abs(dcurr - warped_depth) > np.float32(depth_thr)
            )
        else:
            disocc = np.ones_like(in_bounds, dtype=bool)
    else:
        _, _, in_bounds = motion_coords(oh, ow, mv)
        disocc = ~in_bounds
    return disocc, in_bounds


# ---------------------------------------------------------------------------
# Attribution masks (static / motion / disocc / depth_edge / highlight)
# ---------------------------------------------------------------------------

def _sobel_magnitude(img: np.ndarray) -> np.ndarray:
    p = np.pad(img, 1, mode="edge")
    gx = (
        p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]
        - p[:-2, :-2] - 2.0 * p[1:-1, :-2] - p[2:, :-2]
    )
    gy = (
        p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        - p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
    )
    return np.hypot(gx, gy).astype(np.float32)


def _depth_edge_mask(depth_up: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    """Top depth discontinuities via Sobel on log-normalized depth."""
    d = np.asarray(depth_up, dtype=np.float32)
    if d.ndim != 2:
        raise ValueError("depth_up must be 2D")
    finite = np.isfinite(d)
    if not np.any(finite):
        return np.zeros(d.shape, dtype=bool)
    lo = float(np.min(d[finite]))
    hi = float(np.max(d[finite]))
    span = hi - lo
    if span <= 1e-8:
        return np.zeros(d.shape, dtype=bool)
    d_clean = np.where(finite, d, lo)
    norm = np.clip((d_clean - lo) / span, 0.0, 1.0)
    log_depth = np.log2(1.0 + 15.0 * norm)
    grad = _sobel_magnitude(log_depth)
    grad = np.where(finite, grad, 0.0)
    if float(np.max(grad)) <= 1e-6:
        return np.zeros(d.shape, dtype=bool)
    thr = float(np.percentile(grad[finite], percentile))
    mask = (grad >= thr) & (grad > 1e-6) & finite
    if not np.any(mask):
        # Degenerate percentile (e.g. threshold equals max); keep the peak.
        mask = (grad >= float(np.max(grad))) & (grad > 1e-6) & finite
    return mask


def _highlight_mask(ref_rgb: Any, highlight_luma: float = 1.0) -> np.ndarray:
    """Pixels whose reference scene-linear luminance exceeds `highlight_luma`."""
    arr = np.asarray(ref_rgb, dtype=np.float64)
    if arr.ndim >= 3 and arr.shape[-1] >= 3:
        y = (
            _LUMA_COEFFS[0] * arr[..., 0]
            + _LUMA_COEFFS[1] * arr[..., 1]
            + _LUMA_COEFFS[2] * arr[..., 2]
        )
    elif arr.ndim == 2:
        y = arr
    else:
        raise ValueError("ref_rgb must be 2D luma or (..., 3) RGB")
    return np.isfinite(y) & (y > float(highlight_luma))


def compute_attribution_masks(
    err_map: Any,
    mv_up: np.ndarray | None = None,
    depth_up: np.ndarray | None = None,
    prev_depth_up: np.ndarray | None = None,
    ref_rgb: Any | None = None,
    *,
    depth_thr: float = 0.05,
    motion_thr_px: float = 0.5,
    depth_edge_percentile: float = 90.0,
    highlight_luma: float = 1.0,
) -> dict[str, np.ndarray]:
    """Build boolean attribution masks shaped like `err_map` (squeezed to 2D).

    Existing semantics (unchanged from `verify_dll.compute_masked_flip`):
      - `static`: not disoccluded and |mv| < `motion_thr_px`.
      - `motion`: not disoccluded and |mv| >= `motion_thr_px`.
      - `disocc`: out-of-bounds motion or depth mismatch vs warped prev depth.
    New:
      - `depth_edge`: top depth discontinuities (Sobel on log-normalized
        depth); catches thin-geometry shimmer and edge ringing.
      - `highlight`: reference luminance above `highlight_luma` scene-linear
        (1.0 == display white); catches firefly explosions/clamping.
    When `mv_up` is None the motion/depth masks are all False (buckets None).
    """
    err = np.squeeze(np.asarray(err_map, dtype=np.float32))
    if err.ndim != 2:
        raise ValueError("err_map must squeeze to 2D")
    oh, ow = err.shape
    zeros = np.zeros((oh, ow), dtype=bool)

    if mv_up is not None:
        mv = np.asarray(mv_up, dtype=np.float32)
        if mv.ndim != 3 or mv.shape[2] != 2 or mv.shape[:2] != (oh, ow):
            raise ValueError("mv_up must have shape (oh, ow, 2) matching err_map")
        mv_px = np.hypot(
            mv[..., 0] * np.float32(ow),
            mv[..., 1] * np.float32(oh),
        )
        if depth_up is not None:
            disocc, _ = compute_disocclusion_mask(depth_up, prev_depth_up, mv, depth_thr)
        else:
            _, _, in_bounds = motion_coords(oh, ow, mv)
            disocc = ~in_bounds
        static_mask = (~disocc) & (mv_px < np.float32(motion_thr_px))
        motion_mask = (~disocc) & (mv_px >= np.float32(motion_thr_px))
        disocc_mask = disocc
    else:
        static_mask = zeros.copy()
        motion_mask = zeros.copy()
        disocc_mask = zeros.copy()

    if depth_up is not None:
        d = np.asarray(depth_up, dtype=np.float32)
        if d.shape != (oh, ow):
            raise ValueError("depth_up must match err_map spatial shape")
        depth_edge_mask = _depth_edge_mask(d, depth_edge_percentile)
    else:
        depth_edge_mask = zeros.copy()

    if ref_rgb is not None:
        highlight_mask = _highlight_mask(ref_rgb, highlight_luma)
        if highlight_mask.shape != (oh, ow):
            raise ValueError("ref_rgb spatial shape must match err_map")
    else:
        highlight_mask = zeros.copy()

    return {
        "static": static_mask,
        "motion": motion_mask,
        "disocc": disocc_mask,
        "depth_edge": depth_edge_mask,
        "highlight": highlight_mask,
    }


def bucket_error_map(
    err_map: Any,
    masks: Mapping[str, np.ndarray],
) -> dict[str, float | None]:
    """Mean finite error inside each boolean mask (`None` when empty)."""
    err = np.squeeze(np.asarray(err_map, dtype=np.float32))
    if err.ndim != 2:
        raise ValueError("err_map must squeeze to 2D")
    out: dict[str, float | None] = {}
    for name, mask in masks.items():
        m = np.asarray(mask, dtype=bool)
        if m.shape != err.shape:
            raise ValueError(f"mask {name!r} shape {m.shape} != err_map shape {err.shape}")
        vals = err[m]
        vals = vals[np.isfinite(vals)]
        out[name] = float(np.mean(vals)) if vals.size else None
    return out


def compute_masked_flip(
    err_map: Any,
    mv_uv: np.ndarray,
    depth_curr: np.ndarray | None = None,
    depth_prev: np.ndarray | None = None,
    depth_thr: float = 0.05,
    motion_thr_px: float = 0.5,
    ref_rgb: Any | None = None,
) -> dict[str, float | None]:
    """Partition an HDR-FLIP error map into attribution buckets.

    Returns keys `flip_static`, `flip_motion`, `flip_disocc`,
    `flip_depth_edge`, `flip_highlight`.
    """
    masks = compute_attribution_masks(
        err_map,
        mv_up=mv_uv,
        depth_up=depth_curr,
        prev_depth_up=depth_prev,
        ref_rgb=ref_rgb,
        depth_thr=depth_thr,
        motion_thr_px=motion_thr_px,
    )
    buckets = bucket_error_map(err_map, masks)
    return {f"flip_{name}": val for name, val in buckets.items()}


# ---------------------------------------------------------------------------
# Paired bootstrap statistics
# ---------------------------------------------------------------------------

def paired_bootstrap_delta(
    cand_values: Sequence[float],
    base_values: Sequence[float],
    *,
    higher_is_better: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Deterministic seeded paired bootstrap over per-clip deltas.

    Deltas are `cand_i - base_i`. For lower-is-better metrics a negative delta
    is an improvement; for `higher_is_better=True` a positive delta improves.
    The verdict is `"improved"` / `"regressed"` only when the confidence
    interval excludes 0 in the respective direction, otherwise
    `"inconclusive"`.
    """
    cand = np.asarray(cand_values, dtype=np.float64).reshape(-1)
    base = np.asarray(base_values, dtype=np.float64).reshape(-1)
    if cand.size != base.size:
        raise ValueError(
            f"paired samples must have equal length ({cand.size} != {base.size})"
        )
    valid = np.isfinite(cand) & np.isfinite(base)
    cand = cand[valid]
    base = base[valid]
    n = int(cand.size)
    if n == 0:
        return {
            "n": 0,
            "mean_delta": None,
            "median_delta": None,
            "ci95_low": None,
            "ci95_high": None,
            "worst_delta": None,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "verdict": "inconclusive",
            "higher_is_better": bool(higher_is_better),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "confidence": float(confidence),
        }
    deltas = cand - base
    if higher_is_better:
        win = deltas > 0.0
        loss = deltas < 0.0
        worst_delta = float(np.min(deltas))
    else:
        win = deltas < 0.0
        loss = deltas > 0.0
        worst_delta = float(np.max(deltas))
    ties = int(np.sum(deltas == 0.0))
    rng = np.random.default_rng(int(seed))
    n_boot = max(1, int(n_boot))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = deltas[idx].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    ci_low = float(np.percentile(boot_means, 100.0 * alpha))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    if higher_is_better:
        if ci_low > 0.0:
            verdict = "improved"
        elif ci_high < 0.0:
            verdict = "regressed"
        else:
            verdict = "inconclusive"
    else:
        if ci_high < 0.0:
            verdict = "improved"
        elif ci_low > 0.0:
            verdict = "regressed"
        else:
            verdict = "inconclusive"
    return {
        "n": n,
        "mean_delta": float(np.mean(deltas)),
        "median_delta": float(np.median(deltas)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "worst_delta": worst_delta,
        "wins": int(np.sum(win)),
        "ties": ties,
        "losses": int(np.sum(loss)),
        "verdict": verdict,
        "higher_is_better": bool(higher_is_better),
        "n_boot": n_boot,
        "seed": int(seed),
        "confidence": float(confidence),
    }
