#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Analytic edge-case patterns shared by the training hard overlays and the strobe probe.

Single source of truth for the 4 probe ROIs (thin_stripes, led_matrix, floor_grate,
angled_louvers). Coordinates are output-space pixel centres (`x = ix + 0.5`,
`y = iy + 0.5`) in output pixels, after any pan offset.

Fixes from the 2026-12-29 EdgeSynthAudit:
  - thin_stripes pitch 5.2 / bar 2.4 output px (was 4.0 / 1.2: an exact commensurate
    beat with the 2x render grid -> 42% of frames had all-dark LR);
  - floor_grate v-bar min pitch 4 output px (was 2.0 = output Nyquist);
  - GT is band-limited via the `ss` supersample argument; LR is evaluated analytically
    at the exact jittered render coordinates (no raster round-trip).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

# ROI boxes in normalized frame coords: (u0, u1, v0, v1) fractions of (ow, oh)
ROI_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "thin_stripes": (0.06, 0.44, 0.10, 0.38),
    "led_matrix": (0.56, 0.94, 0.10, 0.38),
    "floor_grate": (0.06, 0.44, 0.54, 0.88),
    "angled_louvers": (0.56, 0.94, 0.54, 0.88),
}
BG_BOX = (0.15, 0.85, 0.42, 0.50)

# --- pattern constants (output px) ------------------------------------------------
TS_PITCH = 5.2
TS_BAR = 2.4
TS_COLOR = np.array([2.8, 2.2, 0.2], np.float32)
TS_PLATE = np.array([0.03, 0.03, 0.04], np.float32)

LED_DOT_PITCH = 3.0
LED_DOT = 1.2
LED_BAR_PITCH = 3.5
LED_BAR = 1.2
LED_GAP = 24.0
LED_GAP_ON = 20.0
LED_DOT_COLOR = np.array([0.15, 3.2, 1.4], np.float32)
LED_BAR_COLOR = np.array([3.5, 0.25, 0.15], np.float32)
LED_PLATE = np.array([0.02, 0.02, 0.025], np.float32)

FG_H_COEF = 4.5
FG_H_DUTY = 0.35
FG_V_C0 = 0.08      # v-bar pitch = 1/(C0+C1): 4.0 px at t=0 -> 12.5 px at t=1
FG_V_C1 = 0.17
FG_V_DUTY = 0.28
FG_PLATE = np.array([0.04, 0.045, 0.055], np.float32)
FG_REFL = (
    np.array([0.3, 2.8, 3.2], np.float32),
    np.array([3.2, 0.4, 0.3], np.float32),
    np.array([3.0, 3.0, 3.0], np.float32),
)

AL_ANGLE = np.float32(np.deg2rad(20.0))
AL_PITCH = 4.2
AL_BAR = 1.1
AL_COLOR = np.array([0.25, 1.3, 0.85], np.float32)
AL_PLATE = np.array([0.03, 0.09, 0.06], np.float32)


def pattern_thin_stripes(
    xx: np.ndarray, yy: np.ndarray, w: float, h: float, p: Optional[dict] = None
) -> np.ndarray:
    """Dark plate + thin HDR yellow horizontal bars. `xx, yy`: box-relative coords."""
    if p is None:
        plate, color, pitch, bar, phase = TS_PLATE, TS_COLOR, TS_PITCH, TS_BAR, 0.0
    else:
        plate, color = p["plate"], p["color"]
        pitch, bar, phase = p["pitch"], p["bar"], p["phase"]
    rgb = np.empty(xx.shape + (3,), dtype=np.float32)
    rgb[...] = plate
    bars = np.mod(yy - phase, pitch) < bar
    rgb[bars] = color
    return rgb


def pattern_led_matrix(
    xx: np.ndarray, yy: np.ndarray, w: float, h: float, p: Optional[dict] = None
) -> np.ndarray:
    """Dark plate + green dot matrix (left half) + red scanline bars (right half)."""
    if p is None:
        plate, dot_color, bar_color = LED_PLATE, LED_DOT_COLOR, LED_BAR_COLOR
        dot_pitch, dot, bar_pitch, bar = LED_DOT_PITCH, LED_DOT, LED_BAR_PITCH, LED_BAR
        gap, gap_on, phase_x, phase_y = LED_GAP, LED_GAP_ON, 0.0, 0.0
    else:
        plate, dot_color, bar_color = p["plate"], p["dot_color"], p["bar_color"]
        dot_pitch, dot, bar_pitch, bar = p["dot_pitch"], p["dot"], p["bar_pitch"], p["bar"]
        gap, gap_on = p["gap"], p["gap_on"]
        phase_x, phase_y = p["phase_x"], p["phase_y"]
    rgb = np.empty(xx.shape + (3,), dtype=np.float32)
    rgb[...] = plate
    left = xx < 0.5 * w
    right = ~left
    dots = (
        left
        & (np.mod(xx - phase_x, dot_pitch) < dot)
        & (np.mod(yy - phase_y, dot_pitch) < dot)
    )
    rgb[dots] = dot_color
    bars = (
        right
        & (np.mod(yy - phase_y, bar_pitch) < bar)
        & (np.mod(xx - phase_x, gap) < gap_on)
    )
    rgb[bars] = bar_color
    return rgb


def pattern_floor_grate(
    xx: np.ndarray, yy: np.ndarray, w: float, h: float, p: Optional[dict] = None
) -> np.ndarray:
    """Dark plate + perspective-foreshortened metallic grid, 3 colour bands."""
    if p is None:
        plate = FG_PLATE
        refl_tbl = np.stack(FG_REFL).astype(np.float32)
        h_coef, h_duty = FG_H_COEF, FG_H_DUTY
        v_c0, v_c1, v_duty = FG_V_C0, FG_V_C1, FG_V_DUTY
        phase_u = phase_v = 0.0
    else:
        plate = p["plate"]
        refl_tbl = np.asarray(p["refl"], dtype=np.float32)
        h_coef, h_duty = p["h_coef"], p["h_duty"]
        v_c0, v_c1, v_duty = p["v_c0"], p["v_c1"], p["v_duty"]
        phase_u, phase_v = p["phase_u"], p["phase_v"]
    rgb = np.empty(xx.shape + (3,), dtype=np.float32)
    rgb[...] = plate
    t = np.clip(yy / max(h, 1e-6), 0.0, 1.0)
    p_v = 1.0 / (0.18 + 0.82 * t)
    h_bars = np.mod(p_v * h_coef + phase_v, 1.0) < h_duty
    v_bars = np.mod((xx - 0.5 * w) * (v_c0 + v_c1 * (1.0 - t)) + phase_u, 1.0) < v_duty
    ribs = h_bars | v_bars
    bu = xx / max(w, 1e-6)
    refl = np.where(
        (bu < 1.0 / 3.0)[..., None],
        refl_tbl[0],
        np.where((bu < 2.0 / 3.0)[..., None], refl_tbl[1], refl_tbl[2]),
    )
    atten = (1.0 - 0.3 * t)[..., None]
    rgb = np.where(ribs[..., None], refl * atten, rgb)
    return rgb


def pattern_angled_louvers(
    xx: np.ndarray, yy: np.ndarray, w: float, h: float, p: Optional[dict] = None
) -> np.ndarray:
    """Dark plate + ~20 deg off horizontal slats."""
    if p is None:
        plate, color, angle, pitch, bar, phase = (
            AL_PLATE, AL_COLOR, AL_ANGLE, AL_PITCH, AL_BAR, 0.0,
        )
    else:
        plate, color = p["plate"], p["color"]
        angle, pitch, bar, phase = p["angle"], p["pitch"], p["bar"], p["phase"]
    rgb = np.empty(xx.shape + (3,), dtype=np.float32)
    rgb[...] = plate
    s = yy * np.float32(np.cos(angle)) - xx * np.float32(np.sin(angle))
    slats = np.mod(s - phase, pitch) < bar
    rgb[slats] = color
    return rgb


PATTERN_FUNCS = {
    "thin_stripes": pattern_thin_stripes,
    "led_matrix": pattern_led_matrix,
    "led_dot_matrix": pattern_led_matrix,  # training-overlay kind alias
    "floor_grate": pattern_floor_grate,
    "angled_louvers": pattern_angled_louvers,
}

# --- seeded scene parameterization (probe seed sweeps) -----------------------------
# `scene_params(seed)` returns a full parameter dict for `eval_probe_scene`. Seed 0
# (or `params=None`) is the fixed default scene, bit-identical to the pre-seed probe.
# Invariants (2026-12-29 EdgeSynthAudit): thin-stripes and louver pitches are offset
# from the even 2x-render grid (non-commensurate), floor-grate min v-bar pitch >= 4
# output px, and the ROI boxes stay disjoint inside the frame.
_HDR_PALETTE = (
    (2.8, 2.2, 0.2),    # yellow (default TS_COLOR)
    (0.25, 2.4, 2.8),   # cyan
    (2.9, 0.3, 2.1),    # magenta
    (2.5, 2.5, 2.3),    # white
    (0.3, 2.8, 0.5),    # green
    (2.8, 1.2, 0.2),    # orange
)


def scene_params(seed: int) -> Dict[str, Any]:
    """Seeded probe-scene parameters (seed 0 = the fixed default scene)."""
    rng = np.random.default_rng(int(seed))

    def _palette_color() -> Tuple[float, float, float]:
        c = np.asarray(_HDR_PALETTE[int(rng.integers(len(_HDR_PALETTE)))], np.float32)
        c = c * float(rng.uniform(0.75, 1.25))
        return (float(c[0]), float(c[1]), float(c[2]))

    def _dark_plate() -> Tuple[float, float, float]:
        c = np.array([0.03, 0.03, 0.035], np.float32) * float(rng.uniform(0.7, 1.6))
        return (float(c[0]), float(c[1]), float(c[2]))

    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    for name, (u0, u1, v0, v1) in ROI_BOXES.items():
        boxes[name] = (
            float(u0 + rng.uniform(-0.02, 0.02)),
            float(u1 + rng.uniform(-0.02, 0.02)),
            float(v0 + rng.uniform(-0.02, 0.02)),
            float(v1 + rng.uniform(-0.02, 0.02)),
        )
    bg_box = (
        float(BG_BOX[0] + rng.uniform(-0.05, 0.05)),
        float(BG_BOX[1] + rng.uniform(-0.05, 0.05)),
        float(BG_BOX[2] + rng.uniform(-0.005, 0.005)),
        float(BG_BOX[3] + rng.uniform(-0.005, 0.005)),
    )

    ts_pitch = float(rng.choice([4.0, 6.0])) + float(rng.uniform(0.28, 1.72))
    al_pitch = float(rng.choice([4.0, 6.0])) + float(rng.uniform(0.28, 1.72))
    al_angle = float(np.deg2rad(float(rng.uniform(12.0, 32.0)) * float(rng.choice([-1.0, 1.0]))))
    led_dot_pitch = float(rng.uniform(2.6, 3.8))
    led_bar_pitch = float(rng.uniform(2.8, 4.4))
    led_gap = float(rng.uniform(16.0, 30.0))
    fg_c0 = float(rng.uniform(0.06, 0.10))
    fg_c1 = float(rng.uniform(0.08, 0.24 - fg_c0))  # min v-bar pitch 1/(c0+c1) >= 4.17 px
    bg_rgb = np.array([1.02, 0.98, 0.92], np.float32) * (
        1.0 + rng.uniform(-0.04, 0.04, 3).astype(np.float32)
    )
    return {
        "roi_boxes": boxes,
        "bg_box": bg_box,
        "bg": {
            "base": float(rng.uniform(0.12, 0.20)),
            "amp": float(rng.uniform(0.02, 0.05)),
            "fx": float(rng.uniform(0.025, 0.065)),
            "fy": float(rng.uniform(0.025, 0.06)),
            "phx": float(rng.uniform(0.0, 2.0 * np.pi)),
            "phy": float(rng.uniform(0.0, 2.0 * np.pi)),
            "rgb": (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])),
        },
        "thin_stripes": {
            "pitch": ts_pitch,
            "bar": ts_pitch * float(rng.uniform(0.32, 0.50)),
            "phase": float(rng.uniform(0.0, ts_pitch)),
            "color": _palette_color(),
            "plate": _dark_plate(),
        },
        "led_matrix": {
            "dot_pitch": led_dot_pitch,
            "dot": led_dot_pitch * float(rng.uniform(0.34, 0.46)),
            "bar_pitch": led_bar_pitch,
            "bar": led_bar_pitch * float(rng.uniform(0.30, 0.45)),
            "gap": led_gap,
            "gap_on": led_gap - float(rng.uniform(3.0, 6.0)),
            "phase_x": float(rng.uniform(0.0, led_dot_pitch)),
            "phase_y": float(rng.uniform(0.0, led_dot_pitch)),
            "dot_color": _palette_color(),
            "bar_color": _palette_color(),
            "plate": _dark_plate(),
        },
        "floor_grate": {
            "h_coef": float(rng.uniform(3.6, 6.0)),
            "h_duty": float(rng.uniform(0.26, 0.42)),
            "v_c0": fg_c0,
            "v_c1": fg_c1,
            "v_duty": float(rng.uniform(0.20, 0.35)),
            "phase_u": float(rng.uniform(0.0, 1.0)),
            "phase_v": float(rng.uniform(0.0, 1.0)),
            "refl": (_palette_color(), _palette_color(), _palette_color()),
            "plate": _dark_plate(),
        },
        "angled_louvers": {
            "angle": al_angle,
            "pitch": al_pitch,
            "bar": al_pitch * float(rng.uniform(0.22, 0.36)),
            "phase": float(rng.uniform(0.0, al_pitch)),
            "color": _palette_color(),
            "plate": _dark_plate(),
        },
    }


def eval_probe_scene(
    X: np.ndarray,
    Y: np.ndarray,
    ow: int,
    oh: int,
    vx: float = 0.0,
    vy: float = 0.0,
    frame: int = 0,
    ss: int = 1,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Analytic probe scene at 1-D output-space pixel-centre coordinates.

    `X` (ow_out,) and `Y` (oh_out,) may be any monotonic grid (output or render res,
    jittered or not). `ss > 1` supersamples each ROI pattern over an `ss x ss` box
    (band-limited GT); the smooth plaster background needs no supersampling.
    `params` (from `scene_params(seed)`) overrides the fixed default scene.
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    nx, ny = int(X.size), int(Y.size)
    u1 = X[None, :] - np.float32(vx * frame)
    v1 = Y[:, None] - np.float32(vy * frame)
    rgb = np.empty((ny, nx, 3), dtype=np.float32)
    if params is None:
        base = 0.16 + 0.03 * np.sin(u1 * 0.04) * np.cos(v1 * 0.035)
        rgb[..., 0] = base * 1.02
        rgb[..., 1] = base * 0.98
        rgb[..., 2] = base * 0.92
        roi_boxes, bg_box = ROI_BOXES, BG_BOX
    else:
        bg = params["bg"]
        base = bg["base"] + bg["amp"] * np.sin(u1 * bg["fx"] + bg["phx"]) * np.cos(
            v1 * bg["fy"] + bg["phy"]
        )
        bg_rgb = bg["rgb"]
        rgb[..., 0] = base * bg_rgb[0]
        rgb[..., 1] = base * bg_rgb[1]
        rgb[..., 2] = base * bg_rgb[2]
        roi_boxes, bg_box = params["roi_boxes"], params["bg_box"]

    screen_ok = (
        (X[None, :] >= 4.0) & (X[None, :] <= ow - 5.0)
        & (Y[:, None] >= 4.0) & (Y[:, None] <= oh - 5.0)
    )
    masks: Dict[str, np.ndarray] = {}
    for name, (u0f, u1f, v0f, v1f) in roi_boxes.items():
        u0, u1 = u0f * ow + vx * frame, u1f * ow + vx * frame
        v0, v1 = v0f * oh + vy * frame, v1f * oh + vy * frame
        cols = np.where((X >= u0) & (X < u1))[0]
        rows = np.where((Y >= v0) & (Y < v1))[0]
        m = np.zeros((ny, nx), dtype=bool)
        if cols.size and rows.size:
            xx = np.broadcast_to(X[cols][None, :] - np.float32(u0), (rows.size, cols.size))
            yy = np.broadcast_to(Y[rows][:, None] - np.float32(v0), (rows.size, cols.size))
            w, h = float(u1 - u0), float(v1 - v0)
            fn = PATTERN_FUNCS[name]
            pp = None if params is None else params[name]
            if ss > 1:
                acc = np.zeros((rows.size, cols.size, 3), dtype=np.float32)
                for i in range(ss):
                    ox = np.float32((i + 0.5) / ss - 0.5)
                    for j in range(ss):
                        oy = np.float32((j + 0.5) / ss - 0.5)
                        acc += fn(xx + ox, yy + oy, w, h, pp)
                pat = acc / np.float32(ss * ss)
            else:
                pat = fn(xx, yy, w, h, pp)
            rgb[np.ix_(rows, cols)] = pat
            m[np.ix_(rows, cols)] = True
        masks[name] = m & screen_ok

    bu0, bu1 = bg_box[0] * ow, bg_box[1] * ow
    bv0, bv1 = bg_box[2] * oh, bg_box[3] * oh
    mb = np.zeros((ny, nx), dtype=bool)
    cols = np.where((X >= bu0) & (X < bu1))[0]
    rows = np.where((Y >= bv0) & (Y < bv1))[0]
    if cols.size and rows.size:
        mb[np.ix_(rows, cols)] = True
    masks["bg_flat"] = mb & screen_ok
    return rgb, masks


def overlay_box_pattern(
    kind: str,
    X: np.ndarray,
    Y: np.ndarray,
    x0: float,
    y0: float,
    w: float,
    h: float,
    ss: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate a probe-mirror overlay pattern in a box of the frame (output coords).

    Returns `(rgb, alpha)`: `rgb` is the box-local pattern colours (same shape as the
    grid restricted to the box) and `alpha` a boolean mask of the in-box pixels.
    Caller composites `out = where(alpha, rgb, base)`.
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    cols = np.where((X >= x0) & (X < x0 + w))[0]
    rows = np.where((Y >= y0) & (Y < y0 + h))[0]
    if not (cols.size and rows.size):
        return np.zeros((0, 0, 3), np.float32), np.zeros((0, 0), bool)
    xx = np.broadcast_to(X[cols][None, :] - np.float32(x0), (rows.size, cols.size))
    yy = np.broadcast_to(Y[rows][:, None] - np.float32(y0), (rows.size, cols.size))
    fn = PATTERN_FUNCS[kind]
    if ss > 1:
        acc = np.zeros((rows.size, cols.size, 3), dtype=np.float32)
        for i in range(ss):
            ox = np.float32((i + 0.5) / ss - 0.5)
            for j in range(ss):
                oy = np.float32((j + 0.5) / ss - 0.5)
                acc += fn(xx + ox, yy + oy, w, h)
        rgb = acc / np.float32(ss * ss)
    else:
        rgb = fn(xx, yy, w, h)
    return rgb, np.ones((rows.size, cols.size), dtype=bool)
