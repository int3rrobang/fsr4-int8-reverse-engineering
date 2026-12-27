#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exact NumPy full-chain simulator of FSR 4.1.2 Lite (PRE -> pass1..3 -> POST).

Used for:
  1. Local CPU parity verification against D3D12 `fp32-exact` and `vega-fast`
     (`fast_grid` 0.5x) without needing PyTorch installed locally.
  2. Serving as the mathematical ground truth for unit-testing `lite_model.py`
     (PyTorch STE twin) at step 0 before launching any Colab GPU training.

Supports arbitrary output resolutions (must be divisible by 8 in full mode, 16 in
stride05 mode, or padded internally) and multi-frame recurrent state (`hist`, `rec`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from t18_io import parse_t18

GAUSS_K_PRE = -3.2655114
GAUSS_K_POST = (-0.5 / (0.47 * 0.47)) * 1.4426950408889634  # * log2(e)


def halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def unpack_r11g11b10f(u32: np.ndarray) -> np.ndarray:
    """Decode packed DXGI_FORMAT_R11G11B10_FLOAT uint32 array -> float32 (..., 3)."""
    def _decode_chan(bits: np.ndarray, mbits: int) -> np.ndarray:
        exp = (bits >> mbits) & 0x1F
        mant = bits & ((1 << mbits) - 1)
        out = np.empty(bits.shape, dtype=np.float32)
        sub = exp == 0
        out[sub] = (mant[sub].astype(np.float32) / float(1 << mbits)) * (2.0 ** -14)
        norm = ~sub
        out[norm] = (1.0 + mant[norm].astype(np.float32) / float(1 << mbits)) * np.exp2(
            exp[norm].astype(np.float32) - 15.0
        )
        return out

    r = _decode_chan(u32 & 0x7FF, 6)
    g = _decode_chan((u32 >> 11) & 0x7FF, 6)
    b = _decode_chan((u32 >> 22) & 0x3FF, 5)
    return np.stack([r, g, b], axis=-1)


def apply_mulaw(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.1174 * np.log(1.0 + 150.0 * np.maximum(x, 0.0)), 0.0).astype(np.float32)


def remove_mulaw(x: np.ndarray) -> np.ndarray:
    return np.maximum((np.exp(8.51788 * x) - 1.0) * 0.006666666828095913, 0.0).astype(np.float32)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return np.stack([y, cb, cr], axis=-1).astype(np.float32)


def rq_even_s(v: np.ndarray, s: int) -> np.ndarray:
    v = np.asarray(v, dtype=np.int64)
    half_m1 = (1 << (s - 1)) - 1
    return (v + half_m1 + ((v >> s) & 1)) >> s


def rq_relu_even_s(v: np.ndarray, s: int) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=np.int64), 0)
    half_m1 = (1 << (s - 1)) - 1
    return (v + half_m1 + ((v >> s) & 1)) >> s


def clamp_s8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -128, 127).astype(np.int8)


def _mm_i8(x_i8: np.ndarray, w_i8: np.ndarray) -> np.ndarray:
    """Exact int32 matmul: x (N, K) int8 @ w (O, K).T int8 -> (N, O) int64."""
    return np.rint(x_i8.astype(np.float32) @ w_i8.astype(np.float32).T).astype(np.int64)


def _conv3x3_i8(plane_hwc: np.ndarray, w_9ocic: np.ndarray, bias_oc: np.ndarray) -> np.ndarray:
    """Zero-padded 3x3 conv matching HLSL ScratchBuffer 1-cell zero border."""
    h, w, c = plane_hwc.shape
    padded = np.zeros((h + 2, w + 2, c), dtype=np.int8)
    padded[1:h + 1, 1:w + 1, :] = plane_hwc
    acc = np.zeros((h, w, w_9ocic.shape[1]), dtype=np.int64) + bias_oc.astype(np.int64).reshape(1, 1, -1)
    for ky in range(3):
        for kx in range(3):
            tap = ky * 3 + kx
            sl = padded[ky:ky + h, kx:kx + w, :].reshape(-1, c)
            acc += _mm_i8(sl, w_9ocic[tap]).reshape(h, w, -1)
    return acc


def _sample_bilinear_clamped(img: np.ndarray, uv_x: np.ndarray, uv_y: np.ndarray) -> np.ndarray:
    """D3D12 linear-clamp texture sampling at normalized UV coords in [0, 1]."""
    h, w = img.shape[:2]
    fx = uv_x * w - 0.5
    fy = uv_y * h - 0.5
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    c00 = img[y0c, x0c]
    c10 = img[y0c, x1c]
    c01 = img[y1c, x0c]
    c11 = img[y1c, x1c]
    return (
        c00 * ((1.0 - wx) * (1.0 - wy))
        + c10 * (wx * (1.0 - wy))
        + c01 * ((1.0 - wx) * wy)
        + c11 * (wx * wy)
    ).astype(np.float32)


def _sample_catmull_rom(img: np.ndarray, uv_x: np.ndarray, uv_y: np.ndarray, five_tap: bool = False) -> np.ndarray:
    """Exact 9-tap or 5-tap Jimenez Catmull-Rom matching pre_rev_411 / pre_grid05."""
    h, w = img.shape[:2]
    sx = uv_x * w
    sy = uv_y * h
    t1x = np.floor(sx - 0.5) + 0.5
    t1y = np.floor(sy - 0.5) + 0.5
    fx = sx - t1x
    fy = sy - t1y

    w0x = fx * (-0.5 + fx * (1.0 - 0.5 * fx))
    w1x = 1.0 + fx * fx * (-2.5 + 1.5 * fx)
    w2x = fx * (0.5 + fx * (2.0 - 1.5 * fx))
    w3x = fx * fx * (-0.5 + 0.5 * fx)
    w12x = w1x + w2x
    off12x = w2x / w12x

    w0y = fy * (-0.5 + fy * (1.0 - 0.5 * fy))
    w1y = 1.0 + fy * fy * (-2.5 + 1.5 * fy)
    w2y = fy * (0.5 + fy * (2.0 - 1.5 * fy))
    w3y = fy * fy * (-0.5 + 0.5 * fy)
    w12y = w1y + w2y
    off12y = w2y / w12y

    u0 = (t1x - 1.0) / w
    u3 = (t1x + 2.0) / w
    u12 = (t1x + off12x) / w
    v0 = (t1y - 1.0) / h
    v3 = (t1y + 2.0) / h
    v12 = (t1y + off12y) / h

    if five_tap:
        wt = (w12x * w0y)[..., None]
        wl = (w0x * w12y)[..., None]
        wc = (w12x * w12y)[..., None]
        wr = (w3x * w12y)[..., None]
        wb = (w12x * w3y)[..., None]
        res = (
            _sample_bilinear_clamped(img, u12, v0) * wt
            + _sample_bilinear_clamped(img, u0, v12) * wl
            + _sample_bilinear_clamped(img, u12, v12) * wc
            + _sample_bilinear_clamped(img, u3, v12) * wr
            + _sample_bilinear_clamped(img, u12, v3) * wb
        )
        return (res / (wt + wl + wc + wr + wb)).astype(np.float32)

    res = (
        _sample_bilinear_clamped(img, u0, v0) * (w0x * w0y)[..., None]
        + _sample_bilinear_clamped(img, u12, v0) * (w12x * w0y)[..., None]
        + _sample_bilinear_clamped(img, u3, v0) * (w3x * w0y)[..., None]
        + _sample_bilinear_clamped(img, u0, v12) * (w0x * w12y)[..., None]
        + _sample_bilinear_clamped(img, u12, v12) * (w12x * w12y)[..., None]
        + _sample_bilinear_clamped(img, u3, v12) * (w3x * w12y)[..., None]
        + _sample_bilinear_clamped(img, u0, v3) * (w0x * w3y)[..., None]
        + _sample_bilinear_clamped(img, u12, v3) * (w12x * w3y)[..., None]
        + _sample_bilinear_clamped(img, u3, v3) * (w3x * w3y)[..., None]
    )
    return res.astype(np.float32)


def run_pre_numpy(
    lr_color: np.ndarray,
    lr_depth: np.ndarray,
    lr_mv: np.ndarray,
    history: np.ndarray,
    recurrent: np.ndarray,
    tensors: Dict[str, np.ndarray],
    out_hw: Tuple[int, int],
    jitter_xy: Tuple[float, float],
    reset: bool = False,
    exposure: float = 1.0,
    prev_exposure: float = 1.0,
    grid_mode: str = "full",
    history_mode: str = "catmull9",
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact NumPy PRE pass returning `(stem_i8 [H_cell, W_cell, 16], reproj [H, W, 3])`."""
    h_lr, w_lr = lr_color.shape[:2]
    h_out, w_out = out_hw
    scale_x = float(w_out) / float(w_lr)
    scale_y = float(h_out) / float(h_lr)
    inv_sx = float(w_lr) / float(w_out)
    inv_sy = float(h_lr) / float(h_out)
    origin_x = 0.5 * inv_sx - 0.5
    origin_y = 0.5 * inv_sy - 0.5

    yy, xx = np.meshgrid(np.arange(h_out, dtype=np.float32), np.arange(w_out, dtype=np.float32), indexing="ij")

    # 1. 4-tap Gaussian input upscale in MuLaw space
    in_fx = origin_x + xx * inv_sx + jitter_xy[0]
    in_fy = origin_y + yy * inv_sy + jitter_xy[1]
    xL = np.floor(in_fx).astype(np.int32)
    yT = np.floor(in_fy).astype(np.int32)
    dxL = in_fx - xL
    dyT = in_fy - yT
    X1 = np.exp2(GAUSS_K_PRE * (scale_x * dxL) ** 2)
    X2 = np.exp2(GAUSS_K_PRE * (scale_x * (1.0 - dxL)) ** 2)
    Y1 = np.exp2(GAUSS_K_PRE * (scale_y * dyT) ** 2)
    Y2 = np.exp2(GAUSS_K_PRE * (scale_y * (1.0 - dyT)) ** 2)
    wTL, wTR, wBL, wBR = X1 * Y1, X2 * Y1, X1 * Y2, X2 * Y2
    w_sum = wTL + wTR + wBL + wBR
    center_w = np.maximum(np.maximum(wTL, wTR), np.maximum(wBL, wBR))

    lr_mulaw = apply_mulaw(lr_color * exposure)

    def _load_lr(xi: np.ndarray, yi: np.ndarray) -> np.ndarray:
        xc = np.clip(xi, 0, w_lr - 1)
        yc = np.clip(yi, 0, h_lr - 1)
        return lr_mulaw[yc, xc]

    up_rgb = (
        wTL[..., None] * _load_lr(xL, yT)
        + wTR[..., None] * _load_lr(xL + 1, yT)
        + wBL[..., None] * _load_lr(xL, yT + 1)
        + wBR[..., None] * _load_lr(xL + 1, yT + 1)
    ) / w_sum[..., None]
    temporal_w = (center_w * 0.1).astype(np.float32)

    # 2. 3x3 inverted-depth MV dilation (max depth wins)
    best_d = np.full((h_out, w_out), -1e30, dtype=np.float32)
    best_x = np.zeros((h_out, w_out), dtype=np.int32)
    best_y = np.zeros((h_out, w_out), dtype=np.int32)
    for dy_i in (-1, 0, 1):
        py = np.rint(origin_y + (yy + dy_i) * inv_sy).astype(np.int32)
        for dx_i in (-1, 0, 1):
            px = np.rint(origin_x + (xx + dx_i) * inv_sx).astype(np.int32)
            ok = (px >= 0) & (px < w_lr) & (py >= 0) & (py < h_lr)
            dval = np.where(ok, lr_depth[np.where(ok, py, 0), np.where(ok, px, 0)], 0.0)
            better = dval > best_d if (dx_i != 0 or dy_i != 0) else np.ones_like(ok)
            if dx_i == -1 and dy_i == -1:
                # Center is initialized first in HLSL; tie-break favors center then scan order
                pass
    # Exact tie-breaking order: center first, then 8 neighbors
    cx = np.rint(origin_x + xx * inv_sx).astype(np.int32)
    cy = np.rint(origin_y + yy * inv_sy).astype(np.int32)
    ok0 = (cx >= 0) & (cx < w_lr) & (cy >= 0) & (cy < h_lr)
    best_d = np.where(ok0, lr_depth[np.where(ok0, cy, 0), np.where(ok0, cx, 0)], 0.0)
    best_x = cx.copy()
    best_y = cy.copy()
    for dx_i, dy_i in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        px = np.rint(origin_x + (xx + dx_i) * inv_sx).astype(np.int32)
        py = np.rint(origin_y + (yy + dy_i) * inv_sy).astype(np.int32)
        ok = (px >= 0) & (px < w_lr) & (py >= 0) & (py < h_lr)
        dval = np.where(ok, lr_depth[np.where(ok, py, 0), np.where(ok, px, 0)], 0.0)
        better = dval > best_d
        best_d = np.where(better, dval, best_d)
        best_x = np.where(better, px, best_x)
        best_y = np.where(better, py, best_y)

    ok_mv = (best_x >= 0) & (best_x < w_lr) & (best_y >= 0) & (best_y < h_lr)
    vel = np.where(
        ok_mv[..., None],
        lr_mv[np.where(ok_mv, best_y, 0), np.where(ok_mv, best_x, 0)].astype(np.float32),
        0.0,
    )
    bad = (~np.isfinite(vel[..., 0])) | (~np.isfinite(vel[..., 1])) | (vel[..., 0] > 1e6) | (vel[..., 1] > 1e6)
    vel = np.where(bad[..., None], 0.0, vel)
    vx = np.where(np.abs(vel[..., 0]) <= (1.0 / w_out) * 0.03125, 0.0, vel[..., 0])
    vy = np.where(np.abs(vel[..., 1]) <= (1.0 / h_out) * 0.03125, 0.0, vel[..., 1])

    # 3. History + recurrent warp
    if reset:
        reproj = up_rgb.copy()
        rec_warped = np.zeros((h_out, w_out, 4), dtype=np.float32)
    else:
        hist_x = xx + vx * w_out
        hist_y = yy + vy * h_out
        hist_u = (hist_x + 0.5) / w_out
        hist_v = (hist_y + 0.5) / h_out
        onscreen = (~bad) & (hist_x >= 0.0) & (hist_x <= w_out - 1.0) & (hist_y >= 0.0) & (hist_y <= h_out - 1.0)
        if history_mode == "bilinear":
            h_samp = _sample_bilinear_clamped(history, hist_u, hist_v)
        elif history_mode == "catmull5":
            h_samp = _sample_catmull_rom(history, hist_u, hist_v, five_tap=True)
        else:
            h_samp = _sample_catmull_rom(history, hist_u, hist_v, five_tap=False)
        r_samp = _sample_bilinear_clamped(recurrent, hist_u, hist_v)
        h_samp = np.where(onscreen[..., None], np.maximum(h_samp, 0.0), 0.0)
        rec_warped = np.where(onscreen[..., None], r_samp, 0.0)
        exp_ratio = exposure / max(prev_exposure, 1e-8)
        if abs(exp_ratio - 1.0) > 1e-4:
            h_samp = apply_mulaw(remove_mulaw(h_samp) * exp_ratio)
        reproj = temporal_w[..., None] * up_rgb + (1.0 - temporal_w[..., None]) * h_samp
        reproj = np.where(bad[..., None], 0.0, reproj).astype(np.float32)

    # 4. Feature extraction (7 channels) -> 2x2 stem conv (full 1.0x or strided 0.5x)
    in_ycc = rgb_to_ycbcr(up_rgb)
    hi_ycc = rgb_to_ycbcr(reproj)
    cdist = np.sqrt((in_ycc[..., 1] - hi_ycc[..., 1]) ** 2 + (in_ycc[..., 2] - hi_ycc[..., 2]) ** 2 + 1e-6)
    feats = np.stack([
        2.0 * in_ycc[..., 0] - 1.0,
        2.0 * hi_ycc[..., 0] - 1.0,
        cdist,
        2.0 * rec_warped[..., 0] - 1.0,
        2.0 * rec_warped[..., 1] - 1.0,
        2.0 * rec_warped[..., 2] - 1.0,
        2.0 * rec_warped[..., 3] - 1.0,
        np.zeros_like(cdist),
    ], axis=-1).astype(np.float16).astype(np.float32)

    if grid_mode == "stride05":
        # Top-left pixel of each 2x2 block, then 2x2 stem -> H/4 x W/4 cells
        f_sub = feats[0::2, 0::2, :]
    elif grid_mode == "full":
        f_sub = feats
    else:
        raise ValueError(f"Unknown grid_mode: {grid_mode}")

    hs, ws, _ = f_sub.shape
    hc, wc = hs // 2, ws // 2
    f_sub = f_sub[:hc * 2, :wc * 2, :]
    pre_w = tensors["pre_stem_w"].astype(np.float32)  # (4, 16, 8)
    pre_b = tensors["pre_stem_b"].astype(np.float32)  # (16,)
    acc = np.zeros((hc, wc, 16), dtype=np.float32) + pre_b.reshape(1, 1, 16)
    for q in range(4):
        qx, qy = q & 1, q >> 1
        sub = f_sub[qy::2, qx::2, :]  # (hc, wc, 8)
        acc += np.einsum("hwk,ok->hwo", sub, pre_w[q])
    stem_i8 = clamp_s8(np.rint(acc * 64.0))
    return stem_i8, reproj


def run_unet_numpy(stem_i8: np.ndarray, tensors: Dict[str, np.ndarray]) -> np.ndarray:
    """Exact int8 U-Net (pass1 -> pass2 -> pass3) for arbitrary even `(H_c, W_c)`."""
    hc, wc, _ = stem_i8.shape
    # Pad to even so 2x downsample & 2x CT2D match cleanly
    pad_h = hc % 2
    pad_w = wc % 2
    if pad_h or pad_w:
        p0 = np.pad(stem_i8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    else:
        p0 = stem_i8
    h1, w1, _ = p0.shape
    h2, w2 = h1 // 2, w1 // 2

    # Pass 1
    p1_dw = clamp_s8(rq_even_s(_conv3x3_i8(p0, tensors["p1_dw_w"], tensors["p1_dw_b"]), 7))
    p1_pw1 = clamp_s8(rq_relu_even_s(
        _mm_i8(p1_dw.reshape(-1, 16), tensors["p1_pw1_w"]).reshape(h1, w1, 32) + tensors["p1_pw1_b"], 9
    ))
    p1_c = _mm_i8(p1_pw1.reshape(-1, 32), tensors["p1_pw2_w"]).reshape(h1, w1, 16) + tensors["p1_pw2_b"]
    skip = clamp_s8(rq_even_s((p0.astype(np.int64) << 5) + p1_c, 6))

    # Downsample 2x2 -> 32ch
    ds_w = tensors["p1_ds_w"]
    ds_b = tensors["p1_ds_b"].astype(np.int64)
    cols = [skip[ty::2, tx::2, :].reshape(-1, 16) for ty in range(2) for tx in range(2)]
    xds = np.concatenate(cols, axis=1)
    wds = np.concatenate([ds_w[t] for t in range(4)], axis=1)
    ds_acc = _mm_i8(xds, wds).reshape(h2, w2, 32) + ds_b
    p2_in_lo = clamp_s8(rq_even_s(ds_acc[..., :16] << 1, 7))
    p2_in_hi = clamp_s8(rq_even_s(ds_acc[..., 16:], 7))

    # Pass 2
    p2_s1 = clamp_s8(rq_even_s(_conv3x3_i8(p2_in_lo, tensors["p2_s1_w"], tensors["p2_s1_b"]), 8))
    p2_feat = np.concatenate([p2_s1, p2_in_hi], axis=-1)
    p2_h = clamp_s8(rq_relu_even_s(
        _mm_i8(p2_feat.reshape(-1, 32), tensors["p2_pw1_w"]).reshape(h2, w2, 64) + tensors["p2_pw1_b"], 8
    ))
    c2 = _mm_i8(p2_h.reshape(-1, 64), tensors["p2_pw2_w"]).reshape(h2, w2, 32) + tensors["p2_pw2_b"]
    p3_in_lo = clamp_s8(rq_even_s((c2[..., :16] << 1) + (p2_in_lo.astype(np.int64) << 6), 7))
    p3_in_hi = clamp_s8(rq_even_s(c2[..., 16:] + (p2_in_hi.astype(np.int64) << 6), 7))

    # Pass 3
    p3_s1 = clamp_s8(rq_even_s(_conv3x3_i8(p3_in_lo, tensors["p3_s1_w"], tensors["p3_s1_b"]), 8))
    p3_feat = np.concatenate([p3_s1, p3_in_hi], axis=-1)
    p3_h = clamp_s8(rq_relu_even_s(
        _mm_i8(p3_feat.reshape(-1, 32), tensors["p3_pw1_w"]).reshape(h2, w2, 64) + tensors["p3_pw1_b"], 7
    ))
    c3 = _mm_i8(p3_h.reshape(-1, 64), tensors["p3_pw2_w"]).reshape(h2, w2, 32) + tensors["p3_pw2_b"]
    out3_lo = clamp_s8(rq_even_s((p3_in_lo.astype(np.int64) << 6) + c3[..., :16], 6))
    out3_hi = clamp_s8(rq_even_s((p3_in_hi.astype(np.int64) << 7) + c3[..., 16:], 6))
    out3 = np.concatenate([out3_lo, out3_hi], axis=-1)

    # CT2D 2x2 -> 16ch + skip
    ct_w = tensors["p3_ct2d_w"]
    ct_b = tensors["p3_ct2d_b"].astype(np.int64)
    out_plane = np.empty((h1, w1, 16), dtype=np.int8)
    for uy in range(2):
        for ux in range(2):
            tap = uy * 2 + ux
            cacc = _mm_i8(out3.reshape(-1, 32), ct_w[tap]).reshape(h2, w2, 16) + ct_b
            sk = skip[uy::2, ux::2, :].astype(np.int64)
            out_plane[uy::2, ux::2, :] = clamp_s8(rq_even_s((sk << 8) + cacc, 8))

    return out_plane[:hc, :wc, :]


def run_post_numpy(
    unet_out_i8: np.ndarray,
    lr_color: np.ndarray,
    reproj: np.ndarray,
    tensors: Dict[str, np.ndarray],
    out_hw: Tuple[int, int],
    jitter_xy: Tuple[float, float],
    exposure: float = 1.0,
    grid_mode: str = "full",
    is_up: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy POST returning `(out_linear, new_history_mulaw, new_rec, steer)`."""
    hc, wc, _ = unet_out_i8.shape
    h_out, w_out = out_hw
    h_lr, w_lr = lr_color.shape[:2]

    # POST_A: DW -> PW1 -> PW2 + residual -> CT2D
    dw_shift = 7 if is_up else 8
    pdw = clamp_s8(rq_even_s(_conv3x3_i8(unet_out_i8, tensors["post_dw_w"], tensors["post_dw_b"]), dw_shift))
    ppw1 = clamp_s8(rq_relu_even_s(
        _mm_i8(pdw.reshape(-1, 16), tensors["post_pw1_w"]).reshape(hc, wc, 32) + tensors["post_pw1_b"], 8
    ))
    pc = _mm_i8(ppw1.reshape(-1, 32), tensors["post_pw2_w"]).reshape(hc, wc, 16) + tensors["post_pw2_b"]
    pv = clamp_s8(rq_even_s((unet_out_i8.astype(np.int64) << 5) + pc, 6))

    ct_w = tensors["post_ct2d_w"]  # (4, 8, 16): 0..3 filt, 4..7 rec
    ct_b = tensors["post_ct2d_b"].astype(np.int64)
    sh, sw = hc * 2, wc * 2
    steer_grid = np.empty((sh, sw, 4), dtype=np.float32)
    rec_grid = np.empty((sh, sw, 4), dtype=np.float32)
    for pk in range(4):
        ox, oy = pk & 1, (pk >> 1) & 1
        acc8 = _mm_i8(pv.reshape(-1, 16), ct_w[pk]).reshape(hc, wc, 8) + ct_b
        filt = acc8[..., :4].astype(np.float32) * (1.0 / 1024.0)
        rec_l = acc8[..., 4:].astype(np.float32) * (1.0 / 1024.0)
        steer_grid[oy::2, ox::2, 0] = np.tanh(filt[..., 0])
        steer_grid[oy::2, ox::2, 1] = 2.0 / (1.0 + np.exp(-filt[..., 1]))
        steer_grid[oy::2, ox::2, 2] = 2.0 / (1.0 + np.exp(-filt[..., 2]))
        steer_grid[oy::2, ox::2, 3] = 1.0 / (1.0 + np.exp(-filt[..., 3]))
        rec_grid[oy::2, ox::2, :] = 1.0 / (1.0 + np.exp(-rec_l))

    if grid_mode == "stride05" or (sh != h_out or sw != w_out):
        yy, xx = np.meshgrid(np.arange(h_out, dtype=np.float32), np.arange(w_out, dtype=np.float32), indexing="ij")
        u = (xx + 0.5) / w_out
        v = (yy + 0.5) / h_out
        steer = _sample_bilinear_clamped(steer_grid, u, v)
        rec = _sample_bilinear_clamped(rec_grid, u, v)
    else:
        steer = steer_grid[:h_out, :w_out]
        rec = rec_grid[:h_out, :w_out]

    # POST_B: 9-tap directional anisotropic Gaussian + reproj blend
    scale_x = float(w_out) / float(w_lr)
    scale_y = float(h_out) / float(h_lr)
    inv_sx = float(w_lr) / float(w_out)
    inv_sy = float(h_lr) / float(h_out)
    lr_bx = (inv_sx * 0.5 - 0.5) + jitter_xy[0]
    lr_by = (inv_sy * 0.5 - 0.5) + jitter_xy[1]
    yy, xx = np.meshgrid(np.arange(h_out, dtype=np.float32), np.arange(w_out, dtype=np.float32), indexing="ij")
    lr_fx = lr_bx + inv_sx * xx
    lr_fy = lr_by + inv_sy * yy
    lr_ix = np.rint(lr_fx).astype(np.int32)
    lr_iy = np.rint(lr_fy).astype(np.int32)

    corr = steer[..., 0]
    sfx = steer[..., 1]
    sfy = steer[..., 2]
    bf = steer[..., 3]
    sfx2 = sfx * sfx
    sfy2 = sfy * sfy
    cc = (corr * 2.0 * sfx) * sfy

    lr_mulaw = apply_mulaw(lr_color * exposure)
    up = np.zeros((h_out, w_out, 3), dtype=np.float32)
    tw = np.zeros((h_out, w_out), dtype=np.float32)
    for dy in (-1, 0, 1):
        py = lr_iy + dy
        yd = np.where(py >= 0, (py.astype(np.float32) - lr_fy) * scale_y, 1e4)
        pyc = np.clip(py, 0, h_lr - 1)
        for dx in (-1, 0, 1):
            px = lr_ix + dx
            xd = np.where(px >= 0, (px.astype(np.float32) - lr_fx) * scale_x, 1e4)
            pxc = np.clip(px, 0, w_lr - 1)
            t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2
            g = np.exp2(np.clip(GAUSS_K_POST * t, -80.0, 0.0))
            tw += g
            up += lr_mulaw[pyc, pxc] * g[..., None]
    up /= np.maximum(tw[..., None], 1e-12)

    res = up * (1.0 - bf[..., None]) + reproj * bf[..., None]
    out_linear = np.clip(remove_mulaw(res) / max(exposure, 1e-8), 0.0, 64000.0).astype(np.float32)
    return out_linear, res.astype(np.float32), rec.astype(np.float32), steer


def load_oracle_clip(clip_root: Path, clip_idx: int = 0) -> dict:
    """Load one Sponza clip from `vega_fast_v3_clips` format."""
    meta = json.loads((clip_root / "clips.json").read_text(encoding="utf-8"))
    c = meta["clips"][clip_idx]
    w_lr, h_lr = c["render_size"]
    w_out, h_out = c["output_size"]
    cdir = clip_root / c["dir"]
    frames = []
    for f in range(c["frames"]):
        col_u32 = np.fromfile(cdir / f"f{f:02d}_color.bin", dtype="<u4").reshape(h_lr, w_lr)
        color = unpack_r11g11b10f(col_u32)
        depth = np.fromfile(cdir / f"f{f:02d}_depth.bin", dtype="<f4").reshape(h_lr, w_lr)
        mv = np.fromfile(cdir / f"f{f:02d}_mv.bin", dtype="<f2").reshape(h_lr, w_lr, 2).astype(np.float32)
        jidx = (f % 16) + 1
        jitter = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
        frames.append({"color": color, "depth": depth, "mv": mv, "jitter": jitter})
    return {"name": c["name"], "out_hw": (h_out, w_out), "lr_hw": (h_lr, w_lr), "frames": frames}
