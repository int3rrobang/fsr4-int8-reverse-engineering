#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Differentiable PyTorch twin of FSR 4.1.2 Lite with exact STE INT8 quantization.

Supports:
  - Exact step-0 bit/numerical match to `fp32-exact` (`default_1x`) and
    `vega-fast --neural-grid 1` (`fast_grid`).
  - Straight-Through Estimator (STE) INT8 weights, int32 biases, FP16 PRE stem,
    and exact HLSL banker's round-to-even right shifts (`rq_even_s` / `rq_relu_even_s`).
  - Modular architecture flags to explore algorithmic PRE/POST cuts without
    rewriting the trainer:
      * grid_mode:   "full" (1.0x) | "stride05" (0.5x fast_grid)
      * pre_mode:    "catmull9" | "catmull5" | "bilinear_noreproj"
      * dilate_mode: "3x3" | "cross5" | "none"
      * post_kernel: "gauss9" | "cross5" | "bilinear2x2"
      * rec_grid:    "full" | "half"
      * hist_fmt:    "fp16" | "r11g11b10f"
  - Multi-frame unrolled BPTT through `histTex` + `recTex`.
  - Direct warm-start from and export to the canonical 27,392-byte `t18` buffer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from t18_io import INT8_LAYERS, pack_t18, parse_t18

GAUSS_K_PRE = -3.2655114
GAUSS_K_POST = (-0.5 / (0.47 * 0.47)) * 1.4426950408889634


@dataclass
class LiteArchConfig:
    grid_mode: str = "stride05"       # "full" | "stride05"
    pre_mode: str = "catmull5"        # "catmull9" | "catmull5" | "bilinear_noreproj"
    dilate_mode: str = "3x3"          # "3x3" | "cross5" | "none"
    post_kernel: str = "gauss9"       # "gauss9" | "cross5" | "bilinear2x2"
    rec_grid: str = "full"            # "full" | "half"
    hist_fmt: str = "fp16"            # "fp16" | "r11g11b10f"
    is_up: bool = False               # False: post_dw shift=8; True: shift=7
    ghost_guard: bool = False         # True: 3x3 LR neighborhood clamp on reproj (POST_B VEGA_FAST_GHOST_GUARD)

    @classmethod
    def from_preset(cls, name: str) -> "LiteArchConfig":
        if name == "default_1x":
            return cls(grid_mode="full", pre_mode="catmull9", dilate_mode="3x3",
                       post_kernel="gauss9", rec_grid="full", hist_fmt="fp16")
        if name == "vega_fast_1x":
            return cls(grid_mode="full", pre_mode="catmull5", dilate_mode="3x3",
                       post_kernel="gauss9", rec_grid="full", hist_fmt="fp16")
        if name == "fast_grid":
            return cls(grid_mode="stride05", pre_mode="catmull5", dilate_mode="3x3",
                       post_kernel="gauss9", rec_grid="full", hist_fmt="fp16")
        if name == "fast_grid_noreproj":
            return cls(grid_mode="stride05", pre_mode="bilinear_noreproj", dilate_mode="3x3",
                       post_kernel="gauss9", rec_grid="full", hist_fmt="fp16")
        if name == "fast_grid_v2":
            return cls(grid_mode="stride05", pre_mode="bilinear_noreproj", dilate_mode="cross5",
                       post_kernel="cross5", rec_grid="half", hist_fmt="r10g10b10a2")
        if name == "fast_grid_slim":
            return cls(grid_mode="stride05", pre_mode="bilinear_noreproj", dilate_mode="none",
                       post_kernel="cross5", rec_grid="half", hist_fmt="r11g11b10f")
        raise ValueError(f"Unknown arch preset: {name}")

    def to_dict(self) -> dict:
        return asdict(self)


# ---- Differentiable STE quantization primitives matching HLSL bit-for-bit ----

def ste_round_even(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_clamp_s8(x: torch.Tensor) -> torch.Tensor:
    """Clamp to [-128, 127] with small leak (0.01) outside range to prevent dead units."""
    clamped = x.clamp(-128.0, 127.0)
    return clamped + 0.01 * (x - clamped) - (0.01 * (x - clamped)).detach()


def ste_rq_even_s(acc: torch.Tensor, shift: int) -> torch.Tensor:
    """Exact HLSL `clamp_s8(rq_even_s(acc, shift))` with STE gradient."""
    scaled = acc * (1.0 / float(1 << shift))
    return ste_clamp_s8(ste_round_even(scaled))


def ste_rq_relu_even_s(acc: torch.Tensor, shift: int) -> torch.Tensor:
    """Exact HLSL `clamp_s8(rq_relu_even_s(acc, shift))` with STE gradient."""
    scaled = F.relu(acc) * (1.0 / float(1 << shift))
    return ste_clamp_s8(ste_round_even(scaled))


def ste_int8_weight(w: torch.Tensor) -> torch.Tensor:
    wc = w.clamp(-128.0, 127.0)
    return wc + (torch.round(wc) - wc).detach()


def ste_int32_bias(b: torch.Tensor) -> torch.Tensor:
    return b + (torch.round(b) - b).detach()


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    return x + (x.to(torch.float16).to(x.dtype) - x).detach()


def ste_rgba8_unorm(x: torch.Tensor) -> torch.Tensor:
    """Simulate DXGI_FORMAT_R8G8B8A8_UNORM (8-bit uniform over [0, 1]) with STE."""
    xp = x.clamp(0.0, 1.0)
    q = torch.round(xp * 255.0) * (1.0 / 255.0)
    return xp + (q - xp).detach()


def ste_r10g10b10a2(x: torch.Tensor) -> torch.Tensor:
    """Simulate R10G10B10A2_UNORM storing MuLaw * 0.5 (10-bit uniform over [0, 2.0])."""
    xp = x.clamp(0.0, 2.0)
    with torch.no_grad():
        q = torch.round((xp * 0.5) * 1023.0) / 1023.0 * 2.0
    return xp + (q - xp).detach()


def ste_r11g11b10f(x: torch.Tensor) -> torch.Tensor:
    """Simulate R11G11B10_FLOAT precision (5-bit exp, 6/6/5-bit mantissa, non-negative)."""
    xp = x.clamp(0.0, 65024.0)
    with torch.no_grad():
        # Quantize mantissa per channel: R=6, G=6, B=5 bits
        eps = 1e-12
        exp = torch.floor(torch.log2(xp.clamp_min(eps)))
        exp = exp.clamp(-14.0, 15.0)
        scale = torch.pow(2.0, exp)
        mant_bits = torch.tensor([64.0, 64.0, 32.0], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        q = torch.round((xp / scale) * mant_bits) / mant_bits * scale
        q = torch.where(xp < (2.0 ** -14) / 64.0, torch.zeros_like(q), q)
    return xp + (q - xp).detach()


# ---- Color & sampling helpers (NCHW tensors) ----

def apply_mulaw(x: torch.Tensor) -> torch.Tensor:
    return (0.1174 * torch.log1p(150.0 * x.clamp_min(0.0))).clamp_min(0.0)


def remove_mulaw(x: torch.Tensor) -> torch.Tensor:
    return ((torch.exp((8.51788 * x).clamp_max(20.0)) - 1.0) * 0.006666666828095913).clamp_min(0.0)


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return torch.cat([y, cb, cr], dim=1)


def _sample_bilinear(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """D3D12 linear-clamp sampling via `F.grid_sample(align_corners=False)`.
    `img`: (B, C, H, W), `u, v`: (B, Hq, Wq) in [0, 1].
    """
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _sample_catmull_rom(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor, five_tap: bool = False) -> torch.Tensor:
    _, _, h, w = img.shape
    sx = u * float(w)
    sy = v * float(h)
    t1x = torch.floor(sx - 0.5) + 0.5
    t1y = torch.floor(sy - 0.5) + 0.5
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

    u0, u12, u3 = (t1x - 1.0) / float(w), (t1x + off12x) / float(w), (t1x + 2.0) / float(w)
    v0, v12, v3 = (t1y - 1.0) / float(h), (t1y + off12y) / float(h), (t1y + 2.0) / float(h)

    if five_tap:
        wt = (w12x * w0y).unsqueeze(1)
        wl = (w0x * w12y).unsqueeze(1)
        wc = (w12x * w12y).unsqueeze(1)
        wr = (w3x * w12y).unsqueeze(1)
        wb = (w12x * w3y).unsqueeze(1)
        num = (
            _sample_bilinear(img, u12, v0) * wt
            + _sample_bilinear(img, u0, v12) * wl
            + _sample_bilinear(img, u12, v12) * wc
            + _sample_bilinear(img, u3, v12) * wr
            + _sample_bilinear(img, u12, v3) * wb
        )
        return num / (wt + wl + wc + wr + wb)

    return (
        _sample_bilinear(img, u0, v0) * (w0x * w0y).unsqueeze(1)
        + _sample_bilinear(img, u12, v0) * (w12x * w0y).unsqueeze(1)
        + _sample_bilinear(img, u3, v0) * (w3x * w0y).unsqueeze(1)
        + _sample_bilinear(img, u0, v12) * (w0x * w12y).unsqueeze(1)
        + _sample_bilinear(img, u12, v12) * (w12x * w12y).unsqueeze(1)
        + _sample_bilinear(img, u3, v12) * (w3x * w12y).unsqueeze(1)
        + _sample_bilinear(img, u0, v3) * (w0x * w3y).unsqueeze(1)
        + _sample_bilinear(img, u12, v3) * (w12x * w3y).unsqueeze(1)
        + _sample_bilinear(img, u3, v3) * (w3x * w3y).unsqueeze(1)
    )


def _gather_2d(img: torch.Tensor, ix: torch.Tensor, iy: torch.Tensor, zero_oob: bool = False) -> torch.Tensor:
    """Gather (B, C, H, W) at integer coords `ix, iy` of shape (B, Hq, Wq)."""
    b, c, h, w = img.shape
    if zero_oob:
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ixc = ix.clamp(0, w - 1)
    iyc = iy.clamp(0, h - 1)
    flat_idx = (iyc * w + ixc).view(b, 1, -1).expand(b, c, -1)
    vals = torch.gather(img.view(b, c, h * w), 2, flat_idx).view(b, c, ix.shape[1], ix.shape[2])
    if zero_oob:
        vals = torch.where(ok.unsqueeze(1), vals, torch.zeros_like(vals))
    return vals


class LiteUpscaler(nn.Module):
    """Differentiable FSR 4.1.2 Lite upscaler (PRE + 4-pass INT8 U-Net + POST)."""

    def __init__(self, cfg: LiteArchConfig | None = None):
        super().__init__()
        self.cfg = cfg or LiteArchConfig()

        # PRE stem: (4, 16, 8) FP16 weights + (16,) FP32 bias
        self.pre_stem_w = nn.Parameter(torch.zeros(4, 16, 8))
        self.pre_stem_b = nn.Parameter(torch.zeros(16))

        # All 15 INT8 weight + INT32 bias layers
        for spec in INT8_LAYERS:
            setattr(self, f"{spec.name}_w", nn.Parameter(torch.zeros(*spec.w_shape)))
            setattr(self, f"{spec.name}_b", nn.Parameter(torch.zeros(spec.b_count)))

        self.reset_random_parameters()

    def reset_random_parameters(self) -> None:
        """Reasonable clean-room initialization inside INT8 dynamic range."""
        with torch.no_grad():
            nn.init.normal_(self.pre_stem_w, 0.0, 0.15)
            self.pre_stem_w[:, :, 7].zero_()
            self.pre_stem_b.zero_()
            for spec in INT8_LAYERS:
                w = getattr(self, f"{spec.name}_w")
                b = getattr(self, f"{spec.name}_b")
                fan_in = float(np.prod(spec.w_shape) / spec.b_count)
                std = min(32.0, max(4.0, 48.0 / (fan_in ** 0.5)))
                nn.init.normal_(w, 0.0, std)
                w.clamp_(-120.0, 120.0)
                b.zero_()

    @torch.no_grad()
    def load_from_t18(self, raw: bytes) -> None:
        """Warm-start all 16 layers verbatim from a 27,392-byte t18 buffer."""
        t = parse_t18(raw)
        self.pre_stem_w.copy_(torch.from_numpy(t["pre_stem_w"].astype(np.float32)))
        self.pre_stem_b.copy_(torch.from_numpy(t["pre_stem_b"].astype(np.float32)))
        for spec in INT8_LAYERS:
            getattr(self, f"{spec.name}_w").copy_(torch.from_numpy(t[f"{spec.name}_w"].astype(np.float32)))
            getattr(self, f"{spec.name}_b").copy_(torch.from_numpy(t[f"{spec.name}_b"].astype(np.float32)))

    @torch.no_grad()
    def export_to_t18(self) -> bytes:
        """Export current parameters to the canonical 27,392-byte t18 binary layout."""
        t: Dict[str, np.ndarray] = {}
        pre_w = self.pre_stem_w.detach().cpu().numpy().astype(np.float16)
        pre_w[:, :, 7] = 0
        t["pre_stem_w"] = pre_w
        t["pre_stem_b"] = self.pre_stem_b.detach().cpu().numpy().astype(np.float32)
        for spec in INT8_LAYERS:
            w = self._q_weight(spec.name).detach().cpu().numpy()
            b = torch.round(getattr(self, f"{spec.name}_b")).detach().cpu().numpy()
            t[f"{spec.name}_w"] = np.clip(np.rint(w), -128, 127).astype(np.int8)
            t[f"{spec.name}_b"] = np.rint(b).astype(np.int32)
        return pack_t18(t)

    def _q_weight(self, name: str) -> torch.Tensor:
        return ste_int8_weight(getattr(self, f"{name}_w"))

    def _q_bias(self, name: str) -> torch.Tensor:
        return ste_int32_bias(getattr(self, f"{name}_b"))

    def _conv3x3(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self._q_weight(name).view(3, 3, -1, x.shape[1]).permute(2, 3, 0, 1).contiguous()
        return F.conv2d(x, w, self._q_bias(name), stride=1, padding=1)

    def _conv1x1(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self._q_weight(name).unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(x, w, self._q_bias(name), stride=1, padding=0)

    def _dilate_mv(
        self,
        lr_depth: torch.Tensor,
        lr_mv: torch.Tensor,
        xx: torch.Tensor,
        yy: torch.Tensor,
        origin_x: float,
        origin_y: float,
        inv_sx: float,
        inv_sy: float,
    ) -> torch.Tensor:
        b = lr_depth.shape[0]
        cx = torch.round(origin_x + xx * inv_sx).long().expand(b, -1, -1)
        cy = torch.round(origin_y + yy * inv_sy).long().expand(b, -1, -1)
        mode = self.cfg.dilate_mode
        if mode == "none":
            return _gather_2d(lr_mv, cx, cy, zero_oob=True)

        offsets = (
            ((-1, 0), (1, 0), (0, -1), (0, 1))
            if mode == "cross5"
            else ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        )
        best_d = _gather_2d(lr_depth, cx, cy, zero_oob=True)[:, 0]
        best_x, best_y = cx, cy
        for dx, dy in offsets:
            px = torch.round(origin_x + (xx + dx) * inv_sx).long().expand(b, -1, -1)
            py = torch.round(origin_y + (yy + dy) * inv_sy).long().expand(b, -1, -1)
            dval = _gather_2d(lr_depth, px, py, zero_oob=True)[:, 0]
            better = dval > best_d
            best_d = torch.where(better, dval, best_d)
            best_x = torch.where(better, px, best_x)
            best_y = torch.where(better, py, best_y)
        return _gather_2d(lr_mv, best_x, best_y, zero_oob=True)

    def _warp_history(
        self,
        history: torch.Tensor,
        recurrent: torch.Tensor,
        vel: torch.Tensor,
        xx: torch.Tensor,
        yy: torch.Tensor,
        out_hw: Tuple[int, int],
        exposure: torch.Tensor,
        prev_exposure: torch.Tensor,
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_out, w_out = out_hw
        vx = torch.where(vel[:, 0].abs() <= (1.0 / w_out) * 0.03125, torch.zeros_like(vel[:, 0]), vel[:, 0])
        vy = torch.where(vel[:, 1].abs() <= (1.0 / h_out) * 0.03125, torch.zeros_like(vel[:, 1]), vel[:, 1])
        bad = (~torch.isfinite(vel[:, 0])) | (~torch.isfinite(vel[:, 1])) | (vel[:, 0] > 1e6) | (vel[:, 1] > 1e6)
        vx = torch.where(bad, torch.zeros_like(vx), vx)
        vy = torch.where(bad, torch.zeros_like(vy), vy)

        hist_x = xx.unsqueeze(0) + vx * float(w_out)
        hist_y = yy.unsqueeze(0) + vy * float(h_out)
        hist_u = (hist_x + 0.5) / float(w_out)
        hist_v = (hist_y + 0.5) / float(h_out)
        onscreen = (~bad) & (hist_x >= 0.0) & (hist_x <= w_out - 1.0) & (hist_y >= 0.0) & (hist_y <= h_out - 1.0)

        if mode == "bilinear" or mode == "bilinear_noreproj":
            h_samp = _sample_bilinear(history, hist_u, hist_v)
        elif mode == "catmull5":
            h_samp = _sample_catmull_rom(history, hist_u, hist_v, five_tap=True)
        else:
            h_samp = _sample_catmull_rom(history, hist_u, hist_v, five_tap=False)

        r_samp = _sample_bilinear(recurrent, hist_u, hist_v)
        h_samp = torch.where(onscreen.unsqueeze(1), h_samp.clamp_min(0.0), torch.zeros_like(h_samp))
        r_samp = torch.where(onscreen.unsqueeze(1), r_samp, torch.zeros_like(r_samp))

        exp_ratio = (exposure / prev_exposure.clamp_min(1e-8)).view(-1, 1, 1, 1)
        if torch.any((exp_ratio - 1.0).abs() > 1e-4):
            h_samp = apply_mulaw(remove_mulaw(h_samp) * exp_ratio)
        return h_samp, r_samp, bad

    def _upscale_input_4tap(
        self,
        lr_mulaw: torch.Tensor,
        xx: torch.Tensor,
        yy: torch.Tensor,
        origin_x: float,
        origin_y: float,
        inv_sx: float,
        inv_sy: float,
        scale_x: float,
        scale_y: float,
        jitter: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact 4-tap Gaussian input pre-upscale matching `optimized_input_upscale_user_f`."""
        b = lr_mulaw.shape[0]
        jx = jitter[:, 0].view(b, 1, 1)
        jy = jitter[:, 1].view(b, 1, 1)
        in_fx = origin_x + xx.unsqueeze(0) * inv_sx + jx
        in_fy = origin_y + yy.unsqueeze(0) * inv_sy + jy
        xL = torch.floor(in_fx).long()
        yT = torch.floor(in_fy).long()
        dxL = in_fx - xL.to(in_fx.dtype)
        dyT = in_fy - yT.to(in_fy.dtype)

        X1 = torch.exp2(GAUSS_K_PRE * (scale_x * dxL) ** 2)
        X2 = torch.exp2(GAUSS_K_PRE * (scale_x * (1.0 - dxL)) ** 2)
        Y1 = torch.exp2(GAUSS_K_PRE * (scale_y * dyT) ** 2)
        Y2 = torch.exp2(GAUSS_K_PRE * (scale_y * (1.0 - dyT)) ** 2)
        wTL, wTR, wBL, wBR = X1 * Y1, X2 * Y1, X1 * Y2, X2 * Y2
        w_sum = (wTL + wTR + wBL + wBR).unsqueeze(1).clamp_min(1e-12)
        center_w = torch.maximum(torch.maximum(wTL, wTR), torch.maximum(wBL, wBR)).unsqueeze(1)

        up = (
            wTL.unsqueeze(1) * _gather_2d(lr_mulaw, xL, yT, zero_oob=False)
            + wTR.unsqueeze(1) * _gather_2d(lr_mulaw, xL + 1, yT, zero_oob=False)
            + wBL.unsqueeze(1) * _gather_2d(lr_mulaw, xL, yT + 1, zero_oob=False)
            + wBR.unsqueeze(1) * _gather_2d(lr_mulaw, xL + 1, yT + 1, zero_oob=False)
        ) / w_sum
        return up, center_w * 0.1

    def forward_frame(
        self,
        lr_color: torch.Tensor,
        lr_depth: torch.Tensor,
        lr_mv: torch.Tensor,
        history: torch.Tensor,
        recurrent: torch.Tensor,
        out_hw: Tuple[int, int],
        jitter: torch.Tensor,
        reset: bool = False,
        exposure: Optional[torch.Tensor] = None,
        prev_exposure: Optional[torch.Tensor] = None,
        ghost_guard: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run one full Lite frame. All tensors NCHW float32."""
        b, _, h_lr, w_lr = lr_color.shape
        h_out, w_out = out_hw
        device, dtype = lr_color.device, lr_color.dtype
        if exposure is None:
            exposure = torch.ones(b, device=device, dtype=dtype)
        if prev_exposure is None:
            prev_exposure = exposure

        scale_x = float(w_out) / float(w_lr)
        scale_y = float(h_out) / float(h_lr)
        inv_sx = float(w_lr) / float(w_out)
        inv_sy = float(h_lr) / float(h_out)
        origin_x = 0.5 * inv_sx - 0.5
        origin_y = 0.5 * inv_sy - 0.5

        lr_mulaw = apply_mulaw(lr_color * exposure.view(b, 1, 1, 1))

        # Full-res pixel grid
        yy_full, xx_full = torch.meshgrid(
            torch.arange(h_out, device=device, dtype=dtype),
            torch.arange(w_out, device=device, dtype=dtype),
            indexing="ij",
        )

        # ---- PRE ----
        if self.cfg.pre_mode == "bilinear_noreproj" and self.cfg.grid_mode == "stride05":
            # Algorithmic cut #1: PRE runs ONLY at 0.5x (even pixels) with no reprojTex;
            # POST_B directly fetches bilinear history from `history`.
            xx_pre = xx_full[0::2, 0::2]
            yy_pre = yy_full[0::2, 0::2]
            up_pre, tw_pre = self._upscale_input_4tap(
                lr_mulaw, xx_pre, yy_pre, origin_x, origin_y, inv_sx, inv_sy, scale_x, scale_y, jitter
            )
            vel_pre = self._dilate_mv(lr_depth, lr_mv, xx_pre, yy_pre, origin_x, origin_y, inv_sx, inv_sy)
            if reset:
                reproj_pre = up_pre
                rec_pre = torch.zeros(b, 4, xx_pre.shape[0], xx_pre.shape[1], device=device, dtype=dtype)
            else:
                h_pre, rec_pre, bad_pre = self._warp_history(
                    history, recurrent, vel_pre, xx_pre, yy_pre, out_hw, exposure, prev_exposure, "bilinear"
                )
                reproj_pre = tw_pre * up_pre + (1.0 - tw_pre) * h_pre
                reproj_pre = torch.where(bad_pre.unsqueeze(1), torch.zeros_like(reproj_pre), reproj_pre)

            # POST_B still needs full-res 1-tap bilinear warped history (no reprojTex roundtrip)
            if reset:
                reproj_for_post = None  # HLSL POST_B sets `if (!haveReproj) reproj = up;`
            else:
                vel_full = self._dilate_mv(lr_depth, lr_mv, xx_full, yy_full, origin_x, origin_y, inv_sx, inv_sy)
                h_full, _, bad_full = self._warp_history(
                    history, recurrent, vel_full, xx_full, yy_full, out_hw, exposure, prev_exposure, "bilinear"
                )
                reproj_for_post = torch.where(bad_full.unsqueeze(1), torch.zeros_like(h_full), h_full)

            in_ycc = rgb_to_ycbcr(up_pre)
            hi_ycc = rgb_to_ycbcr(reproj_pre)
            cdist = torch.sqrt((in_ycc[:, 1:2] - hi_ycc[:, 1:2]) ** 2 + (in_ycc[:, 2:3] - hi_ycc[:, 2:3]) ** 2 + 1e-6)
            f_sub = torch.cat([
                2.0 * in_ycc[:, 0:1] - 1.0,
                2.0 * hi_ycc[:, 0:1] - 1.0,
                cdist,
                2.0 * rec_pre - 1.0,
                torch.zeros_like(cdist),
            ], dim=1)
        else:
            up_full, tw_full = self._upscale_input_4tap(
                lr_mulaw, xx_full, yy_full, origin_x, origin_y, inv_sx, inv_sy, scale_x, scale_y, jitter
            )
            vel_full = self._dilate_mv(lr_depth, lr_mv, xx_full, yy_full, origin_x, origin_y, inv_sx, inv_sy)
            if reset:
                reproj_full = up_full
                rec_warped = torch.zeros(b, 4, h_out, w_out, device=device, dtype=dtype)
            else:
                h_samp, rec_warped, bad = self._warp_history(
                    history, recurrent, vel_full, xx_full, yy_full, out_hw, exposure, prev_exposure, self.cfg.pre_mode
                )
                reproj_full = tw_full * up_full + (1.0 - tw_full) * h_samp
                reproj_full = torch.where(bad.unsqueeze(1), torch.zeros_like(reproj_full), reproj_full)
            reproj_for_post = reproj_full

            if self.cfg.grid_mode == "stride05":
                up_f = up_full[:, :, 0::2, 0::2]
                rp_f = reproj_full[:, :, 0::2, 0::2]
                rc_f = rec_warped[:, :, 0::2, 0::2]
            else:
                up_f, rp_f, rc_f = up_full, reproj_full, rec_warped

            in_ycc = rgb_to_ycbcr(up_f)
            hi_ycc = rgb_to_ycbcr(rp_f)
            cdist = torch.sqrt((in_ycc[:, 1:2] - hi_ycc[:, 1:2]) ** 2 + (in_ycc[:, 2:3] - hi_ycc[:, 2:3]) ** 2 + 1e-6)
            f_sub = torch.cat([
                2.0 * in_ycc[:, 0:1] - 1.0,
                2.0 * hi_ycc[:, 0:1] - 1.0,
                cdist,
                2.0 * rc_f - 1.0,
                torch.zeros_like(cdist),
            ], dim=1)

        f_sub = ste_fp16(f_sub)
        hs, ws = f_sub.shape[2], f_sub.shape[3]
        hc, wc = hs // 2, ws // 2
        f_sub = f_sub[:, :, :hc * 2, :wc * 2]
        pre_w = ste_fp16(self.pre_stem_w).view(2, 2, 16, 8).permute(2, 3, 0, 1).contiguous()
        stem_acc = F.conv2d(f_sub, pre_w, self.pre_stem_b, stride=2, padding=0)
        p0 = ste_clamp_s8(ste_round_even(stem_acc * 64.0))

        # Pad to even cells so 2x downsample & 2x CT2D align cleanly
        pad_h = hc % 2
        pad_w = wc % 2
        if pad_h or pad_w:
            p0 = F.pad(p0, (0, pad_w, 0, pad_h))

        # ---- Pass 1 ----
        p1_dw = ste_rq_even_s(self._conv3x3(p0, "p1_dw"), 7)
        p1_pw1 = ste_rq_relu_even_s(self._conv1x1(p1_dw, "p1_pw1"), 9)
        p1_c = self._conv1x1(p1_pw1, "p1_pw2")
        skip = ste_rq_even_s(p0 * 32.0 + p1_c, 6)

        # Downsample 2x2 -> 32ch
        ds_w = self._q_weight("p1_ds").view(2, 2, 32, 16).permute(2, 3, 0, 1).contiguous()
        ds_acc = F.conv2d(skip, ds_w, self._q_bias("p1_ds"), stride=2, padding=0)
        p2_in_lo = ste_rq_even_s(ds_acc[:, :16] * 2.0, 7)
        p2_in_hi = ste_rq_even_s(ds_acc[:, 16:], 7)

        # ---- Pass 2 ----
        p2_s1 = ste_rq_even_s(self._conv3x3(p2_in_lo, "p2_s1"), 8)
        p2_feat = torch.cat([p2_s1, p2_in_hi], dim=1)
        p2_h = ste_rq_relu_even_s(self._conv1x1(p2_feat, "p2_pw1"), 8)
        c2 = self._conv1x1(p2_h, "p2_pw2")
        p3_in_lo = ste_rq_even_s(c2[:, :16] * 2.0 + p2_in_lo * 64.0, 7)
        p3_in_hi = ste_rq_even_s(c2[:, 16:] + p2_in_hi * 64.0, 7)

        # ---- Pass 3 ----
        p3_s1 = ste_rq_even_s(self._conv3x3(p3_in_lo, "p3_s1"), 8)
        p3_feat = torch.cat([p3_s1, p3_in_hi], dim=1)
        p3_h = ste_rq_relu_even_s(self._conv1x1(p3_feat, "p3_pw1"), 7)
        c3 = self._conv1x1(p3_h, "p3_pw2")
        out3_lo = ste_rq_even_s(p3_in_lo * 64.0 + c3[:, :16], 6)
        out3_hi = ste_rq_even_s(p3_in_hi * 128.0 + c3[:, 16:], 6)
        out3 = torch.cat([out3_lo, out3_hi], dim=1)

        ct3_w = self._q_weight("p3_ct2d").view(2, 2, 16, 32).permute(3, 2, 0, 1).contiguous()
        ct3_acc = F.conv_transpose2d(out3, ct3_w, self._q_bias("p3_ct2d"), stride=2)
        unet_out = ste_rq_even_s(skip * 256.0 + ct3_acc, 8)
        unet_out = unet_out[:, :, :hc, :wc]

        # ---- POST_A ----
        dw_shift = 7 if self.cfg.is_up else 8
        pdw = ste_rq_even_s(self._conv3x3(unet_out, "post_dw"), dw_shift)
        ppw1 = ste_rq_relu_even_s(self._conv1x1(pdw, "post_pw1"), 8)
        pc = self._conv1x1(ppw1, "post_pw2")
        pv = ste_rq_even_s(unet_out * 32.0 + pc, 6)

        pct_w = self._q_weight("post_ct2d").view(2, 2, 8, 16).permute(3, 2, 0, 1).contiguous()
        ct8 = F.conv_transpose2d(pv, pct_w, self._q_bias("post_ct2d"), stride=2) * (1.0 / 1024.0)
        corr_g = torch.tanh(ct8[:, 0:1])
        sfx_g = 2.0 * torch.sigmoid(ct8[:, 1:2])
        sfy_g = 2.0 * torch.sigmoid(ct8[:, 2:3])
        bf_g = torch.sigmoid(ct8[:, 3:4])
        rec_grid = torch.sigmoid(ct8[:, 4:8])
        if self.cfg.grid_mode == "stride05":
            # GPU POST_A writes RGBA8_UNORM steerTex_ & recGridTex_ (1/255 steps)
            corr_g = ste_rgba8_unorm(corr_g * 0.5 + 0.5) * 2.0 - 1.0
            sfx_g = ste_rgba8_unorm(sfx_g * 0.5) * 2.0
            sfy_g = ste_rgba8_unorm(sfy_g * 0.5) * 2.0
            bf_g = ste_rgba8_unorm(bf_g)
            rec_grid = ste_rgba8_unorm(rec_grid)
        steer_grid = torch.cat([corr_g, sfx_g, sfy_g, bf_g], dim=1)

        if steer_grid.shape[2] != h_out or steer_grid.shape[3] != w_out:
            steer = F.interpolate(steer_grid, size=(h_out, w_out), mode="bilinear", align_corners=False)
            if self.cfg.rec_grid == "half":
                new_rec = rec_grid
            else:
                new_rec = F.interpolate(rec_grid, size=(h_out, w_out), mode="bilinear", align_corners=False)
        else:
            steer = steer_grid
            new_rec = rec_grid

        # ---- POST_B ----
        corr = steer[:, 0:1]
        sfx = steer[:, 1:2]
        sfy = steer[:, 2:3]
        bf = steer[:, 3:4]
        sfx2 = sfx * sfx
        sfy2 = sfy * sfy
        cc = (corr * 2.0 * sfx) * sfy

        lr_bx = (inv_sx * 0.5 - 0.5) + jitter[:, 0].view(b, 1, 1)
        lr_by = (inv_sy * 0.5 - 0.5) + jitter[:, 1].view(b, 1, 1)
        lr_fx = lr_bx + inv_sx * xx_full.unsqueeze(0)
        lr_fy = lr_by + inv_sy * yy_full.unsqueeze(0)

        if self.cfg.post_kernel == "bilinear2x2":
            # Algorithmic cut #2 (cheapest): 4-tap 2x2 steered Gaussian
            x0 = torch.floor(lr_fx).long()
            y0 = torch.floor(lr_fy).long()
            taps = ((0, 0), (1, 0), (0, 1), (1, 1))
            base_x, base_y = x0, y0
        elif self.cfg.post_kernel == "cross5":
            # Algorithmic cut #2 (balanced): 5-tap + cross steered Gaussian
            base_x = torch.round(lr_fx).long()
            base_y = torch.round(lr_fy).long()
            taps = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
        else:
            base_x = torch.round(lr_fx).long()
            base_y = torch.round(lr_fy).long()
            taps = ((-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1))

        use_gg = self.cfg.ghost_guard if ghost_guard is None else bool(ghost_guard)
        up = torch.zeros(b, 3, h_out, w_out, device=device, dtype=dtype)
        tw = torch.zeros(b, 1, h_out, w_out, device=device, dtype=dtype)
        cmin: Optional[torch.Tensor] = None
        cmax: Optional[torch.Tensor] = None
        for dx, dy in taps:
            px = base_x + dx
            py = base_y + dy
            xd = torch.where(px >= 0, (px.to(dtype) - lr_fx) * scale_x, torch.full_like(lr_fx, 1e4)).unsqueeze(1)
            yd = torch.where(py >= 0, (py.to(dtype) - lr_fy) * scale_y, torch.full_like(lr_fy, 1e4)).unsqueeze(1)
            t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2
            g = torch.exp2((GAUSS_K_POST * t).clamp(-80.0, 0.0))
            tw = tw + g
            tap_col = _gather_2d(lr_mulaw, px, py, zero_oob=False)
            up = up + tap_col * g
            if use_gg:
                cmin = tap_col if cmin is None else torch.minimum(cmin, tap_col)
                cmax = tap_col if cmax is None else torch.maximum(cmax, tap_col)
        if use_gg and self.cfg.post_kernel == "cross5":
            # Exact match to lite_postpass_b_grid_vega_fast.hlsl: full 3x3 neighborhood includes 4 diagonals
            for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                diag_col = _gather_2d(lr_mulaw, base_x + dx, base_y + dy, zero_oob=False)
                cmin = torch.minimum(cmin, diag_col)
                cmax = torch.maximum(cmax, diag_col)
        up = up / tw.clamp_min(1e-12)
        if reproj_for_post is None:
            reproj_for_post = up

        if use_gg and (not reset) and cmin is not None and cmax is not None:
            span = cmax - cmin
            pad = torch.maximum(torch.full_like(span, 0.03), span * 0.25)
            lo = (cmin - pad).clamp_min(0.0)
            hi = cmax + pad
            clamped = torch.minimum(torch.maximum(reproj_for_post, lo), hi)
            excess = torch.maximum(lo - reproj_for_post, reproj_for_post - hi).clamp_min(0.0)
            e_max = excess.amax(dim=1, keepdim=True)
            clamp_alpha = (e_max * 12.0).clamp(0.0, 1.0)
            reproj_for_post = reproj_for_post + (clamped - reproj_for_post) * clamp_alpha

        res_mulaw = up * (1.0 - bf) + reproj_for_post * bf
        if self.cfg.hist_fmt == "r10g10b10a2":
            new_hist = ste_r10g10b10a2(res_mulaw)
        elif self.cfg.hist_fmt == "r11g11b10f":
            new_hist = ste_r11g11b10f(res_mulaw)
        else:
            new_hist = ste_fp16(res_mulaw)

        out_linear = (remove_mulaw(res_mulaw) / exposure.view(b, 1, 1, 1).clamp_min(1e-8)).clamp(0.0, 64000.0)
        return {
            "out_linear": out_linear,
            "out_mulaw": res_mulaw,
            "history": new_hist,
            "recurrent": new_rec,
            "steer": steer,
            "steer_grid": steer_grid,
        }

    def forward_sequence(
        self,
        lr_color: torch.Tensor,
        lr_depth: torch.Tensor,
        lr_mv: torch.Tensor,
        jitter: torch.Tensor,
        out_hw: Tuple[int, int],
        exposure: Optional[torch.Tensor] = None,
        warmup_no_grad: int = 0,
        ghost_guard: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Unrolled multi-frame BPTT over a sequence `(B, T, C, H_lr, W_lr)`.

        When `warmup_no_grad > 0`, the first `warmup_no_grad` frames run under
        `torch.no_grad()` so the supervised window sees converged steady-state
        temporal history without extra activation VRAM.
        """
        b, t_len, _, _, _ = lr_color.shape
        h_out, w_out = out_hw
        device, dtype = lr_color.device, lr_color.dtype
        history = torch.zeros(b, 3, h_out, w_out, device=device, dtype=dtype)
        rec_h = h_out // 2 if (self.cfg.rec_grid == "half" and self.cfg.grid_mode == "stride05") else h_out
        rec_w = w_out // 2 if (self.cfg.rec_grid == "half" and self.cfg.grid_mode == "stride05") else w_out
        recurrent = torch.zeros(b, 4, rec_h, rec_w, device=device, dtype=dtype)

        outs_lin: List[torch.Tensor] = []
        outs_mu: List[torch.Tensor] = []
        steers: List[torch.Tensor] = []
        steer_grids: List[torch.Tensor] = []
        prev_exp = None
        for t in range(t_len):
            exp_t = exposure[:, t] if exposure is not None else torch.ones(b, device=device, dtype=dtype)
            if t < warmup_no_grad:
                with torch.no_grad():
                    res = self.forward_frame(
                        lr_color[:, t],
                        lr_depth[:, t],
                        lr_mv[:, t],
                        history,
                        recurrent,
                        out_hw=out_hw,
                        jitter=jitter[:, t],
                        reset=(t == 0),
                        exposure=exp_t,
                        prev_exposure=prev_exp if prev_exp is not None else exp_t,
                        ghost_guard=ghost_guard,
                    )
                history = res["history"].detach()
                recurrent = res["recurrent"].detach()
            else:
                res = self.forward_frame(
                    lr_color[:, t],
                    lr_depth[:, t],
                    lr_mv[:, t],
                    history,
                    recurrent,
                    out_hw=out_hw,
                    jitter=jitter[:, t],
                    reset=(t == 0),
                    exposure=exp_t,
                    prev_exposure=prev_exp if prev_exp is not None else exp_t,
                    ghost_guard=ghost_guard,
                )
                history = res["history"]
                recurrent = res["recurrent"]
            prev_exp = exp_t
            outs_lin.append(res["out_linear"])
            outs_mu.append(res["out_mulaw"])
            steers.append(res["steer"])
            steer_grids.append(res["steer_grid"])

        return {
            "out_linear": torch.stack(outs_lin, dim=1),
            "out_mulaw": torch.stack(outs_mu, dim=1),
            "steer": torch.stack(steers, dim=1),
            "steer_grid": torch.stack(steer_grids, dim=1),
        }
