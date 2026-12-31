#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Perceptual + temporal + teacher-distillation losses for FSR 4.1.2 Lite."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lite_model import apply_mulaw, _sample_bilinear


def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = a - b
    return torch.sqrt(diff * diff + eps * eps).mean()


_KERNEL_CACHE: dict = {}


def _cached_kernel(key: str, vals, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Device-cached conv kernel constant (avoids per-call H2D copies that block CUDA graphs)."""
    k = (key, device, dtype)
    t = _KERNEL_CACHE.get(k)
    if t is None:
        t = torch.tensor(vals, device=device, dtype=dtype)
        _KERNEL_CACHE[k] = t
    return t


def sobel_grad(x: torch.Tensor) -> torch.Tensor:
    """Per-channel Sobel spatial gradient magnitude on (N, C, H, W)."""
    c = x.shape[1]
    kx = _cached_kernel("sobel", [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                        x.device, x.dtype).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def laplacian_hf(x: torch.Tensor) -> torch.Tensor:
    """Per-channel 4-neighbor signed Laplacian high-frequency response on (N, C, H, W).

    Matches the 4-neighbor Laplacian energy used by the Sponza motion sharpness
    rubric (`motion_hf_ratio`) so L1/HDR distillation cannot silently widen the
    spatial reconstruction kernel (`sfx`/`sfy`) to hedge subpixel error.
    """
    c = x.shape[1]
    kl = _cached_kernel("laplacian", [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
                        x.device, x.dtype).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kl, groups=c)


def laplacian_hf_energy_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    win: int = 5,
    deficit_boost: float = 2.0,
) -> torch.Tensor:
    """Phase-invariant local 4-neighbor Laplacian HF energy matching on MuLaw luma.

    Unlike pixelwise signed Laplacian error (which hedges toward zero/blur under
    subpixel bilinear-warp phase offsets), matching pooled `|L(Y)|` preserves
    in-motion sharpness (`motion_hf_ratio`) without inducing ringing.
    """
    py = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
    ty = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]
    pad = win // 2
    pe = F.avg_pool2d(laplacian_hf(py).abs(), win, stride=1, padding=pad)
    te = F.avg_pool2d(laplacian_hf(ty).abs(), win, stride=1, padding=pad)
    diff = te - pe
    w = torch.where(diff > 0.0, diff.new_full((), float(deficit_boost)), diff.new_full((), 1.0))
    local_loss = (w * torch.sqrt(diff * diff + 1e-6)).mean()
    g_deficit = F.relu(te.mean(dim=(1, 2, 3)) - pe.mean(dim=(1, 2, 3))).mean()
    return local_loss + 2.0 * g_deficit


def ssim_loss(a: torch.Tensor, b: torch.Tensor, win: int = 7) -> torch.Tensor:
    """Fast structural similarity loss `1 - SSIM` on `(N, C, H, W)` MuLaw frames."""
    pad = win // 2
    mu_a = F.avg_pool2d(a, win, stride=1, padding=pad)
    mu_b = F.avg_pool2d(b, win, stride=1, padding=pad)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = (F.avg_pool2d(a * a, win, stride=1, padding=pad) - mu_a2).clamp_min(0.0)
    sig_b2 = (F.avg_pool2d(b * b, win, stride=1, padding=pad) - mu_b2).clamp_min(0.0)
    sig_ab = F.avg_pool2d(a * b, win, stride=1, padding=pad) - mu_ab
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return (1.0 - (num / den.clamp_min(1e-8))).clamp(0.0, 2.0).mean()


def _dilate_mv_3x3_lr(lr_mv: torch.Tensor, lr_depth: torch.Tensor) -> torch.Tensor:
    """Closest-depth 3x3 MV dilation at LR resolution (matches inverted-Z `max` depth)."""
    b, _, h, w = lr_depth.shape
    d_pad = F.pad(lr_depth, (1, 1, 1, 1), mode="replicate")
    mv_pad = F.pad(lr_mv, (1, 1, 1, 1), mode="replicate")
    best_d = lr_depth
    best_mv = lr_mv
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dx == 1 and dy == 1:
                continue
            cand_d = d_pad[:, :, dy:dy + h, dx:dx + w]
            cand_mv = mv_pad[:, :, dy:dy + h, dx:dx + w]
            better = cand_d > best_d
            best_d = torch.where(better, cand_d, best_d)
            best_mv = torch.where(better, cand_mv, best_mv)
    return best_mv


def warped_temporal_loss(
    pred_mu: torch.Tensor,
    target_mu: torch.Tensor,
    lr_mv: torch.Tensor,
    start_t: int = 1,
    disocc_thr: float = 0.12,
    lr_depth: Optional[torch.Tensor] = None,
    depth_disocc_thr: float = 0.05,
) -> torch.Tensor:
    """Disocclusion-masked warped temporal consistency loss in MuLaw domain.

    Matches `pred_t - warp(pred_{t-1})` against `target_t - warp(target_{t-1})`
    on onscreen, non-disoccluded pixels. When `lr_depth` is supplied, uses
    closest-depth dilated MVs and depth-disocclusion masking (`|d_t - warp(d_{t-1})| < depth_disocc_thr`)
    so moving silhouettes match runtime dilation without masking out small dark-region motion.
    """
    b, t_len, c, h, w = pred_mu.shape
    t0 = max(1, start_t)
    if t_len <= t0:
        return pred_mu.new_zeros(())
    device, dtype = pred_mu.device, pred_mu.dtype
    nt = t_len - t0
    bt = b * nt
    lh, lw = lr_mv.shape[-2], lr_mv.shape[-1]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    if lr_depth is not None:
        mv_t = _dilate_mv_3x3_lr(
            lr_mv[:, t0:].reshape(bt, 2, lh, lw),
            lr_depth[:, t0:].reshape(bt, 1, lh, lw),
        )
    else:
        mv_t = lr_mv[:, t0:].reshape(bt, 2, lh, lw)
    mv_hi = F.interpolate(mv_t, size=(h, w), mode="nearest" if lr_depth is not None else "bilinear")
    u = (xx.unsqueeze(0) + mv_hi[:, 0] * float(w) + 0.5) / float(w)
    v = (yy.unsqueeze(0) + mv_hi[:, 1] * float(h) + 0.5) / float(h)
    onscreen = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    p_prev_w = _sample_bilinear(pred_mu[:, t0 - 1:t_len - 1].reshape(bt, c, h, w), u, v)
    t_prev_w = _sample_bilinear(target_mu[:, t0 - 1:t_len - 1].reshape(bt, c, h, w), u, v)
    dp = pred_mu[:, t0:].reshape(bt, c, h, w) - p_prev_w
    dt = target_mu[:, t0:].reshape(bt, c, h, w) - t_prev_w
    valid = onscreen.unsqueeze(1)
    if lr_depth is not None and depth_disocc_thr > 0.0:
        d_curr = F.interpolate(lr_depth[:, t0:].reshape(bt, 1, lh, lw), size=(h, w), mode="nearest")
        d_prev = F.interpolate(lr_depth[:, t0 - 1:t_len - 1].reshape(bt, 1, lh, lw), size=(h, w), mode="nearest")
        d_prev_w = _sample_bilinear(d_prev, u, v)
        valid = valid & ((d_curr - d_prev_w).abs() < depth_disocc_thr)
    if disocc_thr > 0.0:
        valid = valid & (dt.detach().abs().amax(dim=1, keepdim=True) < disocc_thr)
    mask = valid.to(dtype)
    diff = dp - dt
    err = torch.sqrt(diff * diff + 1e-6) * mask
    mask_sum = mask.reshape(b, nt, 1, h, w).sum(dim=(0, 2, 3, 4))
    err_sum = err.reshape(b, nt, c, h, w).sum(dim=(0, 2, 3, 4))
    denom = (mask_sum * float(c)).clamp_min(1.0)
    return (err_sum / denom).mean()


def warped_alt_strobe_loss(
    pred_mu: torch.Tensor,
    target_mu: torch.Tensor,
    lr_mv: torch.Tensor,
    start_t: int = 2,
    disocc_thr: float = 0.12,
    lr_depth: Optional[torch.Tensor] = None,
    depth_disocc_thr: float = 0.05,
    hf_boost: float = 2.0,
) -> torch.Tensor:
    """Disocclusion-masked 2nd-difference alternating-strobe loss on MuLaw sequences."""
    b, t_len, c, h, w = pred_mu.shape
    t0 = max(int(start_t), 2)
    if t_len <= t0:
        return pred_mu.new_zeros(())
    device, dtype = pred_mu.device, pred_mu.dtype
    nt = t_len - t0
    bt = b * nt
    lh, lw = lr_mv.shape[-2], lr_mv.shape[-1]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    mv_mode = "nearest" if lr_depth is not None else "bilinear"
    mv_lo = t0 - 2
    if lr_depth is not None:
        mv_all = _dilate_mv_3x3_lr(
            lr_mv[:, mv_lo:].reshape(b * (nt + 2), 2, lh, lw),
            lr_depth[:, mv_lo:].reshape(b * (nt + 2), 1, lh, lw),
        )
    else:
        mv_all = lr_mv[:, mv_lo:].reshape(b * (nt + 2), 2, lh, lw)
    mv5 = F.interpolate(mv_all, size=(h, w), mode=mv_mode).reshape(b, nt + 2, 2, h, w)
    mv_t = mv5[:, 2:].reshape(bt, 2, h, w)
    mv_tm1 = mv5[:, 1:-1].reshape(bt, 2, h, w)

    # Backward grid t -> t-1
    u1 = (xx.unsqueeze(0) + mv_t[:, 0] * float(w) + 0.5) / float(w)
    v1 = (yy.unsqueeze(0) + mv_t[:, 1] * float(h) + 0.5) / float(h)
    on1 = (u1 >= 0.0) & (u1 <= 1.0) & (v1 >= 0.0) & (v1 <= 1.0)
    p_prev = pred_mu[:, t0 - 1:t_len - 1].reshape(bt, c, h, w)
    t_prev = target_mu[:, t0 - 1:t_len - 1].reshape(bt, c, h, w)
    p1 = _sample_bilinear(p_prev, u1, v1)
    t1 = _sample_bilinear(t_prev, u1, v1)
    v1_m = _sample_bilinear(torch.ones_like(p_prev), u1, v1)

    # First hop t-2 -> t-1 via mv_{t-1}
    u0 = (xx.unsqueeze(0) + mv_tm1[:, 0] * float(w) + 0.5) / float(w)
    v0 = (yy.unsqueeze(0) + mv_tm1[:, 1] * float(h) + 0.5) / float(h)
    on0 = (u0 >= 0.0) & (u0 <= 1.0) & (v0 >= 0.0) & (v0 <= 1.0)
    p1a = _sample_bilinear(pred_mu[:, t0 - 2:t_len - 2].reshape(bt, c, h, w), u0, v0)
    t1a = _sample_bilinear(target_mu[:, t0 - 2:t_len - 2].reshape(bt, c, h, w), u0, v0)
    v0a = on0.to(dtype).unsqueeze(1)
    # Second hop t-1 -> t via mv_t
    p0 = _sample_bilinear(p1a, u1, v1)
    t0w = _sample_bilinear(t1a, u1, v1)
    v0a_w = _sample_bilinear(v0a, u1, v1)
    v0b = on1

    valid = on1.unsqueeze(1) & v0b.unsqueeze(1) & (v1_m > 0.99) & (v0a_w > 0.99)
    target_t = target_mu[:, t0:].reshape(bt, c, h, w)
    if disocc_thr > 0.0:
        valid = valid & ((target_t - t1).abs().mean(dim=1, keepdim=True) < disocc_thr)
        valid = valid & ((target_t - t0w).abs().mean(dim=1, keepdim=True) < disocc_thr * 1.5)
    if lr_depth is not None and depth_disocc_thr > 0.0:
        d_curr = F.interpolate(lr_depth[:, t0:].reshape(bt, 1, lh, lw), size=(h, w), mode="nearest")
        d_prev = F.interpolate(lr_depth[:, t0 - 1:t_len - 1].reshape(bt, 1, lh, lw), size=(h, w), mode="nearest")
        d_prev2 = F.interpolate(lr_depth[:, t0 - 2:t_len - 2].reshape(bt, 1, lh, lw), size=(h, w), mode="nearest")
        d1_w = _sample_bilinear(d_prev, u1, v1)
        d1a = _sample_bilinear(d_prev2, u0, v0)
        d0w = _sample_bilinear(d1a, u1, v1)
        valid = valid & ((d_curr - d1_w).abs() < depth_disocc_thr)
        valid = valid & ((d_curr - d0w).abs() < depth_disocc_thr)
    valid = valid.detach().to(dtype)

    alt_pred = 0.5 * (pred_mu[:, t0:].reshape(bt, c, h, w) - 2.0 * p1 + p0)
    alt_tgt = 0.5 * (target_t - 2.0 * t1 + t0w)
    if hf_boost > 0.0:
        g_mean_5d = sobel_grad(target_t).mean(dim=1, keepdim=True).reshape(b, nt, 1, h, w)
        g_norm = g_mean_5d.mean(dim=(0, 2, 3, 4), keepdim=True)
        edge_w = (1.0 + hf_boost * (g_mean_5d / (g_norm + 1e-4)).clamp(0.0, 4.0)).detach().reshape(bt, 1, h, w)
    else:
        edge_w = 1.0
    wgt = valid * edge_w
    err = torch.sqrt((alt_pred - alt_tgt) ** 2 + 1e-6)
    num = (wgt * err).reshape(b, nt, c, h, w).sum(dim=(0, 2, 3, 4))
    denom = wgt.reshape(b, nt, c, h, w).sum(dim=(0, 2, 3, 4)).clamp_min(1.0)
    return (num / denom).mean()


def karis_hdr_loss(
    pred_lin: torch.Tensor,
    target_lin: torch.Tensor,
    exposure: torch.Tensor,
    karis_power: float = 1.0,
) -> torch.Tensor:
    """Exposure-normalized log1p Charbonnier with detached target-luminance Karis weighting."""
    p_e = (pred_lin * exposure).clamp_min(0.0)
    t_e = (target_lin * exposure).clamp_min(0.0)
    t_luma = (0.2126 * t_e[:, 0:1] + 0.7152 * t_e[:, 1:2] + 0.0722 * t_e[:, 2:3]).detach()
    if karis_power > 0.0:
        w = 1.0 / (1.0 + t_luma).pow(float(karis_power))
    else:
        w = torch.ones_like(t_luma)
    diff = torch.log1p(p_e) - torch.log1p(t_e)
    per = torch.sqrt(diff * diff + 1e-6)
    return (w * per).sum() / (w * torch.ones_like(per)).sum().clamp_min(1e-8)


def _alias_weight_map(
    lr_color: torch.Tensor,
    gt_mu: torch.Tensor,
    exposure: torch.Tensor,
    thr: float = 0.08,
    boost: float = 1.5,
) -> torch.Tensor:
    """Herveau-style aliasing-aware per-pixel soft weight map (detached)."""
    is_5d = lr_color.dim() == 5
    if is_5d:
        b, t, c, lh, lw = lr_color.shape
        h, w = gt_mu.shape[-2], gt_mu.shape[-1]
        lr4 = lr_color.reshape(b * t, c, lh, lw)
        gt4 = gt_mu.reshape(b * t, gt_mu.shape[2], h, w)
        exp4 = exposure.reshape(b * t, 1, 1, 1)
    else:
        lr4 = lr_color
        gt4 = gt_mu
        exp4 = exposure.reshape(lr_color.shape[0], 1, 1, 1)
    lr_mu = apply_mulaw((lr4 * exp4).clamp_min(0.0))
    lr_up = F.interpolate(lr_mu, size=gt4.shape[-2:], mode="bilinear", align_corners=False)
    diff = (lr_up - gt4).abs().mean(dim=1, keepdim=True)
    wmap = 1.0 + (boost - 1.0) * ((diff - thr) / max(thr, 1e-4)).clamp(0.0, 1.0)
    wmap = wmap.detach()
    if is_5d:
        wmap = wmap.reshape(b, t, 1, gt_mu.shape[-2], gt_mu.shape[-1])
    return wmap


class LiteCompositeLoss(nn.Module):
    """Combined GT + Teacher Distillation + HDR log1p + Edge + SSIM + Disocclusion-Masked Temporal loss."""

    def __init__(
        self,
        gt_weight: float = 1.0,
        teacher_weight: float = 0.5,
        steer_weight: float = 0.05,
        steer_channels: str = "all",
        edge_weight: float = 0.2,
        hf_weight: float = 0.0,
        hf_energy_weight: float = 0.0,
        hf_deficit_boost: float = 2.0,
        ssim_weight: float = 0.0,
        hdr_weight: float = 0.0,
        temporal_weight: float = 0.05,
        temporal_disocc_thr: float = 0.12,
        cold_weight: float = 1.0,
        warmup_skip_frames: int = 1,
        spatial_skip_frames: Optional[int] = None,
        alt_strobe_weight: float = 0.0,
        alt_strobe_hf_boost: float = 2.0,
        gt_alt_strobe_weight: Optional[float] = None,
        karis_hdr: bool = False,
        alias_boost: float = 1.0,
        alias_thr: float = 0.08,
    ):
        super().__init__()
        self.gt_weight = gt_weight
        self.teacher_weight = teacher_weight
        self.steer_weight = steer_weight
        self.steer_channels = steer_channels
        self.edge_weight = edge_weight
        self.hf_weight = hf_weight
        self.hf_energy_weight = hf_energy_weight
        self.hf_deficit_boost = hf_deficit_boost
        self.ssim_weight = ssim_weight
        self.hdr_weight = hdr_weight
        self.temporal_weight = temporal_weight
        self.temporal_disocc_thr = temporal_disocc_thr
        self.cold_weight = cold_weight
        self.warmup_skip_frames = warmup_skip_frames
        self.spatial_skip_frames = warmup_skip_frames if spatial_skip_frames is None else spatial_skip_frames
        self.alt_strobe_weight = alt_strobe_weight
        self.alt_strobe_hf_boost = alt_strobe_hf_boost
        self.gt_alt_strobe_weight = gt_alt_strobe_weight
        self.karis_hdr = bool(karis_hdr)
        self.alias_boost = alias_boost
        self.alias_thr = alias_thr

    def forward(
        self,
        student: Dict[str, torch.Tensor],
        lr_mv: torch.Tensor,
        exposure: torch.Tensor,
        gt_linear: Optional[torch.Tensor] = None,
        teacher: Optional[Dict[str, torch.Tensor]] = None,
        lr_depth: Optional[torch.Tensor] = None,
        lr_color: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pred_mu = student["out_mulaw"]
        pred_lin = student["out_linear"]
        t_len = pred_mu.shape[1]
        s0 = min(self.spatial_skip_frames, t_len - 1)
        t_temp_start = max(1, min(self.warmup_skip_frames, t_len - 1))
        p_eval = pred_mu[:, s0:]
        b, t_ev, c, h, w = p_eval.shape
        p_flat = p_eval.reshape(b * t_ev, c, h, w)
        exp_5d = exposure.view(b, -1, 1, 1, 1)
        use_karis = bool(self.karis_hdr) and self.hdr_weight > 0.0
        p_log_flat = (
            torch.log1p((pred_lin[:, s0:] * exp_5d[:, s0:]).clamp_min(0.0)).reshape(b * t_ev, c, h, w)
            if self.hdr_weight > 0.0 and not use_karis else None
        )
        exp_eval_flat = exp_5d[:, s0:].reshape(b * t_ev, 1, 1, 1)
        p_lin_raw_flat = pred_lin[:, s0:].reshape(b * t_ev, c, h, w)

        total = pred_mu.new_zeros(())
        metrics: Dict[str, torch.Tensor] = {}

        gt_active = gt_linear is not None and self.gt_weight > 0.0
        gt_alt_extra = (
            gt_linear is not None
            and self.gt_alt_strobe_weight is not None
            and self.gt_alt_strobe_weight > 0.0
        )
        if gt_active or gt_alt_extra:
            gt_exp = (gt_linear * exp_5d).clamp_min(0.0)
            gt_mu = apply_mulaw(gt_exp)
            l_gt_alt = None
            if gt_active:
                gt_eval = gt_mu[:, s0:]
                g_flat = gt_eval.reshape(b * t_ev, c, h, w)
                if self.alias_boost > 1.0 and lr_color is not None:
                    wmap = _alias_weight_map(
                        lr_color[:, s0:], gt_mu[:, s0:], exp_5d[:, s0:],
                        thr=self.alias_thr, boost=self.alias_boost,
                    ).reshape(b * t_ev, 1, h, w)
                    per = torch.sqrt((p_flat - g_flat) ** 2 + 1e-6)
                    l_gt_l1 = (wmap * per).sum() / (wmap * torch.ones_like(per)).sum().clamp_min(1e-8)
                else:
                    l_gt_l1 = charbonnier(p_flat, g_flat)
                if use_karis:
                    l_gt_hdr = karis_hdr_loss(
                        p_lin_raw_flat,
                        gt_linear[:, s0:].reshape(b * t_ev, c, h, w),
                        exp_eval_flat,
                    )
                else:
                    l_gt_hdr = (
                        charbonnier(p_log_flat, torch.log1p(gt_exp[:, s0:]).reshape(b * t_ev, c, h, w))
                        if p_log_flat is not None else pred_mu.new_zeros(())
                    )
                l_gt_edge = charbonnier(sobel_grad(p_flat), sobel_grad(g_flat)) if self.edge_weight > 0 else pred_mu.new_zeros(())
                l_gt_hf = charbonnier(laplacian_hf(p_flat), laplacian_hf(g_flat)) if self.hf_weight > 0 else pred_mu.new_zeros(())
                l_gt_ssim = ssim_loss(p_flat, g_flat) if self.ssim_weight > 0 else pred_mu.new_zeros(())
                l_gt_temp = (
                    warped_temporal_loss(
                        pred_mu, gt_mu, lr_mv, start_t=t_temp_start,
                        disocc_thr=self.temporal_disocc_thr, lr_depth=lr_depth,
                    )
                    if self.temporal_weight > 0 else pred_mu.new_zeros(())
                )
                use_inherited_gt_alt = (
                    self.gt_alt_strobe_weight is None and self.alt_strobe_weight > 0.0
                )
                if use_inherited_gt_alt or gt_alt_extra:
                    l_gt_alt = warped_alt_strobe_loss(
                        pred_mu, gt_mu, lr_mv, start_t=max(t_temp_start, 2),
                        disocc_thr=self.temporal_disocc_thr, lr_depth=lr_depth,
                        hf_boost=self.alt_strobe_hf_boost,
                    )
                l_gt = (
                    l_gt_l1
                    + self.hdr_weight * l_gt_hdr
                    + self.edge_weight * l_gt_edge
                    + self.hf_weight * l_gt_hf
                    + self.ssim_weight * l_gt_ssim
                    + self.temporal_weight * l_gt_temp
                )
                if use_inherited_gt_alt and l_gt_alt is not None:
                    # Inside l_gt so gt_weight scales all GT terms consistently when not overridden.
                    l_gt = l_gt + self.alt_strobe_weight * l_gt_alt
                total = total + self.gt_weight * l_gt
                metrics["gt_l1"] = l_gt_l1.detach()
                if self.hdr_weight > 0:
                    metrics["gt_hdr"] = l_gt_hdr.detach()
                metrics["gt_edge"] = l_gt_edge.detach()
                if self.hf_weight > 0:
                    metrics["gt_hf"] = l_gt_hf.detach()
                if self.ssim_weight > 0:
                    metrics["gt_ssim"] = l_gt_ssim.detach()
                metrics["gt_temp"] = l_gt_temp.detach()
            if gt_alt_extra:
                if l_gt_alt is None:
                    l_gt_alt = warped_alt_strobe_loss(
                        pred_mu, gt_mu, lr_mv, start_t=max(t_temp_start, 2),
                        disocc_thr=self.temporal_disocc_thr, lr_depth=lr_depth,
                        hf_boost=self.alt_strobe_hf_boost,
                    )
                # Explicit unscaled term (works even when gt_weight == 0).
                total = total + self.gt_alt_strobe_weight * l_gt_alt
            if l_gt_alt is not None:
                metrics["gt_alt_strobe"] = l_gt_alt.detach()

        if teacher is not None and self.teacher_weight > 0.0:
            t_mu = teacher["out_mulaw"].detach()
            t_eval = t_mu[:, s0:]
            t_flat = t_eval.reshape(b * t_ev, c, h, w)
            if self.alias_boost > 1.0 and lr_color is not None:
                wmap_t = _alias_weight_map(
                    lr_color[:, s0:], t_mu[:, s0:], exp_5d[:, s0:],
                    thr=self.alias_thr, boost=self.alias_boost,
                ).reshape(b * t_ev, 1, h, w)
                per_t = torch.sqrt((p_flat - t_flat) ** 2 + 1e-6)
                l_t_l1 = (wmap_t * per_t).sum() / (wmap_t * torch.ones_like(per_t)).sum().clamp_min(1e-8)
            else:
                l_t_l1 = charbonnier(p_flat, t_flat)
            if use_karis:
                l_t_hdr = karis_hdr_loss(
                    p_lin_raw_flat,
                    teacher["out_linear"][:, s0:].detach().reshape(b * t_ev, c, h, w),
                    exp_eval_flat,
                )
            else:
                l_t_hdr = (
                    charbonnier(
                        p_log_flat,
                        torch.log1p((teacher["out_linear"][:, s0:].detach() * exp_5d[:, s0:]).clamp_min(0.0)).reshape(b * t_ev, c, h, w),
                    )
                    if p_log_flat is not None else pred_mu.new_zeros(())
                )
            l_t_edge = charbonnier(sobel_grad(p_flat), sobel_grad(t_flat)) if self.edge_weight > 0 else pred_mu.new_zeros(())
            l_t_hf = charbonnier(laplacian_hf(p_flat), laplacian_hf(t_flat)) if self.hf_weight > 0 else pred_mu.new_zeros(())
            l_t_hfe = (
                laplacian_hf_energy_loss(p_flat, t_flat, deficit_boost=self.hf_deficit_boost)
                if self.hf_energy_weight > 0 else pred_mu.new_zeros(())
            )
            l_t_ssim = ssim_loss(p_flat, t_flat) if self.ssim_weight > 0 else pred_mu.new_zeros(())
            l_t_temp = (
                warped_temporal_loss(
                    pred_mu, t_mu, lr_mv, start_t=t_temp_start,
                    disocc_thr=self.temporal_disocc_thr, lr_depth=lr_depth,
                )
                if self.temporal_weight > 0 else pred_mu.new_zeros(())
            )
            if self.alt_strobe_weight > 0.0:
                l_t_alt = warped_alt_strobe_loss(
                    pred_mu, t_mu, lr_mv, start_t=max(t_temp_start, 2),
                    disocc_thr=self.temporal_disocc_thr, lr_depth=lr_depth,
                    hf_boost=self.alt_strobe_hf_boost,
                )
            else:
                l_t_alt = pred_mu.new_zeros(())
            l_t = (
                l_t_l1
                + self.hdr_weight * l_t_hdr
                + self.edge_weight * l_t_edge
                + self.hf_weight * l_t_hf
                + self.hf_energy_weight * l_t_hfe
                + self.ssim_weight * l_t_ssim
                + self.temporal_weight * l_t_temp
                + self.alt_strobe_weight * l_t_alt
            )
            if self.cold_weight > 1.0 and s0 == 0 and t_ev >= 2:
                # Extra supervision on cold-start frames (f0, f1) where history is empty/settling
                p_cold = p_eval[:, :2].reshape(b * 2, c, h, w)
                t_cold = t_eval[:, :2].reshape(b * 2, c, h, w)
                l_cold = charbonnier(p_cold, t_cold)
                if self.hf_weight > 0:
                    l_cold = l_cold + self.hf_weight * charbonnier(laplacian_hf(p_cold), laplacian_hf(t_cold))
                if self.hf_energy_weight > 0:
                    l_cold = l_cold + self.hf_energy_weight * laplacian_hf_energy_loss(
                        p_cold, t_cold, deficit_boost=self.hf_deficit_boost
                    )
                cold_scale = (self.cold_weight - 1.0) * (2.0 / float(t_ev))
                l_t = l_t + cold_scale * l_cold
                metrics["t_cold"] = l_cold.detach()
            if self.steer_weight > 0.0 and "steer" in teacher:
                # Match teacher steer at the student's native grid resolution (avoids half-res vs full-res noise)
                s_st = student.get("steer_grid", student["steer"])[:, s0:]
                t_st = teacher["steer"][:, s0:].detach()
                if s_st.shape[-2:] != t_st.shape[-2:]:
                    bt, cs, hs, ws = s_st.shape[0] * s_st.shape[1], s_st.shape[2], s_st.shape[3], s_st.shape[4]
                    t_st = F.adaptive_avg_pool2d(t_st.reshape(bt, cs, t_st.shape[3], t_st.shape[4]), (hs, ws)).reshape_as(s_st)
                if self.steer_channels == "bf_corr":
                    # Leave sfx/sfy free to sharpen and compensate for 1-tap bilinear history blur
                    # (slice+cat instead of advanced indexing, which is not CUDA-graph capturable)
                    l_steer = charbonnier(
                        torch.cat([s_st[:, :, 0:1], s_st[:, :, 3:4]], dim=2),
                        torch.cat([t_st[:, :, 0:1], t_st[:, :, 3:4]], dim=2),
                    )
                else:
                    l_steer = charbonnier(s_st, t_st)
                l_t = l_t + self.steer_weight * l_steer
                metrics["t_steer"] = l_steer.detach()
            total = total + self.teacher_weight * l_t
            if self.alt_strobe_weight > 0.0:
                metrics["t_alt_strobe"] = l_t_alt.detach()
            metrics["t_l1"] = l_t_l1.detach()
            if self.hdr_weight > 0:
                metrics["t_hdr"] = l_t_hdr.detach()
            if self.hf_weight > 0:
                metrics["t_hf"] = l_t_hf.detach()
            if self.hf_energy_weight > 0:
                metrics["t_hfe"] = l_t_hfe.detach()
            metrics["t_temp"] = l_t_temp.detach()

        metrics["loss"] = total
        return metrics
