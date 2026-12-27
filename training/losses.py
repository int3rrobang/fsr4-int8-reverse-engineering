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


def sobel_grad(x: torch.Tensor) -> torch.Tensor:
    """Per-channel Sobel spatial gradient magnitude on (N, C, H, W)."""
    c = x.shape[1]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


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


def warped_temporal_loss(
    pred_mu: torch.Tensor,
    target_mu: torch.Tensor,
    lr_mv: torch.Tensor,
    start_t: int = 1,
    disocc_thr: float = 0.12,
) -> torch.Tensor:
    """Disocclusion-masked warped temporal consistency loss in MuLaw domain.

    Matches `pred_t - warp(pred_{t-1})` against `target_t - warp(target_{t-1})`
    only on onscreen, non-disoccluded pixels (`|target_t - warp(target_{t-1})| < disocc_thr`).
    Keep `temporal_weight` small (~0.05; cf. Yu & Zhao 2026 "Frozen History") so
    temporal regularization damps flicker without suppressing sample uptake or
    blurring textures in motion.
    """
    b, t_len, _, h, w = pred_mu.shape
    t0 = max(1, start_t)
    if t_len <= t0:
        return pred_mu.new_zeros(())
    device, dtype = pred_mu.device, pred_mu.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    losses = []
    for t in range(t0, t_len):
        mv_hi = F.interpolate(lr_mv[:, t], size=(h, w), mode="bilinear", align_corners=False)
        u = (xx.unsqueeze(0) + mv_hi[:, 0] * float(w) + 0.5) / float(w)
        v = (yy.unsqueeze(0) + mv_hi[:, 1] * float(h) + 0.5) / float(h)
        onscreen = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        p_prev_w = _sample_bilinear(pred_mu[:, t - 1], u, v)
        t_prev_w = _sample_bilinear(target_mu[:, t - 1], u, v)
        dp = pred_mu[:, t] - p_prev_w
        dt = target_mu[:, t] - t_prev_w
        valid = onscreen.unsqueeze(1)
        if disocc_thr > 0.0:
            valid = valid & (dt.detach().abs().amax(dim=1, keepdim=True) < disocc_thr)
        mask = valid.to(dtype)
        diff = dp - dt
        err = torch.sqrt(diff * diff + 1e-6) * mask
        denom = (mask.sum() * float(pred_mu.shape[2])).clamp_min(1.0)
        losses.append(err.sum() / denom)
    return torch.stack(losses).mean()


class LiteCompositeLoss(nn.Module):
    """Combined GT + Teacher Distillation + Edge + SSIM + Disocclusion-Masked Temporal loss."""

    def __init__(
        self,
        gt_weight: float = 1.0,
        teacher_weight: float = 0.5,
        steer_weight: float = 0.05,
        edge_weight: float = 0.2,
        ssim_weight: float = 0.0,
        temporal_weight: float = 0.05,
        temporal_disocc_thr: float = 0.12,
        warmup_skip_frames: int = 1,
        spatial_skip_frames: Optional[int] = None,
    ):
        super().__init__()
        self.gt_weight = gt_weight
        self.teacher_weight = teacher_weight
        self.steer_weight = steer_weight
        self.edge_weight = edge_weight
        self.ssim_weight = ssim_weight
        self.temporal_weight = temporal_weight
        self.temporal_disocc_thr = temporal_disocc_thr
        self.warmup_skip_frames = warmup_skip_frames
        self.spatial_skip_frames = warmup_skip_frames if spatial_skip_frames is None else spatial_skip_frames

    def forward(
        self,
        student: Dict[str, torch.Tensor],
        lr_mv: torch.Tensor,
        exposure: torch.Tensor,
        gt_linear: Optional[torch.Tensor] = None,
        teacher: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        pred_mu = student["out_mulaw"]
        t_len = pred_mu.shape[1]
        s0 = min(self.spatial_skip_frames, t_len - 1)
        t_temp_start = max(1, min(self.warmup_skip_frames, t_len - 1))
        p_eval = pred_mu[:, s0:]
        b, t_ev, c, h, w = p_eval.shape
        p_flat = p_eval.reshape(b * t_ev, c, h, w)

        total = pred_mu.new_zeros(())
        metrics: Dict[str, torch.Tensor] = {}

        if gt_linear is not None and self.gt_weight > 0.0:
            gt_mu = apply_mulaw(gt_linear * exposure.view(b, -1, 1, 1, 1))
            gt_eval = gt_mu[:, s0:]
            g_flat = gt_eval.reshape(b * t_ev, c, h, w)
            l_gt_l1 = charbonnier(p_flat, g_flat)
            l_gt_edge = charbonnier(sobel_grad(p_flat), sobel_grad(g_flat)) if self.edge_weight > 0 else pred_mu.new_zeros(())
            l_gt_ssim = ssim_loss(p_flat, g_flat) if self.ssim_weight > 0 else pred_mu.new_zeros(())
            l_gt_temp = (
                warped_temporal_loss(pred_mu, gt_mu, lr_mv, start_t=t_temp_start, disocc_thr=self.temporal_disocc_thr)
                if self.temporal_weight > 0 else pred_mu.new_zeros(())
            )
            l_gt = (
                l_gt_l1
                + self.edge_weight * l_gt_edge
                + self.ssim_weight * l_gt_ssim
                + self.temporal_weight * l_gt_temp
            )
            total = total + self.gt_weight * l_gt
            metrics["gt_l1"] = l_gt_l1.detach()
            metrics["gt_edge"] = l_gt_edge.detach()
            if self.ssim_weight > 0:
                metrics["gt_ssim"] = l_gt_ssim.detach()
            metrics["gt_temp"] = l_gt_temp.detach()

        if teacher is not None and self.teacher_weight > 0.0:
            t_mu = teacher["out_mulaw"].detach()
            t_eval = t_mu[:, s0:]
            t_flat = t_eval.reshape(b * t_ev, c, h, w)
            l_t_l1 = charbonnier(p_flat, t_flat)
            l_t_edge = charbonnier(sobel_grad(p_flat), sobel_grad(t_flat)) if self.edge_weight > 0 else pred_mu.new_zeros(())
            l_t_ssim = ssim_loss(p_flat, t_flat) if self.ssim_weight > 0 else pred_mu.new_zeros(())
            l_t_temp = (
                warped_temporal_loss(pred_mu, t_mu, lr_mv, start_t=t_temp_start, disocc_thr=self.temporal_disocc_thr)
                if self.temporal_weight > 0 else pred_mu.new_zeros(())
            )
            l_t = (
                l_t_l1
                + self.edge_weight * l_t_edge
                + self.ssim_weight * l_t_ssim
                + self.temporal_weight * l_t_temp
            )
            if self.steer_weight > 0.0 and "steer" in teacher:
                l_steer = charbonnier(student["steer"][:, s0:], teacher["steer"][:, s0:].detach())
                l_t = l_t + self.steer_weight * l_steer
                metrics["t_steer"] = l_steer.detach()
            total = total + self.teacher_weight * l_t
            metrics["t_l1"] = l_t_l1.detach()
            metrics["t_temp"] = l_t_temp.detach()

        metrics["loss"] = total
        return metrics
