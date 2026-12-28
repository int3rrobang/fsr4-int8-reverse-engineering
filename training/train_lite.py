#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Colab-ready unrolled BPTT trainer & distiller for FSR 4.1.2 Lite (27 KiB t18).

Examples:
  # 1. Step-0 exact parity check (PyTorch twin vs NumPy reference) + 2-step smoke:
  python training/train_lite.py --t18-init t18_std.bin --dataset procedural --verify-step0 --steps 2

  # 2. Drop-in fast_grid (0.5x strided, 0 new HLSL) fine-tune on Spring + 1.0x teacher:
  python training/train_lite.py --arch fast_grid --t18-init t18_std.bin \\
      --dataset spring --data-root /content/data/spring \\
      --teacher-weight 0.5 --gt-weight 1.0 --steps 4000 --out-dir /content/runs/fast_grid_v1

  # 3. Algorithmic PRE/POST cut (0.5x PRE, no reprojTex, 5-tap POST_B, 0.5x recTex):
  python training/train_lite.py --arch fast_grid_slim --t18-init t18_std.bin \\
      --dataset spring --data-root /content/data/spring \\
      --teacher-weight 0.5 --gt-weight 1.0 --steps 6000 --out-dir /content/runs/fast_grid_slim_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import (
    OracleClipDataset,
    ProceduralSequenceDataset,
    RenderedClipDataset,
    S2RHDRSequenceDataset,
    SpringSequenceDataset,
)
from lite_model import LiteArchConfig, LiteUpscaler, apply_mulaw
from lite_numpy_ref import run_post_numpy, run_pre_numpy, run_unet_numpy
from losses import LiteCompositeLoss
from t18_io import load_t18_bytes, parse_t18


def verify_step0_parity(raw_t18: bytes, cfg: LiteArchConfig, device: torch.device) -> None:
    """Verify PyTorch twin matches `lite_numpy_ref` at step 0 before spending GPU time."""
    if cfg.pre_mode == "bilinear_noreproj" or cfg.post_kernel != "gauss9" or cfg.dilate_mode != "3x3":
        print(f"[step0] Skipping strict NumPy parity for custom arch {cfg.to_dict()} (running forward/export sanity)")
        m = LiteUpscaler(cfg).to(device)
        m.load_from_t18(raw_t18)
        assert m.export_to_t18() == raw_t18, "t18 load->export round-trip mismatch!"
        print("[step0] OK: load_from_t18 -> export_to_t18 is 100% byte-identical")
        return

    rng = np.random.default_rng(7)
    h_out, w_out = 64, 64
    h_lr, w_lr = 44, 44
    lr_c = rng.uniform(0.0, 2.5, size=(h_lr, w_lr, 3)).astype(np.float32)
    lr_d = rng.uniform(0.0, 1.0, size=(h_lr, w_lr)).astype(np.float32)
    lr_mv = rng.uniform(-0.04, 0.04, size=(h_lr, w_lr, 2)).astype(np.float32)
    hist_np = rng.uniform(0.0, 0.8, size=(h_out, w_out, 3)).astype(np.float32)
    rec_np = rng.uniform(0.0, 1.0, size=(h_out, w_out, 4)).astype(np.float32)
    jit = (0.125, -0.25)

    tensors = parse_t18(raw_t18)
    stem, reproj = run_pre_numpy(
        lr_c, lr_d, lr_mv, hist_np, rec_np, tensors, (h_out, w_out), jit,
        reset=False, grid_mode=cfg.grid_mode, history_mode=cfg.pre_mode,
    )
    unet = run_unet_numpy(stem, tensors)
    out_np, _, _, _ = run_post_numpy(
        unet, lr_c, reproj, tensors, (h_out, w_out), jit, grid_mode=cfg.grid_mode, is_up=cfg.is_up,
    )

    model = LiteUpscaler(cfg).to(device).eval()
    model.load_from_t18(raw_t18)
    assert model.export_to_t18() == raw_t18, "t18 load->export round-trip mismatch!"
    with torch.no_grad():
        res = model.forward_frame(
            torch.from_numpy(lr_c).permute(2, 0, 1).unsqueeze(0).to(device),
            torch.from_numpy(lr_d).unsqueeze(0).unsqueeze(0).to(device),
            torch.from_numpy(lr_mv).permute(2, 0, 1).unsqueeze(0).to(device),
            torch.from_numpy(hist_np).permute(2, 0, 1).unsqueeze(0).to(device),
            torch.from_numpy(rec_np).permute(2, 0, 1).unsqueeze(0).to(device),
            out_hw=(h_out, w_out),
            jitter=torch.tensor([jit], dtype=torch.float32, device=device),
            reset=False,
        )
    out_pt = res["out_linear"][0].permute(1, 2, 0).cpu().numpy()
    diff = np.abs(out_pt - out_np)
    mae = float(diff.mean())
    max_e = float(diff.max())
    print(f"[step0] PyTorch vs NumPy ({cfg.grid_mode}/{cfg.pre_mode}): MAE={mae:.6f}, MAX={max_e:.6f}")
    if mae > 1e-3:
        raise RuntimeError(f"Step-0 parity failed: MAE={mae:.6f} > 1e-3")


@torch.no_grad()
def evaluate_oracle_clips(
    student: LiteUpscaler,
    teacher: LiteUpscaler,
    clip_root: Path,
    device: torch.device,
) -> dict:
    """Evaluate student vs 1.0x exact teacher on held-out Sponza clips."""
    ds = OracleClipDataset(clip_root)
    student.eval()
    teacher.eval()
    per_clip = {}
    for i in range(len(ds)):
        item = ds[i]
        lr_c = item["lr_color"].unsqueeze(0).to(device)
        lr_d = item["lr_depth"].unsqueeze(0).to(device)
        lr_m = item["lr_mv"].unsqueeze(0).to(device)
        jit = item["jitter"].unsqueeze(0).to(device)
        exp = item["exposure"].unsqueeze(0).to(device)
        out_hw = item["out_hw"]
        s_out = student.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp)["out_mulaw"]
        t_out = teacher.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp)["out_mulaw"]
        mse = float(torch.mean((s_out[:, 1:] - t_out[:, 1:]) ** 2).item())
        psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)
        mae = float(torch.mean(torch.abs(s_out[:, 1:] - t_out[:, 1:])).item())
        per_clip[item["name"]] = {"mulaw_psnr_db": round(psnr, 3), "mulaw_mae": round(mae, 5)}
    mean_psnr = float(np.mean([v["mulaw_psnr_db"] for v in per_clip.values()]))
    return {"mean_mulaw_psnr_db": round(mean_psnr, 3), "clips": per_clip}


@torch.no_grad()
def evaluate_s2r_val(
    student: LiteUpscaler,
    teacher: Optional[LiteUpscaler],
    val_root: Path,
    device: torch.device,
    seq_len: int = 12,
    crop: int = 256,
    ghost_guard: bool = True,
    ratio: float = 1.5,
) -> dict:
    """Evaluate student on held-out multi-scene S2R-HDR val clips (no test-set leakage)."""
    ds = S2RHDRSequenceDataset(val_root, split="val", seq_len=seq_len, crop_hw=(crop, crop), static_prob=0.0, zero_mv_overlay_prob=0.0)
    items = ds.sample_deterministic_val(ratio=ratio)
    student.eval()
    if teacher is not None:
        teacher.eval()
    def _lap_hf_mean(seq_mu: torch.Tensor) -> float:
        y = 0.299 * seq_mu[:, :, 0] + 0.587 * seq_mu[:, :, 1] + 0.114 * seq_mu[:, :, 2]
        lap = (4.0 * y[..., 1:-1, 1:-1] - y[..., :-2, 1:-1] - y[..., 2:, 1:-1] - y[..., 1:-1, :-2] - y[..., 1:-1, 2:]).abs()
        return float(lap.mean().item())

    t_psnrs, t_cold_psnrs, gt_psnrs, gt_log_maes = [], [], [], []
    s_hfs, t_hfs, sfxs, sfys, bfs = [], [], [], [], []
    for item in items:
        lr_c = item["lr_color"].unsqueeze(0).to(device)
        lr_d = item["lr_depth"].unsqueeze(0).to(device)
        lr_m = item["lr_mv"].unsqueeze(0).to(device)
        gt_c = item["gt_color"].unsqueeze(0).to(device)
        jit = item["jitter"].unsqueeze(0).to(device)
        exp = item["exposure"].unsqueeze(0).to(device)
        out_hw = item["out_hw"]
        s_out = student.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp, ghost_guard=ghost_guard)
        exp5 = exp.view(1, -1, 1, 1, 1)
        gt_mu = apply_mulaw((gt_c * exp5).clamp_min(0.0))
        mse_gt = float(torch.mean((s_out["out_mulaw"][:, 2:] - gt_mu[:, 2:]) ** 2).item())
        gt_psnrs.append(99.0 if mse_gt < 1e-12 else 10.0 * math.log10(1.0 / mse_gt))
        log_mae = float(torch.mean(torch.abs(
            torch.log1p((s_out["out_linear"][:, 2:] * exp5[:, 2:]).clamp_min(0.0))
            - torch.log1p((gt_c[:, 2:] * exp5[:, 2:]).clamp_min(0.0))
        )).item())
        gt_log_maes.append(log_mae)
        s_hfs.append(_lap_hf_mean(s_out["out_mulaw"][:, 2:]))
        st = s_out["steer"][:, 2:]
        sfxs.append(float(st[:, :, 1].mean().item()))
        sfys.append(float(st[:, :, 2].mean().item()))
        bfs.append(float(st[:, :, 3].mean().item()))
        if teacher is not None:
            t_out = teacher.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp)
            mse_t = float(torch.mean((s_out["out_mulaw"][:, 2:] - t_out["out_mulaw"][:, 2:]) ** 2).item())
            t_psnrs.append(99.0 if mse_t < 1e-12 else 10.0 * math.log10(1.0 / mse_t))
            mse_c = float(torch.mean((s_out["out_mulaw"][:, :2] - t_out["out_mulaw"][:, :2]) ** 2).item())
            t_cold_psnrs.append(99.0 if mse_c < 1e-12 else 10.0 * math.log10(1.0 / mse_c))
            t_hfs.append(_lap_hf_mean(t_out["out_mulaw"][:, 2:]))
    # Deterministic static-camera Halton-jitter shimmer probe on same val center crops
    from datasets import _downsample_jittered
    stat_shims = []
    for item in items:
        gt0 = item["gt_color"][:1]  # (1, 3, H, W)
        lr_hw = (item["lr_color"].shape[2], item["lr_color"].shape[3])
        d0 = item["lr_depth"][:1]
        jit = item["jitter"]
        lrc_s = torch.stack([
            _downsample_jittered(gt0, lr_hw, (float(jit[t, 0]), float(jit[t, 1])), aliased=True)[0]
            for t in range(seq_len)
        ], dim=0).unsqueeze(0).to(device)
        lrd_s = d0.unsqueeze(0).expand(1, seq_len, -1, -1, -1).to(device)
        lrm_s = torch.zeros(1, seq_len, 2, lr_hw[0], lr_hw[1], device=device, dtype=torch.float32)
        so = student.forward_sequence(
            lrc_s, lrd_s, lrm_s, jit.unsqueeze(0).to(device),
            item["out_hw"], item["exposure"].unsqueeze(0).to(device), ghost_guard=ghost_guard,
        )
        mu = so["out_mulaw"][:, min(4, seq_len - 2):]
        stat_shims.append(float(torch.mean(torch.abs(mu[:, 1:] - mu[:, :-1])).item()))
    hf_ratio = (float(np.mean(s_hfs)) / max(float(np.mean(t_hfs)), 1e-8)) if t_hfs else None
    return {
        "n_scenes": len(items),
        "vs_teacher_psnr_db": round(float(np.mean(t_psnrs)), 3) if t_psnrs else None,
        "f01_vs_teacher_psnr_db": round(float(np.mean(t_cold_psnrs)), 3) if t_cold_psnrs else None,
        "vs_gt_mulaw_psnr_db": round(float(np.mean(gt_psnrs)), 3),
        "vs_gt_hdr_log_mae": round(float(np.mean(gt_log_maes)), 5),
        "lap_hf_ratio": round(hf_ratio, 4) if hf_ratio is not None else None,
        "static_shim": round(float(np.mean(stat_shims)), 6),
        "sfx": round(float(np.mean(sfxs)), 4),
        "sfy": round(float(np.mean(sfys)), 4),
        "bf": round(float(np.mean(bfs)), 4),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train / distill FSR 4.1.2 Lite 27 KiB t18 weights with unrolled BPTT.")
    ap.add_argument("--arch", default="fast_grid",
                    choices=["default_1x", "vega_fast_1x", "fast_grid", "fast_grid_noreproj", "fast_grid_v2", "fast_grid_slim"])
    ap.add_argument("--grid-mode", choices=["full", "stride05"])
    ap.add_argument("--pre-mode", choices=["catmull9", "catmull5", "bilinear_noreproj"])
    ap.add_argument("--dilate-mode", choices=["3x3", "cross5", "none"])
    ap.add_argument("--post-kernel", choices=["gauss9", "cross5", "bilinear2x2"])
    ap.add_argument("--rec-grid", choices=["full", "half"])
    ap.add_argument("--hist-fmt", choices=["fp16", "r10g10b10a2", "r11g11b10f"])
    ap.add_argument("--t18-init", type=Path, help="Path to 27,392 B t18.bin or official 4.1.2 Lite DLL (omit for random init)")
    ap.add_argument("--t18-teacher", type=Path, help="Optional separate teacher t18.bin/DLL (defaults to --t18-init)")
    ap.add_argument("--dataset", default="rendered", choices=["rendered", "spring", "s2r_hdr", "procedural"])
    ap.add_argument("--data-root", type=Path, help="Dataset root (required for rendered/spring/s2r_hdr)")
    ap.add_argument("--aux-rendered-root", type=Path, help="Optional secondary RenderedClipDataset root (e.g. cc0_v2) mixed into primary training at its native clip length")
    ap.add_argument("--aux-rendered-prob", type=float, default=0.20, help="Fraction of micro-steps drawn from --aux-rendered-root")
    ap.add_argument("--aux-rendered-unroll", type=int, default=8, help="Unroll frames for --aux-rendered-root")
    ap.add_argument("--val-clips", type=Path, help="Held-out vega_fast_v3_clips directory for periodic evaluation")
    ap.add_argument("--val-s2r-root", type=Path, help="Held-out packed S2R-HDR val root for clean multi-scene HDR validation")
    ap.add_argument("--val-ratio", type=float, default=1.5, help="Upscale ratio for S2R-HDR validation clips")
    ap.add_argument("--ghost-guard-prob", type=float, default=0.0, help="Probability of enabling POST_B 3x3 ghost_guard per micro-step (0.5 trains both gg=0 & gg=1)")
    ap.add_argument("--zero-mv-overlay-prob", type=float, default=0.0, help="Probability of compositing zero-MV scrolling text/translucent smoke overlays onto clips")
    ap.add_argument("--hard-overlay-prob", type=float, default=0.0, help="Probability of compositing non-geometric HDR overlays (beams, sparks, thin gratings/wires, glints)")
    ap.add_argument("--exposure-pop-prob", type=float, default=0.0, help="Probability of a crisp mid-clip exposure step on S2R-HDR clips")
    ap.add_argument("--unroll", type=int, default=6, help="Frames per unrolled BPTT sequence")
    ap.add_argument("--warmup-no-grad", type=int, default=0, help="Leading frames run with no_grad before BPTT to settle history")
    ap.add_argument("--warmup-skip", type=int, default=1, help="Leading frames excluded from temporal loss (default 1; auto >= warmup-no-grad)")
    ap.add_argument("--spatial-skip", type=int, default=0, help="Leading frames excluded from spatial/teacher/steer loss (default 0 so cold-start frame 0 is supervised)")
    ap.add_argument("--crop", type=int, default=256, help="Output crop size (square, multiple of 16)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4, help="Gradient accumulation micro-steps per optimizer step (supports mixed ratios)")
    ap.add_argument("--mix-procedural", type=float, default=0.15, help="Fraction of procedural hard-disocclusion/HDR clips mixed into rendered/spring")
    ap.add_argument("--static-prob", type=float, default=0.10, help="Fraction of clips turned into static-camera Halton-jitter stability sequences")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--warmup-steps", type=int, default=100, help="Linear LR warmup steps before cosine decay")
    ap.add_argument("--lr", type=float, default=2e-2, help="Base LR for INT8 shadow weights (in int8 units)")
    ap.add_argument("--eta-min-ratio", type=float, default=0.0, help="Final cosine LR fraction of base LR (0.0 damps STE oscillation)")
    ap.add_argument("--pre-lr-scale", type=float, default=5e-4, help="LR multiplier for FP16 PRE stem weights")
    ap.add_argument("--bias-lr-scale", type=float, default=1.0, help="Base LR multiplier for int32 biases")
    ap.add_argument("--auto-bias-lr", action="store_true", help="Scale each int32 bias LR proportionally to its initial fixed-point magnitude (clamp 1..24x)")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay for QAT shadow weights (0 disables; exported checkpoints use EMA)")
    ap.add_argument("--gt-weight", type=float, default=1.0)
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--steer-weight", type=float, default=0.05)
    ap.add_argument("--steer-channels", choices=["all", "bf_corr"], default="all", help="Which steer channels to supervise against teacher ('bf_corr' leaves sfx/sfy free to sharpen)")
    ap.add_argument("--edge-weight", type=float, default=0.2)
    ap.add_argument("--hf-weight", type=float, default=0.0, help="Weight on 4-neighbor signed Laplacian high-frequency loss")
    ap.add_argument("--hf-energy-weight", type=float, default=0.0, help="Weight on phase-invariant pooled |Laplacian(Y)| energy matching loss")
    ap.add_argument("--hf-deficit-boost", type=float, default=2.0, help="Asymmetric boost when student HF energy is below teacher")
    ap.add_argument("--ssim-weight", type=float, default=0.0)
    ap.add_argument("--hdr-weight", type=float, default=0.0, help="Weight on linear log1p(x*exp) HDR loss alongside MuLaw")
    ap.add_argument("--cold-weight", type=float, default=1.0, help="Relative spatial weight multiplier on cold-start frames f0/f1 (>=1.0)")
    ap.add_argument("--anchor-weight", type=float, default=0.0, help="Scale-normalized L2 anchor weight toward --t18-init parameters")
    ap.add_argument("--temporal-weight", type=float, default=0.05)
    ap.add_argument("--temporal-disocc-thr", type=float, default=0.12)
    ap.add_argument("--alt-strobe-weight", type=float, default=0.0, help="Weight on disocclusion-masked 2nd-difference alternating-strobe loss")
    ap.add_argument("--alt-strobe-hf-boost", type=float, default=2.0, help="High-frequency edge weighting boost for alt-strobe loss")
    ap.add_argument("--karis-hdr", action="store_true", help="Use target-luminance Karis weighting on log1p HDR loss")
    ap.add_argument("--alias-boost", type=float, default=1.0, help="Aliasing-aware per-pixel weight boost on GT spatial loss (1.0 off)")
    ap.add_argument("--alias-thr", type=float, default=0.08, help="MuLaw LR/GT mismatch threshold for aliasing weight map")
    ap.add_argument("--perf-heavy", action="store_true", help="Bias upscale ratio sampling toward 2.0-3.0 performance-heavy ratios")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/lite_train"))
    ap.add_argument(
        "--mirror-dir", type=Path, default=None,
        help="Optional durable mirror (e.g. /content/drive/MyDrive/...) synced on every --save-every round step",
    )
    ap.add_argument(
        "--resume", type=Path, default=None,
        help="Resume student, EMA, optimizer, scheduler, and step counter from a saved ckpt_latest.pt",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-preload", action="store_true", help="Stream rendered npz clips from disk instead of RAM cache")
    ap.add_argument("--verify-step0", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    cfg = LiteArchConfig.from_preset(args.arch)
    for attr in ("grid_mode", "pre_mode", "dilate_mode", "post_kernel", "rec_grid", "hist_fmt"):
        val = getattr(args, attr)
        if val is not None:
            setattr(cfg, attr, val)

    raw_init: Optional[bytes] = load_t18_bytes(args.t18_init) if args.t18_init else None
    raw_teacher: Optional[bytes] = load_t18_bytes(args.t18_teacher) if args.t18_teacher else raw_init

    if args.verify_step0:
        if raw_init is None:
            raise ValueError("--verify-step0 requires --t18-init")
        verify_step0_parity(raw_init, cfg, device)

    student = LiteUpscaler(cfg).to(device)
    if raw_init is not None:
        student.load_from_t18(raw_init)
        print(f"Warm-started student from {args.t18_init}")
    else:
        print("Initialized student randomly (clean-room)")

    teacher: Optional[LiteUpscaler] = None
    if args.teacher_weight > 0.0:
        if raw_teacher is None:
            raise ValueError("--teacher-weight > 0 requires --t18-init or --t18-teacher")
        teacher = LiteUpscaler(LiteArchConfig.from_preset("default_1x")).to(device).eval()
        teacher.load_from_t18(raw_teacher)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print("Loaded frozen 1.0x exact teacher")

    total_micro = max(args.steps * args.batch_size * max(args.accum, 1), 1000)
    use_prebatched = False
    ratios = (1.5, 1.7, 2.0, 2.0, 2.0, 2.5, 3.0) if args.perf_heavy else (1.5, 1.7, 2.0, 2.5, 3.0)
    if args.dataset == "rendered":
        if not args.data_root:
            raise ValueError("--dataset rendered requires --data-root")
        ds = RenderedClipDataset(
            args.data_root, seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            samples_per_epoch=total_micro, seed=args.seed, preload=(not args.no_preload),
            static_prob=args.static_prob,
        )
        if args.batch_size > 1:
            use_prebatched = True
    elif args.dataset == "spring":
        if not args.data_root:
            raise ValueError("--dataset spring requires --data-root")
        ds = SpringSequenceDataset(
            args.data_root, seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            ratios=ratios, samples_per_epoch=total_micro, static_prob=args.static_prob,
            hard_overlay_prob=args.hard_overlay_prob, seed=args.seed,
        )
        if args.batch_size > 1:
            use_prebatched = True
    elif args.dataset == "s2r_hdr":
        if not args.data_root:
            raise ValueError("--dataset s2r_hdr requires --data-root")
        ds = S2RHDRSequenceDataset(
            args.data_root, split="train", seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            ratios=ratios, samples_per_epoch=total_micro, static_prob=args.static_prob,
            zero_mv_overlay_prob=args.zero_mv_overlay_prob,
            hard_overlay_prob=args.hard_overlay_prob, exposure_pop_prob=args.exposure_pop_prob,
            seed=args.seed,
        )
        if args.batch_size > 1:
            use_prebatched = True
    else:
        ds = ProceduralSequenceDataset(
            seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            length=max(total_micro, 256), zero_mv_overlay_prob=max(args.zero_mv_overlay_prob, 0.25),
            hard_overlay_prob=args.hard_overlay_prob, seed=args.seed,
        )

    proc_ds = None
    if args.dataset in ("rendered", "spring", "s2r_hdr") and args.mix_procedural > 0.0:
        proc_ds = ProceduralSequenceDataset(
            seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            ratio=1.5, length=total_micro,
            zero_mv_overlay_prob=max(args.zero_mv_overlay_prob, 0.35),
            hard_overlay_prob=args.hard_overlay_prob, seed=args.seed + 777,
        )

    if use_prebatched:
        class _BucketBatchDataset(torch.utils.data.Dataset):
            def __init__(self, primary, aux, p_aux, bs, n_batches, seed):
                self.primary, self.aux, self.p_aux = primary, aux, p_aux
                self.bs, self.n_batches = bs, n_batches
                self.rng = np.random.default_rng(seed)
            def __len__(self):
                return self.n_batches
            def __getitem__(self, idx):
                if self.aux is not None and float(self.rng.random()) < self.p_aux:
                    items = [self.aux[(idx * self.bs + k) % len(self.aux)] for k in range(self.bs)]
                    return {
                        "lr_color": torch.stack([it["lr_color"] for it in items], dim=0),
                        "lr_depth": torch.stack([it["lr_depth"] for it in items], dim=0),
                        "lr_mv": torch.stack([it["lr_mv"] for it in items], dim=0),
                        "gt_color": torch.stack([it["gt_color"] for it in items], dim=0),
                        "jitter": torch.stack([it["jitter"] for it in items], dim=0),
                        "exposure": torch.stack([it["exposure"] for it in items], dim=0),
                        "out_hw": items[0]["out_hw"],
                    }
                return self.primary.sample_batch(self.bs)
        bds = _BucketBatchDataset(ds, proc_ds, args.mix_procedural, args.batch_size,
                                  max(args.steps * max(args.accum, 1), 256), args.seed + 999)
        loader = DataLoader(bds, batch_size=None, num_workers=args.num_workers,
                            pin_memory=(device.type == "cuda"))
    else:
        if proc_ds is not None:
            class _MixedDataset(torch.utils.data.Dataset):
                def __init__(self, primary, aux, p_aux, seed):
                    self.primary, self.aux, self.p_aux = primary, aux, p_aux
                    self.rng = np.random.default_rng(seed)
                def __len__(self):
                    return len(self.primary)
                def __getitem__(self, idx):
                    if float(self.rng.random()) < self.p_aux:
                        return self.aux[idx % len(self.aux)]
                    return self.primary[idx]
            ds = _MixedDataset(ds, proc_ds, args.mix_procedural, args.seed + 999)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=True)

    aux_iter = None
    if args.aux_rendered_root and args.aux_rendered_prob > 0.0:
        aux_ds = RenderedClipDataset(
            args.aux_rendered_root, seq_len=args.aux_rendered_unroll, crop_hw=(args.crop, args.crop),
            samples_per_epoch=total_micro, seed=args.seed + 313, preload=(not args.no_preload),
            static_prob=args.static_prob,
        )
        if args.batch_size > 1:
            class _AuxBatchDS(torch.utils.data.Dataset):
                def __init__(self, inner, bs, n_b):
                    self.inner, self.bs, self.n_b = inner, bs, n_b
                def __len__(self): return self.n_b
                def __getitem__(self, _): return self.inner.sample_batch(self.bs)
            aux_loader = DataLoader(_AuxBatchDS(aux_ds, args.batch_size, max(args.steps * max(args.accum, 1), 256)),
                                    batch_size=None, num_workers=0, pin_memory=(device.type == "cuda"))
        else:
            aux_loader = DataLoader(aux_ds, batch_size=1, shuffle=True, num_workers=0,
                                    pin_memory=(device.type == "cuda"), drop_last=True)
        aux_iter = iter(aux_loader)
        print(f"Mixing auxiliary rendered dataset {args.aux_rendered_root} (p={args.aux_rendered_prob}, T={args.aux_rendered_unroll})")

    # Separate param groups: FP16 stem (~[-2, 2]), INT8 weights (~[-128, 127]), and
    # int32 biases whose fixed-point accumulator scale varies across layers (3..940).
    pre_params, w_params, b_groups = [], [], []
    for name, p in student.named_parameters():
        if name.startswith("pre_stem"):
            pre_params.append(p)
        elif name.endswith("_b"):
            if args.auto_bias_lr:
                mag = float(p.detach().abs().mean().item())
                scale = max(1.0, min(24.0, mag / 32.0))
            else:
                scale = 1.0
            b_groups.append({"params": [p], "lr": args.lr * args.bias_lr_scale * scale, "weight_decay": 0.0})
        else:
            w_params.append(p)
    param_groups = [
        {"params": pre_params, "lr": args.lr * args.pre_lr_scale, "weight_decay": 0.0},
        {"params": w_params, "lr": args.lr, "weight_decay": 0.0},
        *b_groups,
    ]
    opt = torch.optim.AdamW(param_groups)
    warmup_steps = max(0, min(int(args.warmup_steps), max(args.steps - 1, 0)))
    eta_min_ratio = max(0.0, min(1.0, float(args.eta_min_ratio)))

    def lr_lambda(cur_step: int) -> float:
        if warmup_steps > 0 and cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        denom = max(1, args.steps - warmup_steps)
        prog = min(1.0, max(0.0, float(cur_step - warmup_steps) / float(denom)))
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    ema_decay = float(args.ema_decay)
    ema_state: Optional[dict[str, torch.Tensor]] = None
    if ema_decay > 0.0:
        ema_state = {k: v.detach().clone() for k, v in student.state_dict().items()}

    def export_student_t18() -> bytes:
        if ema_state is None:
            return student.export_to_t18()
        backup = {k: v.detach().clone() for k, v in student.state_dict().items()}
        student.load_state_dict(ema_state)
        raw = student.export_to_t18()
        student.load_state_dict(backup)
        return raw

    warmup_skip = max(int(args.warmup_skip), int(args.warmup_no_grad))
    spatial_skip = max(int(args.spatial_skip), int(args.warmup_no_grad))
    anchor_ref: Optional[list[tuple[torch.nn.Parameter, torch.Tensor, float]]] = None
    if args.anchor_weight > 0.0 and raw_init is not None:
        anchor_ref = []
        for name, p in student.named_parameters():
            p0 = p.detach().clone()
            scale = max(float(p0.abs().mean().item()), 0.1 if name.startswith("pre_stem") else 4.0)
            anchor_ref.append((p, p0, 1.0 / (scale * scale)))

    criterion = LiteCompositeLoss(
        gt_weight=args.gt_weight,
        teacher_weight=args.teacher_weight,
        steer_weight=args.steer_weight,
        steer_channels=args.steer_channels,
        edge_weight=args.edge_weight,
        hf_weight=args.hf_weight,
        hf_energy_weight=args.hf_energy_weight,
        hf_deficit_boost=args.hf_deficit_boost,
        ssim_weight=args.ssim_weight,
        hdr_weight=args.hdr_weight,
        temporal_weight=args.temporal_weight,
        temporal_disocc_thr=args.temporal_disocc_thr,
        cold_weight=args.cold_weight,
        warmup_skip_frames=warmup_skip,
        spatial_skip_frames=spatial_skip,
        alt_strobe_weight=args.alt_strobe_weight,
        alt_strobe_hf_boost=args.alt_strobe_hf_boost,
        karis_hdr=args.karis_hdr,
        alias_boost=args.alias_boost,
        alias_thr=args.alias_thr,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(
        json.dumps({"arch": cfg.to_dict(), "args": {k: str(v) for k, v in vars(args).items()}}, indent=2),
        encoding="utf-8",
    )

    def _mirror_files(files: list[Path]) -> None:
        if args.mirror_dir is None:
            return
        try:
            args.mirror_dir.mkdir(parents=True, exist_ok=True)
            for src in files:
                if not src.is_file():
                    continue
                dst = args.mirror_dir / src.name
                tmp = args.mirror_dir / f".{src.name}.tmp"
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
        except OSError as exc:
            print(f"[warn] mirror to {args.mirror_dir} failed (continuing): {exc}", flush=True)

    step = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["model"])
        if ema_state is not None and ckpt.get("ema") is not None:
            ema_state = {k: v.to(device).detach().clone() for k, v in ckpt["ema"].items()}
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        print(f"Resumed from {args.resume} at step {step}")

    if args.val_clips and teacher is not None and step == 0:
        v0 = evaluate_oracle_clips(student, teacher, args.val_clips, device)
        print(f"[val step 0] mean_mulaw_psnr={v0['mean_mulaw_psnr_db']:.3f} dB  {v0['clips']}")
    if args.val_s2r_root and step == 0:
        sv0 = evaluate_s2r_val(student, teacher, args.val_s2r_root, device, seq_len=min(args.unroll, 12), crop=args.crop, ghost_guard=(args.ghost_guard_prob > 0.0), ratio=args.val_ratio)
        print(f"[s2r_val step 0] {sv0}", flush=True)

    log_path = args.out_dir / "train_log.jsonl"
    t_start = time.time()
    data_iter = iter(loader)

    mix_rng = np.random.default_rng(args.seed + 2026)
    accum = max(1, int(args.accum))
    while step < args.steps:
        student.train()
        opt.zero_grad(set_to_none=True)
        loss_accum: dict[str, float] = {}
        for _ in range(accum):
            use_aux = aux_iter is not None and float(mix_rng.random()) < args.aux_rendered_prob
            if use_aux:
                try:
                    batch = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    batch = next(aux_iter)
                wng = 0
            else:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)
                wng = int(args.warmup_no_grad)

            lr_c = batch["lr_color"].to(device, non_blocking=True)
            lr_d = batch["lr_depth"].to(device, non_blocking=True)
            lr_m = batch["lr_mv"].to(device, non_blocking=True)
            gt_c = batch["gt_color"].to(device, non_blocking=True)
            jit = batch["jitter"].to(device, non_blocking=True)
            exp = batch["exposure"].to(device, non_blocking=True)
            oh, ow = batch["out_hw"]
            out_hw = (int(oh[0]) if torch.is_tensor(oh) else int(oh),
                      int(ow[0]) if torch.is_tensor(ow) else int(ow))

            use_gg = (args.ghost_guard_prob > 0.0) and (float(mix_rng.random()) < args.ghost_guard_prob)
            s_out = student.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp, warmup_no_grad=wng, ghost_guard=use_gg)
            t_out = None
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw, exp, warmup_no_grad=wng)

            # Respect per-batch warmup skip when aux clips are shorter than main warmup_no_grad
            saved_skip = criterion.warmup_skip_frames
            saved_sp = criterion.spatial_skip_frames
            criterion.warmup_skip_frames = min(max(int(args.warmup_skip), wng), lr_c.shape[1] - 1)
            criterion.spatial_skip_frames = min(max(int(args.spatial_skip), wng), lr_c.shape[1] - 1)
            losses = criterion(s_out, lr_m, exp, gt_linear=gt_c, teacher=t_out, lr_depth=lr_d, lr_color=lr_c)
            criterion.warmup_skip_frames = saved_skip
            criterion.spatial_skip_frames = saved_sp
            step_loss = losses["loss"]
            if anchor_ref is not None:
                anc = sum(((p - p0).pow(2).mean() * inv_s2) for p, p0, inv_s2 in anchor_ref) / float(len(anchor_ref))
                step_loss = step_loss + args.anchor_weight * anc
                losses["anchor"] = anc.detach()
                losses["loss"] = step_loss.detach()
            (step_loss / float(accum)).backward()
            for k, v in losses.items():
                loss_accum[k] = loss_accum.get(k, 0.0) + float(v.item()) / float(accum)

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
        opt.step()
        # Keep shadow INT8 weights bounded so they don't drift far outside [-128, 127]
        with torch.no_grad():
            for p in w_params:
                p.clamp_(-128.0, 127.0)
            student.pre_stem_w[:, :, 7].zero_()
            if ema_state is not None:
                # Warmup effective decay early so EMA tracks quickly then smooths STE oscillations
                eff_d = min(ema_decay, float(step + 1) / float(step + 10))
                for k, v in student.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(eff_d).add_(v.detach(), alpha=(1.0 - eff_d))
                    else:
                        ema_state[k].copy_(v)
        sched.step()
        step += 1

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.time() - t_start
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "lr": round(opt.param_groups[1]["lr"], 6),
                **{k: round(v, 5) for k, v in loss_accum.items()},
            }
            print(f"step {step:5d}/{args.steps} | " + " ".join(f"{k}={v}" for k, v in rec.items() if k != "step"))
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if step % args.save_every == 0 or step == args.steps:
            t18_out = args.out_dir / f"t18_step{step:05d}.bin"
            t18_latest = args.out_dir / "t18_latest.bin"
            ckpt_latest = args.out_dir / "ckpt_latest.pt"
            t18_out.write_bytes(export_student_t18())
            t18_latest.write_bytes(t18_out.read_bytes())
            torch.save({
                "step": step,
                "cfg": cfg.to_dict(),
                "model": student.state_dict(),
                "ema": ema_state,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            }, ckpt_latest)
            _mirror_files([t18_out, t18_latest, ckpt_latest, log_path, args.out_dir / "config.json"])
            if args.val_clips and teacher is not None:
                v = evaluate_oracle_clips(student, teacher, args.val_clips, device)
                print(f"[val step {step}] mean_mulaw_psnr={v['mean_mulaw_psnr_db']:.3f} dB  {v['clips']}")
            if args.val_s2r_root:
                # Evaluate EMA weights (the exported artifact)
                backup = None
                if ema_state is not None:
                    backup = {k: v.detach().clone() for k, v in student.state_dict().items()}
                    student.load_state_dict(ema_state)
                sv = evaluate_s2r_val(student, teacher, args.val_s2r_root, device, seq_len=min(args.unroll, 12), crop=args.crop, ghost_guard=(args.ghost_guard_prob > 0.0), ratio=args.val_ratio)
                sv20 = (
                    evaluate_s2r_val(student, teacher, args.val_s2r_root, device, seq_len=min(args.unroll, 12), crop=args.crop, ghost_guard=(args.ghost_guard_prob > 0.0), ratio=2.0)
                    if args.perf_heavy else None
                )
                if backup is not None:
                    student.load_state_dict(backup)
                print(f"[s2r_val step {step}] {sv}", flush=True)
                if sv20 is not None:
                    print(f"[s2r_val@2.0 step {step}] {sv20}", flush=True)

    print(f"Done. Exported final 27,392 B weights -> {args.out_dir / 't18_latest.bin'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
