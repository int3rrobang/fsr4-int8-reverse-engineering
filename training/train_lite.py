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
    SAMPLE_CACHE_VERSION,
    OracleClipDataset,
    PrecomputedBatchDataset,
    PrecomputedSampleDataset,
    ProceduralSequenceDataset,
    RenderedClipDataset,
    S2RHDRSequenceDataset,
    SpringSequenceDataset,
    RATIO_MIXES,
    _CACHE_RECORD_ORDER,
    ratios_for_args,
    sample_cache_hash,
    sample_cache_spec,
    student_steer_grid_hw,
)
from graph_step import GraphStepManager
from lite_model import LiteArchConfig, LiteUpscaler, apply_mulaw
from lite_numpy_ref import run_post_numpy, run_pre_numpy, run_unet_numpy
from losses import LiteCompositeLoss
from t18_io import load_t18_bytes, parse_t18


def exposure_changed(exposure: torch.Tensor) -> bool:
    """Host-side exposure-change flag for a whole sequence (one check per sequence)."""
    if exposure.shape[1] <= 1:
        return False
    ratios = exposure[:, 1:] / exposure[:, :-1].clamp_min(1e-8)
    return bool(((ratios - 1.0).abs() > 1e-4).any().item())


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


def _worker_init_single_thread(worker_id: int) -> None:
    """DataLoader worker init: one CPU thread per worker (2 vCPUs -> no oversubscription)."""
    torch.set_num_threads(1)


def _make_worker_init(base_seed: int, rng_objs: list) -> object:
    """Worker init: single-threaded CPU + per-worker reseed of dataset RNGs (deterministic, non-duplicated)."""
    def _init(worker_id: int) -> None:
        torch.set_num_threads(1)
        import random as _random
        for obj, seed in rng_objs:
            if obj is None or not hasattr(obj, "rng"):
                continue
            if isinstance(obj.rng, np.random.Generator):
                obj.rng = np.random.default_rng(int(seed) + (worker_id + 1) * 1000003)
            else:
                obj.rng = _random.Random(int(seed) ^ ((worker_id + 1) * 2654435761))
    return _init


def build_sample_cache(
    cache_dir: Path,
    spec: dict,
    config_hash: str,
    args,
    cfg: LiteArchConfig,
    raw_teacher: bytes,
    device: torch.device,
    loader_workers: int = 2,
) -> None:
    """Generate `spec['n_samples']` fixed training samples + frozen-teacher targets.

    Mirrors train_lite's training mix (primary dataset + procedural mix + aux rendered
    clips) and writes one raw fixed-record file per (T, lr_hw, out_hw) bucket plus a
    `manifest.json` pinning the spec hash. Records hold fp32 student inputs and fp16
    teacher outputs (`out_mulaw`, `out_linear`, `steer` pooled to the student grid) for
    every frame `0..T-1`.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    seed = int(spec["seed"])
    n_samples = int(spec["n_samples"])
    crop = int(spec["crop"])
    ratios = tuple(spec["ratios"])
    p_aux = float(spec["aux_rendered_prob"]) if (args.aux_rendered_root and args.aux_rendered_prob > 0.0) else 0.0
    p_proc = float(spec["mix_procedural"]) if args.dataset in ("rendered", "spring", "s2r_hdr") else 0.0
    aux_T = int(spec["aux_rendered_unroll"])
    seq_T = int(spec["unroll"])

    teacher = LiteUpscaler(LiteArchConfig.from_preset("default_1x")).to(device).eval()
    teacher.load_from_t18(raw_teacher)
    for p in teacher.parameters():
        p.requires_grad_(False)

    def _lr_hw(ratio: float, ch: int = crop, cw: int = crop) -> tuple:
        return (max(32, int(round(ch / ratio)) // 2 * 2), max(32, int(round(cw / ratio)) // 2 * 2))

    plan: list[dict] = []
    primary_ds = None
    proc_ds = None
    aux_ds = None
    if p_aux < 1.0:
        if args.dataset != "s2r_hdr":
            raise ValueError(f"--sample-cache currently supports --dataset s2r_hdr (got {args.dataset!r})")
        primary_ds = S2RHDRSequenceDataset(
            args.data_root, split="train", seq_len=seq_T, crop_hw=(crop, crop), ratios=ratios,
            samples_per_epoch=1, static_prob=args.static_prob,
            zero_mv_overlay_prob=args.zero_mv_overlay_prob,
            hard_overlay_prob=args.hard_overlay_prob, exposure_pop_prob=args.exposure_pop_prob,
            balance_sources=bool(getattr(args, "balance_sources", True)),
            seed=seed,
        )
        for r in sorted(set(ratios)):
            mult = sum(1 for x in ratios if x == r)
            plan.append({
                "source": "primary", "ratio": r, "T": seq_T, "lr_hw": _lr_hw(r), "out_hw": (crop, crop),
                "weight": (1.0 - p_aux) * (1.0 - p_proc) * float(mult) / float(len(ratios)),
            })
        if p_proc > 0.0:
            proc_ds = ProceduralSequenceDataset(
                seq_len=seq_T, crop_hw=(crop, crop), ratio=1.5, length=1,
                zero_mv_overlay_prob=max(args.zero_mv_overlay_prob, 0.35),
                hard_overlay_prob=args.hard_overlay_prob, seed=seed + 777,
            )
            plan.append({
                "source": "proc", "T": seq_T, "lr_hw": _lr_hw(1.5), "out_hw": (crop, crop),
                "weight": (1.0 - p_aux) * p_proc,
            })
    if p_aux > 0.0:
        aux_ds = RenderedClipDataset(
            args.aux_rendered_root, seq_len=aux_T, crop_hw=(crop, crop), samples_per_epoch=1,
            seed=seed + 313, preload=(not args.no_preload), static_prob=args.static_prob,
            balance_sources=bool(getattr(args, "balance_sources", True)),
            exclude_prefixes=tuple(getattr(args, "aux_exclude_prefix", []) or []),
        )
        clip_buckets: dict = {}
        for ci, c in enumerate(aux_ds.clips):
            gt_h, gt_w = c["gt_hw"]
            lr_h, lr_w = c["lr_hw"]
            ch, cw = min(crop, gt_h), min(crop, gt_w)
            lr_ch = max(32, int(round(ch * lr_h / gt_h)))
            lr_cw = max(32, int(round(cw * lr_w / gt_w)))
            clip_buckets.setdefault((lr_ch, lr_cw, ch, cw), []).append(ci)
        total_clips = float(sum(len(v) for v in clip_buckets.values()))
        for (lr_ch, lr_cw, ch, cw), idxs in sorted(clip_buckets.items()):
            plan.append({
                "source": "aux", "clips": idxs, "T": aux_T, "lr_hw": (lr_ch, lr_cw), "out_hw": (ch, cw),
                "weight": p_aux * float(len(idxs)) / total_clips,
            })

    weights = np.array([b["weight"] for b in plan], dtype=np.float64)
    weights = weights / weights.sum()
    raw = weights * float(n_samples)
    counts = np.floor(raw).astype(int)
    rem = n_samples - int(counts.sum())
    order = np.argsort(-(raw - counts))
    for k in range(rem):
        counts[int(order[k % len(order)])] += 1
    for b, c in zip(plan, counts):
        b["n"] = int(c)
    plan = [b for b in plan if b["n"] > 0]

    class _BucketSampler:
        def __init__(self, bucket: dict):
            self.b = bucket

        def __len__(self) -> int:
            return self.b["n"]

        def __getitem__(self, i: int) -> dict:
            src = self.b["source"]
            if src == "primary":
                return primary_ds._sample_one(self.b["ratio"])
            if src == "proc":
                return proc_ds[i]
            clips = self.b["clips"]
            return aux_ds._sample_clip(clips[aux_ds.rng.randrange(len(clips))])

    winit = _make_worker_init(seed, [(aux_ds, seed + 313), (proc_ds, seed + 777)])
    stale = set(cache_dir.glob("b*.bin")) | set(cache_dir.glob("b*.bin.tmp"))
    keep = set()
    print(f"[sample-cache] building {n_samples} samples in {len(plan)} buckets -> {cache_dir} "
          f"(T={seq_T}, crop={crop}, p_aux={p_aux}, p_proc={p_proc})", flush=True)
    for bi, b in enumerate(plan):
        T_b = int(b["T"])
        h_lr, w_lr = b["lr_hw"]
        H, W = b["out_hw"]
        gh, gw = student_steer_grid_hw(cfg, (H, W))
        shapes = {
            "lr_color": ((T_b, 3, h_lr, w_lr), "float32"),
            "lr_depth": ((T_b, 1, h_lr, w_lr), "float32"),
            "lr_mv": ((T_b, 2, h_lr, w_lr), "float32"),
            "jitter": ((T_b, 2), "float32"),
            "exposure": ((T_b,), "float32"),
            "t_mulaw": ((T_b, 3, H, W), "float16"),
        }
        if spec["store_linear"]:
            shapes["t_linear"] = ((T_b, 3, H, W), "float16")
        if spec["store_steer"]:
            shapes["t_steer"] = ((T_b, 4, gh, gw), "float16")
        if spec["store_gt"]:
            shapes["gt_color"] = ((T_b, 3, H, W), "float16")
        fields: dict = {}
        off = 0
        for name in _CACHE_RECORD_ORDER:
            if name in shapes:
                shp, dt = shapes[name]
                fields[name] = [off, [int(x) for x in shp], dt]
                off += int(np.prod(shp)) * np.dtype(dt).itemsize
        b["fields"] = fields
        b["record_bytes"] = off
        bid = f"b{bi}"
        keep.add(f"{bid}.bin")
        tmp_path = cache_dir / f"{bid}.bin.tmp"
        mp = np.memmap(tmp_path, dtype=np.uint8, mode="w+", shape=(b["n"], off))
        sampler = _BucketSampler(b)
        dl = DataLoader(
            sampler, batch_size=None, num_workers=loader_workers, prefetch_factor=2 if loader_workers > 0 else None,
            worker_init_fn=winit,
        )
        tb = time.time()
        done_n = 0
        pending: dict = {False: [], True: []}

        def _flush(flag: bool) -> None:
            nonlocal done_n
            items = pending[flag]
            if not items:
                return
            pending[flag] = []
            bn = len(items)
            lr_c = torch.stack([it["lr_color"] for it in items]).to(device, non_blocking=True)
            lr_d = torch.stack([it["lr_depth"] for it in items]).to(device, non_blocking=True)
            lr_m = torch.stack([it["lr_mv"] for it in items]).to(device, non_blocking=True)
            jit = torch.stack([it["jitter"] for it in items]).to(device, non_blocking=True)
            exp = torch.stack([it["exposure"] for it in items]).to(device, non_blocking=True)
            out_hw_b = (int(items[0]["out_hw"][0]), int(items[0]["out_hw"][1]))
            with torch.inference_mode():
                t_out = teacher.forward_sequence(lr_c, lr_d, lr_m, jit, out_hw_b, exp, exp_check=flag)
            t_mu = t_out["out_mulaw"].to(torch.float16).cpu().numpy()
            t_lin = (
                t_out["out_linear"].to(torch.float16).cpu().numpy()
                if "t_linear" in fields else None
            )
            t_st = None
            if "t_steer" in fields:
                st = t_out["steer"]
                if st.shape[-2:] != (gh, gw):
                    bt, cs = int(st.shape[0] * st.shape[1]), int(st.shape[2])
                    st = torch.nn.functional.adaptive_avg_pool2d(
                        st.reshape(bt, cs, st.shape[3], st.shape[4]), (gh, gw)
                    ).reshape(st.shape[0], st.shape[1], cs, gh, gw)
                t_st = st.to(torch.float16).cpu().numpy()
            for j, it in enumerate(items):
                rec = mp[done_n]

                def _put(name: str, arr: np.ndarray, _rec=rec) -> None:
                    o, shp, dt = fields[name]
                    dst = np.ndarray(shp, dtype=np.dtype(dt), buffer=_rec, offset=int(o))
                    dst[...] = arr

                _put("lr_color", it["lr_color"].numpy())
                _put("lr_depth", it["lr_depth"].numpy())
                _put("lr_mv", it["lr_mv"].numpy())
                _put("jitter", it["jitter"].numpy())
                _put("exposure", it["exposure"].numpy())
                _put("t_mulaw", t_mu[j])
                if t_lin is not None:
                    _put("t_linear", t_lin[j])
                if t_st is not None:
                    _put("t_steer", t_st[j])
                if "gt_color" in fields:
                    _put("gt_color", it["gt_color"].to(torch.float16).numpy())
                done_n += 1
            if done_n // 100 != (done_n - bn) // 100 or done_n == b["n"]:
                el = time.time() - tb
                print(f"[sample-cache] bucket {bi + 1}/{len(plan)} ({b['source']} T={T_b} lr={h_lr}x{w_lr}) "
                      f"{done_n}/{b['n']} {el:.1f}s ({el / done_n * 1e3:.0f} ms/sample)", flush=True)

        for item in dl:
            flag = exposure_changed(item["exposure"].unsqueeze(0))
            pending[flag].append(item)
            if len(pending[flag]) >= 4:
                _flush(flag)
        _flush(False)
        _flush(True)
        mp.flush()
        del mp
        os.replace(tmp_path, cache_dir / f"{bid}.bin")

    manifest = {
        "version": SAMPLE_CACHE_VERSION,
        "config_hash": config_hash,
        "spec": spec,
        "n_samples": n_samples,
        "has_gt": bool(spec["store_gt"]),
        "has_linear": bool(spec["store_linear"]),
        "has_steer": bool(spec["store_steer"]),
        "teacher_dtype": "float16",
        "buckets": [
            {
                "id": f"b{bi}", "source": b["source"], "T": int(b["T"]),
                "lr_hw": [int(x) for x in b["lr_hw"]], "out_hw": [int(x) for x in b["out_hw"]],
                "n": int(b["n"]), "record_bytes": int(b["record_bytes"]), "fields": b["fields"],
            }
            for bi, b in enumerate(plan)
        ],
    }
    man_tmp = cache_dir / "manifest.json.tmp"
    man_tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(man_tmp, cache_dir / "manifest.json")
    for p in stale:
        if p.name not in keep:
            try:
                p.unlink()
            except OSError:
                pass
    total_bytes = sum(b["n"] * b["record_bytes"] for b in plan)
    print(f"[sample-cache] done: {n_samples} samples, {total_bytes / 1e9:.2f} GB "
          f"({total_bytes / max(n_samples, 1) / 1e6:.2f} MB/sample), gen time {time.time() - t_start:.1f}s", flush=True)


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
    ap.add_argument(
        "--gt-alt-strobe-weight", type=float, default=None,
        help="Unscaled GT alt-strobe loss weight added directly to total (works even with --gt-weight 0; default: inside gt_weight)",
    )
    ap.add_argument("--karis-hdr", action="store_true", help="Use target-luminance Karis weighting on log1p HDR loss")
    ap.add_argument("--alias-boost", type=float, default=1.0, help="Aliasing-aware per-pixel weight boost on GT spatial loss (1.0 off)")
    ap.add_argument("--alias-thr", type=float, default=0.08, help="MuLaw LR/GT mismatch threshold for aliasing weight map")
    ap.add_argument(
        "--ratio-mix", choices=tuple(RATIO_MIXES), default="default",
        help="Upscale ratio sampling mix: default (1.5,1.7,2.0,2.5,3.0), perf_heavy (2.0x3), balanced (1.0/1.3/1.5/1.7/2.0 NAA..Perf, drops 3.0x)",
    )
    ap.add_argument("--perf-heavy", action="store_true", help="Alias for --ratio-mix perf_heavy (unless --ratio-mix was set to another mix)")
    ap.add_argument(
        "--balance-sources", action=argparse.BooleanOptionalAction, default=True,
        help="Sample multi-source S2R/aux datasets by source group uniformly instead of by scene/clip count (default on)",
    )
    ap.add_argument(
        "--aux-exclude-prefix", action="append", default=[], metavar="PREFIX",
        help="Exclude auxiliary rendered clips whose dir/source/scene starts with PREFIX (repeatable, e.g. arm_nss)",
    )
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
    ap.add_argument("--prefetch-factor", type=int, default=2, help="DataLoader prefetch_factor (only passed when --num-workers > 0)")
    ap.add_argument("--cuda-graph", action="store_true", help="Capture each optimizer micro-step (student+teacher+criterion+backward) into a cached CUDA graph; falls back to eager for ghost_guard / warmup_no_grad")
    ap.add_argument("--no-preload", action="store_true", help="Stream rendered npz clips from disk instead of RAM cache")
    ap.add_argument("--sample-cache", type=Path, default=None, help="Directory of precomputed samples + frozen-teacher targets (built on first use or with --rebuild-cache)")
    ap.add_argument("--cache-seed", type=int, default=None, help="Seed for precomputed sample cache (defaults to --seed)")
    ap.add_argument("--cache-samples", type=int, default=1000, help="Number of samples to generate when building the sample cache")
    ap.add_argument("--rebuild-cache", action="store_true", help="Regenerate the sample cache even if its manifest hash matches")
    ap.add_argument("--timing", action="store_true", help="Log per-step data-wait vs compute seconds in the train log")
    ap.add_argument("--verify-step0", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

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

    sample_cache_ds: Optional[PrecomputedSampleDataset] = None
    if args.sample_cache is not None:
        if int(args.warmup_no_grad) != 0:
            raise ValueError("--sample-cache requires --warmup-no-grad 0")
        if args.teacher_weight > 0.0 and raw_teacher is None:
            raise ValueError("--teacher-weight > 0 requires --t18-init or --t18-teacher")
        cache_spec = sample_cache_spec(args, cfg, raw_teacher)
        cache_hash = sample_cache_hash(cache_spec)
        cache_dir = Path(args.sample_cache)
        man_path = cache_dir / "manifest.json"
        need_build = bool(args.rebuild_cache) or not man_path.is_file()
        if not need_build:
            try:
                cur_man = json.loads(man_path.read_text(encoding="utf-8"))
                need_build = (
                    cur_man.get("config_hash") != cache_hash
                    or int(cur_man.get("version", -1)) != SAMPLE_CACHE_VERSION
                )
            except (OSError, ValueError):
                need_build = True
        if need_build:
            if raw_teacher is None:
                raise ValueError("building --sample-cache requires --t18-init or --t18-teacher")
            build_sample_cache(cache_dir, cache_spec, cache_hash, args, cfg, raw_teacher, device,
                               loader_workers=max(1, min(2, int(args.num_workers))))
        sample_cache_ds = PrecomputedSampleDataset(
            cache_dir, seed=args.seed + 999, expected_hash=cache_hash,
            need_gt=(args.gt_weight > 0.0), need_linear=(args.hdr_weight > 0.0),
            need_steer=(args.steer_weight > 0.0),
        )
        print(f"Using precomputed sample cache {cache_dir} ({len(sample_cache_ds)} samples, "
              f"{len(sample_cache_ds.buckets)} buckets)", flush=True)

    teacher: Optional[LiteUpscaler] = None
    if args.teacher_weight > 0.0 and sample_cache_ds is None:
        if raw_teacher is None:
            raise ValueError("--teacher-weight > 0 requires --t18-init or --t18-teacher")
        teacher = LiteUpscaler(LiteArchConfig.from_preset("default_1x")).to(device).eval()
        teacher.load_from_t18(raw_teacher)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print("Loaded frozen 1.0x exact teacher")

    total_micro = max(args.steps * args.batch_size * max(args.accum, 1), 1000)
    use_prebatched = False
    ratios = ratios_for_args(args)
    if sample_cache_ds is not None:
        pass
    elif args.dataset == "rendered":
        if not args.data_root:
            raise ValueError("--dataset rendered requires --data-root")
        ds = RenderedClipDataset(
            args.data_root, seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            samples_per_epoch=total_micro, seed=args.seed, preload=(not args.no_preload),
            static_prob=args.static_prob, balance_sources=args.balance_sources,
            exclude_prefixes=tuple(args.aux_exclude_prefix),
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
            balance_sources=args.balance_sources,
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
    if sample_cache_ds is None and args.dataset in ("rendered", "spring", "s2r_hdr") and args.mix_procedural > 0.0:
        proc_ds = ProceduralSequenceDataset(
            seq_len=args.unroll, crop_hw=(args.crop, args.crop),
            ratio=1.5, length=total_micro,
            zero_mv_overlay_prob=max(args.zero_mv_overlay_prob, 0.35),
            hard_overlay_prob=args.hard_overlay_prob, seed=args.seed + 777,
        )

    if sample_cache_ds is not None:
        loader_kw = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                         persistent_workers=(args.num_workers > 0), worker_init_fn=_worker_init_single_thread)
        if args.num_workers > 0:
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(
            PrecomputedBatchDataset(sample_cache_ds, args.batch_size, max(args.steps * max(args.accum, 1), 256)),
            batch_size=None, **loader_kw,
        )
    elif use_prebatched:
        class _BucketBatchDataset(torch.utils.data.Dataset):
            def __init__(self, primary, aux, p_aux, bs, n_batches, seed):
                self.primary, self.aux, self.p_aux = primary, aux, p_aux
                self.bs, self.n_batches = bs, n_batches
                self._base_seed, self._pid = int(seed), 0
                self.rng = np.random.default_rng(seed)
            def __len__(self):
                return self.n_batches
            def __getitem__(self, idx):
                pid = os.getpid()
                if pid != self._pid:
                    self._pid = pid
                    self.rng = np.random.default_rng(self._base_seed ^ (pid * 2654435761))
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
        loader_kw = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                         persistent_workers=(args.num_workers > 0),
                         worker_init_fn=_make_worker_init(args.seed + 999, [(bds, args.seed + 999)]))
        if args.num_workers > 0:
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(bds, batch_size=None, **loader_kw)
    else:
        if proc_ds is not None:
            class _MixedDataset(torch.utils.data.Dataset):
                def __init__(self, primary, aux, p_aux, seed):
                    self.primary, self.aux, self.p_aux = primary, aux, p_aux
                    self._base_seed, self._pid = int(seed), 0
                    self.rng = np.random.default_rng(seed)
                def __len__(self):
                    return len(self.primary)
                def __getitem__(self, idx):
                    pid = os.getpid()
                    if pid != self._pid:
                        self._pid = pid
                        self.rng = np.random.default_rng(self._base_seed ^ (pid * 2654435761))
                    if float(self.rng.random()) < self.p_aux:
                        return self.aux[idx % len(self.aux)]
                    return self.primary[idx]
            ds = _MixedDataset(ds, proc_ds, args.mix_procedural, args.seed + 999)
        loader_kw = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=True,
                         persistent_workers=(args.num_workers > 0), worker_init_fn=_worker_init_single_thread)
        if args.num_workers > 0:
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, **loader_kw)

    aux_iter = None
    if sample_cache_ds is None and args.aux_rendered_root and args.aux_rendered_prob > 0.0:
        aux_ds = RenderedClipDataset(
            args.aux_rendered_root, seq_len=args.aux_rendered_unroll, crop_hw=(args.crop, args.crop),
            samples_per_epoch=total_micro, seed=args.seed + 313, preload=(not args.no_preload),
            static_prob=args.static_prob, balance_sources=args.balance_sources,
            exclude_prefixes=tuple(args.aux_exclude_prefix),
        )
        if args.batch_size > 1:
            class _AuxBatchDS(torch.utils.data.Dataset):
                def __init__(self, inner, bs, n_b):
                    self.inner, self.bs, self.n_b = inner, bs, n_b
                def __len__(self): return self.n_b
                def __getitem__(self, _): return self.inner.sample_batch(self.bs)
            aux_loader_kw = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                                 persistent_workers=(args.num_workers > 0),
                                 worker_init_fn=_make_worker_init(args.seed + 313, [(aux_ds, args.seed + 313)]))
            if args.num_workers > 0:
                aux_loader_kw["prefetch_factor"] = args.prefetch_factor
            aux_loader = DataLoader(_AuxBatchDS(aux_ds, args.batch_size, max(args.steps * max(args.accum, 1), 256)),
                                    batch_size=None, **aux_loader_kw)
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
    anchor_params: list[torch.Tensor] = []
    anchor_p0s: list[torch.Tensor] = []
    if args.anchor_weight > 0.0 and raw_init is not None:
        anchor_ref = []
        for name, p in student.named_parameters():
            p0 = p.detach().clone()
            scale = max(float(p0.abs().mean().item()), 0.1 if name.startswith("pre_stem") else 4.0)
            anchor_ref.append((p, p0, 1.0 / (scale * scale)))
        anchor_params = [p for p, _, _ in anchor_ref]
        anchor_p0s = [p0 for _, p0, _ in anchor_ref]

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
        gt_alt_strobe_weight=args.gt_alt_strobe_weight,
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
    data_wait_total = 0.0
    log_t_prev = 0.0
    log_dw_prev = 0.0

    mix_rng = np.random.default_rng(args.seed + 2026)
    accum = max(1, int(args.accum))
    graph_mgr: Optional[GraphStepManager] = None
    if args.cuda_graph:
        if device.type == "cuda":
            graph_mgr = GraphStepManager(
                student, teacher, criterion, device,
                anchor_weight=args.anchor_weight, anchor_ref=anchor_ref,
            )
            print("[cuda-graph] enabled: capturing per-shape micro-step graphs (eager fallback for ghost_guard / warmup_no_grad)", flush=True)
        else:
            print("[cuda-graph] ignored: CUDA device not available", flush=True)
    while step < args.steps:
        student.train()
        if graph_mgr is None:
            opt.zero_grad(set_to_none=True)
        loss_accum: dict[str, list[torch.Tensor]] = {}
        for micro in range(accum):
            t_d0 = time.perf_counter()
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
            data_wait_total += time.perf_counter() - t_d0

            oh, ow = batch["out_hw"]
            out_hw = (int(oh[0]) if torch.is_tensor(oh) else int(oh),
                      int(ow[0]) if torch.is_tensor(ow) else int(ow))
            use_gg = (args.ghost_guard_prob > 0.0) and (float(mix_rng.random()) < args.ghost_guard_prob)
            fallback = (
                GraphStepManager.fallback_reason(ghost_guard=use_gg, warmup_no_grad=wng)
                if graph_mgr is not None else "disabled"
            )
            if graph_mgr is not None and fallback is None:
                t_len = int(batch["lr_color"].shape[1])
                losses = graph_mgr.step(
                    batch, out_hw, zero_grad=(micro == 0), accum=accum,
                    exp_check=exposure_changed(batch["exposure"]),
                    warmup_skip=min(max(int(args.warmup_skip), wng), t_len - 1),
                    spatial_skip=min(max(int(args.spatial_skip), wng), t_len - 1),
                )
            else:
                if graph_mgr is not None:
                    graph_mgr.note_fallback(fallback)
                    if micro == 0:
                        graph_mgr.zero_grads_inplace()
                lr_c = batch["lr_color"].to(device, non_blocking=True)
                lr_d = batch["lr_depth"].to(device, non_blocking=True)
                lr_m = batch["lr_mv"].to(device, non_blocking=True)
                gt_c = batch["gt_color"].to(device, non_blocking=True) if "gt_color" in batch else None
                jit = batch["jitter"].to(device, non_blocking=True)
                exp = batch["exposure"].to(device, non_blocking=True)
                exp_chk = exposure_changed(batch["exposure"])
                s_out = student.forward_sequence(
                    lr_c, lr_d, lr_m, jit, out_hw, exp,
                    warmup_no_grad=wng, ghost_guard=use_gg, exp_check=exp_chk,
                )
                t_out = None
                if "t_out_mulaw" in batch:
                    def _to_f32(t: torch.Tensor) -> torch.Tensor:
                        return t.to(device=device, dtype=torch.float32, non_blocking=True)

                    t_out = {"out_mulaw": _to_f32(batch["t_out_mulaw"])}
                    if batch.get("t_out_linear") is not None:
                        t_out["out_linear"] = _to_f32(batch["t_out_linear"])
                    if batch.get("t_out_steer") is not None:
                        t_out["steer"] = _to_f32(batch["t_out_steer"])
                elif teacher is not None:
                    with torch.inference_mode():
                        t_out = teacher.forward_sequence(
                            lr_c, lr_d, lr_m, jit, out_hw, exp,
                            warmup_no_grad=wng, exp_check=exp_chk,
                        )
                    # Clone out of inference mode so the criterion can save them for backward.
                    t_out = {k: v.clone() for k, v in t_out.items()}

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
                    diffs = torch._foreach_sub(anchor_params, anchor_p0s)
                    sq = torch._foreach_mul(diffs, diffs)
                    anc = torch.stack([d.mean() * inv_s2 for d, (_, _, inv_s2) in zip(sq, anchor_ref)]).sum() / float(len(anchor_ref))
                    step_loss = step_loss + args.anchor_weight * anc
                    losses["anchor"] = anc.detach()
                    losses["loss"] = step_loss.detach()
                (step_loss / float(accum)).backward()
            for k, v in losses.items():
                loss_accum.setdefault(k, []).append(v.detach())

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
        opt.step()
        # Keep shadow INT8 weights bounded so they don't drift far outside [-128, 127]
        with torch.no_grad():
            if w_params:
                torch._foreach_clamp_min_(w_params, -128.0)
                torch._foreach_clamp_max_(w_params, 127.0)
            student.pre_stem_w[:, :, 7].zero_()
            if ema_state is not None:
                # Warmup effective decay early so EMA tracks quickly then smooths STE oscillations
                eff_d = min(ema_decay, float(step + 1) / float(step + 10))
                ema_fp: list[torch.Tensor] = []
                src_fp: list[torch.Tensor] = []
                for k, v in student.state_dict().items():
                    if v.is_floating_point():
                        ema_fp.append(ema_state[k])
                        src_fp.append(v.detach())
                    else:
                        ema_state[k].copy_(v)
                if ema_fp:
                    torch._foreach_mul_(ema_fp, eff_d)
                    torch._foreach_add_(ema_fp, src_fp, alpha=(1.0 - eff_d))
        sched.step()
        step += 1

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.time() - t_start
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "lr": round(opt.param_groups[1]["lr"], 6),
                **{k: round(sum(float(x.item()) / float(accum) for x in vs), 5) for k, vs in loss_accum.items()},
            }
            if args.timing:
                dt_log = elapsed - log_t_prev
                dw_log = data_wait_total - log_dw_prev
                rec["data_wait_s"] = round(dw_log, 3)
                rec["compute_s"] = round(dt_log - dw_log, 3)
                log_t_prev = elapsed
                log_dw_prev = data_wait_total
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
                    if (args.perf_heavy or args.ratio_mix == "perf_heavy") else None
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
