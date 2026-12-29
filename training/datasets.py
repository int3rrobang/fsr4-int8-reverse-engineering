#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Multi-source sequence datasets for FSR 4.1.2 Lite unrolled BPTT training.

Supported sources (all returning uniform dicts of `(T, C, H, W)` float32 tensors):
  1. `SpringSequenceDataset`:
     Reads the Spring dataset (CVPR 2023, CC-BY 4.0, 1920x1080 Blender Studio
     renders with exact backward optical flow `flow_BW_left/*.flo5` and
     disparity `disp1_left/*.dsp5`). Converts sRGB -> linear with randomized HDR
     highlight lift and samples subpixel-jittered low-res inputs across variable
     upscale ratios (1.5x..3.0x) using a mix of aliased point & sharp resampling.
  2. `OracleClipDataset`:
     Reads `vega_fast_v3_clips` format (`clips.json` + `fNN_{color,depth,mv}.bin`)
     for held-out real-scene validation (and any additional Cycles clips).
  3. `ProceduralSequenceDataset`:
     Zero-download synthetic multi-layer parallax generator (high-frequency thin
     geometry, sharp foreground occluders with fast motion + disocclusion, HDR
     speculars up to 8.0, exact analytic depth & backward MV). Great for instant
     CPU/GPU smoke tests and mixing hard disocclusion/aliasing cases into training.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lite_numpy_ref import halton, unpack_r11g11b10f
import edge_patterns as EP

RATIO_MIXES = {
    "default": (1.5, 1.7, 2.0, 2.5, 3.0),
    "perf_heavy": (1.5, 1.7, 2.0, 2.0, 2.0, 2.5, 3.0),
    # Real NAA/UQ/Q/B/P ladder (drops 3.0x UP which t18_std never executes statically).
    "balanced": (1.0, 1.3, 1.5, 1.5, 1.7, 2.0, 2.0),
}


def ratios_for_args(args) -> Tuple[float, ...]:
    """Resolve the active upscale-ratio mix from CLI args (keeps cache spec & trainer in sync)."""
    mix = getattr(args, "ratio_mix", "default")
    if getattr(args, "perf_heavy", False) and mix == "default":
        mix = "perf_heavy"
    return RATIO_MIXES[mix]


def _lr_hw_for_ratio(ch: int, cw: int, ratio: float) -> Tuple[int, int]:
    """Low-res crop geometry for an upscale ratio (even-aligned; ratio=1.0 gives Native AA ch x cw)."""
    return (
        max(32, int(round(ch / ratio)) // 2 * 2),
        max(32, int(round(cw / ratio)) // 2 * 2),
    )


def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _apply_synthetic_hdr(lin: np.ndarray, boost: float) -> np.ndarray:
    """Smoothly expand top highlights above 1.0 so MuLaw sees true HDR speculars."""
    if boost <= 1.0:
        return lin
    # Keeps midtones untouched, smoothly lifts values > 0.7 toward `boost`
    hi = np.maximum(lin - 0.7, 0.0) / 0.3
    return lin + (hi ** 3) * (boost - 1.0)


def _read_spring_flo5(path: Path) -> np.ndarray:
    """Read Spring `.flo5` HDF5 optical flow file -> (H, W, 2) float32 in 1080p px."""
    import h5py
    with h5py.File(path, "r") as f:
        flow = np.asarray(f["flow"], dtype=np.float32)
    # Spring stores 2x-superresolved flow (2H, 2W, 2); subsample centers to (H, W, 2)
    if flow.ndim == 3 and flow.shape[0] == 2160 and flow.shape[1] == 3840:
        flow = flow[0::2, 0::2, :]
    return flow


def _read_spring_dsp5(path: Path) -> np.ndarray:
    """Read Spring `.dsp5` HDF5 disparity -> (H, W) float32 normalized inverted depth in [0, 1]."""
    import h5py
    with h5py.File(path, "r") as f:
        disp = np.asarray(f["disparity"], dtype=np.float32)
    if disp.ndim == 2 and disp.shape[0] == 2160 and disp.shape[1] == 3840:
        disp = disp[0::2, 0::2]
    disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
    dmax = float(np.percentile(disp, 99.5)) + 1e-6
    return np.clip(disp / dmax, 0.0, 1.0).astype(np.float32)


def _downsample_jittered(
    gt_nchw: torch.Tensor,
    lr_hw: Tuple[int, int],
    jitter_xy: Tuple[float, float],
    aliased: bool = True,
) -> torch.Tensor:
    """Sample high-res `(1, C, H, W)` at exact FSR4 low-res pixel centers with jitter.

    In FSR4 `PRE`/`POST_B`, LR pixel `(ix, iy)` corresponds to output coordinate:
        out_x = (ix - jitter_x + 0.5) * scale_x - 0.5
    Sampling GT at those exact subpixel coordinates matches rasterizer jitter.
    When `aliased=True`, uses nearest/narrow-filter sampling to preserve real
    1-spp rasterizer aliasing rather than pre-blurred video downscales.
    """
    _, _, h_out, w_out = gt_nchw.shape
    h_lr, w_lr = lr_hw
    scale_x = float(w_out) / float(w_lr)
    scale_y = float(h_out) / float(h_lr)

    yy, xx = torch.meshgrid(
        torch.arange(h_lr, dtype=torch.float32),
        torch.arange(w_lr, dtype=torch.float32),
        indexing="ij",
    )
    ox = (xx - jitter_xy[0] + 0.5) * scale_x - 0.5
    oy = (yy - jitter_xy[1] + 0.5) * scale_y - 0.5
    u = ((ox + 0.5) / float(w_out)) * 2.0 - 1.0
    v = ((oy + 0.5) / float(h_out)) * 2.0 - 1.0
    grid = torch.stack([u, v], dim=-1).unsqueeze(0)
    mode = "nearest" if aliased else "bilinear"
    return F.grid_sample(gt_nchw, grid, mode=mode, padding_mode="border", align_corners=False)


def _downsample_jittered_seq(
    gt_ncthw: torch.Tensor,
    lr_hw: Tuple[int, int],
    jitters: torch.Tensor,
    aliased: bool = True,
) -> torch.Tensor:
    """Batched `_downsample_jittered` over a `(T, C, H, W)` stack with per-frame `(T, 2)` jitters.

    Same per-frame arithmetic as `_downsample_jittered`, fused into one `grid_sample`.
    """
    t_len, _, h_out, w_out = gt_ncthw.shape
    h_lr, w_lr = lr_hw
    scale_x = float(w_out) / float(w_lr)
    scale_y = float(h_out) / float(h_lr)
    yy, xx = torch.meshgrid(
        torch.arange(h_lr, dtype=torch.float32),
        torch.arange(w_lr, dtype=torch.float32),
        indexing="ij",
    )
    ox = (xx.unsqueeze(0) - jitters[:, 0].view(t_len, 1, 1) + 0.5) * scale_x - 0.5
    oy = (yy.unsqueeze(0) - jitters[:, 1].view(t_len, 1, 1) + 0.5) * scale_y - 0.5
    u = ((ox + 0.5) / float(w_out)) * 2.0 - 1.0
    v = ((oy + 0.5) / float(h_out)) * 2.0 - 1.0
    grid = torch.stack([u, v], dim=-1)
    mode = "nearest" if aliased else "bilinear"
    return F.grid_sample(gt_ncthw, grid, mode=mode, padding_mode="border", align_corners=False)


class SpringSequenceDataset(Dataset):
    """CC-BY-4.0 Spring dataset sequence sampler for unrolled BPTT training.

    Expects directory layout from `prepare_spring.py`:
      `<root>/train/<seq_id>/frame_left/frame_left_0001.png`
      `<root>/train/<seq_id>/flow_BW_left/flow_BW_left_0002.flo5`
      `<root>/train/<seq_id>/disp1_left/disp1_left_0001.dsp5`
    """

    def __init__(
        self,
        root: Path,
        seq_len: int = 6,
        crop_hw: Tuple[int, int] = (256, 256),
        ratios: Sequence[float] = (1.5, 1.7, 2.0, 2.5, 3.0),
        samples_per_epoch: int = 2000,
        hdr_max_boost: float = 4.0,
        aliased_prob: float = 0.65,
        static_prob: float = 0.10,
        hard_overlay_prob: float = 0.0,
        seed: int = 42,
    ):
        self.root = Path(root)
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.ratios = tuple(ratios)
        self.samples_per_epoch = samples_per_epoch
        self.hdr_max_boost = hdr_max_boost
        self.aliased_prob = aliased_prob
        self.static_prob = float(static_prob)
        self.hard_overlay_prob = float(hard_overlay_prob)
        self._base_seed = int(seed)
        self._pid = 0
        self.rng = random.Random(seed)

        self.sequences: List[dict] = []
        base = self.root / "train" if (self.root / "train").is_dir() else self.root
        for seq_dir in sorted(base.iterdir()):
            fdir = seq_dir / "frame_left"
            if not fdir.is_dir():
                continue
            frames = sorted(fdir.glob("*.png"))
            if len(frames) < seq_len + 1:
                continue
            self.sequences.append({
                "dir": seq_dir,
                "frames": frames,
                "flow_dir": seq_dir / "flow_BW_left",
                "disp_dir": seq_dir / "disp1_left",
            })
        if not self.sequences:
            raise FileNotFoundError(f"No Spring sequences found under {self.root}")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _ensure_worker_rng(self) -> None:
        """Reseed per worker PID so `num_workers > 0` never duplicates batches."""
        import os
        pid = os.getpid()
        if pid != self._pid:
            self._pid = pid
            self.rng = random.Random(self._base_seed ^ (pid * 2654435761))

    def __getitem__(self, idx: int) -> dict:
        self._ensure_worker_rng()
        return self._sample_one(self.rng.choice(self.ratios))

    def sample_batch(self, batch_size: int) -> dict:
        self._ensure_worker_rng()
        ratio = self.rng.choice(self.ratios)
        items = [self._sample_one(ratio) for _ in range(batch_size)]
        return {
            "lr_color": torch.stack([it["lr_color"] for it in items], dim=0),
            "lr_depth": torch.stack([it["lr_depth"] for it in items], dim=0),
            "lr_mv": torch.stack([it["lr_mv"] for it in items], dim=0),
            "gt_color": torch.stack([it["gt_color"] for it in items], dim=0),
            "jitter": torch.stack([it["jitter"] for it in items], dim=0),
            "exposure": torch.stack([it["exposure"] for it in items], dim=0),
            "out_hw": items[0]["out_hw"],
        }

    def _sample_one(self, ratio: float) -> dict:
        from PIL import Image
        self._ensure_worker_rng()
        seq = self.sequences[self.rng.randrange(len(self.sequences))]
        # Start at >=1 so frame 0..T-1 all have valid backward flow to t-1 if needed
        max_start = len(seq["frames"]) - self.seq_len
        start = self.rng.randint(0, max_start)
        ch, cw = self.crop_hw
        lr_h, lr_w = _lr_hw_for_ratio(ch, cw, ratio)

        # Pick consistent even-aligned random crop box across all T frames
        first = np.asarray(Image.open(seq["frames"][start]).convert("RGB"), dtype=np.float32) / 255.0
        fh, fw = first.shape[:2]
        max_y = max(0, fh - ch)
        max_x = max(0, fw - cw)
        y0 = self.rng.randrange(0, max_y + 1, 2) if max_y >= 2 else 0
        x0 = self.rng.randrange(0, max_x + 1, 2) if max_x >= 2 else 0
        hdr_boost = 1.0 if self.rng.random() < 0.3 else self.rng.uniform(1.5, self.hdr_max_boost)
        exposure = self.rng.uniform(0.6, 1.8)
        aliased = self.rng.random() < self.aliased_prob
        j_phase = self.rng.randint(0, 15)
        is_static = self.static_prob > 0.0 and self.rng.random() < self.static_prob
        use_hard = self.hard_overlay_prob > 0.0 and self.rng.random() < self.hard_overlay_prob

        gt_list, lr_c_list, lr_d_list, lr_mv_list, jit_list = [], [], [], [], []
        if is_static:
            crop_rgb = _apply_synthetic_hdr(_srgb_to_linear(first[y0:y0 + ch, x0:x0 + cw]), hdr_boost)
            gt_seq_static = None
            plate_meta = None
            if use_hard:
                kind = _choose_hard_overlay_kind(self.rng)
                seq0 = np.repeat(crop_rgb[None], self.seq_len, axis=0)
                if kind in PLATE_OVERLAY_KINDS:
                    gt_seq_static, plate_meta = _apply_plate_overlay_seq(seq0, self.rng, kind=kind)
                else:
                    gt_seq_static = _apply_hard_overlay_seq(seq0, self.rng, kind=kind)
            gt_t = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0)
            stem_idx = seq["frames"][start].stem.split("_")[-1]
            dpath = seq["disp_dir"] / f"disp1_left_{stem_idx}.dsp5"
            disp = _read_spring_dsp5(dpath)[y0:y0 + ch, x0:x0 + cw] if dpath.is_file() else np.full((ch, cw), 0.5, dtype=np.float32)
            if plate_meta is not None:
                disp = disp.copy()
                y0p, x0p, hp, wp = plate_meta["y0"], plate_meta["x0"], plate_meta["h"], plate_meta["w"]
                disp[y0p:y0p + hp, x0p:x0p + wp] = 0.5
            depth_t = torch.from_numpy(disp).unsqueeze(0).unsqueeze(0)
            zero_mv = torch.zeros((2, lr_h, lr_w), dtype=torch.float32)
            for t in range(self.seq_len):
                jidx = ((j_phase + t) % 16) + 1
                jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
                if gt_seq_static is not None:
                    gt_t = torch.from_numpy(gt_seq_static[t]).permute(2, 0, 1).unsqueeze(0)
                lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=aliased)[0]
                if plate_meta is not None:
                    lr_c = torch.from_numpy(_plate_lr_frame(lr_c.numpy(), plate_meta, jit, ch, cw))
                lr_d = _downsample_jittered(depth_t, (lr_h, lr_w), jit, aliased=True)[0]
                gt_list.append(gt_t[0])
                lr_c_list.append(lr_c)
                lr_d_list.append(lr_d)
                lr_mv_list.append(zero_mv)
                jit_list.append(torch.tensor(jit, dtype=torch.float32))
            return {
                "lr_color": torch.stack(lr_c_list, dim=0),
                "lr_depth": torch.stack(lr_d_list, dim=0),
                "lr_mv": torch.stack(lr_mv_list, dim=0),
                "gt_color": torch.stack(gt_list, dim=0),
                "jitter": torch.stack(jit_list, dim=0),
                "exposure": torch.full((self.seq_len,), exposure, dtype=torch.float32),
                "out_hw": (ch, cw),
            }

        raw_gt, raw_depth, raw_mv, raw_jit = [], [], [], []
        for t in range(self.seq_len):
            fpath = seq["frames"][start + t]
            stem_idx = fpath.stem.split("_")[-1]
            rgb = first if t == 0 else np.asarray(Image.open(fpath).convert("RGB"), dtype=np.float32) / 255.0
            crop_rgb = _apply_synthetic_hdr(_srgb_to_linear(rgb[y0:y0 + ch, x0:x0 + cw]), hdr_boost)

            # Disparity -> inverted depth in [0, 1]
            dpath = seq["disp_dir"] / f"disp1_left_{stem_idx}.dsp5"
            if dpath.is_file():
                disp = _read_spring_dsp5(dpath)[y0:y0 + ch, x0:x0 + cw]
            else:
                disp = np.full((ch, cw), 0.5, dtype=np.float32)
            depth_t = torch.from_numpy(disp).unsqueeze(0).unsqueeze(0)

            # Backward flow (curr -> prev) in crop UV units
            mvpath = seq["flow_dir"] / f"flow_BW_left_{stem_idx}.flo5"
            if t > 0 and mvpath.is_file():
                flow = _read_spring_flo5(mvpath)[y0:y0 + ch, x0:x0 + cw]
                mv_uv = np.stack([flow[..., 0] / float(cw), flow[..., 1] / float(ch)], axis=0)
            else:
                mv_uv = np.zeros((2, ch, cw), dtype=np.float32)
            mv_t = torch.from_numpy(mv_uv).unsqueeze(0)

            jidx = ((j_phase + t) % 16) + 1
            jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))

            raw_gt.append(crop_rgb)
            raw_depth.append(depth_t)
            raw_mv.append(mv_t)
            raw_jit.append(jit)

        plate_meta = None
        if use_hard:
            kind = _choose_hard_overlay_kind(self.rng)
            if kind in PLATE_OVERLAY_KINDS:
                gt_overlaid, plate_meta = _apply_plate_overlay_seq(np.stack(raw_gt, axis=0), self.rng, kind=kind)
                raw_gt = [gt_overlaid[t] for t in range(self.seq_len)]
                y0p, x0p, hp, wp = plate_meta["y0"], plate_meta["x0"], plate_meta["h"], plate_meta["w"]
                for t in range(self.seq_len):
                    raw_depth[t][0, 0, y0p:y0p + hp, x0p:x0p + wp] = 0.5
                    raw_mv[t][0, :, y0p:y0p + hp, x0p:x0p + wp] = 0.0
            else:
                gt_overlaid = _apply_hard_overlay_seq(np.stack(raw_gt, axis=0), self.rng, kind=kind)
                raw_gt = [gt_overlaid[t] for t in range(self.seq_len)]

        for t in range(self.seq_len):
            gt_t = torch.from_numpy(raw_gt[t]).permute(2, 0, 1).unsqueeze(0)
            depth_t = raw_depth[t]
            mv_t = raw_mv[t]
            jit = raw_jit[t]
            lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=aliased)[0]
            if plate_meta is not None:
                lr_c = torch.from_numpy(_plate_lr_frame(lr_c.numpy(), plate_meta, jit, ch, cw))
            lr_d = _downsample_jittered(depth_t, (lr_h, lr_w), jit, aliased=True)[0]
            lr_m = _downsample_jittered(mv_t, (lr_h, lr_w), (0.0, 0.0), aliased=True)[0]

            gt_list.append(gt_t[0])
            lr_c_list.append(lr_c)
            lr_d_list.append(lr_d)
            lr_mv_list.append(lr_m)
            jit_list.append(torch.tensor(jit, dtype=torch.float32))

        return {
            "lr_color": torch.stack(lr_c_list, dim=0),
            "lr_depth": torch.stack(lr_d_list, dim=0),
            "lr_mv": torch.stack(lr_mv_list, dim=0),
            "gt_color": torch.stack(gt_list, dim=0),
            "jitter": torch.stack(jit_list, dim=0),
            "exposure": torch.full((self.seq_len,), exposure, dtype=torch.float32),
            "out_hw": (ch, cw),
        }


HARD_OVERLAY_KINDS = (
    "additive_beam_flare",
    "sparks_muzzle",
    "thin_wires_text",
    "firefly_glints",
    "thin_stripes",
    "led_dot_matrix",
    "floor_grate",
    "angled_louvers",
)
# Probe-mirror plate kinds: analytic patterns shared with subpixel_strobe_probe.py
# (`edge_patterns`). Static screen-space plates: MV=0 and depth=0.5 inside the box,
# GT band-limited (4x4 supersampled), LR composited analytically at the jittered
# render coordinates -> matches the probe's static mode.
PLATE_OVERLAY_KINDS = ("thin_stripes", "led_dot_matrix", "floor_grate", "angled_louvers")
# Weighted budget: probe-mirror kinds 2x, additive effect kinds 1x.
HARD_OVERLAY_WEIGHTS = {
    "thin_stripes": 2.0, "led_dot_matrix": 2.0, "floor_grate": 2.0, "angled_louvers": 2.0,
    "additive_beam_flare": 1.0, "sparks_muzzle": 1.0, "thin_wires_text": 1.0, "firefly_glints": 1.0,
}
ADDITIVE_OVERLAY_KINDS = ("additive_beam_flare", "sparks_muzzle", "thin_wires_text", "firefly_glints")


def _choose_hard_overlay_kind(rng: random.Random) -> str:
    kinds = list(HARD_OVERLAY_WEIGHTS)
    return rng.choices(kinds, weights=[HARD_OVERLAY_WEIGHTS[k] for k in kinds], k=1)[0]


def _apply_plate_overlay_seq(
    gt_seq: np.ndarray,
    rng: random.Random,
    kind: Optional[str] = None,
) -> Tuple[np.ndarray, dict]:
    """Composite a probe-mirror plate pattern onto `(T, H, W, 3)` GT (band-limited, 4x4 supersampled).

    Returns `(gt_out, meta)` with `meta = {kind, x0, y0, w, h}`; the caller zeroes MV / sets
    depth 0.5 inside the box and composites the analytic LR via `_plate_lr_frame`.
    """
    if kind is None:
        kind = rng.choice(PLATE_OVERLAY_KINDS)
    out = np.array(gt_seq, dtype=np.float32, copy=True)
    _, ch, cw, _ = out.shape
    ph = max(16, int(round(ch * rng.uniform(0.30, 0.55))))
    pw = max(16, int(round(cw * rng.uniform(0.30, 0.55))))
    y0 = rng.randint(0, max(0, ch - ph))
    x0 = rng.randint(0, max(0, cw - pw))
    X = np.arange(cw, dtype=np.float32) + 0.5
    Y = np.arange(ch, dtype=np.float32) + 0.5
    pat, _ = EP.overlay_box_pattern(kind, X, Y, float(x0), float(y0), float(pw), float(ph), ss=4)
    cols = np.where((X >= x0) & (X < x0 + pw))[0]
    rows = np.where((Y >= y0) & (Y < y0 + ph))[0]
    if rows.size and cols.size:
        out[:, rows[:, None], cols[None, :], :] = pat[None]
    return out, {"kind": kind, "x0": int(x0), "y0": int(y0), "w": int(pw), "h": int(ph)}


def _plate_lr_frame(lr_np: np.ndarray, meta: dict, jit: Tuple[float, float], ch: int, cw: int) -> np.ndarray:
    """Composite the analytic plate onto one LR frame `(3, lr_h, lr_w)` at the jittered sample coords."""
    _, lr_h, lr_w = lr_np.shape
    sx = float(cw) / float(lr_w)
    sy = float(ch) / float(lr_h)
    X = (np.arange(lr_w, dtype=np.float32) + 0.5 - float(jit[0])) * sx
    Y = (np.arange(lr_h, dtype=np.float32) + 0.5 - float(jit[1])) * sy
    x0, y0, w, h = float(meta["x0"]), float(meta["y0"]), float(meta["w"]), float(meta["h"])
    cols = np.where((X >= x0) & (X < x0 + w))[0]
    rows = np.where((Y >= y0) & (Y < y0 + h))[0]
    if not (rows.size and cols.size):
        return lr_np
    pat, _ = EP.overlay_box_pattern(meta["kind"], X, Y, x0, y0, w, h, ss=1)
    out = lr_np.copy()
    out[:, rows[:, None], cols[None, :]] = pat.transpose(2, 0, 1)
    return out


def _apply_hard_overlay_seq(
    gt_seq: np.ndarray,
    rng: random.Random,
    kind: Optional[str] = None,
) -> np.ndarray:
    """Composite a non-geometric HDR additive overlay onto `(T, H, W, 3)` linear GT.

    Additive effect kinds only (beam/flare, sparks/muzzle, thin wires, glints); the
    probe-mirror plate kinds go through `_apply_plate_overlay_seq`. Amplitudes and
    feature sizes are clamped (sigma >= 1 GT px, peak <= ~16 linear) so the transient
    energy stays observable in the LR input.
    """
    if kind is None:
        kind = rng.choice(ADDITIVE_OVERLAY_KINDS)
    if kind not in ADDITIVE_OVERLAY_KINDS:
        raise ValueError(f"Unknown additive hard overlay kind: {kind!r}")
    out = np.array(gt_seq, dtype=np.float32, copy=True)
    t_len, ch, cw, _ = out.shape
    yy, xx = np.meshgrid(np.arange(ch, dtype=np.float32), np.arange(cw, dtype=np.float32), indexing="ij")

    if kind == "additive_beam_flare":
        amp = rng.uniform(2.0, 6.0)
        sigma = rng.uniform(1.5, 3.5)
        x0 = rng.uniform(0.15 * cw, 0.85 * cw)
        vx = rng.uniform(-5.0, 5.0)
        y_apex = rng.uniform(-0.1 * ch, 0.2 * ch)
        spread = rng.uniform(2.0, 6.0)
        amp_f = rng.uniform(2.0, 8.0)
        fx = rng.uniform(0.1 * cw, 0.9 * cw)
        fy = rng.uniform(0.1 * ch, 0.9 * ch)
        rho = rng.uniform(8.0, 28.0)
        beam_col = np.array([rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0), rng.uniform(0.8, 1.0)], dtype=np.float32)
        flare_col = np.array([rng.uniform(0.7, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.3, 1.0)], dtype=np.float32)
        for t in range(t_len):
            xc = x0 + vx * t
            y_norm = np.clip((yy - y_apex) / max(ch * 0.75, 1.0), 0.0, 1.0)
            ss = y_norm * y_norm * (3.0 - 2.0 * y_norm)
            sig_t = sigma * (0.6 + spread * ss)
            dx = xx - xc
            beam = amp * np.exp(-(dx * dx) / (2.0 * sig_t * sig_t)) * ss
            r = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2)
            flare = amp_f * np.exp(-r / max(rho, 1e-3))
            out[t] += beam[..., None] * beam_col[None, None, :] + flare[..., None] * flare_col[None, None, :]
    elif kind == "sparks_muzzle":
        n_sparks = rng.randint(8, 16)
        for _ in range(n_sparks):
            p0x = rng.uniform(0.1 * cw, 0.9 * cw)
            p0y = rng.uniform(0.1 * ch, 0.9 * ch)
            vx = rng.uniform(-14.0, 14.0)
            vy = rng.uniform(-16.0, 4.0)
            g = rng.uniform(0.4, 1.2)
            sigma = rng.uniform(1.0, 2.0)
            amp = rng.uniform(4.0, 16.0)
            life = rng.randint(4, 10)
            birth = rng.randint(0, max(0, t_len - 1))
            col = np.array([rng.uniform(0.8, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.2, 0.9)], dtype=np.float32)
            for age in range(life):
                t = birth + age
                if t >= t_len:
                    break
                px = p0x + vx * age
                py = p0y + vy * age + 0.5 * g * age * age
                dx = xx - px
                dy = yy - py
                gauss = amp * np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
                out[t] += gauss[..., None] * col[None, None, :]
        t0 = rng.randint(0, max(0, t_len - 2))
        mx = rng.uniform(0.15 * cw, 0.85 * cw)
        my = rng.uniform(0.15 * ch, 0.85 * ch)
        rad = rng.uniform(18.0, 36.0)
        amp_m = rng.uniform(4.0, 12.0)
        col_m = np.array([rng.uniform(0.9, 1.0), rng.uniform(0.6, 0.95), rng.uniform(0.2, 0.6)], dtype=np.float32)
        r2 = ((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * (0.45 * rad) ** 2)
        flash = amp_m * np.exp(-r2)
        for t in (t0, min(t0 + 1, t_len - 1)):
            out[t] += flash[..., None] * col_m[None, None, :]
    elif kind == "thin_wires_text":
        n_wires = rng.randint(2, 4)
        for _ in range(n_wires):
            x0w = float(rng.randint(0, max(0, cw - 1)))
            y0w = float(rng.randint(0, max(0, ch - 1)))
            ang = rng.uniform(0.0, math.pi)
            length = rng.uniform(0.5 * min(ch, cw), 1.4 * max(ch, cw))
            x1w = x0w + length * math.cos(ang)
            y1w = y0w + length * math.sin(ang)
            w_px = rng.uniform(0.6, 1.2)
            amp = rng.uniform(2.0, 8.0)
            sag = rng.uniform(-4.0, 4.0)
            vx = rng.uniform(-0.6, 0.6)
            vy = rng.uniform(-0.4, 0.4)
            col = np.array([rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)], dtype=np.float32)
            seg = max(math.hypot(x1w - x0w, y1w - y0w), 1e-6)
            for t in range(t_len):
                ox0 = x0w + vx * t
                oy0 = y0w + vy * t
                ox1 = x1w + vx * t
                oy1 = y1w + vy * t
                seg_t = max(math.hypot(ox1 - ox0, oy1 - oy0), 1e-6)
                ux_t = (ox1 - ox0) / seg_t
                uy_t = (oy1 - oy0) / seg_t
                u = ((xx - ox0) * ux_t + (yy - oy0) * uy_t) / seg_t
                perp = (xx - ox0) * (-uy_t) + (yy - oy0) * ux_t
                sag_off = sag * np.sin(math.pi * np.clip(u, 0.0, 1.0))
                d = np.abs(perp - sag_off)
                alpha = np.clip(1.0 - d / max(w_px, 1e-3), 0.0, 1.0)
                alpha = np.where((u >= 0.0) & (u <= 1.0), alpha, 0.0)
                out[t] += (amp * alpha)[..., None] * col[None, None, :]
    else:  # firefly_glints
        n_glints = rng.randint(2, 5)
        for _ in range(n_glints):
            cx = float(rng.randint(0, max(0, cw - 1)))
            cy = float(rng.randint(0, max(0, ch - 1)))
            sigma = rng.uniform(1.0, 2.0)
            amp = rng.uniform(4.0, 12.0)
            freq = rng.uniform(0.1, 0.5)
            t_peak = rng.randint(0, max(0, t_len - 1))
            phi = 0.5 * math.pi - 2.0 * math.pi * freq * t_peak
            col = np.array([rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0)], dtype=np.float32)
            dx = xx - cx
            dy = yy - cy
            gauss = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            for t in range(t_len):
                mod = 0.5 + 0.5 * math.sin(2.0 * math.pi * freq * t + phi)
                out[t] += (amp * mod * gauss)[..., None] * col[None, None, :]

    return np.maximum(out, 0.0).astype(np.float32)


def _apply_zero_mv_overlay_seq(gt_seq: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Composite a zero-MV moving element (scrolling high-contrast bars or translucent HDR smoke)
    onto `(T, H, W, 3)` linear HDR GT; returns `(out, mask_seq)` where `mask_seq` is the
    `(T, H, W)` footprint whose MV the caller must zero (true zero-MV motion).

    Directly supervises MV-less motion rejection (`text_ghost` and `smoke_sparks`).
    """
    t_len, ch, cw, _ = gt_seq.shape
    out = gt_seq.copy()
    yy, xx = np.meshgrid(np.arange(ch, dtype=np.float32), np.arange(cw, dtype=np.float32), indexing="ij")
    mask_seq = np.zeros((t_len, ch, cw), dtype=bool)
    if rng.random() < 0.6:
        # Crisp scrolling UI/sign strip with thin high-contrast vertical bars (like scrolling text)
        bh = rng.randint(max(16, ch // 10), max(24, ch // 4))
        by0 = rng.randint(0, max(0, ch - bh))
        vx = rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 7.5)
        period = rng.uniform(5.0, 11.0)
        bg_col = np.array([rng.uniform(0.01, 0.06)] * 3, dtype=np.float32)
        fg_col = np.array([rng.uniform(0.8, 3.0), rng.uniform(0.7, 2.8), rng.uniform(0.4, 2.5)], dtype=np.float32)
        in_band = (yy >= by0) & (yy < by0 + bh)
        in_inner = (yy >= by0 + 3) & (yy < by0 + bh - 3)
        for t in range(t_len):
            phase = (xx - vx * t) % period
            glyph = in_inner & (phase < period * 0.42) & (((yy - by0 + np.floor((xx - vx * t) / period) * 3.0) % 7.0) < 5.0)
            frame = out[t]
            frame = np.where(in_band[..., None], frame * 0.15 + bg_col[None, None, :], frame)
            frame = np.where(glyph[..., None], fg_col[None, None, :], frame)
            out[t] = frame
            mask_seq[t] = in_band
    else:
        # Translucent HDR smoke / bright sparks drifting with zero MV
        cx0 = rng.uniform(0.2 * cw, 0.8 * cw)
        cy0 = rng.uniform(0.2 * ch, 0.8 * ch)
        vx = rng.uniform(-6.0, 6.0)
        vy = rng.uniform(-6.0, 6.0)
        rad = rng.uniform(18.0, 48.0)
        alpha_max = rng.uniform(0.35, 0.72)
        smoke_col = np.array([rng.uniform(0.4, 2.5), rng.uniform(0.3, 2.0), rng.uniform(0.2, 1.8)], dtype=np.float32)
        for t in range(t_len):
            dx = xx - (cx0 + vx * t)
            dy = yy - (cy0 + vy * t)
            r2 = (dx * dx + dy * dy) / (rad * rad)
            puff = np.exp(-1.5 * r2) * (0.65 + 0.35 * np.sin(dx * 0.25) * np.cos(dy * 0.25))
            a = np.clip(puff * alpha_max, 0.0, 0.85)[..., None]
            out[t] = out[t] * (1.0 - a) + smoke_col[None, None, :] * a
            mask_seq[t] = puff > 0.05
    return out, mask_seq


_S2R_TILE = 64


def _s2r_source_group(sdir: Path) -> str:
    """Group key for an S2R-HDR scene: meta.json repo, else scene_<N> repo split, else name prefix."""
    meta_p = sdir / "meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            for key in ("repo", "source", "group"):
                if meta.get(key):
                    return str(meta[key])
        except (OSError, ValueError):
            pass
    import re
    m = re.match(r"scene_(\d+)", sdir.name)
    if m:
        return "s2r_hdr1" if int(m.group(1)) < 500 else "s2r_hdr2"
    return sdir.name.split("_", 1)[0]


def _read_s2r_crop(sc: dict, key: str, start: int, y0: int, x0: int, seq_len: int, ch: int, cw: int) -> np.ndarray:
    """Read a `(seq_len, ch, cw, C)` float32 crop from a scene's raw or tiled sidecar arrays.

    Raw layout `(N, H, W, C)` faults whole W-px rows of each frame; the optional
    `tile64/` sidecar (`(N, nty, ntx, 64, 64, C)`, written by `tile_s2r_hdr.py`)
    only touches the intersecting tiles (~5x less disk traffic for a 256x256 crop).
    """
    tiles = sc.get("tiles")
    if tiles is None:
        out = np.array(sc[key][start:start + seq_len, y0:y0 + ch, x0:x0 + cw], dtype=np.float32)
        return out
    arr = tiles[key]
    tile = tiles["tile"]
    ty0, ty1 = y0 // tile, (y0 + ch + tile - 1) // tile
    tx0, tx1 = x0 // tile, (x0 + cw + tile - 1) // tile
    y_parts = []
    for ty in range(ty0, ty1):
        gy = ty * tile
        a, b = max(y0, gy), min(y0 + ch, gy + tile)
        y_parts.append((ty, a - y0, a - gy, b - a))
    x_parts = []
    for tx in range(tx0, tx1):
        gx = tx * tile
        a, b = max(x0, gx), min(x0 + cw, gx + tile)
        x_parts.append((tx, a - x0, a - gx, b - a))
    out = np.empty((seq_len, ch, cw, arr.shape[-1]), dtype=arr.dtype)
    sl = arr[start:start + seq_len]
    for ty, dy, sy, ly in y_parts:
        for tx, dx, sx, lx in x_parts:
            out[:, dy:dy + ly, dx:dx + lx] = sl[:, ty, tx, sy:sy + ly, sx:sx + lx]
    out = out.astype(np.float32)
    return out[..., 0] if sc[key].ndim == 3 else out


class S2RHDRSequenceDataset(Dataset):
    """Multi-scene Unreal Engine 5 Linear HDR sequence dataset from `prepare_s2r_hdr.py`.

    Expects packed fp16 memory-mapped scenes under `<root>/<split>/<scene>/`:
      `rgb.npy`       (N, H, W, 3) float16 linear HDR RGB (>=0)
      `mv_px.npy`     (N, H, W, 2) float16 backward displacement `(dx, dy)` in full-res pixels
      `inv_depth.npy` (N, H, W)    float16 inverted depth in [0, 1] (larger = closer)

    Samples random even-aligned crops across variable upscale ratios (`1.5x..3.0x`),
    with random horizontal flip, static-camera Halton-jitter sequences, smooth
    per-frame exposure variation, and optional zero-MV moving overlays.
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        seq_len: int = 16,
        crop_hw: Tuple[int, int] = (256, 256),
        ratios: Sequence[float] = (1.5, 1.7, 2.0, 2.5, 3.0),
        samples_per_epoch: int = 2000,
        aliased_prob: float = 0.65,
        static_prob: float = 0.12,
        zero_mv_overlay_prob: float = 0.12,
        hard_overlay_prob: float = 0.0,
        exposure_pop_prob: float = 0.0,
        balance_sources: bool = True,
        seed: int = 42,
    ):
        self.root = Path(root)
        self.split = split
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.ratios = tuple(ratios)
        self.samples_per_epoch = samples_per_epoch
        self.aliased_prob = float(aliased_prob)
        self.static_prob = float(static_prob)
        self.zero_mv_overlay_prob = float(zero_mv_overlay_prob)
        self.hard_overlay_prob = float(hard_overlay_prob)
        self.exposure_pop_prob = float(exposure_pop_prob)
        self.balance_sources = bool(balance_sources)
        self._base_seed = int(seed)
        self._pid = 0
        self.rng = random.Random(seed)

        base = self.root / split if (self.root / split).is_dir() else self.root
        self.scenes: List[dict] = []
        for sdir in sorted(base.iterdir()):
            if not sdir.is_dir():
                continue
            rp, mp, dp = sdir / "rgb.npy", sdir / "mv_px.npy", sdir / "inv_depth.npy"
            if not (rp.is_file() and mp.is_file() and dp.is_file()):
                continue
            rgb_mm = np.load(rp, mmap_mode="r")
            if rgb_mm.shape[0] < seq_len:
                continue
            scene = {
                "name": sdir.name,
                "group": _s2r_source_group(sdir),
                "dir": sdir,
                "rgb": rgb_mm,
                "mv_px": np.load(mp, mmap_mode="r"),
                "inv_depth": np.load(dp, mmap_mode="r"),
                "frames": int(rgb_mm.shape[0]),
                "hw": (int(rgb_mm.shape[1]), int(rgb_mm.shape[2])),
            }
            tile_dir = sdir / f"tile{_S2R_TILE}"
            t_paths = {k: tile_dir / f"{k}.npy" for k in ("rgb", "inv_depth", "mv_px")}
            if all(p.is_file() for p in t_paths.values()):
                t_mm = {k: np.load(p, mmap_mode="r") for k, p in t_paths.items()}
                h, w = scene["hw"]
                nt = _S2R_TILE
                ok = all(
                    a.shape[0] == scene["frames"] and a.shape[3] == nt and a.shape[4] == nt
                    and a.shape[1] * nt >= h and a.shape[2] * nt >= w
                    for a in t_mm.values()
                )
                if ok:
                    try:
                        import mmap as _mmap
                        # Random tile access: disable readahead so each crop reads only the
                        # ~10 MB of intersecting tiles instead of ~55 MB of readahead windows.
                        for a in t_mm.values():
                            a._mmap.madvise(_mmap.MADV_RANDOM)
                    except (AttributeError, OSError):
                        pass
                    scene["tiles"] = {"tile": nt, **t_mm}
            self.scenes.append(scene)
        if not self.scenes:
            raise FileNotFoundError(f"No packed S2R-HDR scenes with >= {seq_len} frames under {base}")

        # Group scenes by source repo/prefix (e.g. S2R-HDR-1 vs S2R-HDR-2) so a
        # larger source never dominates sampling; single-group falls back to uniform.
        groups: dict[str, List[int]] = {}
        for i, sc in enumerate(self.scenes):
            groups.setdefault(sc["group"], []).append(i)
        self.scene_groups: List[List[int]] = list(groups.values()) if self.balance_sources and len(groups) > 1 else [list(range(len(self.scenes)))]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _ensure_worker_rng(self) -> None:
        """Reseed per worker PID so `num_workers > 0` never duplicates batches."""
        import os
        pid = os.getpid()
        if pid != self._pid:
            self._pid = pid
            self.rng = random.Random(self._base_seed ^ (pid * 2654435761))

    def _pick_scene(self) -> dict:
        groups = self.scene_groups
        g = groups[self.rng.randrange(len(groups))] if len(groups) > 1 else groups[0]
        return self.scenes[g[self.rng.randrange(len(g))]]

    def __getitem__(self, idx: int) -> dict:
        self._ensure_worker_rng()
        return self._sample_one(self.rng.choice(self.ratios))

    def sample_batch(self, batch_size: int) -> dict:
        self._ensure_worker_rng()
        ratio = self.rng.choice(self.ratios)
        items = [self._sample_one(ratio) for _ in range(batch_size)]
        return {
            "lr_color": torch.stack([it["lr_color"] for it in items], dim=0),
            "lr_depth": torch.stack([it["lr_depth"] for it in items], dim=0),
            "lr_mv": torch.stack([it["lr_mv"] for it in items], dim=0),
            "gt_color": torch.stack([it["gt_color"] for it in items], dim=0),
            "jitter": torch.stack([it["jitter"] for it in items], dim=0),
            "exposure": torch.stack([it["exposure"] for it in items], dim=0),
            "out_hw": items[0]["out_hw"],
        }

    def sample_deterministic_val(self, ratio: float = 1.5) -> List[dict]:
        """Deterministic center crops across all loaded scenes for validation."""
        ch, cw = self.crop_hw
        lr_h, lr_w = _lr_hw_for_ratio(ch, cw, ratio)
        out_items: List[dict] = []
        for sc in self.scenes:
            fh, fw = sc["hw"]
            y0 = max(0, ((fh - ch) // 2) // 2 * 2)
            x0 = max(0, ((fw - cw) // 2) // 2 * 2)
            rgb_seq = _read_s2r_crop(sc, "rgb", 0, y0, x0, self.seq_len, ch, cw)
            mv_seq = _read_s2r_crop(sc, "mv_px", 0, y0, x0, self.seq_len, ch, cw)
            dep_seq = _read_s2r_crop(sc, "inv_depth", 0, y0, x0, self.seq_len, ch, cw)
            med = float(np.median(rgb_seq[0]))
            exp = float(np.clip(0.18 / max(med, 0.02), 0.5, 4.0))
            gt_l, lrc_l, lrd_l, lrm_l, jit_l = [], [], [], [], []
            for t in range(self.seq_len):
                gt_t = torch.from_numpy(rgb_seq[t]).permute(2, 0, 1).unsqueeze(0)
                dep_t = torch.from_numpy(dep_seq[t]).unsqueeze(0).unsqueeze(0)
                if t > 0:
                    mv_uv = np.stack([mv_seq[t, ..., 0] / float(cw), mv_seq[t, ..., 1] / float(ch)], axis=0)
                else:
                    mv_uv = np.zeros((2, ch, cw), dtype=np.float32)
                mv_t = torch.from_numpy(mv_uv).unsqueeze(0)
                jidx = (t % 16) + 1
                jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
                gt_l.append(gt_t[0])
                lrc_l.append(_downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=True)[0])
                lrd_l.append(_downsample_jittered(dep_t, (lr_h, lr_w), jit, aliased=True)[0])
                lrm_l.append(_downsample_jittered(mv_t, (lr_h, lr_w), (0.0, 0.0), aliased=True)[0])
                jit_l.append(torch.tensor(jit, dtype=torch.float32))
            out_items.append({
                "name": sc["name"],
                "lr_color": torch.stack(lrc_l, dim=0),
                "lr_depth": torch.stack(lrd_l, dim=0),
                "lr_mv": torch.stack(lrm_l, dim=0),
                "gt_color": torch.stack(gt_l, dim=0),
                "jitter": torch.stack(jit_l, dim=0),
                "exposure": torch.full((self.seq_len,), exp, dtype=torch.float32),
                "out_hw": (ch, cw),
            })
        return out_items

    def _sample_one(self, ratio: float) -> dict:
        self._ensure_worker_rng()
        sc = self._pick_scene()
        ch, cw = self.crop_hw
        lr_h, lr_w = _lr_hw_for_ratio(ch, cw, ratio)
        fh, fw = sc["hw"]
        max_y = max(0, fh - ch)
        max_x = max(0, fw - cw)
        y0 = self.rng.randrange(0, max_y + 1, 2) if max_y >= 2 else 0
        x0 = self.rng.randrange(0, max_x + 1, 2) if max_x >= 2 else 0
        start = self.rng.randint(0, sc["frames"] - self.seq_len)

        flip_x = self.rng.random() < 0.5
        aliased = self.rng.random() < self.aliased_prob
        j_phase = self.rng.randint(0, 15)
        is_static = self.static_prob > 0.0 and self.rng.random() < self.static_prob

        if is_static:
            f0 = self.rng.randint(0, sc["frames"] - 1)
            rgb0 = _read_s2r_crop(sc, "rgb", f0, y0, x0, 1, ch, cw)[0]
            dep0 = _read_s2r_crop(sc, "inv_depth", f0, y0, x0, 1, ch, cw)[0]
            if flip_x:
                rgb0 = rgb0[:, ::-1, :].copy()
                dep0 = dep0[:, ::-1].copy()
            rgb_seq = np.repeat(rgb0[None], self.seq_len, axis=0)
            dep_seq = np.repeat(dep0[None], self.seq_len, axis=0)
            mv_seq = np.zeros((self.seq_len, ch, cw, 2), dtype=np.float32)
        else:
            rgb_seq = _read_s2r_crop(sc, "rgb", start, y0, x0, self.seq_len, ch, cw)
            dep_seq = _read_s2r_crop(sc, "inv_depth", start, y0, x0, self.seq_len, ch, cw)
            mv_seq = _read_s2r_crop(sc, "mv_px", start, y0, x0, self.seq_len, ch, cw)
            if flip_x:
                rgb_seq = rgb_seq[:, :, ::-1, :].copy()
                dep_seq = dep_seq[:, :, ::-1].copy()
                mv_seq = mv_seq[:, :, ::-1, :].copy()
                mv_seq[..., 0] = -mv_seq[..., 0]

        zmv_mask = None
        plate_meta = None
        if self.zero_mv_overlay_prob > 0.0 and self.rng.random() < self.zero_mv_overlay_prob:
            rgb_seq, zmv_mask = _apply_zero_mv_overlay_seq(rgb_seq, self.rng)
        if self.hard_overlay_prob > 0.0 and self.rng.random() < self.hard_overlay_prob:
            kind = _choose_hard_overlay_kind(self.rng)
            if kind in PLATE_OVERLAY_KINDS:
                rgb_seq, plate_meta = _apply_plate_overlay_seq(rgb_seq, self.rng, kind=kind)
            else:
                rgb_seq = _apply_hard_overlay_seq(rgb_seq, self.rng, kind=kind)
        if plate_meta is not None:
            y0p, x0p, hp, wp = plate_meta["y0"], plate_meta["x0"], plate_meta["h"], plate_meta["w"]
            dep_seq[:, y0p:y0p + hp, x0p:x0p + wp] = 0.5
            if not is_static:
                mv_seq[:, y0p:y0p + hp, x0p:x0p + wp, :] = 0.0
        if zmv_mask is not None and not is_static:
            mv_seq[zmv_mask] = 0.0

        # Auto-expose around scene median so night/day UE5 scenes span realistic MuLaw midtones
        med = float(np.median(rgb_seq[0]))
        auto_exp = float(np.clip(0.18 / max(med, 0.015), 0.35, 5.0))
        exp_base = auto_exp * self.rng.uniform(0.65, 1.55)
        if self.rng.random() < 0.25:
            # Smooth per-frame auto-exposure drift to exercise history exposure rescaling
            exp_end = exp_base * self.rng.uniform(0.85, 1.18)
            exp_vec = torch.linspace(exp_base, exp_end, self.seq_len, dtype=torch.float32)
        else:
            exp_vec = torch.full((self.seq_len,), exp_base, dtype=torch.float32)
        if self.exposure_pop_prob > 0.0 and self.rng.random() < self.exposure_pop_prob:
            t_pop = self.rng.randint(self.seq_len // 3, max(self.seq_len // 3, 2 * self.seq_len // 3))
            mult = self.rng.choice([0.25, 0.35, 2.8, 4.0])
            step = torch.ones(self.seq_len, dtype=torch.float32)
            step[t_pop:] = float(mult)
            exp_vec = torch.clamp(exp_vec * step, 0.1, 10.0)

        gt_seq = torch.from_numpy(rgb_seq).permute(0, 3, 1, 2)
        dep_ts = torch.from_numpy(dep_seq).unsqueeze(1)
        if is_static:
            mv_ts = torch.zeros((self.seq_len, 2, ch, cw), dtype=torch.float32)
        else:
            mv_uv = np.empty((self.seq_len, 2, ch, cw), dtype=np.float32)
            mv_uv[0] = 0.0
            mv_uv[1:, 0] = mv_seq[1:, :, :, 0] / float(cw)
            mv_uv[1:, 1] = mv_seq[1:, :, :, 1] / float(ch)
            mv_ts = torch.from_numpy(mv_uv)
        jits = [
            (-(halton(((j_phase + t) % 16) + 1, 2) - 0.5), -(halton(((j_phase + t) % 16) + 1, 3) - 0.5))
            for t in range(self.seq_len)
        ]
        jit_t = torch.tensor(jits, dtype=torch.float32)
        lrc = _downsample_jittered_seq(gt_seq, (lr_h, lr_w), jit_t, aliased=aliased)
        if plate_meta is not None:
            lrc_np = lrc.numpy().copy()
            for t in range(self.seq_len):
                lrc_np[t] = _plate_lr_frame(lrc_np[t], plate_meta, (float(jits[t][0]), float(jits[t][1])), ch, cw)
            lrc = torch.from_numpy(lrc_np)
        lrd = _downsample_jittered_seq(dep_ts, (lr_h, lr_w), jit_t, aliased=True)
        lrm = _downsample_jittered_seq(mv_ts, (lr_h, lr_w), torch.zeros((self.seq_len, 2), dtype=torch.float32), aliased=True)
        return {
            "lr_color": lrc,
            "lr_depth": lrd,
            "lr_mv": lrm,
            "gt_color": gt_seq,
            "jitter": jit_t,
            "exposure": exp_vec,
            "out_hw": (ch, cw),
        }


def _clip_matches_prefix(c: dict, prefixes: Tuple[str, ...]) -> bool:
    if not prefixes:
        return False
    fields = [str(c[k]) for k in ("dir", "source", "scene", "group") if c.get(k) is not None]
    return any(f.startswith(p) for f in fields for p in prefixes)


def _rendered_source_group(c: dict) -> str:
    """Group key for a rendered clip: manifest `source`/`scene`/`group`, else its clip dir."""
    for key in ("source", "scene", "group"):
        if c.get(key):
            return str(c[key])
    return str(c.get("dir", c.get("clip", "")))


class RenderedClipDataset(Dataset):
    """Loads CC0 linear-HDR multi-frame clips generated by `render_dataset.py`.

    Each clip stores exact jittered low-res `(lr_color, lr_depth, lr_mv)` paired
    with denoised high-res `gt_color` in `clip_NNNN/fNN.npz`. Samples random
    aligned crops `(crop_hw)` and random temporal windows of length `seq_len`
    with random horizontal/vertical flips (adjusting MV signs cleanly!).
    """

    def __init__(
        self,
        root: Path,
        seq_len: int = 6,
        crop_hw: Tuple[int, int] = (256, 256),
        samples_per_epoch: int = 2000,
        seed: int = 42,
        preload: bool = True,
        static_prob: float = 0.25,
        max_preload_frames: Optional[int] = 24,
        balance_sources: bool = True,
        exclude_prefixes: Sequence[str] = (),
    ):
        self.root = Path(root)
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.samples_per_epoch = samples_per_epoch
        self.static_prob = float(static_prob)
        self._base_seed = int(seed)
        self._pid = 0
        self.rng = random.Random(seed)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        prefixes = tuple(str(p) for p in exclude_prefixes if str(p))
        self.clips = [
            c for c in manifest["clips"]
            if c["frames"] >= seq_len and not _clip_matches_prefix(c, prefixes)
        ]
        if not self.clips:
            raise FileNotFoundError(
                f"No clips with >= {seq_len} frames in {self.root / 'manifest.json'}"
                + (f" after excluding prefixes {prefixes}" if prefixes else "")
            )

        # Group clips by (lr_hw, gt_hw) so batch_size > 1 always collates cleanly
        buckets: dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = {}
        for i, c in enumerate(self.clips):
            key = (tuple(c["lr_hw"]), tuple(c["gt_hw"]))
            buckets.setdefault(key, []).append(i)
        self.bucket_lists: List[List[int]] = list(buckets.values())

        # Group clips by source sequence (manifest `source`/`scene`/`group`, else clip dir)
        # so one multi-clip sequence cannot dominate; sample groups uniformly then clips.
        groups: dict[str, List[int]] = {}
        for i, c in enumerate(self.clips):
            groups.setdefault(_rendered_source_group(c), []).append(i)
        self.clip_groups: List[List[int]] = (
            list(groups.values()) if balance_sources and len(groups) > 1 else [list(range(len(self.clips)))]
        )
        self.bucket_groups: List[List[List[int]]] = []
        if len(self.clip_groups) > 1:
            group_of = {ci: gi for gi, g in enumerate(self.clip_groups) for ci in g}
            for bucket in self.bucket_lists:
                per_group: dict[int, List[int]] = {}
                for ci in bucket:
                    per_group.setdefault(group_of[ci], []).append(ci)
                self.bucket_groups.append(list(per_group.values()))
            # Weight buckets by distinct source-group count (not raw clip count) so a
            # single multi-clip sequence in its own resolution bucket cannot dominate batches.
            self.bucket_weights: List[int] = [len(bg) for bg in self.bucket_groups]
        else:
            self.bucket_groups = [[bucket] for bucket in self.bucket_lists]
            self.bucket_weights = [len(b) for b in self.bucket_lists]

        self._cache: Optional[List[Optional[List[dict]]]] = None
        if preload:
            self._cache = []
            for c in self.clips:
                cdir = self.root / c["dir"]
                n_fr = int(c["frames"])
                if max_preload_frames is not None and n_fr > max_preload_frames:
                    # Too long to preload: keep None so `_sample_clip` lazy-loads ALL frames from disk.
                    self._cache.append(None)
                    continue
                frames = []
                for f in range(n_fr):
                    with np.load(cdir / f"f{f:02d}.npz") as d:
                        frames.append({
                            "lr_color": np.array(d["lr_color"]),
                            "lr_depth": np.array(d["lr_depth"]),
                            "lr_mv": np.array(d["lr_mv"]),
                            "gt_color": np.array(d["gt_color"]),
                            "jitter": np.array(d["jitter"], dtype=np.float32),
                        })
                self._cache.append(frames)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _ensure_worker_rng(self) -> None:
        """Reseed per worker PID so `num_workers > 0` never duplicates batches."""
        import os
        pid = os.getpid()
        if pid != self._pid:
            self._pid = pid
            self.rng = random.Random(self._base_seed ^ (pid * 2654435761))

    def _pick_clip(self, groups: List[List[int]]) -> int:
        g = groups[self.rng.randrange(len(groups))] if len(groups) > 1 else groups[0]
        return g[self.rng.randrange(len(g))]

    def _sample_clip(self, clip_idx: int) -> dict:
        self._ensure_worker_rng()
        c = self.clips[clip_idx]
        cdir = self.root / c["dir"]
        gt_h, gt_w = c["gt_hw"]
        lr_h, lr_w = c["lr_hw"]
        ch, cw = self.crop_hw
        ch = min(ch, gt_h)
        cw = min(cw, gt_w)
        # Keep exact scale ratio (do NOT force even lr_ch/lr_cw when ch*lr/gt is an odd int like 85)
        lr_ch = max(32, int(round(ch * lr_h / gt_h)))
        lr_cw = max(32, int(round(cw * lr_w / gt_w)))
        inv_sy = float(lr_h) / float(gt_h)
        inv_sx = float(lr_w) / float(gt_w)

        # Pick even GT origin so 0.5x neural-grid parity matches, then absorb the
        # exact fractional LR origin offset into crop jitter (zero subpixel drift!).
        max_gy = max(0, gt_h - ch)
        max_gx = max(0, gt_w - cw)
        gy0 = self.rng.randrange(0, max_gy + 1, 2) if max_gy >= 2 else 0
        gx0 = self.rng.randrange(0, max_gx + 1, 2) if max_gx >= 2 else 0
        fy0 = gy0 * inv_sy
        fx0 = gx0 * inv_sx
        ly0 = min(max(0, int(round(fy0))), max(0, lr_h - lr_ch))
        lx0 = min(max(0, int(round(fx0))), max(0, lr_w - lr_cw))
        dj_y = fy0 - float(ly0)
        dj_x = fx0 - float(lx0)

        flip_x = self.rng.random() < 0.5
        exp_aug = self.rng.uniform(0.6, 1.8)
        cached = self._cache[clip_idx] if self._cache is not None else None
        n_frames = len(cached) if cached is not None else c["frames"]

        # Static-camera idle-jitter augmentation: freezes a denoised GT frame and
        # resamples T subpixel-jittered LR frames with zero motion vectors so the
        # network learns rock-solid idle temporal stability (no Halton shimmer).
        if self.static_prob > 0.0 and self.rng.random() < self.static_prob:
            f0 = self.rng.randint(0, n_frames - 1)
            d0 = cached[f0] if cached is not None else np.load(cdir / f"f{f0:02d}.npz")
            gc = d0["gt_color"][gy0:gy0 + ch, gx0:gx0 + cw].astype(np.float32)
            ld = d0["lr_depth"][ly0:ly0 + lr_ch, lx0:lx0 + lr_cw].astype(np.float32)
            if flip_x:
                gc = gc[:, ::-1, :].copy()
                ld = ld[:, ::-1].copy()
            gt_t = torch.from_numpy(gc).permute(2, 0, 1).unsqueeze(0)
            depth_t = torch.from_numpy(ld).unsqueeze(0)
            zero_mv = torch.zeros((2, lr_ch, lr_cw), dtype=torch.float32)
            j_phase = self.rng.randint(0, 15)
            aliased = self.rng.random() < 0.7
            lr_c_l, lr_d_l, lr_m_l, gt_l, jit_l = [], [], [], [], []
            for t in range(self.seq_len):
                jidx = ((j_phase + t) % 16) + 1
                jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
                lc_t = _downsample_jittered(gt_t, (lr_ch, lr_cw), jit, aliased=aliased)[0]
                lr_c_l.append(lc_t)
                lr_d_l.append(depth_t)
                lr_m_l.append(zero_mv)
                gt_l.append(gt_t[0])
                jit_l.append(torch.tensor(jit, dtype=torch.float32))
            return {
                "lr_color": torch.stack(lr_c_l, dim=0),
                "lr_depth": torch.stack(lr_d_l, dim=0),
                "lr_mv": torch.stack(lr_m_l, dim=0),
                "gt_color": torch.stack(gt_l, dim=0),
                "jitter": torch.stack(jit_l, dim=0),
                "exposure": torch.full((self.seq_len,), exp_aug, dtype=torch.float32),
                "out_hw": (ch, cw),
            }

        start = self.rng.randint(0, n_frames - self.seq_len)
        lr_c_l, lr_d_l, lr_m_l, gt_l, jit_l = [], [], [], [], []
        for t in range(self.seq_len):
            d = cached[start + t] if cached is not None else np.load(cdir / f"f{start + t:02d}.npz")
            lc = d["lr_color"][ly0:ly0 + lr_ch, lx0:lx0 + lr_cw].astype(np.float32)
            ld = d["lr_depth"][ly0:ly0 + lr_ch, lx0:lx0 + lr_cw].astype(np.float32)
            lm = d["lr_mv"][ly0:ly0 + lr_ch, lx0:lx0 + lr_cw].astype(np.float32)
            # Rescale UV motion vectors from full clip dims to crop dims!
            lm[..., 0] *= float(lr_w) / float(lr_cw)
            lm[..., 1] *= float(lr_h) / float(lr_ch)
            gc = d["gt_color"][gy0:gy0 + ch, gx0:gx0 + cw].astype(np.float32)
            jit = d["jitter"].astype(np.float32).copy()
            jit[0] += dj_x
            jit[1] += dj_y

            if flip_x:
                lc = lc[:, ::-1, :].copy()
                ld = ld[:, ::-1].copy()
                lm = lm[:, ::-1, :].copy()
                lm[..., 0] = -lm[..., 0]
                gc = gc[:, ::-1, :].copy()
                jit[0] = -jit[0]

            lr_c_l.append(torch.from_numpy(lc).permute(2, 0, 1))
            lr_d_l.append(torch.from_numpy(ld).unsqueeze(0))
            lr_m_l.append(torch.from_numpy(lm).permute(2, 0, 1))
            gt_l.append(torch.from_numpy(gc).permute(2, 0, 1))
            jit_l.append(torch.from_numpy(jit))

        return {
            "lr_color": torch.stack(lr_c_l, dim=0),
            "lr_depth": torch.stack(lr_d_l, dim=0),
            "lr_mv": torch.stack(lr_m_l, dim=0),
            "gt_color": torch.stack(gt_l, dim=0),
            "jitter": torch.stack(jit_l, dim=0),
            "exposure": torch.full((self.seq_len,), exp_aug, dtype=torch.float32),
            "out_hw": (ch, cw),
        }

    def __getitem__(self, idx: int) -> dict:
        self._ensure_worker_rng()
        return self._sample_clip(self._pick_clip(self.clip_groups))

    def sample_batch(self, batch_size: int) -> dict:
        """Sample a same-shape batch from one (lr_hw, gt_hw) ratio bucket."""
        self._ensure_worker_rng()
        bi = self.rng.choices(range(len(self.bucket_lists)), weights=self.bucket_weights, k=1)[0]
        groups = self.bucket_groups[bi]
        items = [self._sample_clip(self._pick_clip(groups)) for _ in range(batch_size)]
        return {
            "lr_color": torch.stack([it["lr_color"] for it in items], dim=0),
            "lr_depth": torch.stack([it["lr_depth"] for it in items], dim=0),
            "lr_mv": torch.stack([it["lr_mv"] for it in items], dim=0),
            "gt_color": torch.stack([it["gt_color"] for it in items], dim=0),
            "jitter": torch.stack([it["jitter"] for it in items], dim=0),
            "exposure": torch.stack([it["exposure"] for it in items], dim=0),
            "out_hw": items[0]["out_hw"],
        }


class OracleClipDataset(Dataset):
    """Loads `vega_fast_v3_clips` binary clips for held-out real-scene validation."""

    def __init__(self, clip_root: Path):
        self.clip_root = Path(clip_root)
        self.meta = json.loads((self.clip_root / "clips.json").read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self.meta["clips"])

    def __getitem__(self, idx: int) -> dict:
        c = self.meta["clips"][idx]
        w_lr, h_lr = c["render_size"]
        w_out, h_out = c["output_size"]
        cdir = self.clip_root / c["dir"]
        lr_c, lr_d, lr_m, jits = [], [], [], []
        for f in range(c["frames"]):
            col_u32 = np.fromfile(cdir / f"f{f:02d}_color.bin", dtype="<u4").reshape(h_lr, w_lr)
            color = unpack_r11g11b10f(col_u32)
            depth = np.fromfile(cdir / f"f{f:02d}_depth.bin", dtype="<f4").reshape(h_lr, w_lr)
            mv = np.fromfile(cdir / f"f{f:02d}_mv.bin", dtype="<f2").reshape(h_lr, w_lr, 2).astype(np.float32)
            jidx = (f % 16) + 1
            jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
            lr_c.append(torch.from_numpy(color).permute(2, 0, 1))
            lr_d.append(torch.from_numpy(depth).unsqueeze(0))
            lr_m.append(torch.from_numpy(mv).permute(2, 0, 1))
            jits.append(torch.tensor(jit, dtype=torch.float32))
        return {
            "name": c["name"],
            "lr_color": torch.stack(lr_c, dim=0),
            "lr_depth": torch.stack(lr_d, dim=0),
            "lr_mv": torch.stack(lr_m, dim=0),
            "jitter": torch.stack(jits, dim=0),
            "exposure": torch.ones(c["frames"], dtype=torch.float32),
            "out_hw": (h_out, w_out),
        }


class ProceduralSequenceDataset(Dataset):
    """Zero-download multi-layer parallax + aliasing + HDR + disocclusion dataset.

    Generates crisp 2D/2.5D moving layers with:
      - High-frequency diagonal gratings, thin wires, checkerboards (moiré stress)
      - Smooth shaded + textured background layer moving at camera pan speed
      - 2-4 foreground occluding shapes moving at distinct parallax speeds (creates
        exact sharp disocclusion boundaries & depth discontinuities!)
      - Bright HDR specular highlights (up to 6.0 linear)
      - Exact analytic backward motion vectors (`prev_uv - curr_uv`) & inverted depth.
    """

    def __init__(
        self,
        seq_len: int = 6,
        crop_hw: Tuple[int, int] = (256, 256),
        ratio: float = 1.5,
        length: int = 512,
        zero_mv_overlay_prob: float = 0.25,
        hard_overlay_prob: float = 0.0,
        seed: int = 123,
    ):
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.ratio = ratio
        self.length = length
        self.zero_mv_overlay_prob = float(zero_mv_overlay_prob)
        self.hard_overlay_prob = float(hard_overlay_prob)
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.seed + idx * 9973)
        ch, cw = self.crop_hw
        lr_h = max(32, int(round(ch / self.ratio)) // 2 * 2)
        lr_w = max(32, int(round(cw / self.ratio)) // 2 * 2)

        yy, xx = np.meshgrid(np.arange(ch, dtype=np.float32), np.arange(cw, dtype=np.float32), indexing="ij")

        # Background pan velocity (px/frame)
        bg_vx = float(rng.uniform(-10.0, 10.0))
        bg_vy = float(rng.uniform(-6.0, 6.0))
        bg_freq = float(rng.uniform(0.08, 0.45))
        bg_angle = float(rng.uniform(0, math.pi))
        bg_c1 = rng.uniform(0.05, 0.7, size=3).astype(np.float32)
        bg_c2 = rng.uniform(0.1, 1.2, size=3).astype(np.float32)
        hdr_spec = float(rng.uniform(1.5, 6.0)) if rng.random() < 0.5 else 1.0

        # Foreground occluder rectangles/discs with strong parallax (disocclusions!)
        n_fg = int(rng.integers(2, 5))
        fgs = []
        for k in range(n_fg):
            fgs.append({
                "cx": float(rng.uniform(0.15 * cw, 0.85 * cw)),
                "cy": float(rng.uniform(0.15 * ch, 0.85 * ch)),
                "rx": float(rng.uniform(16.0, 56.0)),
                "ry": float(rng.uniform(16.0, 56.0)),
                "vx": float(rng.uniform(-18.0, 18.0)),
                "vy": float(rng.uniform(-12.0, 12.0)),
                "depth": float(0.45 + 0.12 * k),
                "col": rng.uniform(0.05, 1.5, size=3).astype(np.float32),
                "freq": float(rng.uniform(0.25, 0.9)),
                "is_disc": bool(rng.random() < 0.5),
            })

        j_phase = int(rng.integers(0, 16))
        use_zmv = self.zero_mv_overlay_prob > 0.0 and float(rng.random()) < self.zero_mv_overlay_prob
        py_rng = random.Random(self.seed + idx * 1009)
        gt_frames_np, dep_frames_np, mv_frames_np = [], [], []

        for t in range(self.seq_len):
            bx = xx - bg_vx * t
            by = yy - bg_vy * t
            u_rot = bx * math.cos(bg_angle) + by * math.sin(bg_angle)
            v_rot = -bx * math.sin(bg_angle) + by * math.cos(bg_angle)
            pat = 0.5 + 0.5 * np.sin(u_rot * bg_freq) * np.cos(v_rot * bg_freq * 0.7)
            thin = (np.abs(np.sin(u_rot * bg_freq * 2.3)) > 0.96).astype(np.float32)
            gt = bg_c1[None, None, :] * (1.0 - pat[..., None]) + bg_c2[None, None, :] * pat[..., None]
            gt = gt + thin[..., None] * hdr_spec * 0.6

            depth = np.full((ch, cw), 0.15, dtype=np.float32)
            mv_x = np.full((ch, cw), -bg_vx / float(cw), dtype=np.float32) if t > 0 else np.zeros((ch, cw), np.float32)
            mv_y = np.full((ch, cw), -bg_vy / float(ch), dtype=np.float32) if t > 0 else np.zeros((ch, cw), np.float32)

            for fg in fgs:
                fcx = fg["cx"] + fg["vx"] * t
                fcy = fg["cy"] + fg["vy"] * t
                dx = xx - fcx
                dy = yy - fcy
                if fg["is_disc"]:
                    mask = (dx / fg["rx"]) ** 2 + (dy / fg["ry"]) ** 2 <= 1.0
                else:
                    mask = (np.abs(dx) <= fg["rx"]) & (np.abs(dy) <= fg["ry"])
                stripes = 0.35 + 0.65 * (np.sin(dx * fg["freq"]) * np.sin(dy * fg["freq"]) > 0).astype(np.float32)
                fg_col = fg["col"][None, None, :] * stripes[..., None]
                gt = np.where(mask[..., None], fg_col, gt)
                depth = np.where(mask, fg["depth"], depth)
                if t > 0:
                    mv_x = np.where(mask, -fg["vx"] / float(cw), mv_x)
                    mv_y = np.where(mask, -fg["vy"] / float(ch), mv_y)

            gt_frames_np.append(gt.astype(np.float32))
            dep_frames_np.append(depth)
            mv_frames_np.append(np.stack([mv_x, mv_y], axis=0))

        gt_seq = np.stack(gt_frames_np, axis=0)
        zmv_mask = None
        plate_meta = None
        if use_zmv:
            gt_seq, zmv_mask = _apply_zero_mv_overlay_seq(gt_seq, py_rng)
        if self.hard_overlay_prob > 0.0 and float(py_rng.random()) < self.hard_overlay_prob:
            kind = _choose_hard_overlay_kind(py_rng)
            if kind in PLATE_OVERLAY_KINDS:
                gt_seq, plate_meta = _apply_plate_overlay_seq(gt_seq, py_rng, kind=kind)
            else:
                gt_seq = _apply_hard_overlay_seq(gt_seq, py_rng, kind=kind)
        if plate_meta is not None:
            y0p, x0p, hp, wp = plate_meta["y0"], plate_meta["x0"], plate_meta["h"], plate_meta["w"]
            for t in range(self.seq_len):
                dep_frames_np[t][y0p:y0p + hp, x0p:x0p + wp] = 0.5
                mv_frames_np[t][:, y0p:y0p + hp, x0p:x0p + wp] = 0.0
        if zmv_mask is not None:
            for t in range(self.seq_len):
                mv_frames_np[t][:, zmv_mask[t]] = 0.0

        gt_list, lr_c_list, lr_d_list, lr_mv_list, jit_list = [], [], [], [], []
        for t in range(self.seq_len):
            gt_t = torch.from_numpy(gt_seq[t]).permute(2, 0, 1).unsqueeze(0)
            depth_t = torch.from_numpy(dep_frames_np[t]).unsqueeze(0).unsqueeze(0)
            mv_t = torch.from_numpy(mv_frames_np[t]).unsqueeze(0)

            jidx = ((j_phase + t) % 16) + 1
            jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))

            lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=True)[0]
            if plate_meta is not None:
                lr_c = torch.from_numpy(_plate_lr_frame(lr_c.numpy(), plate_meta, jit, ch, cw))
            lr_d = _downsample_jittered(depth_t, (lr_h, lr_w), jit, aliased=True)[0]
            lr_m = _downsample_jittered(mv_t, (lr_h, lr_w), (0.0, 0.0), aliased=True)[0]

            gt_list.append(gt_t[0])
            lr_c_list.append(lr_c)
            lr_d_list.append(lr_d)
            lr_mv_list.append(lr_m)
            jit_list.append(torch.tensor(jit, dtype=torch.float32))

        return {
            "lr_color": torch.stack(lr_c_list, dim=0),
            "lr_depth": torch.stack(lr_d_list, dim=0),
            "lr_mv": torch.stack(lr_mv_list, dim=0),
            "gt_color": torch.stack(gt_list, dim=0),
            "jitter": torch.stack(jit_list, dim=0),
            "exposure": torch.ones(self.seq_len, dtype=torch.float32),
            "out_hw": (ch, cw),
        }


# ---- Precomputed sample cache (fixed sample set + frozen-teacher targets) ----

SAMPLE_CACHE_VERSION = 2

_CACHE_RECORD_ORDER = (
    "lr_color", "lr_depth", "lr_mv", "jitter", "exposure",
    "t_mulaw", "t_linear", "t_steer", "gt_color",
)


def sample_cache_spec(args, cfg, raw_teacher: Optional[bytes]) -> dict:
    """Description of a precomputed sample cache (everything affecting sample content / targets)."""
    import hashlib
    ratios = ratios_for_args(args)
    return {
        "version": SAMPLE_CACHE_VERSION,
        "seed": int(args.cache_seed if args.cache_seed is not None else args.seed),
        "n_samples": int(args.cache_samples),
        "dataset": str(args.dataset),
        "data_root": str(Path(args.data_root).resolve()) if args.data_root else None,
        "aux_rendered_root": str(Path(args.aux_rendered_root).resolve()) if args.aux_rendered_root else None,
        "aux_rendered_prob": float(args.aux_rendered_prob),
        "aux_rendered_unroll": int(args.aux_rendered_unroll),
        "aux_exclude_prefixes": [str(p) for p in getattr(args, "aux_exclude_prefix", []) or []],
        "balance_sources": bool(getattr(args, "balance_sources", True)),
        "mix_procedural": float(args.mix_procedural),
        "unroll": int(args.unroll),
        "crop": int(args.crop),
        "ratios": [float(r) for r in ratios],
        "static_prob": float(args.static_prob),
        "zero_mv_overlay_prob": float(args.zero_mv_overlay_prob),
        "hard_overlay_prob": float(args.hard_overlay_prob),
        "exposure_pop_prob": float(args.exposure_pop_prob),
        "arch": cfg.to_dict(),
        "teacher_sha1": hashlib.sha1(raw_teacher).hexdigest() if raw_teacher is not None else None,
        "store_gt": bool(args.gt_weight > 0.0),
        "store_linear": bool(args.hdr_weight > 0.0),
        "store_steer": bool(args.steer_weight > 0.0),
        "teacher_dtype": "float16",
    }


def sample_cache_hash(spec: dict) -> str:
    import hashlib
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()


def student_steer_grid_hw(cfg, out_hw: Tuple[int, int]) -> Tuple[int, int]:
    """`steer_grid` resolution emitted by the student for a given `out_hw`."""
    if cfg.grid_mode == "stride05":
        return (int(out_hw[0]) // 2, int(out_hw[1]) // 2)
    return (int(out_hw[0]), int(out_hw[1]))


class PrecomputedSampleDataset(Dataset):
    """Samples from a fixed precomputed record store (student inputs + frozen-teacher targets).

    Layout: `<cache_dir>/manifest.json` + one raw fixed-record file per shape bucket
    (`<bucket_id>.bin`). Records hold fp32 student inputs and fp16 teacher outputs
    for every frame `0..T-1` (the criterion reads from `spatial_skip_frames` on).
    The manifest pins a hash of the sampling/teacher spec; a mismatch raises instead
    of silently mixing distributions (bump `--cache-seed` or pass `--rebuild-cache`).
    """

    def __init__(
        self,
        cache_dir,
        seed: int = 0,
        expected_hash: Optional[str] = None,
        need_gt: bool = False,
        need_linear: bool = True,
        need_steer: bool = True,
    ):
        self.root = Path(cache_dir)
        man = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if int(man.get("version", -1)) != SAMPLE_CACHE_VERSION:
            raise ValueError(f"sample cache version mismatch in {self.root}: {man.get('version')} != {SAMPLE_CACHE_VERSION}")
        if expected_hash is not None and man.get("config_hash") != expected_hash:
            raise ValueError(f"sample cache spec mismatch in {self.root} (config/seed changed; rebuild with --rebuild-cache)")
        if need_gt and not man.get("has_gt", False):
            raise ValueError("sample cache lacks gt_color but gt_weight > 0; rebuild cache")
        if need_linear and not man.get("has_linear", True):
            raise ValueError("sample cache lacks teacher out_linear but hdr_weight > 0; rebuild cache")
        if need_steer and not man.get("has_steer", True):
            raise ValueError("sample cache lacks teacher steer but steer_weight > 0; rebuild cache")
        self.manifest = man
        self.buckets = man["buckets"]
        self._maps = [
            np.memmap(self.root / f"{b['id']}.bin", dtype=np.uint8, mode="r", shape=(int(b["n"]), int(b["record_bytes"])))
            for b in self.buckets
        ]
        self._weights = [int(b["n"]) for b in self.buckets]
        self._seed = int(seed)
        self._pid = 0
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return int(self.manifest["n_samples"])

    def sample_batch(self, batch_size: int) -> dict:
        import os
        pid = os.getpid()
        if pid != self._pid:
            self._pid = pid
            self.rng = random.Random(self._seed ^ (pid * 2654435761))
        bi = self.rng.choices(range(len(self.buckets)), weights=self._weights, k=1)[0]
        b = self.buckets[bi]
        mp = self._maps[bi]
        n = int(b["n"])
        idxs = [self.rng.randrange(n) for _ in range(batch_size)]
        out = {}
        for name, (off, shape, dt) in b["fields"].items():
            npdt = np.dtype(dt)
            cnt = 1
            for d in shape:
                cnt *= int(d)
            arrs = [np.frombuffer(mp[i], dtype=npdt, count=cnt, offset=int(off)).reshape(shape) for i in idxs]
            out[name] = torch.from_numpy(np.stack(arrs, axis=0))
        res = {
            "lr_color": out["lr_color"],
            "lr_depth": out["lr_depth"],
            "lr_mv": out["lr_mv"],
            "jitter": out["jitter"],
            "exposure": out["exposure"],
            "out_hw": (int(b["out_hw"][0]), int(b["out_hw"][1])),
            "t_out_mulaw": out["t_mulaw"],
        }
        if "t_linear" in out:
            res["t_out_linear"] = out["t_linear"]
        if "t_steer" in out:
            res["t_out_steer"] = out["t_steer"]
        if "gt_color" in out:
            res["gt_color"] = out["gt_color"]
        return res


class PrecomputedBatchDataset(Dataset):
    """Pre-batched view over `PrecomputedSampleDataset` for DataLoader workers."""

    def __init__(self, inner: PrecomputedSampleDataset, batch_size: int, n_batches: int):
        self.inner = inner
        self.batch_size = int(batch_size)
        self.n_batches = int(n_batches)

    def __len__(self) -> int:
        return self.n_batches

    def __getitem__(self, idx: int) -> dict:
        return self.inner.sample_batch(self.batch_size)
