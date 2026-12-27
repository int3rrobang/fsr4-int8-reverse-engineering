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

    def __getitem__(self, idx: int) -> dict:
        return self._sample_one(self.rng.choice(self.ratios))

    def sample_batch(self, batch_size: int) -> dict:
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
        seq = self.sequences[self.rng.randrange(len(self.sequences))]
        # Start at >=1 so frame 0..T-1 all have valid backward flow to t-1 if needed
        max_start = len(seq["frames"]) - self.seq_len
        start = self.rng.randint(0, max_start)
        ch, cw = self.crop_hw
        lr_h = max(32, int(round(ch / ratio)) // 2 * 2)
        lr_w = max(32, int(round(cw / ratio)) // 2 * 2)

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

        gt_list, lr_c_list, lr_d_list, lr_mv_list, jit_list = [], [], [], [], []
        if is_static:
            crop_rgb = _apply_synthetic_hdr(_srgb_to_linear(first[y0:y0 + ch, x0:x0 + cw]), hdr_boost)
            gt_t = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0)
            stem_idx = seq["frames"][start].stem.split("_")[-1]
            dpath = seq["disp_dir"] / f"disp1_left_{stem_idx}.dsp5"
            disp = _read_spring_dsp5(dpath)[y0:y0 + ch, x0:x0 + cw] if dpath.is_file() else np.full((ch, cw), 0.5, dtype=np.float32)
            depth_t = torch.from_numpy(disp).unsqueeze(0).unsqueeze(0)
            zero_mv = torch.zeros((2, lr_h, lr_w), dtype=torch.float32)
            for t in range(self.seq_len):
                jidx = ((j_phase + t) % 16) + 1
                jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))
                lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=aliased)[0]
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

        for t in range(self.seq_len):
            fpath = seq["frames"][start + t]
            stem_idx = fpath.stem.split("_")[-1]
            rgb = first if t == 0 else np.asarray(Image.open(fpath).convert("RGB"), dtype=np.float32) / 255.0
            crop_rgb = _apply_synthetic_hdr(_srgb_to_linear(rgb[y0:y0 + ch, x0:x0 + cw]), hdr_boost)
            gt_t = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,ch,cw)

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

            lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=aliased)[0]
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
    ):
        self.root = Path(root)
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.samples_per_epoch = samples_per_epoch
        self.static_prob = float(static_prob)
        self.rng = random.Random(seed)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.clips = [c for c in manifest["clips"] if c["frames"] >= seq_len]
        if not self.clips:
            raise FileNotFoundError(f"No clips with >= {seq_len} frames in {self.root / 'manifest.json'}")

        # Group clips by (lr_hw, gt_hw) so batch_size > 1 always collates cleanly
        buckets: dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = {}
        for i, c in enumerate(self.clips):
            key = (tuple(c["lr_hw"]), tuple(c["gt_hw"]))
            buckets.setdefault(key, []).append(i)
        self.bucket_lists: List[List[int]] = list(buckets.values())
        self.bucket_weights: List[int] = [len(b) for b in self.bucket_lists]

        self._cache: Optional[List[List[dict]]] = None
        if preload:
            self._cache = []
            for c in self.clips:
                cdir = self.root / c["dir"]
                frames = []
                for f in range(c["frames"]):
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

    def _sample_clip(self, clip_idx: int) -> dict:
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

        # Static-camera idle-jitter augmentation: freezes a denoised GT frame and
        # resamples T subpixel-jittered LR frames with zero motion vectors so the
        # network learns rock-solid idle temporal stability (no Halton shimmer).
        if self.static_prob > 0.0 and self.rng.random() < self.static_prob:
            f0 = self.rng.randint(0, c["frames"] - 1)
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

        start = self.rng.randint(0, c["frames"] - self.seq_len)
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
        return self._sample_clip(self.rng.randrange(len(self.clips)))

    def sample_batch(self, batch_size: int) -> dict:
        """Sample a same-shape batch from one (lr_hw, gt_hw) ratio bucket."""
        bucket = self.rng.choices(self.bucket_lists, weights=self.bucket_weights, k=1)[0]
        items = [self._sample_clip(self.rng.choice(bucket)) for _ in range(batch_size)]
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
        seed: int = 123,
    ):
        self.seq_len = seq_len
        self.crop_hw = crop_hw
        self.ratio = ratio
        self.length = length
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
        gt_list, lr_c_list, lr_d_list, lr_mv_list, jit_list = [], [], [], [], []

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

            gt_t = torch.from_numpy(gt.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
            depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
            mv_t = torch.from_numpy(np.stack([mv_x, mv_y], axis=0)).unsqueeze(0)

            jidx = ((j_phase + t) % 16) + 1
            jit = (-(halton(jidx, 2) - 0.5), -(halton(jidx, 3) - 0.5))

            lr_c = _downsample_jittered(gt_t, (lr_h, lr_w), jit, aliased=True)[0]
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
