# SPDX-License-Identifier: MIT
"""CPU unit tests for run12 training upgrades (losses, overlays, CLI defaults)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

try:
    import torch

    from datasets import (
        HARD_OVERLAY_KINDS,
        RATIO_MIXES,
        RenderedClipDataset,
        S2RHDRSequenceDataset,
        SpringSequenceDataset,
        _apply_hard_overlay_seq,
        _lr_hw_for_ratio,
        ratios_for_args,
    )
    from lite_model import apply_mulaw
    from losses import (
        LiteCompositeLoss,
        _alias_weight_map,
        karis_hdr_loss,
        warped_alt_strobe_loss,
    )
    import train_lite
    _HAS_TORCH = True
except ModuleNotFoundError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestRun12Upgrades(unittest.TestCase):
    def test_warped_alt_strobe_loss_zero_on_ramp_high_on_strobe(self) -> None:
        torch.manual_seed(0)
        b, t_len, c, h, w = 1, 6, 3, 64, 64
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h), torch.linspace(0.0, 1.0, w), indexing="ij"
        )
        ramp = (0.5 * (xx + yy)).view(1, 1, 1, h, w).expand(b, t_len, c, h, w).clone()
        lr_mv = torch.zeros(b, t_len, 2, h // 2, w // 2)
        target = ramp
        loss_ramp = warped_alt_strobe_loss(ramp, target, lr_mv, hf_boost=0.0)
        self.assertLess(float(loss_ramp), 0.01)
        loss_ramp_hf = warped_alt_strobe_loss(ramp, target, lr_mv, hf_boost=2.0)
        self.assertTrue(torch.isfinite(loss_ramp_hf))
        self.assertLess(float(loss_ramp_hf), 0.05)

        pred = target.clone()
        for t in range(t_len):
            pred[:, t, :, 16:48, 16:48] = float(t % 2)
        loss_strobe = warped_alt_strobe_loss(pred, target, lr_mv, hf_boost=0.0)
        self.assertGreater(float(loss_strobe), 0.1)
        loss_strobe_hf = warped_alt_strobe_loss(pred, target, lr_mv, hf_boost=2.0)
        self.assertTrue(torch.isfinite(loss_strobe_hf))

    def test_warped_alt_strobe_loss_pan_aligned_near_zero(self) -> None:
        b, t_len, c, h, w = 1, 6, 3, 64, 64
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
        )
        dx, dy = 2, 1
        # Integer-frequency periodic texture: exact integer-pixel pan is wrap-safe.
        def _scene(xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
            u = 2.0 * math.pi * xs / float(w)
            v = 2.0 * math.pi * ys / float(h)
            base = (
                0.5
                + 0.25 * torch.sin(3.0 * u + 2.0 * v)
                + 0.15 * torch.cos(5.0 * u - 4.0 * v)
            )
            return base.clamp(0.05, 0.95).unsqueeze(0).expand(c, h, w)

        frames = []
        for t in range(t_len):
            frames.append(_scene(xx - dx * t, yy - dy * t))
        seq = torch.stack(frames, dim=0).unsqueeze(0)
        lr_mv = torch.zeros(b, t_len, 2, h // 2, w // 2)
        lr_mv[:, :, 0] = -float(dx) / float(w)
        lr_mv[:, :, 1] = -float(dy) / float(h)
        loss = warped_alt_strobe_loss(seq, seq, lr_mv, hf_boost=0.0)
        self.assertLess(float(loss), 0.01)

    def test_warped_alt_strobe_loss_grad_flows(self) -> None:
        torch.manual_seed(1)
        pred = torch.rand(1, 6, 3, 32, 32, requires_grad=True)
        target = torch.rand(1, 6, 3, 32, 32)
        lr_mv = torch.zeros(1, 6, 2, 16, 16)
        loss = warped_alt_strobe_loss(pred, target, lr_mv)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)

        pred2 = torch.rand(1, 2, 3, 32, 32, requires_grad=True)
        loss2 = warped_alt_strobe_loss(pred2, target[:, :2], lr_mv[:, :2])
        self.assertEqual(float(loss2), 0.0)

    def test_karis_hdr_loss_dampens_firefly_gradient(self) -> None:
        target = torch.full((1, 3, 32, 32), 0.01)
        target[:, :, 16, 16] = 100.0
        exposure = torch.ones(1, 1, 1, 1)

        pred0 = torch.full_like(target, 0.05, requires_grad=True)
        loss0 = karis_hdr_loss(pred0, target, exposure, karis_power=0.0)
        loss0.backward()
        grad0 = pred0.grad[:, :, 16, 16].abs().sum()

        pred1 = torch.full_like(target, 0.05, requires_grad=True)
        loss1 = karis_hdr_loss(pred1, target, exposure, karis_power=1.0)
        loss1.backward()
        grad1 = pred1.grad[:, :, 16, 16].abs().sum()

        self.assertTrue(torch.isfinite(loss0) and torch.isfinite(loss1))
        self.assertGreater(float(grad0), 0.0)
        self.assertLess(float(grad1), 0.1 * float(grad0))

    def test_composite_loss_defaults_and_new_terms(self) -> None:
        torch.manual_seed(2)
        b, t_len, c, h, w = 1, 4, 3, 32, 32
        lh, lw = 16, 16
        exp = torch.ones(b, t_len)
        gt_linear = torch.rand(b, t_len, c, h, w) * 1.5
        lr_color = torch.rand(b, t_len, c, lh, lw) * 1.5
        lr_mv = torch.zeros(b, t_len, 2, lh, lw)

        # Default behavior: no alt-strobe metric, finite total.
        out_lin0 = (torch.rand(b, t_len, c, h, w) * 2.0).requires_grad_(True)
        out_mu0 = apply_mulaw(out_lin0)
        student0 = {"out_mulaw": out_mu0, "out_linear": out_lin0}
        crit0 = LiteCompositeLoss()
        m0 = crit0(student0, lr_mv, exp, gt_linear=gt_linear)
        self.assertNotIn("gt_alt_strobe", m0)
        self.assertTrue(torch.isfinite(m0["loss"]))
        m0["loss"].backward()
        self.assertTrue(torch.isfinite(out_lin0.grad).all())

        # New terms enabled: finite total, alt-strobe metric, valid gradients.
        out_lin1 = (torch.rand(b, t_len, c, h, w) * 2.0).requires_grad_(True)
        out_mu1 = apply_mulaw(out_lin1)
        student1 = {"out_mulaw": out_mu1, "out_linear": out_lin1}
        crit1 = LiteCompositeLoss(
            alt_strobe_weight=0.2,
            alt_strobe_hf_boost=2.0,
            karis_hdr=True,
            hdr_weight=0.5,
            alias_boost=1.5,
            alias_thr=0.08,
        )
        m1 = crit1(student1, lr_mv, exp, gt_linear=gt_linear, lr_color=lr_color)
        self.assertIn("gt_alt_strobe", m1)
        self.assertTrue(torch.isfinite(m1["loss"]))
        self.assertTrue(torch.isfinite(m1["gt_alt_strobe"]))
        m1["loss"].backward()
        self.assertIsNotNone(out_lin1.grad)
        self.assertTrue(torch.isfinite(out_lin1.grad).all())
        self.assertGreater(float(out_lin1.grad.abs().sum()), 0.0)

        wmap = _alias_weight_map(
            lr_color[:, 1:], apply_mulaw(gt_linear * exp.view(b, -1, 1, 1, 1))[:, 1:],
            exp.view(b, -1, 1, 1, 1)[:, 1:], thr=0.08, boost=1.5,
        )
        self.assertTrue(torch.isfinite(wmap).all())
        self.assertGreaterEqual(float(wmap.min()), 1.0)
        self.assertLessEqual(float(wmap.max()), 1.5 + 1e-5)

    def test_teacher_branch_alt_strobe_and_alias(self) -> None:
        torch.manual_seed(5)
        b, t_len, c, h, w = 1, 6, 3, 64, 64
        lh, lw = 32, 32
        exp = torch.ones(b, t_len)
        lr_mv = torch.zeros(b, t_len, 2, lh, lw)
        lr_color = torch.rand(b, t_len, c, lh, lw) * 1.5
        t_lin = torch.rand(b, t_len, c, h, w) * 1.5
        t_steer = torch.rand(b, t_len, 4, lh, lw)
        teacher = {
            "out_mulaw": apply_mulaw(t_lin),
            "out_linear": t_lin,
            "steer": t_steer,
            "steer_grid": t_steer,
        }

        out_lin = (torch.rand(b, t_len, c, h, w) * 2.0).requires_grad_(True)
        student = {
            "out_mulaw": apply_mulaw(out_lin),
            "out_linear": out_lin,
            "steer": torch.zeros(b, t_len, 4, lh, lw),
            "steer_grid": torch.zeros(b, t_len, 4, lh, lw),
        }
        crit = LiteCompositeLoss(
            gt_weight=0.0,
            teacher_weight=1.0,
            alt_strobe_weight=0.2,
            alt_strobe_hf_boost=2.0,
            karis_hdr=True,
            hdr_weight=0.5,
            alias_boost=1.5,
            alias_thr=0.08,
        )
        m = crit(student, lr_mv, exp, gt_linear=None, teacher=teacher, lr_color=lr_color)
        self.assertIn("t_alt_strobe", m)
        self.assertTrue(torch.isfinite(m["loss"]))
        self.assertTrue(torch.isfinite(m["t_alt_strobe"]))
        self.assertGreater(float(m["t_alt_strobe"]), 0.0)
        m["loss"].backward()
        self.assertIsNotNone(out_lin.grad)
        self.assertTrue(torch.isfinite(out_lin.grad).all())
        self.assertGreater(float(out_lin.grad.abs().sum()), 0.0)

        # Same teacher-only config with the new terms disabled: no metric, finite total.
        out_lin0 = (torch.rand(b, t_len, c, h, w) * 2.0).requires_grad_(True)
        student0 = {
            "out_mulaw": apply_mulaw(out_lin0),
            "out_linear": out_lin0,
            "steer": torch.zeros(b, t_len, 4, lh, lw),
            "steer_grid": torch.zeros(b, t_len, 4, lh, lw),
        }
        crit0 = LiteCompositeLoss(
            gt_weight=0.0,
            teacher_weight=1.0,
            alt_strobe_weight=0.0,
            alt_strobe_hf_boost=2.0,
            karis_hdr=True,
            hdr_weight=0.5,
            alias_boost=1.0,
            alias_thr=0.08,
        )
        m0 = crit0(student0, lr_mv, exp, gt_linear=None, teacher=teacher, lr_color=lr_color)
        self.assertNotIn("t_alt_strobe", m0)
        self.assertTrue(torch.isfinite(m0["loss"]))

    def test_teacher_branch_alt_strobe_zero_on_smooth(self) -> None:
        torch.manual_seed(6)
        b, t_len, c, h, w = 1, 6, 3, 64, 64
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h), torch.linspace(0.0, 1.0, w), indexing="ij"
        )
        ramp = (0.5 * (xx + yy)).view(1, 1, 1, h, w).expand(b, t_len, c, h, w).clone()
        pred_lin = ramp.clone().requires_grad_(True)
        student = {"out_mulaw": apply_mulaw(pred_lin), "out_linear": pred_lin}
        teacher = {"out_mulaw": apply_mulaw(ramp), "out_linear": ramp}
        exp = torch.ones(b, t_len)
        lr_mv = torch.zeros(b, t_len, 2, h // 2, w // 2)
        crit = LiteCompositeLoss(
            gt_weight=0.0,
            teacher_weight=1.0,
            alt_strobe_weight=0.2,
            alt_strobe_hf_boost=2.0,
            karis_hdr=True,
            hdr_weight=0.5,
            alias_boost=1.5,
            alias_thr=0.08,
        )
        m = crit(student, lr_mv, exp, gt_linear=None, teacher=teacher)
        self.assertIn("t_alt_strobe", m)
        self.assertTrue(torch.isfinite(m["loss"]))
        self.assertLess(float(m["t_alt_strobe"]), 0.05)

    def test_hard_overlays_all_kinds_finite_hdr(self) -> None:
        from datasets import PLATE_OVERLAY_KINDS, _apply_plate_overlay_seq
        canvas = np.random.default_rng(3).uniform(0.0, 0.4, size=(6, 128, 128, 3)).astype(np.float32)
        for i, kind in enumerate(HARD_OVERLAY_KINDS):
            if kind in PLATE_OVERLAY_KINDS:
                out, meta = _apply_plate_overlay_seq(canvas, random.Random(100 + i), kind=kind)
                self.assertEqual(meta["kind"], kind)
                self.assertGreater(meta["w"], 0)
                self.assertGreater(meta["h"], 0)
                self.assertGreater(float(out.max()), 1.0, f"{kind} peak too low")
            else:
                out = _apply_hard_overlay_seq(canvas, random.Random(100 + i), kind=kind)
                peak = float(out.max())
                self.assertGreater(peak, 2.0, f"{kind} peak too low: {peak}")
                if kind in ("firefly_glints", "sparks_muzzle"):
                    self.assertGreater(peak, 3.0, f"{kind} peak too low: {peak}")
            self.assertEqual(out.shape, canvas.shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertGreater(float(np.abs(out - canvas).max()), 0.0)
        with self.assertRaises(ValueError):
            _apply_hard_overlay_seq(canvas, random.Random(0), kind="not_a_real_kind")

    def test_train_lite_new_flags_default_neutral(self) -> None:
        parser = train_lite.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.alt_strobe_weight, 0.0)
        self.assertEqual(args.alt_strobe_hf_boost, 2.0)
        self.assertFalse(args.karis_hdr)
        self.assertEqual(args.alias_boost, 1.0)
        self.assertEqual(args.alias_thr, 0.08)
        self.assertEqual(args.hard_overlay_prob, 0.0)
        self.assertEqual(args.exposure_pop_prob, 0.0)
        self.assertFalse(args.perf_heavy)
        self.assertEqual(args.val_ratio, 1.5)
        self.assertEqual(args.ratio_mix, "default")
        self.assertTrue(args.balance_sources)
        self.assertEqual(args.aux_exclude_prefix, [])
        self.assertIsNone(args.gt_alt_strobe_weight)

        args_on = parser.parse_args([
            "--alt-strobe-weight", "0.3",
            "--alt-strobe-hf-boost", "3.0",
            "--karis-hdr",
            "--alias-boost", "1.7",
            "--alias-thr", "0.1",
            "--hard-overlay-prob", "0.25",
            "--exposure-pop-prob", "0.2",
            "--perf-heavy",
            "--val-ratio", "2.0",
        ])
        self.assertEqual(args_on.alt_strobe_weight, 0.3)
        self.assertEqual(args_on.alt_strobe_hf_boost, 3.0)
        self.assertTrue(args_on.karis_hdr)
        self.assertEqual(args_on.alias_boost, 1.7)
        self.assertEqual(args_on.alias_thr, 0.1)
        self.assertEqual(args_on.hard_overlay_prob, 0.25)
        self.assertEqual(args_on.exposure_pop_prob, 0.2)
        self.assertTrue(args_on.perf_heavy)
        self.assertEqual(args_on.val_ratio, 2.0)


def _close_s2r_mmaps(ds) -> None:
    """Release Windows memmap file handles so TemporaryDirectory cleanup succeeds."""
    for sc in getattr(ds, "scenes", []):
        for key in ("rgb", "mv_px", "inv_depth"):
            mm = getattr(sc.get(key), "_mmap", None)
            if mm is not None:
                mm.close()
        for k, arr in (sc.get("tiles") or {}).items():
            if k != "tile":
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    mm.close()


def _write_s2r_scene(scene_dir: Path, frames: int = 4, hw: int = 64) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.05, 0.8, (frames, hw, hw, 3)).astype(np.float16)
    mv = rng.uniform(-1.0, 1.0, (frames, hw, hw, 2)).astype(np.float16)
    dep = rng.uniform(0.1, 1.0, (frames, hw, hw)).astype(np.float16)
    np.save(scene_dir / "rgb.npy", rgb)
    np.save(scene_dir / "mv_px.npy", mv)
    np.save(scene_dir / "inv_depth.npy", dep)


def _write_rendered_manifest(
    root: Path,
    clips,
    write_frames: bool = False,
    frame_val=None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    metas = []
    for i, (cdir, frames, source) in enumerate(clips):
        metas.append({
            "clip": i, "dir": cdir, "frames": frames,
            "gt_hw": [32, 32], "lr_hw": [16, 16], "source": source,
        })
        if write_frames:
            d = root / cdir
            d.mkdir(parents=True, exist_ok=True)
            for f in range(frames):
                val = float(frame_val(f)) if frame_val is not None else 0.25
                np.savez(
                    d / f"f{f:02d}.npz",
                    lr_color=np.full((16, 16, 3), 0.1, dtype=np.float32),
                    lr_depth=np.full((16, 16), 0.5, dtype=np.float32),
                    lr_mv=np.zeros((16, 16, 2), dtype=np.float32),
                    gt_color=np.full((32, 32, 3), val, dtype=np.float32),
                    jitter=np.zeros(2, dtype=np.float32),
                )
    (root / "manifest.json").write_text(json.dumps({"clips": metas}), encoding="utf-8")


class _FixedRng:
    """Deterministic RNG stub that forces `_sample_clip` to pick the last temporal window."""

    def randrange(self, start, stop=None, step=1):
        return start

    def random(self):
        return 0.9

    def uniform(self, a, b):
        return 1.0

    def randint(self, a, b):
        return b


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestRun14RecipeFixes(unittest.TestCase):
    def test_ratio_mix_and_ratio1_geometry(self) -> None:
        parser = train_lite.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(ratios_for_args(args), RATIO_MIXES["default"])
        self.assertEqual(ratios_for_args(parser.parse_args(["--perf-heavy"])), RATIO_MIXES["perf_heavy"])
        self.assertEqual(ratios_for_args(parser.parse_args(["--ratio-mix", "balanced"])), RATIO_MIXES["balanced"])
        # Explicit --ratio-mix wins over the --perf-heavy alias.
        explicit = parser.parse_args(["--ratio-mix", "balanced", "--perf-heavy"])
        self.assertEqual(ratios_for_args(explicit), RATIO_MIXES["balanced"])
        extra = parser.parse_args([
            "--no-balance-sources", "--aux-exclude-prefix", "arm_nss",
            "--gt-alt-strobe-weight", "0.2",
        ])
        self.assertFalse(extra.balance_sources)
        self.assertEqual(extra.aux_exclude_prefix, ["arm_nss"])
        self.assertEqual(extra.gt_alt_strobe_weight, 0.2)

        self.assertEqual(_lr_hw_for_ratio(256, 256, 1.0), (256, 256))
        self.assertEqual(_lr_hw_for_ratio(256, 256, 2.0), (128, 128))
        for ratio in RATIO_MIXES["balanced"]:
            lh, lw = _lr_hw_for_ratio(256, 256, ratio)
            self.assertGreaterEqual(lh, 32)
            self.assertLessEqual(lh, 256)
            self.assertEqual(lh, lw)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_s2r_scene(root / "train" / "scene_0_FM")
            ds = S2RHDRSequenceDataset(
                root, split="train", seq_len=2, crop_hw=(32, 32), ratios=(1.0,),
                static_prob=0.0, seed=3,
            )
            item = ds._sample_one(1.0)
            self.assertEqual(tuple(item["lr_color"].shape), (2, 3, 32, 32))
            self.assertEqual(item["out_hw"], (32, 32))
            self.assertTrue(torch.isfinite(item["gt_color"]).all())

            if importlib.util.find_spec("PIL") is not None:
                from PIL import Image
                sroot = root / "spring"
                fdir = sroot / "train" / "seq0" / "frame_left"
                fdir.mkdir(parents=True)
                img = np.random.default_rng(0).uniform(0, 0.8, (64, 64, 3))
                for i in range(4):
                    Image.fromarray((img * 255).astype(np.uint8)).save(fdir / f"frame_left_{i + 1:04d}.png")
                sds = SpringSequenceDataset(
                    sroot, seq_len=2, crop_hw=(32, 32), ratios=(1.0,),
                    samples_per_epoch=4, static_prob=0.0, seed=3,
                )
                sit = sds._sample_one(1.0)
                self.assertEqual(tuple(sit["lr_color"].shape), (2, 3, 32, 32))
                self.assertTrue(torch.isfinite(sit["gt_color"]).all())
            _close_s2r_mmaps(ds)

    def test_worker_pid_rng_reseed_unique(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_rendered_manifest(root / "rendered", [("clip_0000", 4, "seqA")], write_frames=False)
            rds = RenderedClipDataset(
                root / "rendered", seq_len=2, crop_hw=(16, 16), preload=False,
                static_prob=0.0, seed=7,
            )
            fdir = root / "spring" / "train" / "seq0" / "frame_left"
            fdir.mkdir(parents=True)
            for i in range(4):
                (fdir / f"frame_left_{i + 1:04d}.png").write_bytes(b"")
            sds = SpringSequenceDataset(
                root / "spring", seq_len=2, crop_hw=(32, 32), ratios=(1.0,),
                samples_per_epoch=4, seed=7,
            )
            for ds in (rds, sds):
                with patch("os.getpid", return_value=101):
                    ds._ensure_worker_rng()
                    a = [ds.rng.random() for _ in range(3)]
                with patch("os.getpid", return_value=202):
                    ds._ensure_worker_rng()
                    b = [ds.rng.random() for _ in range(3)]
                self.assertNotEqual(a, b)
                # Same PID must not reseed mid-stream.
                with patch("os.getpid", return_value=202):
                    ds._ensure_worker_rng()
                ref = random.Random(ds._base_seed ^ (202 * 2654435761))
                for _ in range(3):
                    ref.random()
                self.assertEqual(ds.rng.random(), ref.random())

    def test_rendered_long_clip_lazy_loads_without_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_rendered_manifest(
                root, [("clip_0000", 28, "seqA"), ("clip_0001", 4, "seqA")],
                write_frames=True, frame_val=lambda f: (f + 1) / 28.0,
            )
            ds = RenderedClipDataset(
                root, seq_len=4, crop_hw=(16, 16), preload=True,
                max_preload_frames=24, static_prob=0.0, seed=0,
            )
            self.assertIsNone(ds._cache[0])
            self.assertEqual(len(ds._cache[1]), 4)
            ds._pid = os.getpid()
            ds.rng = _FixedRng()
            out = ds._sample_clip(0)
            self.assertEqual(tuple(out["gt_color"].shape), (4, 3, 16, 16))
            # Forced start=24 -> frames 24..27, proving frames beyond max_preload_frames load.
            self.assertGreater(float(out["gt_color"].mean()), 0.9)

    def test_source_balanced_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s2r = root / "s2r"
            for name in ("scene_0_FM", "scene_1_FM", "scene_500_FM"):
                _write_s2r_scene(s2r / "train" / name)
            ds = S2RHDRSequenceDataset(
                s2r, split="train", seq_len=2, crop_hw=(32, 32), ratios=(1.0,),
                static_prob=0.0, balance_sources=True, seed=11,
            )
            self.assertEqual(len(ds.scene_groups), 2)
            names = [ds._pick_scene()["name"] for _ in range(2000)]
            frac_b = sum(n == "scene_500_FM" for n in names) / len(names)
            self.assertGreater(frac_b, 0.42)
            self.assertLess(frac_b, 0.58)

            ds_un = S2RHDRSequenceDataset(
                s2r, split="train", seq_len=2, crop_hw=(32, 32), ratios=(1.0,),
                static_prob=0.0, balance_sources=False, seed=11,
            )
            self.assertEqual(len(ds_un.scene_groups), 1)
            names = [ds_un._pick_scene()["name"] for _ in range(2000)]
            frac_un = sum(n == "scene_500_FM" for n in names) / len(names)
            self.assertGreater(frac_un, 0.26)
            self.assertLess(frac_un, 0.41)
            _close_s2r_mmaps(ds)
            _close_s2r_mmaps(ds_un)

            rroot = root / "rendered"
            _write_rendered_manifest(rroot, [
                ("clip_0000", 4, "seqA"), ("clip_0001", 4, "seqA"),
                ("clip_0002", 4, "seqA"), ("clip_0003", 4, "seqB"),
            ])
            rds = RenderedClipDataset(
                rroot, seq_len=2, crop_hw=(16, 16), preload=False,
                static_prob=0.0, balance_sources=True, seed=11,
            )
            picks = [rds._pick_clip(rds.clip_groups) for _ in range(2000)]
            frac_rb = sum(p == 3 for p in picks) / len(picks)
            self.assertGreater(frac_rb, 0.42)
            self.assertLess(frac_rb, 0.58)
            rds_un = RenderedClipDataset(
                rroot, seq_len=2, crop_hw=(16, 16), preload=False,
                static_prob=0.0, balance_sources=False, seed=11,
            )
            picks = [rds_un._pick_clip(rds_un.clip_groups) for _ in range(2000)]
            frac_ru = sum(p == 3 for p in picks) / len(picks)
            self.assertGreater(frac_ru, 0.18)
            self.assertLess(frac_ru, 0.32)
            rds_ex = RenderedClipDataset(
                rroot, seq_len=2, crop_hw=(16, 16), preload=False,
                static_prob=0.0, exclude_prefixes=("seqB",),
            )
            self.assertEqual(len(rds_ex.clips), 3)
            with self.assertRaises(FileNotFoundError):
                RenderedClipDataset(
                    rroot, seq_len=2, crop_hw=(16, 16), preload=False,
                    static_prob=0.0, exclude_prefixes=("seqA", "seqB"),
                )

    def test_gt_alt_strobe_scaling(self) -> None:
        torch.manual_seed(0)
        b, t_len, c, h, w = 1, 6, 3, 32, 32
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h), torch.linspace(0.0, 1.0, w), indexing="ij"
        )
        ramp = (0.4 * (xx + yy)).view(1, 1, 1, h, w).expand(b, t_len, c, h, w).clone()
        pred = ramp.clone()
        sign = torch.tensor([0.35 if t % 2 else -0.35 for t in range(t_len)]).view(1, t_len, 1, 1, 1)
        pred[:, :, :, 8:24, 8:24] = (pred[:, :, :, 8:24, 8:24] + sign).clamp(0.0, 1.0)
        exp = torch.ones(b, t_len)
        lr_mv = torch.zeros(b, t_len, 2, h // 2, w // 2)
        student = {"out_mulaw": apply_mulaw(pred), "out_linear": pred}

        def run(gt_weight: float, alt_strobe_weight: float, gt_alt_strobe_weight=None) -> dict:
            crit = LiteCompositeLoss(
                gt_weight=gt_weight,
                teacher_weight=0.0,
                edge_weight=0.0,
                temporal_weight=0.0,
                hdr_weight=0.0,
                alt_strobe_weight=alt_strobe_weight,
                alt_strobe_hf_boost=2.0,
                gt_alt_strobe_weight=gt_alt_strobe_weight,
                spatial_skip_frames=0,
                warmup_skip_frames=1,
            )
            return crit(student, lr_mv, exp, gt_linear=ramp)

        base1 = run(1.0, 0.0)
        m1 = run(1.0, 0.5)
        self.assertNotIn("gt_alt_strobe", base1)
        self.assertIn("gt_alt_strobe", m1)
        l_alt = float(m1["gt_alt_strobe"])
        self.assertGreater(l_alt, 0.01)
        # Inside l_gt: gt_weight scales alt_strobe_weight * l_gt_alt.
        diff1 = float(m1["loss"] - base1["loss"])
        self.assertAlmostEqual(diff1, 0.5 * l_alt, delta=1e-4)
        base2 = run(2.0, 0.0)
        m2 = run(2.0, 0.5)
        diff2 = float(m2["loss"] - base2["loss"])
        self.assertAlmostEqual(diff2, 2.0 * 0.5 * l_alt, delta=2e-4)

        # gt_weight == 0: alt_strobe_weight alone contributes nothing.
        m0 = run(0.0, 0.5)
        self.assertNotIn("gt_alt_strobe", m0)
        self.assertEqual(float(m0["loss"]), 0.0)
        # Explicit gt_alt_strobe_weight adds directly to total even with gt_weight == 0.
        me = run(0.0, 0.0, 0.3)
        self.assertIn("gt_alt_strobe", me)
        self.assertAlmostEqual(float(me["loss"]), 0.3 * float(me["gt_alt_strobe"]), delta=1e-5)
        # Explicit gt_alt_strobe_weight overrides (does not double-count) alt_strobe_weight on GT.
        mb = run(1.0, 0.5, 0.25)
        diff_b = float(mb["loss"] - base1["loss"])
        self.assertAlmostEqual(diff_b, 0.25 * l_alt, delta=1e-4)
        # Explicit 0.0 disables GT alt-strobe even when gt_weight > 0 and alt_strobe_weight > 0.
        m_off = run(1.0, 0.5, 0.0)
        self.assertNotIn("gt_alt_strobe", m_off)
        self.assertAlmostEqual(float(m_off["loss"]), float(base1["loss"]), delta=1e-6)


if __name__ == "__main__":
    unittest.main()
