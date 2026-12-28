# SPDX-License-Identifier: MIT
"""CPU unit tests for run12 training upgrades (losses, overlays, CLI defaults)."""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

try:
    import torch

    from datasets import HARD_OVERLAY_KINDS, _apply_hard_overlay_seq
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

    def test_hard_overlays_all_5_kinds_finite_hdr(self) -> None:
        canvas = np.random.default_rng(3).uniform(0.0, 0.4, size=(6, 128, 128, 3)).astype(np.float32)
        for i, kind in enumerate(HARD_OVERLAY_KINDS):
            out = _apply_hard_overlay_seq(canvas, random.Random(100 + i), kind=kind)
            self.assertEqual(out.shape, canvas.shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertGreater(float(np.abs(out - canvas).max()), 0.0)
            peak = float(out.max())
            self.assertGreater(peak, 2.0, f"{kind} peak too low: {peak}")
            if kind in ("firefly_glints", "sparks_muzzle"):
                self.assertGreater(peak, 5.0, f"{kind} peak too low: {peak}")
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


if __name__ == "__main__":
    unittest.main()
