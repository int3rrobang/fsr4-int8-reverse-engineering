#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for `subpixel_strobe_probe.py` (no GPU / oracle)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "provider" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import subpixel_strobe_probe as ssp  # noqa: E402


def _inv_mulaw(mu: np.ndarray) -> np.ndarray:
    """Inverse of `zero_mv_ghost_probe._mulaw` (MuLaw -> linear)."""
    return (np.exp(np.asarray(mu, dtype=np.float32) * np.log(151.0)) - 1.0) / 150.0


def _output_axes(ow: int, oh: int) -> tuple[np.ndarray, np.ndarray]:
    ox = np.arange(ow, dtype=np.float32) + 0.5
    oy = np.arange(oh, dtype=np.float32) + 0.5
    return ox, oy


def _full_masks(oh: int, ow: int, frames: int) -> list[dict[str, np.ndarray]]:
    return [
        {r: np.ones((oh, ow), dtype=bool) for r in ssp.ALL_ROIS}
        for _ in range(frames)
    ]


class TestSubpixelStrobeProbe(unittest.TestCase):
    def test_eval_scene_and_masks_shape_and_hdr(self) -> None:
        ow, oh = 256, 144
        ox, oy = _output_axes(ow, oh)
        rgb, masks = ssp._eval_scene(ox, oy, 0, ow, oh)

        self.assertEqual(rgb.shape, (oh, ow, 3))
        self.assertTrue(np.all(np.isfinite(rgb)))
        self.assertTrue(np.all(rgb >= 0.0))

        names = list(ssp.ALL_ROIS)
        self.assertEqual(set(masks), set(names))
        for r in names:
            self.assertTrue(np.any(masks[r]), f"ROI {r} mask is empty")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(
                    np.any(masks[a] & masks[b]),
                    f"ROI masks {a} and {b} overlap",
                )

        for r in ("thin_stripes", "led_matrix", "floor_grate"):
            self.assertGreater(float(rgb[masks[r]].max()), 2.0, f"{r} lacks HDR peak")

    def test_generate_clip_file_sizes_and_mv_sign(self) -> None:
        rw, rh, ow, oh = 128, 72, 256, 144
        frames = 4
        for label, vx, vy in (("static", 0.0, 0.0), ("pan", 0.5, 0.0)):
            with self.subTest(mode=label), tempfile.TemporaryDirectory() as td:
                clip_dir = Path(td)
                ssp.generate_clip(
                    clip_dir, frames=frames, rw=rw, rh=rh, ow=ow, oh=oh, vx=vx, vy=vy
                )
                expected_size = rw * rh * 4
                for f in range(frames):
                    for kind in ("color", "depth", "mv"):
                        p = clip_dir / f"f{f:02d}_{kind}.bin"
                        self.assertTrue(p.is_file(), f"missing {p.name}")
                        self.assertEqual(p.stat().st_size, expected_size, p.name)
                mv = np.fromfile(clip_dir / "f00_mv.bin", dtype=np.float16).reshape(rh, rw, 2)
                if label == "static":
                    self.assertTrue(np.all(mv == 0.0))
                else:
                    np.testing.assert_allclose(
                        mv[..., 0].astype(np.float32), -0.5 / ow, atol=1e-5
                    )
                    np.testing.assert_allclose(
                        mv[..., 1].astype(np.float32), 0.0, atol=1e-5
                    )

    def test_score_outputs_detects_localized_strobe(self) -> None:
        rw, rh, ow, oh = 128, 72, 256, 144
        frames, eval_start = 6, 2
        with tempfile.TemporaryDirectory() as td:
            gt, masks = ssp.generate_clip(
                Path(td), frames=frames, rw=rw, rh=rh, ow=ow, oh=oh
            )

        base = ssp.score_outputs(gt, gt, masks, eval_start=eval_start)
        for r in ssp.ALL_ROIS:
            m = base["rois"][r]
            self.assertAlmostEqual(m["dt_mean"], 0.0, places=5)
            self.assertAlmostEqual(m["dt_p99"], 0.0, places=5)
            self.assertAlmostEqual(m["alt_strobe_mean"], 0.0, places=5)
            self.assertAlmostEqual(m["alt_strobe_p99"], 0.0, places=5)
            self.assertAlmostEqual(m["gt_mae"], 0.0, places=5)
            if r == "bg_flat":
                # v2 guards flat-region GT HF < 1e-4 to 0.0 instead of dividing by noise.
                self.assertEqual(m["gt_hf_ratio"], 0.0)
            else:
                self.assertAlmostEqual(m["gt_hf_ratio"], 1.0, places=3)
        self.assertAlmostEqual(base["worst_alt_p99"], 0.0, places=5)

        pred = [g.copy() for g in gt]
        for f in range(frames):
            pred[f][masks[f]["thin_stripes"]] = 1.0 if (f % 2) else 0.0

        bad = ssp.score_outputs(pred, gt, masks, eval_start=eval_start)
        self.assertGreater(bad["rois"]["thin_stripes"]["alt_strobe_p99"], 0.5)
        self.assertGreater(bad["worst_alt_p99"], 0.5)
        self.assertEqual(bad["rois"]["bg_flat"]["dt_mean"], 0.0)

    def test_score_outputs_pan_constant_ramp_not_strobe(self) -> None:
        ow, oh = 256, 144
        frames, eval_start = 6, 2
        vx, vy = 0.5, 0.0
        ox, oy = _output_axes(ow, oh)
        masks = [
            ssp._eval_scene(ox, oy, f, ow, oh, vx, vy)[1]
            for f in range(frames)
        ]

        xs = np.arange(ow, dtype=np.float32)[None, :]
        ys = np.arange(oh, dtype=np.float32)[:, None]
        pred: list[np.ndarray] = []
        for f in range(frames):
            mu = 0.25 + 0.002 * (xs - vx * f) + 0.001 * ys
            lin = _inv_mulaw(np.broadcast_to(mu, (oh, ow)))
            pred.append(np.stack([lin, lin, lin], axis=-1).astype(np.float32))

        mv = np.full((oh, ow, 2), [-vx / ow, -vy / oh], dtype=np.float16).astype(np.float32)
        res = ssp.score_outputs(pred, pred, masks, eval_start=eval_start, mv_uv=mv)
        for r in ssp.ALL_ROIS:
            self.assertLess(res["rois"][r]["dt_mean"], 1e-4, r)
            self.assertLess(res["rois"][r]["alt_strobe_mean"], 1e-4, r)

    def test_score_outputs_distinguishes_ramp_from_strobe(self) -> None:
        oh, ow = 16, 16
        masks = _full_masks(oh, ow, 4)

        # MuLaw-domain linear ramp 0 -> 0.2 -> 0.4 -> 0.6: alt ~ 0, dt > 0.
        ramp: list[np.ndarray] = []
        for f in range(4):
            lin = float(_inv_mulaw(np.float32(0.2 * f)))
            ramp.append(np.full((oh, ow, 3), lin, dtype=np.float32))
        ramp_res = ssp.score_outputs(ramp, ramp, masks, eval_start=2)
        self.assertLess(ramp_res["hard_alt_p99_mean"], 1e-5)
        self.assertLess(ramp_res["rois"]["bg_flat"]["alt_strobe_mean"], 1e-5)
        self.assertGreater(ramp_res["rois"]["bg_flat"]["dt_mean"], 0.05)

        # Alternating 0 <-> 1 strobe: alt ~ 1.0.
        strobe = [
            np.full((oh, ow, 3), 1.0 if (f % 2) else 0.0, dtype=np.float32)
            for f in range(4)
        ]
        strobe_res = ssp.score_outputs(strobe, strobe, masks, eval_start=2)
        self.assertGreater(strobe_res["worst_alt_p99"], 0.9)

    def test_parse_size_and_validation(self) -> None:
        self.assertEqual(ssp._parse_size("960x540"), (960, 540))
        with self.assertRaises(ValueError):
            ssp._parse_size("961x540")
        with self.assertRaises(ValueError):
            ssp._parse_size("0x540")
        with self.assertRaises(ValueError):
            ssp.generate_clip(Path("."), frames=4, rw=129, rh=72, ow=256, oh=144)

        oh, ow = 16, 16
        frames = [np.zeros((oh, ow, 3), dtype=np.float32) for _ in range(4)]
        masks = _full_masks(oh, ow, 4)
        with self.assertRaises(ValueError):
            ssp.score_outputs(frames, frames, masks, eval_start=1)
        with self.assertRaises(ValueError):
            ssp.score_outputs(frames, frames, masks, eval_start=4)

    def test_cache_key_sensitivity(self) -> None:
        base = dict(
            dll_sha="deadbeef",
            env_map={"FSR411_FOO": "1"},
            render=(960, 540),
            output=(1920, 1080),
            frames=24,
            eval_start=8,
            mode="both",
            pan_vx=0.35,
            pan_vy=0.0,
        )
        k0 = ssp._cache_key(**base)
        self.assertEqual(k0, ssp._cache_key(**base))

        variants = {
            "mode": dict(base, mode="static"),
            "pan_vx": dict(base, pan_vx=0.5),
            "env": dict(base, env_map={"FSR411_FOO": "0"}),
            "render": dict(base, render=(1280, 720)),
        }
        keys = {k0}
        for name, kw in variants.items():
            k = ssp._cache_key(**kw)
            self.assertNotEqual(k, k0, name)
            keys.add(k)
        self.assertEqual(len(keys), 5)


if __name__ == "__main__":
    unittest.main()
