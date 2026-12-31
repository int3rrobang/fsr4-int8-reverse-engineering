#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for `eval_ood_matrix.py` telemetry outlier helpers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import eval_ood_matrix as eom  # noqa: E402


class TestEvalOodMatrixOutliers(unittest.TestCase):
    def test_flip_stats_percentiles_and_nonfinite(self) -> None:
        err = np.full((100, 100), 0.02, dtype=np.float32)
        # ~1.1% hot region (110 px) so the 99th percentile lands in the hot tail.
        err[:11, :10] = 0.8
        mean, p99, p995 = eom._flip_stats(err)
        self.assertLess(mean, 0.05)
        self.assertGreater(p99, 0.7)
        self.assertGreaterEqual(p995, p99)
        self.assertAlmostEqual(mean, float(err.mean()), places=6)

        dirty = np.full((20, 20), 0.5, dtype=np.float32)
        dirty[0, 0] = np.nan
        dirty[0, 1] = np.inf
        dirty[0, 2] = -np.inf
        m2, p99_2, p995_2 = eom._flip_stats(dirty)
        self.assertTrue(np.isfinite(m2) and np.isfinite(p99_2) and np.isfinite(p995_2))
        self.assertAlmostEqual(m2, 0.5, places=6)
        self.assertAlmostEqual(p99_2, 0.5, places=6)
        self.assertAlmostEqual(p995_2, 0.5, places=6)

    def test_temporal_outliers_unwarped_strobe_vs_ramp(self) -> None:
        h, w = 100, 100
        ramp = [
            np.full((h, w, 3), 0.2 + 0.01 * f, dtype=np.float32)
            for f in range(8)
        ]
        r = eom._compute_temporal_outliers(ramp, None)
        self.assertIsNotNone(r["alt_strobe_p99"])
        self.assertAlmostEqual(float(r["alt_strobe_p99"]), 0.0, places=6)
        self.assertGreater(float(r["d_temp_p99"]), 0.0)

        base = np.full((h, w, 3), 0.5, dtype=np.float32)
        strobe = [base.copy() for _ in range(8)]
        # 2% of pixels (first 2 rows) alternate 0 <-> 1 every frame.
        for f in range(8):
            strobe[f][:2, :, :] = float(f % 2)
        s = eom._compute_temporal_outliers(strobe, None)
        self.assertGreater(float(s["alt_strobe_p99"]), 0.5)
        self.assertLess(float(s["d_temp_settled"]), 0.05)

    def test_temporal_outliers_warped_pan_exact_zero(self) -> None:
        oh, ow = 48, 64
        vx = 0.5
        ys, xs = np.mgrid[0:oh, 0:ow].astype(np.float32)
        ch = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        frames = [
            (
                0.1
                + 0.001 * (xs - f * vx)[..., None] * ch
                + 0.0005 * ys[..., None]
            ).astype(np.float32)
            for f in range(8)
        ]
        mv = np.zeros((oh, ow, 2), dtype=np.float16)
        mv[..., 0] = np.float16(-vx / ow)
        mvs = [mv.astype(np.float32) for _ in range(8)]

        out = eom._compute_temporal_outliers(frames, mvs)
        self.assertLess(float(out["t_mae_mean"]), 1e-4)
        self.assertLess(float(out["t_mae_p99"]), 1e-4)
        self.assertLess(float(out["alt_strobe_warped_p99"]), 1e-4)
        self.assertGreater(float(out["d_temp_settled"]), 0.0)

    def test_temporal_outliers_short_sequence_returns_none(self) -> None:
        frames = [np.zeros((8, 8, 3), dtype=np.float32) for _ in range(2)]
        out = eom._compute_temporal_outliers(frames, None)
        self.assertTrue(out)
        self.assertTrue(all(v is None for v in out.values()))

    def test_load_clip_mv_upsampled_missing_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(eom._load_clip_mv_upsampled(Path(td), 3, 8, 8, 16, 16))

    def test_eval_pair_flip_locks_parameters_and_supports_legacy_mock(self) -> None:
        class _ParamFlip:
            def __init__(self):
                self.calls = []

            def evaluate(self, ref, test, mode, applyMagma=False, parameters=None):
                self.calls.append((mode, applyMagma, parameters))
                diff = np.abs(
                    np.asarray(ref, dtype=np.float32) - np.asarray(test, dtype=np.float32)
                )
                return diff.mean(axis=-1), float(diff.mean()), parameters or {}

        class _LegacyFlip:
            def __init__(self):
                self.calls = []

            def evaluate(self, ref, test, mode, applyMagma=False):
                self.calls.append((mode, applyMagma))
                diff = np.abs(
                    np.asarray(ref, dtype=np.float32) - np.asarray(test, dtype=np.float32)
                )
                return diff.mean(axis=-1), float(diff.mean()), {}

        ref = np.full((4, 4, 3), 0.5, dtype=np.float32)
        cand = np.full((4, 4, 3), 0.4, dtype=np.float32)
        params = {"startExposure": -1.0, "stopExposure": 2.0}
        pf = _ParamFlip()
        mean, p99, _ = eom._eval_pair_flip(pf, ref, cand, 0, parameters=params)
        self.assertAlmostEqual(mean, 0.1, places=6)
        self.assertEqual(pf.calls[0], ("HDR", False, params))

        # LDR is evaluated without HDR exposure parameters.
        eom._eval_pair_flip(pf, ref, cand, 2, parameters=params)
        self.assertEqual(pf.calls[1], ("LDR", False, None))

        # PQ is decoded to linear HDR and receives the locked stop range.
        pf.calls.clear()
        eom._eval_pair_flip(pf, np.full((4, 4, 3), 0.5, np.float32),
                            np.full((4, 4, 3), 0.45, np.float32), 3, parameters=params)
        self.assertEqual(pf.calls[0], ("HDR", False, params))

        # Old-style mock without `parameters` still works via clean fallback.
        lf = _LegacyFlip()
        mean2, _, _ = eom._eval_pair_flip(lf, ref, cand, 0, parameters=params)
        self.assertAlmostEqual(mean2, 0.1, places=6)
        self.assertEqual(lf.calls[0], ("HDR", False))

    def test_pu21_clip_stats_linear_srgb_and_pq(self) -> None:
        lin_ref = [np.full((8, 8, 3), 0.5, dtype=np.float32)]
        lin_cand = [np.full((8, 8, 3), 0.45, dtype=np.float32)]
        st = eom._pu21_clip_stats(lin_cand, lin_ref, 0)
        self.assertLess(st["pu21_bias_mean"], 0.0)
        self.assertLess(st["pu21_psnr_db"], 99.0)
        self.assertIn("chroma_bias_rg", st)

        # Multi-frame clips average per-frame statistics.
        st_multi = eom._pu21_clip_stats(lin_cand * 2, lin_ref * 2, 0)
        self.assertAlmostEqual(st_multi["pu21_bias_mean"], st["pu21_bias_mean"], places=9)

        srgb_ref = [np.full((8, 8, 3), 0.5, dtype=np.float32)]
        srgb_cand = [np.full((8, 8, 3), 0.45, dtype=np.float32)]
        st_srgb = eom._pu21_clip_stats(srgb_cand, srgb_ref, 2)
        self.assertLess(st_srgb["pu21_bias_mean"], 0.0)
        self.assertLess(st_srgb["pu21_psnr_db"], 99.0)

        pq_ref = [np.full((8, 8, 3), 0.6, dtype=np.float32)]
        pq_cand = [np.full((8, 8, 3), 0.55, dtype=np.float32)]
        st_pq = eom._pu21_clip_stats(pq_cand, pq_ref, 3)
        self.assertLess(st_pq["pu21_bias_mean"], 0.0)
        self.assertLess(st_pq["pu21_psnr_db"], 99.0)

    def test_attribution_buckets_with_and_without_buffers(self) -> None:
        oh, ow = 8, 8
        err = np.full((oh, ow), 0.1, dtype=np.float32)
        err[0:2, 0:2] = 0.8
        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        depth = np.zeros((oh, ow), dtype=np.float32)
        depth[:, 4:] = 1.0
        prev_depth = depth.copy()
        ref = np.full((oh, ow, 3), 0.2, dtype=np.float32)
        ref[0:2, 0:2] = 2.0

        b = eom._attribution_buckets(err, mv, depth, prev_depth, ref, 0)
        self.assertAlmostEqual(b["highlight"], 0.8, places=6)
        self.assertAlmostEqual(b["static"], float(err.mean()), places=6)
        self.assertIsNotNone(b["depth_edge"])
        self.assertIsNone(b["motion"])
        self.assertIsNone(b["disocc"])

        b2 = eom._attribution_buckets(err, None, None, None, ref, 0)
        self.assertIsNone(b2["static"])
        self.assertIsNone(b2["motion"])
        self.assertIsNone(b2["disocc"])
        self.assertIsNone(b2["depth_edge"])
        self.assertAlmostEqual(b2["highlight"], 0.8, places=6)

        # PQ-decoded reference: 0.6 PQ ~ 1.22 scene-linear (>1 highlight);
        # 0.5 PQ ~ 0.46 (<1, no highlight).
        pq_ref = np.full((oh, ow, 3), 0.5, dtype=np.float32)
        pq_ref[0:2, 0:2] = 0.6
        b3 = eom._attribution_buckets(err, None, None, None, pq_ref, 3)
        self.assertAlmostEqual(b3["highlight"], 0.8, places=6)

    def test_paired_vs_stock_summary(self) -> None:
        results: dict = {"cases": {}}
        base_ref = {"c1": 0.10, "c2": 0.20, "c3": 0.30}
        base_gt = {"c1": 0.12, "c2": 0.22, "c3": 0.32}
        for i, cname in enumerate(("c1", "c2", "c3")):
            stock_m = {
                "vs_ref_flip_mean": base_ref[cname],
                "vs_gt_flip_mean": base_gt[cname],
                "vs_ref_flip_p99": 0.5 + i * 0.1,
                "vs_gt_flip_p99": 0.6 + i * 0.1,
                "pu21_bias_abs_vs_ref": 0.5,
                "pu21_bias_abs_vs_gt": 0.6,
                "vs_ref_psnr_db": 30.0 + i,
                "vs_gt_psnr_db": 29.0 + i,
                "pu21_psnr_vs_ref_db": 30.0 + i * 0.5,
                "pu21_psnr_vs_gt_db": 29.0 + i * 0.5,
            }
            cand_m = dict(
                stock_m,
                vs_ref_flip_mean=base_ref[cname] * 0.9,
                vs_gt_flip_mean=base_gt[cname] * 0.9,
                vs_ref_flip_p99=(0.5 + i * 0.1) * 0.9,
                vs_gt_flip_p99=(0.6 + i * 0.1) * 0.9,
                pu21_bias_abs_vs_ref=0.4,
                pu21_bias_abs_vs_gt=0.5,
                vs_ref_psnr_db=30.5 + i,
                vs_gt_psnr_db=29.5 + i,
                pu21_psnr_vs_ref_db=30.6 + i * 0.5,
                pu21_psnr_vs_gt_db=29.6 + i * 0.5,
            )
            results["cases"][cname] = {"legs": {"stock": stock_m, "cand": cand_m}}

        summary = eom._paired_vs_stock_summary(results, baseline="stock")
        self.assertEqual(set(summary), {"cand"})
        sg = summary["cand"]["vs_gt"]
        sr = summary["cand"]["vs_ref"]
        self.assertEqual(sg["vs_gt_flip_mean"]["verdict"], "improved")
        self.assertEqual(sg["vs_gt_flip_mean"]["n"], 3)
        self.assertLess(sg["vs_gt_flip_mean"]["ci95_high"], 0.0)
        self.assertEqual(sg["vs_gt_flip_p99"]["verdict"], "improved")
        self.assertEqual(sg["pu21_bias_abs_vs_gt"]["verdict"], "improved")
        self.assertEqual(sg["pu21_psnr_vs_gt_db"]["verdict"], "improved")
        self.assertEqual(sr["vs_ref_flip_mean"]["verdict"], "improved")
        self.assertEqual(sr["vs_ref_flip_p99"]["verdict"], "improved")
        self.assertEqual(sr["pu21_bias_abs_vs_ref"]["verdict"], "improved")
        self.assertEqual(sr["pu21_psnr_vs_ref_db"]["verdict"], "improved")
        self.assertNotIn("stock", summary)

        self.assertEqual(eom._paired_vs_stock_summary(results, baseline="nope"), {})
        flipped = eom._paired_vs_stock_summary(results, baseline="cand")
        self.assertEqual(set(flipped), {"stock"})
        self.assertEqual(flipped["stock"]["vs_gt"]["vs_gt_flip_mean"]["verdict"], "regressed")


if __name__ == "__main__":
    unittest.main()
