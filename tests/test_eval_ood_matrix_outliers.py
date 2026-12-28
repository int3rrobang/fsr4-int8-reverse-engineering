#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for `eval_ood_matrix.py` telemetry outlier helpers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "provider" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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


if __name__ == "__main__":
    unittest.main()
