#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for autoresearch/eval.py correctness and verdict gates."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "autoresearch"))

import eval as ev  # noqa: E402


class TestEvalGates(unittest.TestCase):
    def test_normalize_track_and_default_psnr(self):
        self.assertEqual(ev._normalize_track("EXACT"), "EXACT")
        self.assertEqual(ev._normalize_track("INEXACT"), "INEXACT")
        self.assertEqual(ev._normalize_track("APPROXIMATE"), "APPROXIMATE")
        self.assertEqual(ev._normalize_track("APPROX_FAST"), "APPROXIMATE")
        with self.assertRaises(ValueError):
            ev._normalize_track("BOGUS")
        self.assertEqual(ev._default_min_psnr("INEXACT"), 50.0)
        self.assertEqual(ev._default_min_psnr("APPROXIMATE"), 40.0)

    def test_fixture_correctness_exact(self):
        ok, mism = ev._fixture_correctness({"correctness": {"mismatch_bytes": 0}}, "EXACT", 50.0)
        self.assertTrue(ok)
        self.assertEqual(mism, 0)

        ok, mism = ev._fixture_correctness({"correctness": {"mismatch_bytes": 1}}, "EXACT", 50.0)
        self.assertFalse(ok)
        self.assertEqual(mism, 1)

    def test_fixture_correctness_inexact_boundaries(self):
        base = {
            "mismatch_bytes": 50,
            "psnr_db": 50.0,
            "max_abs_i8": 2,
            "hist_gt4": 0,
            "signed_bias": 0.05,
            "hist_d2": 5,
            "total_bytes": 1000,  # 0.005 exact boundary
        }
        ok, _ = ev._fixture_correctness({"correctness": base}, "INEXACT", 50.0)
        self.assertTrue(ok)

        for delta in (
            {"psnr_db": 49.99},
            {"max_abs_i8": 3},
            {"hist_gt4": 1},
            {"signed_bias": -0.051},
            {"hist_d2": 6},  # 0.006 > 0.005
        ):
            c = dict(base)
            c.update(delta)
            ok, _ = ev._fixture_correctness({"correctness": c}, "INEXACT", 50.0)
            self.assertFalse(ok, f"INEXACT should fail on {delta}")

    def test_fixture_correctness_approximate_boundaries(self):
        base = {"mismatch_bytes": 500, "psnr_db": 40.0, "signed_bias": -0.5}
        ok, _ = ev._fixture_correctness({"correctness": base}, "APPROXIMATE", 40.0)
        self.assertTrue(ok)

        for delta in ({"psnr_db": 39.99}, {"signed_bias": 0.51}):
            c = dict(base)
            c.update(delta)
            ok, _ = ev._fixture_correctness({"correctness": c}, "APPROXIMATE", 40.0)
            self.assertFalse(ok, f"APPROXIMATE should fail on {delta}")

    def test_verdict_transitions(self):
        self.assertEqual(ev._verdict({}, "EXACT", 50.0, False, False, True), "BASELINE_PROFILE")
        self.assertEqual(ev._verdict({}, "EXACT", 50.0, True, False, False), "REJECT_INCORRECT")
        self.assertEqual(ev._verdict({}, "EXACT", 50.0, True, True, True), "PASS_CORRECTNESS_ONLY")

        # EXACT & INEXACT: >= 1.0% and paired_t <= -2.5
        fast = {"ab_summary": {"speedup_pct": 1.2, "paired_t_stat": -3.1}}
        self.assertEqual(ev._verdict(fast, "EXACT", 50.0, True, False, True), "KEEP_EXACT")
        self.assertEqual(ev._verdict(fast, "INEXACT", 50.0, True, False, True), "KEEP_INEXACT")
        # APPROXIMATE requires >= 5.0%
        self.assertEqual(ev._verdict(fast, "APPROXIMATE", 40.0, True, False, True), "REJECT_NOISE")

        approx_fast = {"ab_summary": {"speedup_pct": 5.0, "paired_t_stat": -2.5}}
        self.assertEqual(ev._verdict(approx_fast, "APPROXIMATE", 40.0, True, False, True), "KEEP_APPROX")

        slower = {"ab_summary": {"speedup_pct": -1.5, "paired_t_stat": 3.0}}
        self.assertEqual(ev._verdict(slower, "EXACT", 50.0, True, False, True), "REJECT_SLOWER")

        noisy = {"ab_summary": {"speedup_pct": 10.0, "paired_t_stat": -1.0}}
        self.assertEqual(ev._verdict(noisy, "EXACT", 50.0, True, False, True), "REJECT_NOISE")


if __name__ == "__main__":
    unittest.main()
