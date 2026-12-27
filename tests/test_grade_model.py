#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for the objective worst-axis floor grader (`grade_model.py`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "provider" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import grade_model  # noqa: E402


class TestGradeModel(unittest.TestCase):
    def test_exact_reference_earns_S(self) -> None:
        res = grade_model.grade_metrics({
            "exact": True,
            "legacy_passed": 14,
            "motion_hf_ratio": 1.00,
            "idle_shim": 0.00024,
            "real_flip_max": 0.0,
            "fvvdp_jod_min": 10.0,
            "t_mae_ratio": 1.00,
            "real0_flip_di": 0.0,
            "gpu_ms": 19.65,
        })
        self.assertEqual(res["grade"], "S")
        self.assertFalse(res["provisional"])
        self.assertEqual(res["limiting_axes"], [])

    def test_vega_fast_default_earns_A(self) -> None:
        res = grade_model.grade_metrics({
            "exact": False,
            "legacy_passed": 14,
            "motion_hf_ratio": 1.00,
            "idle_shim": 0.00025,
            "real_flip_max": 0.0524,
            "fvvdp_jod_min": 9.93,
            "t_mae_ratio": 1.00,
            "real0_flip_di": 0.049,
            "gpu_ms": 13.18,
        })
        self.assertEqual(res["grade"], "A")
        self.assertFalse(res["provisional"])
        lim_names = {x["axis"] for x in res["limiting_axes"]}
        self.assertIn("exact", lim_names)

    def test_v2_stock_gg_capped_at_B_solely_by_idle_shim_and_promotes_when_fixed(self) -> None:
        base = {
            "exact": False,
            "legacy_passed": 13,
            "motion_hf_ratio": 0.09616 / 0.095379,
            "idle_shim": 0.00063,
            "real_flip_max": 0.1482,
            "fvvdp_jod_min": 9.20,
            "t_mae_ratio": 1.01,
            "real0_flip_di": 0.1859,
            "gpu_ms": 5.94,
        }
        res_stock = grade_model.grade_metrics(base)
        self.assertEqual(res_stock["grade"], "B")
        self.assertFalse(res_stock["provisional"])
        self.assertEqual([x["axis"] for x in res_stock["limiting_axes"]], ["idle_shim"])
        self.assertEqual(res_stock["limiting_axes"][0]["required_for"], "B+")

        # Fixing idle shimmer without losing sharpness promotes cleanly to B+.
        promoted = dict(base, idle_shim=0.00028)
        res_run6 = grade_model.grade_metrics(promoted)
        self.assertEqual(res_run6["grade"], "B+")
        self.assertFalse(res_run6["provisional"])

    def test_motion_blur_caps_grade_at_C_even_with_perfect_shimmer(self) -> None:
        # Mirrors the Wave 2 (5a/5b) Frozen History failure: great shimmer, -21% motion hf.
        res = grade_model.grade_metrics({
            "exact": False,
            "legacy_passed": 13,
            "motion_hf_ratio": 0.075583 / 0.095379,
            "idle_shim": 0.00021,
            "real_flip_max": 0.1520,
            "fvvdp_jod_min": 9.25,
            "t_mae_ratio": 1.00,
            "real0_flip_di": 0.19,
        })
        self.assertEqual(res["grade"], "C")
        self.assertEqual([x["axis"] for x in res["limiting_axes"]], ["motion_hf_ratio"])

    def test_plaster_grain_caps_grade_at_C(self) -> None:
        # Mirrors Wave 1 (run3a/run2c): idle shimmer 0.00120 caps at C.
        res = grade_model.grade_metrics({
            "exact": False,
            "legacy_passed": 13,
            "motion_hf_ratio": 0.99,
            "idle_shim": 0.00120,
            "real_flip_max": 0.15,
            "fvvdp_jod_min": 9.20,
            "t_mae_ratio": 1.09,
            "real0_flip_di": 0.19,
        })
        self.assertEqual(res["grade"], "C")
        self.assertEqual([x["axis"] for x in res["limiting_axes"]], ["idle_shim"])

    def test_hard_failure_forces_D_regardless_of_other_metrics(self) -> None:
        res = grade_model.grade_metrics({
            "exact": True,
            "badexp": 1,
            "legacy_passed": 14,
            "motion_hf_ratio": 1.0,
            "idle_shim": 0.0002,
            "real_flip_max": 0.0,
            "fvvdp_jod_min": 10.0,
            "t_mae_ratio": 1.0,
            "real0_flip_di": 0.0,
        })
        self.assertEqual(res["grade"], "D")
        self.assertFalse(res["provisional"])
        self.assertIn("badexp=1 > 0", res["hard_failures"])

    def test_missing_axes_mark_grade_provisional(self) -> None:
        res = grade_model.grade_metrics({
            "exact": False,
            "legacy_passed": 14,
            "real_flip_max": 0.05,
        })
        self.assertEqual(res["grade"], "A")
        self.assertTrue(res["provisional"])
        self.assertIn("motion_hf_ratio", res["provisional_missing_axes"])
        self.assertIn("idle_shim", res["provisional_missing_axes"])

    def test_extract_from_verify_and_motion_reports(self) -> None:
        verify_rep = {
            "cases": [
                {"name": "std_1080_q", "exact": False, "sanity_passed": True, "badexp": [0, 0], "removed": [False, False]},
                {"name": "real_0", "exact": False, "flip_mean": [0.1482], "flip_disocc": [0.1859], "fvvdp_jod": 9.25, "t_mae": [0.025]},
            ],
            "timings": {"1080p_q": {"name": "1080p_q", "total_ms": 5.9422}},
        }
        motion_rep = {
            "legs": {
                "ref_fp32": {"hf_mean": 0.095379},
                "v2_stock_gg": {"hf_mean": 0.09616},
            }
        }
        m = grade_model.extract_from_verify_report(verify_rep, ref_t_mae=0.02465)
        m.update(grade_model.extract_from_motion_report(motion_rep, "v2_stock_gg"))
        self.assertAlmostEqual(m["real_flip_max"], 0.1482)
        self.assertAlmostEqual(m["real0_flip_di"], 0.1859)
        self.assertAlmostEqual(m["fvvdp_jod_min"], 9.25)
        self.assertAlmostEqual(m["gpu_ms"], 5.9422)
        self.assertGreater(m["motion_hf_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
