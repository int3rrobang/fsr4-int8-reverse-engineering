#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for the objective worst-axis floor grader (`grade_model.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import grade_model  # noqa: E402


def _full_good(**overrides):
    base = {
        "exact": False,
        "legacy_passed": 14,
        "motion_hf_ratio": 1.0,
        "plaster_idle_shim": 0.00025,
        "idle_shim_source": "plaster",
        "real_flip_max": 0.0525,
        "real_flip_p99_max": 0.155,
        "cvvdp_jod_min": 9.79,
        "pu21_bias_abs_max": 0.06,
        "t_mae_ratio": 1.00,
        "disocc_flip_max": 0.0886,
        "depth_edge_flip_max": 0.0564,
        "highlight_flip_max": 0.0535,
    }
    base.update(overrides)
    return base


def _exact_good(**overrides):
    base = {
        "exact": True,
        "legacy_passed": 14,
        "motion_hf_ratio": 1.0,
        "plaster_idle_shim": 0.00024,
        "idle_shim_source": "plaster",
        "real_flip_max": 0.0,
        "real_flip_p99_max": 0.0,
        "cvvdp_jod_min": 10.0,
        "pu21_bias_abs_max": 0.0,
        "t_mae_ratio": 1.0,
        "disocc_flip_max": 0.0,
        "depth_edge_flip_max": 0.0,
        "highlight_flip_max": 0.0,
    }
    base.update(overrides)
    return base


def _stock_table1_b(**overrides):
    base = dict(
        exact=False,
        legacy_passed=13,
        motion_hf_ratio=0.09616 / 0.095379,
        plaster_idle_shim=0.00063,
        real_flip_max=0.1482,
        real_flip_p99_max=0.55,
        cvvdp_jod_min=9.20,
        pu21_bias_abs_max=1.20,
        t_mae_ratio=1.01,
        disocc_flip_max=0.1859,
        depth_edge_flip_max=0.15,
        highlight_flip_max=0.11,
    )
    base.update(overrides)
    return _full_good(**base)


class TestGradeModel(unittest.TestCase):
    def test_exact_reference_earns_S(self) -> None:
        res = grade_model.grade_metrics(_exact_good(gpu_ms=19.65))
        self.assertEqual(res["grade"], "S")
        self.assertFalse(res["provisional"])
        self.assertEqual(res["limiting_axes"], [])
        self.assertEqual(res["rubric_version"], "v2")
        self.assertEqual(res["vdp_backend"], "cvvdp")
        self.assertEqual(res["warnings"], [])

    def test_vega_fast_default_earns_A(self) -> None:
        res = grade_model.grade_metrics(_full_good(gpu_ms=13.18))
        self.assertEqual(res["grade"], "A")
        self.assertFalse(res["provisional"])
        lim_names = {x["axis"] for x in res["limiting_axes"]}
        self.assertIn("exact", lim_names)

    def test_v2_stock_gg_capped_at_B_solely_by_idle_shim_and_promotes_when_fixed(self) -> None:
        base = _stock_table1_b(gpu_ms=5.94)
        res_stock = grade_model.grade_metrics(base)
        self.assertEqual(res_stock["grade"], "B")
        self.assertFalse(res_stock["provisional"])
        self.assertEqual([x["axis"] for x in res_stock["limiting_axes"]], ["idle_shim"])
        self.assertEqual(res_stock["limiting_axes"][0]["required_for"], "B+")

        # Fixing idle shimmer without losing sharpness promotes cleanly to B+.
        promoted = dict(base, plaster_idle_shim=0.00028)
        res_run6 = grade_model.grade_metrics(promoted)
        self.assertEqual(res_run6["grade"], "B+")
        self.assertFalse(res_run6["provisional"])

    def test_motion_blur_caps_grade_at_C_even_with_perfect_shimmer(self) -> None:
        res = grade_model.grade_metrics(_full_good(
            exact=False,
            legacy_passed=13,
            motion_hf_ratio=0.075583 / 0.095379,
            plaster_idle_shim=0.00021,
            real_flip_max=0.1520,
            real_flip_p99_max=0.55,
            cvvdp_jod_min=9.25,
            pu21_bias_abs_max=1.20,
            t_mae_ratio=1.00,
            disocc_flip_max=0.19,
            depth_edge_flip_max=0.15,
            highlight_flip_max=0.11,
        ))
        self.assertEqual(res["grade"], "C")
        self.assertEqual([x["axis"] for x in res["limiting_axes"]], ["motion_hf_ratio"])

    def test_plaster_grain_caps_grade_at_C(self) -> None:
        res = grade_model.grade_metrics(_full_good(
            exact=False,
            legacy_passed=13,
            motion_hf_ratio=0.99,
            plaster_idle_shim=0.00120,
            real_flip_max=0.15,
            real_flip_p99_max=0.55,
            cvvdp_jod_min=9.20,
            pu21_bias_abs_max=1.20,
            t_mae_ratio=1.09,
            disocc_flip_max=0.19,
            depth_edge_flip_max=0.15,
            highlight_flip_max=0.11,
        ))
        self.assertEqual(res["grade"], "C")
        self.assertEqual([x["axis"] for x in res["limiting_axes"]], ["idle_shim"])

    def test_hard_failure_forces_D_regardless_of_other_metrics(self) -> None:
        res = grade_model.grade_metrics(_exact_good(badexp=1))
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
        for axis in (
            "motion_hf_ratio", "idle_shim", "cvvdp_jod_min", "real_flip_p99_max",
            "pu21_bias_abs_max", "disocc_flip_max", "depth_edge_flip_max",
            "highlight_flip_max",
        ):
            self.assertIn(axis, res["provisional_missing_axes"])
            self.assertIn(axis, res["missing_axes"])

    def test_cvvdp_preferred_and_legacy_fvvdp_warned(self) -> None:
        res = grade_model.grade_metrics(_full_good(
            cvvdp_jod_min=9.95, fvvdp_jod_min=8.0
        ))
        self.assertEqual(res["grade"], "A")
        self.assertEqual(res["vdp_backend"], "cvvdp")
        self.assertIn("cvvdp_jod_min", res["axis_grades"])
        self.assertTrue(any("fvvdp_jod_min" in w for w in res["warnings"]))
        self.assertIn("9.95 JOD", res["summary"])

        legacy = _full_good()
        legacy.pop("cvvdp_jod_min")
        legacy["fvvdp_jod_min"] = 9.93
        res_legacy = grade_model.grade_metrics(legacy)
        self.assertEqual(res_legacy["grade"], "A")
        self.assertEqual(res_legacy["vdp_backend"], "fvvdp_legacy")
        self.assertIn("cvvdp_jod_min", res_legacy["axis_grades"])
        self.assertTrue(any("legacy" in w.lower() for w in res_legacy["warnings"]))
        self.assertIn("JOD(legacy)", res_legacy["summary"])

        # Legacy JOD is still graded against the same provisional ladder.
        low = dict(legacy, fvvdp_jod_min=7.5)
        self.assertEqual(grade_model.grade_metrics(low)["grade"], "D")

    def test_idle_shim_source_typing_and_plaster_precedence(self) -> None:
        # Canonical plaster probe passes.
        ok = _full_good()
        res_ok = grade_model.grade_metrics(ok)
        self.assertIn("idle_shim", res_ok["axis_grades"])
        self.assertFalse(res_ok["provisional"])

        # Zero-MV probe passed under the generic idle_shim key is rejected.
        bad = _full_good(idle_shim_source="zero_mv_bg")
        bad.pop("plaster_idle_shim")
        bad["idle_shim"] = 0.00020
        res_bad = grade_model.grade_metrics(bad)
        self.assertNotIn("idle_shim", res_bad["axis_grades"])
        self.assertIn("idle_shim", res_bad["missing_axes"])
        self.assertTrue(res_bad["provisional"])
        self.assertTrue(any("zero_mv_bg" in w for w in res_bad["warnings"]))

        # Canonical plaster_idle_shim wins over a conflicting legacy idle_shim.
        both = _full_good(plaster_idle_shim=0.00024, idle_shim=0.00140)
        res_both = grade_model.grade_metrics(both)
        self.assertEqual(res_both["axis_grades"]["idle_shim"], "S")

        # Legacy idle_shim without source still works but emits a warning.
        legacy = _full_good()
        legacy.pop("plaster_idle_shim")
        legacy.pop("idle_shim_source")
        legacy["idle_shim"] = 0.00024
        res_legacy = grade_model.grade_metrics(legacy)
        self.assertFalse(res_legacy["provisional"])
        self.assertEqual(res_legacy["axis_grades"]["idle_shim"], "S")
        self.assertTrue(any("idle_shim_source" in w for w in res_legacy["warnings"]))

    def test_disocc_axis_precedence_and_legacy_alias(self) -> None:
        # Legacy-only report maps real0_flip_di -> disocc_flip_max with warning.
        legacy = _full_good()
        legacy.pop("disocc_flip_max")
        legacy["real0_flip_di"] = 0.1859
        res = grade_model.grade_metrics(legacy)
        self.assertEqual(res["axis_grades"]["disocc_flip_max"], "B+")
        self.assertTrue(any("real0_flip_di" in w for w in res["warnings"]))

        # New worst-clip axis wins over a bad legacy single-clip number.
        both = _full_good(disocc_flip_max=0.05, real0_flip_di=0.40)
        res2 = grade_model.grade_metrics(both)
        self.assertEqual(res2["axis_grades"]["disocc_flip_max"], "A")
        self.assertTrue(any("disocc_flip_max" in w for w in res2["warnings"]))

    def test_tail_and_attribution_axes_cap_grade(self) -> None:
        cases = [
            ("real_flip_p99_max", 0.90, "C"),
            ("pu21_bias_abs_max", 1.80, "B"),
            ("depth_edge_flip_max", 0.50, "C"),
            ("highlight_flip_max", 0.30, "C"),
            ("highlight_flip_max", 0.14, "B"),
            ("depth_edge_flip_max", 0.20, "B"),
        ]
        for axis, value, expected in cases:
            with self.subTest(axis=axis, value=value):
                res = grade_model.grade_metrics(_full_good(**{axis: value}))
                self.assertEqual(res["grade"], expected)
                self.assertIn(axis, {x["axis"] for x in res["limiting_axes"]})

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
        self.assertAlmostEqual(m["disocc_flip_max"], 0.1859)
        self.assertAlmostEqual(m["fvvdp_jod_min"], 9.25)
        self.assertAlmostEqual(m["gpu_ms"], 5.9422)
        self.assertGreater(m["motion_hf_ratio"], 1.0)

    def test_extract_v2_axes_from_verify_report(self) -> None:
        verify_rep = {
            "cases": [
                {
                    "name": "real_0",
                    "exact": False,
                    "gt_metrics": {
                        "flip_mean": [0.10, 0.12],
                        "flip_p99": [0.30, 0.50],
                        "flip_disocc": [0.15, 0.20],
                        "flip_depth_edge": [0.22, 0.31],
                        "flip_highlight": [0.35, 0.40],
                        "pu21_bias_mean": [-0.4, -0.6],
                        "cvvdp_jod": 9.35,
                    },
                },
                {
                    "name": "real_1",
                    "exact": False,
                    "gt_metrics": {
                        "flip_mean": [0.14],
                        "flip_p99": [0.75],
                        "flip_disocc": [0.25],
                        "flip_depth_edge": [0.42],
                        "flip_highlight": [0.55],
                        "pu21_bias_mean": [1.2],
                        "cvvdp_jod": 9.10,
                    },
                },
                {"name": "std_1080_q", "exact": False},
            ],
        }
        m = grade_model.extract_from_verify_report(verify_rep)
        self.assertAlmostEqual(m["real_flip_max"], 0.14)
        self.assertAlmostEqual(m["real_flip_p99_max"], 0.75)
        self.assertAlmostEqual(m["disocc_flip_max"], 0.25)
        self.assertAlmostEqual(m["depth_edge_flip_max"], 0.42)
        self.assertAlmostEqual(m["highlight_flip_max"], 0.55)
        self.assertAlmostEqual(m["pu21_bias_abs_max"], 1.2)
        self.assertAlmostEqual(m["cvvdp_jod_min"], 9.10)
        self.assertNotIn("fvvdp_jod_min", m)

    def test_extract_table1_axes_prefer_vs_ref_over_gt_metrics(self) -> None:
        """Table 1 is `vs fp32-exact`: top-level metrics win when `--compare-gt` is also on."""
        verify_rep = {
            "cases": [
                {
                    "name": "real_0",
                    "exact": False,
                    "flip_mean": [0.04],
                    "flip_p99": [0.12],
                    "flip_disocc": [0.08],
                    "flip_depth_edge": [0.05],
                    "flip_highlight": [0.06],
                    "pu21_bias_mean": [0.30],
                    "cvvdp_jod": 9.80,
                    "t_mae": [None, 0.003],
                    "gt_metrics": {
                        "flip_mean": [0.38],
                        "flip_p99": [0.90],
                        "flip_disocc": [0.60],
                        "flip_depth_edge": [0.50],
                        "flip_highlight": [0.30],
                        "pu21_bias_mean": [-20.0],
                        "cvvdp_jod": 3.20,
                        "t_mae": [None, 0.02],
                    },
                },
                {
                    "name": "real_1",
                    "exact": False,
                    # top-level absent -> falls back to native GT
                    "gt_metrics": {
                        "flip_mean": [0.20],
                        "flip_p99": [0.40],
                        "flip_disocc": [0.22],
                        "flip_depth_edge": [0.18],
                        "flip_highlight": [0.19],
                        "pu21_bias_mean": [0.50],
                        "cvvdp_jod": 9.10,
                    },
                },
            ],
        }
        m = grade_model.extract_from_verify_report(verify_rep, ref_t_mae=0.02465)
        # Worst clips come from the vs-ref top-level values on real_0 and the
        # GT fallback on real_1 (0.20 > 0.04).
        self.assertAlmostEqual(m["real_flip_max"], 0.20)
        self.assertAlmostEqual(m["real_flip_p99_max"], 0.40)
        self.assertAlmostEqual(m["disocc_flip_max"], 0.22)
        self.assertAlmostEqual(m["depth_edge_flip_max"], 0.18)
        self.assertAlmostEqual(m["highlight_flip_max"], 0.19)
        self.assertAlmostEqual(m["pu21_bias_abs_max"], 0.50)
        self.assertAlmostEqual(m["cvvdp_jod_min"], 9.10)
        # `t_mae_ratio` must use `gt_metrics.t_mae` (0.02), NOT top-level
        # vs-ref `t_mae` (0.003), because `ref_t_mae` (0.02465) is vs-GT.
        self.assertAlmostEqual(m["t_mae_ratio"], 0.02 / 0.02465, places=5)

        # Older vs-ref reports missing top-level pu21_bias_mean (and missing
        # gt_metrics.t_mae) must NOT leak gt_metrics.pu21_bias_mean OR mix
        # top-level vs-ref t_mae with a vs-GT denominator.
        older_rep = {
            "cases": [
                {
                    "name": "real_0",
                    "exact": False,
                    "flip_mean": [0.05],
                    "cvvdp_jod": 9.80,
                    "t_mae": [None, 0.003],
                    "gt_metrics": {
                        "flip_mean": [0.35],
                        "pu21_bias_mean": [-28.7],
                        "cvvdp_jod": 3.10,
                    },
                },
            ],
        }
        m_old = grade_model.extract_from_verify_report(older_rep, ref_t_mae=0.02465)
        self.assertAlmostEqual(m_old["real_flip_max"], 0.05)
        self.assertAlmostEqual(m_old["cvvdp_jod_min"], 9.80)
        self.assertNotIn("pu21_bias_abs_max", m_old)
        self.assertNotIn("t_mae_ratio", m_old)

    def test_extract_from_ood_report(self) -> None:
        report = {
            "cases": {
                "arm_bistro_perf": {
                    "render": "1280x720",
                    "output": "2560x1440",
                    "legs": {
                        "legA": {
                            "vs_gt_flip_mean": 0.12,
                            "vs_gt_flip_p99": 0.7,
                            "vs_ref_flip_p99": 0.4,
                            "vs_gt_flip_disocc": 0.22,
                            "vs_gt_flip_depth_edge": 0.31,
                            "vs_gt_flip_highlight": 0.40,
                            "pu21_bias_abs_vs_gt": 0.9,
                            "alt_strobe_warped_p99": 0.3,
                            "alt_strobe_p99": 0.9,
                            "t_mae_p99": 0.2,
                        }
                    },
                },
                "perf_05": {
                    "render": "1920x1080",
                    "output": "3840x2160",
                    "legs": {
                        "legA": {
                            "vs_ref_flip_p99": 0.5,
                            "alt_strobe_p99": 0.8,
                            "t_mae_p99": 0.4,
                        }
                    },
                },
                "full": {
                    "render": "1920x1080",
                    "output": "3840x2160",
                    "legs": {
                        "legA": {
                            "vs_ref_flip_p99": 0.6,
                            "vs_ref_flip_disocc": 0.26,
                            "alt_strobe_warped_p99": 0.25,
                            "alt_strobe_p99": 0.95,
                            "t_mae_p99": 0.1,
                        }
                    },
                },
                "other_scale": {
                    "render": "1280x720",
                    "output": "1920x1080",
                    "legs": {
                        "legA": {
                            "vs_ref_flip_p99": 0.99,
                            "alt_strobe_p99": 0.1,
                            "t_mae_p99": 0.05,
                        }
                    },
                },
            }
        }
        t = grade_model.extract_from_ood_report(report, "legA")
        self.assertAlmostEqual(t["bistro_gt_flip"], 0.12)
        self.assertAlmostEqual(t["bistro_gt_flip_p99"], 0.7)
        self.assertAlmostEqual(t["ood_perf_flip_p99"], 0.6)
        self.assertAlmostEqual(t["ood_flip_p99_max"], 0.99)
        self.assertAlmostEqual(t["ood_gt_flip_p99_max"], 0.7)
        self.assertAlmostEqual(t["ood_flip_disocc_max"], 0.26)
        self.assertAlmostEqual(t["ood_depth_edge_flip_max"], 0.31)
        self.assertAlmostEqual(t["ood_highlight_flip_max"], 0.40)
        self.assertAlmostEqual(t["ood_pu21_bias_abs_max"], 0.9)
        # Prefers warped alt strobe (0.3) over unwarped (0.9) in arm_bistro_perf.
        self.assertAlmostEqual(t["ood_alt_strobe_p99_max"], 0.8)
        self.assertAlmostEqual(t["ood_t_mae_p99_max"], 0.4)
        with self.assertRaises(KeyError):
            grade_model.extract_from_ood_report(report, "missing_leg")

    def test_extract_from_real_content_report(self) -> None:
        report = {
            "cases": {
                "clip_a": {
                    "legs": {
                        "legA": {
                            "vs_ref_flip_mean": 0.05,
                            "vs_ref_flip_p99": 0.4,
                            "vs_ref_flip_disocc": 0.12,
                            "vs_ref_flip_depth_edge": 0.18,
                            "vs_ref_flip_highlight": 0.22,
                            "pu21_bias_abs_vs_ref": 0.4,
                            "d_temp_p99": 0.02,
                            "alt_strobe_p99": 0.3,
                        }
                    }
                },
                "clip_b": {
                    "legs": {
                        "legA": {
                            "vs_ref_flip_mean": 0.07,
                            "vs_ref_flip_p99": 0.6,
                            "vs_ref_flip_disocc": 0.20,
                            "vs_ref_flip_depth_edge": 0.25,
                            "vs_ref_flip_highlight": 0.30,
                            "pu21_bias_abs_vs_ref": 0.7,
                            "d_temp_p99": 0.04,
                            "alt_strobe_p99": 0.5,
                        }
                    }
                },
                "clip_v2": {
                    "legs": {
                        "legA": {"vs_ref_flip_mean": 0.03}
                    }
                },
            }
        }
        t = grade_model.extract_from_real_content_report(report, "legA")
        self.assertAlmostEqual(t["real_content_flip_mean_max"], 0.07)
        self.assertAlmostEqual(t["real_content_flip_p99_max"], 0.6)
        self.assertAlmostEqual(t["real_content_dt_p99_max"], 0.04)
        self.assertAlmostEqual(t["real_content_alt_strobe_p99_max"], 0.5)
        self.assertAlmostEqual(t["real_content_flip_disocc_max"], 0.20)
        self.assertAlmostEqual(t["real_content_depth_edge_flip_max"], 0.25)
        self.assertAlmostEqual(t["real_content_highlight_flip_max"], 0.30)
        self.assertAlmostEqual(t["real_content_pu21_bias_abs_max"], 0.7)

        v2_only = {
            "cases": {"clip_a": {"legs": {"legA": {"vs_ref_flip_mean": 0.02}}}}
        }
        t2 = grade_model.extract_from_real_content_report(v2_only, "legA")
        self.assertEqual(set(t2), {"real_content_flip_mean_max"})
        with self.assertRaises(KeyError):
            grade_model.extract_from_real_content_report(report, "missing_leg")

    def test_extract_from_strobe_report(self) -> None:
        report = {
            "legs": {
                "legA": {
                    "modes": {
                        "static": {"worst_alt_p99": 0.4, "hard_gt_hf_ratio": 0.9},
                        "pan": {"worst_alt_p99": 0.6, "hard_gt_hf_ratio": 0.7},
                    }
                }
            }
        }
        t = grade_model.extract_from_strobe_report(report, "legA")
        self.assertAlmostEqual(t["strobe_static_worst_alt_p99"], 0.4)
        self.assertAlmostEqual(t["strobe_pan_worst_alt_p99"], 0.6)
        self.assertAlmostEqual(t["strobe_worst_alt_p99"], 0.6)
        self.assertAlmostEqual(t["strobe_hard_gt_hf_min"], 0.7)
        with self.assertRaises(KeyError):
            grade_model.extract_from_strobe_report(report, "missing_leg")

    def test_telemetry_does_not_alter_grade_or_provisional(self) -> None:
        metrics = _exact_good(gpu_ms=19.65)
        base = grade_model.grade_metrics(metrics)
        self.assertNotIn("telemetry", base)

        tele = {"strobe_worst_alt_p99": 0.95}
        with_tele = grade_model.grade_metrics(metrics, telemetry=tele)
        self.assertEqual(with_tele["telemetry"], tele)
        self.assertEqual(with_tele["grade"], base["grade"])
        self.assertEqual(with_tele["provisional"], base["provisional"])
        self.assertEqual(with_tele["limiting_axes"], base["limiting_axes"])
        self.assertEqual(with_tele["axis_grades"], base["axis_grades"])


FLIP_BASE = [0.10, 0.12, 0.11, 0.13, 0.09, 0.14, 0.12, 0.10]
JOD_BASE = [9.00, 9.10, 8.90, 9.20, 9.05, 9.15, 8.95, 9.10]
PU21_BASE = [30.0, 30.5, 29.5, 31.0, 30.2, 30.8, 29.8, 30.3]


def _delta_side(
    flips=None, jods=None, pu21s=None, *, drop=(), **overrides
):
    d = {
        "badexp": 0,
        "nan_inf": 0,
        "removed": False,
        "motion_hf_ratio": 0.99,
        "plaster_idle_shim": 0.00030,
        "idle_shim_source": "plaster",
        "t_mae_ratio": 1.00,
        "pu21_bias_abs_max": 0.40,
        "table1_grade": "B",
    }
    if flips is not None:
        d["flip_gt"] = list(flips)
    if jods is not None:
        d["cvvdp_gt"] = list(jods)
    if pu21s is not None:
        d["pu21_gt"] = list(pu21s)
    d.update(overrides)
    for key in drop:
        d.pop(key, None)
    return d


def _passing_pair():
    cand = _delta_side(
        [b * 0.92 for b in FLIP_BASE],
        [j + 0.30 for j in JOD_BASE],
        [p + 0.5 for p in PU21_BASE],
    )
    stock = _delta_side(FLIP_BASE, JOD_BASE, PU21_BASE)
    return cand, stock


class TestGradeWeightDelta(unittest.TestCase):
    def test_improved_candidate_passes_with_paired_ci(self) -> None:
        cand, stock = _passing_pair()
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["blockers"], [])
        self.assertEqual(res["safety_failures"], [])
        self.assertTrue(res["table1"]["passed"])
        self.assertEqual(res["table1"]["candidate_grade"], res["table1"]["stock_grade"])
        flip = res["primary"]["flip_gt"]
        self.assertEqual(flip["status"], "passed")
        self.assertEqual(flip["verdict"], "improved")
        self.assertLess(flip["ci95_high"], 0.0)
        self.assertAlmostEqual(flip["tolerance"], 0.015)
        self.assertLessEqual(res["worst_clip_delta"]["flip_gt"], 0.015)
        self.assertEqual(res["primary"]["cvvdp_gt"]["status"], "passed")
        self.assertEqual(res["primary"]["pu21_gt"]["status"], "passed")
        self.assertEqual(res["limiting_axes"], [])
        self.assertEqual(res["n_boot"], 2000)
        self.assertEqual(res["seed"], 0)
        self.assertIn("PASS", res["summary"])

    def test_non_inferior_within_margin_passes(self) -> None:
        deltas = [-0.005, 0.005, -0.004, 0.004, -0.006, 0.006, -0.003, 0.003]
        cand = _delta_side([b + d for b, d in zip(FLIP_BASE, deltas)])
        stock = _delta_side(FLIP_BASE)
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["primary"]["flip_gt"]["status"], "non_inferior")
        self.assertEqual(res["verdict"], "PASS")

    def test_worst_clip_regression_cap_fails(self) -> None:
        cand_flips = [b * 0.92 for b in FLIP_BASE]
        cand_flips[3] = FLIP_BASE[3] + 0.05  # single clip regression beyond cap
        cand = _delta_side(cand_flips)
        stock = _delta_side(FLIP_BASE)
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["verdict"], "FAIL")
        flip = res["primary"]["flip_gt"]
        self.assertEqual(flip["status"], "failed")
        self.assertAlmostEqual(res["worst_clip_delta"]["flip_gt"], 0.05, places=6)
        self.assertIn("worst-clip", flip["reason"])
        self.assertTrue(any(x["axis"] == "flip_gt" for x in res["limiting_axes"]))

    def test_ci_regression_fails(self) -> None:
        cand = _delta_side([b + 0.03 for b in FLIP_BASE])
        stock = _delta_side(FLIP_BASE)
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertEqual(res["primary"]["flip_gt"]["verdict"], "regressed")
        self.assertEqual(res["primary"]["flip_gt"]["status"], "failed")
        self.assertGreater(res["primary"]["flip_gt"]["ci95_low"], 0.0)

    def test_jod_regression_direction_and_tolerance(self) -> None:
        # JOD is higher-is-better: a drop beyond -0.25 worst-clip cap fails.
        jods = [j - 0.30 for j in JOD_BASE]
        cand = _delta_side(FLIP_BASE, jods, PU21_BASE)
        stock = _delta_side(FLIP_BASE, JOD_BASE, PU21_BASE)
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["primary"]["cvvdp_gt"]["status"], "failed")
        self.assertEqual(res["primary"]["cvvdp_gt"]["verdict"], "regressed")
        self.assertAlmostEqual(res["worst_clip_delta"]["cvvdp_gt"], -0.30, places=6)
        self.assertEqual(res["verdict"], "FAIL")

        # Custom tolerance and alias jod_gt accepted.
        cand2 = _delta_side(FLIP_BASE, jods, PU21_BASE)
        stock2 = _delta_side(FLIP_BASE, JOD_BASE, PU21_BASE)
        stock2.pop("cvvdp_gt")
        stock2["jod_gt"] = list(JOD_BASE)
        res2 = grade_model.grade_weight_delta(cand2, stock2, jod_tolerance=0.35)
        self.assertEqual(res2["verdict"], "PASS")

    def test_safety_floor_violations_fail(self) -> None:
        violations = [
            ("badexp", 1),
            ("nan_inf", 2),
            ("removed", True),
            ("motion_hf_ratio", 0.80),
            ("plaster_idle_shim", 0.0010),
            ("t_mae_ratio", 1.50),
            ("pu21_bias_abs_max", 2.50),
        ]
        for key, value in violations:
            with self.subTest(key=key):
                cand, stock = _passing_pair()
                cand[key] = value
                res = grade_model.grade_weight_delta(cand, stock)
                self.assertEqual(res["verdict"], "FAIL")
                self.assertTrue(res["safety_failures"])
                self.assertFalse(res["safety"][key]["passed"])
                self.assertIn("FAIL", res["summary"])

    def test_table1_grade_drop_fails_auto_and_explicit(self) -> None:
        cand, stock = _passing_pair()
        cand["table1_grade"] = "C"
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["table1"]["passed"])
        self.assertTrue(any(x["axis"] == "table1_grade" for x in res["limiting_axes"]))

        # Auto-computed Table 1 grades from raw axes: stock B vs candidate C.
        cand2, stock2 = _passing_pair()
        cand2.pop("table1_grade")
        stock2.pop("table1_grade")
        stock2.update(_stock_table1_b())
        cand_table1_c = _stock_table1_b()
        cand_table1_c["plaster_idle_shim"] = 0.00120
        cand2.update(cand_table1_c)
        res2 = grade_model.grade_weight_delta(cand2, stock2)
        self.assertEqual(res2["table1"]["stock_grade"], "B")
        self.assertEqual(res2["table1"]["candidate_grade"], "C")
        self.assertFalse(res2["table1"]["passed"])
        self.assertEqual(res2["verdict"], "FAIL")

    def test_missing_evidence_yields_conditional(self) -> None:
        # Missing safety floor.
        cand, stock = _passing_pair()
        cand.pop("motion_hf_ratio")
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["verdict"], "CONDITIONAL")
        self.assertIsNone(res["safety"]["motion_hf_ratio"]["passed"])
        self.assertTrue(any("motion_hf_ratio" in w for w in res["warnings"]))
        self.assertTrue(any("motion_hf_ratio" in b for b in res["blockers"]))

        # Missing Table 1 guardrail.
        cand2, stock2 = _passing_pair()
        cand2.pop("table1_grade")
        stock2.pop("table1_grade")
        res2 = grade_model.grade_weight_delta(cand2, stock2)
        self.assertEqual(res2["verdict"], "CONDITIONAL")
        self.assertIsNone(res2["table1"]["passed"])

        # No primary paired metrics at all.
        cand3 = _delta_side(drop=("flip_gt", "cvvdp_gt", "pu21_gt"))
        stock3 = _delta_side(drop=("flip_gt", "cvvdp_gt", "pu21_gt"))
        res3 = grade_model.grade_weight_delta(cand3, stock3)
        self.assertEqual(res3["verdict"], "CONDITIONAL")
        self.assertIn("no primary vs-GT paired metrics supplied", res3["blockers"])

        # Incompatible idle_shim source is treated as missing safety evidence.
        cand4, stock4 = _passing_pair()
        cand4.pop("plaster_idle_shim")
        cand4["idle_shim"] = 0.00020
        cand4["idle_shim_source"] = "zero_mv_bg"
        res4 = grade_model.grade_weight_delta(cand4, stock4)
        self.assertEqual(res4["verdict"], "CONDITIONAL")
        self.assertIsNone(res4["safety"]["plaster_idle_shim"]["passed"])

    def test_relative_safety_floor_for_tier_cd_stock(self) -> None:
        # On a C/D baseline (e.g. fast_grid stock with pu21_bias_abs_max=3.77 > 2.10),
        # safety floors switch to non-regression (`stock + 0.30 = 4.07`): small drift
        # passes, while real darkening regression (4.50) fails.
        cand_ok, stock = _passing_pair()
        stock["pu21_bias_abs_max"] = 3.77
        cand_ok["pu21_bias_abs_max"] = 3.95
        res_ok = grade_model.grade_weight_delta(cand_ok, stock)
        self.assertEqual(res_ok["verdict"], "PASS")
        self.assertTrue(res_ok["safety"]["pu21_bias_abs_max"]["passed"])
        self.assertAlmostEqual(res_ok["safety"]["pu21_bias_abs_max"]["effective_limit"], 4.07)

        cand_bad = dict(cand_ok, pu21_bias_abs_max=4.50)
        res_bad = grade_model.grade_weight_delta(cand_bad, stock)
        self.assertEqual(res_bad["verdict"], "FAIL")
        self.assertFalse(res_bad["safety"]["pu21_bias_abs_max"]["passed"])

    def test_within_d_axis_regression_guardrail(self) -> None:
        # Both stock and candidate are Table 1 D (cvvdp_jod_min < 8.0), but
        # candidate drops pu21_bias_abs_max from C (3.77) to D (4.50) -> FAIL.
        cand, stock = _passing_pair()
        cand.pop("table1_grade")
        stock.pop("table1_grade")
        base_d = _stock_table1_b(cvvdp_jod_min=7.51, pu21_bias_abs_max=3.77)
        stock.update(base_d)
        cand.update(dict(base_d, cvvdp_jod_min=7.62, pu21_bias_abs_max=4.50))
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["table1"]["stock_grade"], "D")
        self.assertEqual(res["table1"]["candidate_grade"], "D")
        self.assertFalse(res["table1"]["passed"])
        self.assertEqual(res["verdict"], "FAIL")
        self.assertTrue(any(r["axis"] == "pu21_bias_abs_max" and r["severe"]
                            for r in res["table1"]["axis_regressions"]))

    def test_standard_non_inferiority_allows_regression_ci_within_tolerance(self) -> None:
        # Standard non-inferiority: CI [-0.12, -0.08] excludes 0 in regression
        # direction, yet lower bound >= -0.25 and worst >= -0.25 -> non_inferior.
        cand = _delta_side(FLIP_BASE, [j - 0.10 for j in JOD_BASE], PU21_BASE)
        stock = _delta_side(FLIP_BASE, JOD_BASE, PU21_BASE)
        res = grade_model.grade_weight_delta(cand, stock)
        self.assertEqual(res["primary"]["cvvdp_gt"]["verdict"], "regressed")
        self.assertEqual(res["primary"]["cvvdp_gt"]["status"], "non_inferior")
        self.assertEqual(res["verdict"], "PASS")

    def test_extract_weight_delta_metrics_from_ood_report(self) -> None:
        report = {
            "cases": {
                "case_a": {
                    "legs": {
                        "stock": {
                            "vs_gt_flip_mean": 0.12,
                            "pu21_psnr_vs_gt_db": 30.0,
                            "cvvdp_jod": 9.1,
                            "badexp": 0,
                            "hf_ratio_vs_ref": 0.98,
                            "pu21_bias_abs_vs_gt": 1.8,
                            "pu21_bias_abs_vs_ref": 0.3,
                        },
                        "cand": {
                            "vs_gt_flip_mean": 0.11,
                            "pu21_psnr_vs_gt_db": 30.4,
                            "cvvdp_jod": 9.3,
                            "badexp": 0,
                            "hf_ratio_vs_ref": 1.00,
                            "pu21_bias_abs_vs_gt": 1.9,
                            "pu21_bias_abs_vs_ref": 0.4,
                        },
                    }
                },
                "case_b": {
                    "legs": {
                        "stock": {
                            "vs_gt_flip_mean": 0.15,
                            "pu21_psnr_vs_gt_db": 29.0,
                            "cvvdp_jod": 8.9,
                            "badexp": 0,
                            "hf_ratio_vs_ref": 0.96,
                            "pu21_bias_abs_vs_ref": 0.5,
                        },
                        "cand": {
                            "vs_gt_flip_mean": 0.14,
                            "pu21_psnr_vs_gt_db": 29.3,
                            "cvvdp_jod": 9.0,
                            "badexp": 0,
                            "hf_ratio_vs_ref": 0.98,
                            "pu21_bias_abs_vs_ref": 0.6,
                        },
                    }
                },
                "ultra_perf_1080": {
                    "legs": {
                        "stock": {"vs_gt_flip_mean": 0.125, "pu21_psnr_vs_gt_db": 34.45, "badexp": 0},
                        "cand": {"vs_gt_flip_mean": 0.125, "pu21_psnr_vs_gt_db": 34.45, "badexp": 0},
                    }
                },
            }
        }
        m = grade_model.extract_weight_delta_metrics(report, "cand")
        # ultra_perf_1080 skipped by default; static hf_ratio_vs_ref NOT mapped
        # to motion_hf_ratio; pu21_bias_abs_max uses vs_ref (0.6), not vs_gt (1.9).
        self.assertEqual(m["flip_gt"], [0.11, 0.14])
        self.assertEqual(m["cvvdp_gt"], [9.3, 9.0])
        self.assertEqual(m["pu21_gt"], [30.4, 29.3])
        self.assertEqual(m["badexp"], 0)
        self.assertFalse(m["removed"])
        self.assertNotIn("motion_hf_ratio", m)
        self.assertAlmostEqual(m["pu21_bias_abs_max"], 0.6)
        with self.assertRaises(KeyError):
            grade_model.extract_weight_delta_metrics(report, "missing")

    def test_extract_weight_delta_from_verify_report_and_cli(self) -> None:
        def _rep(flip_g, pu21_g, jod_g, bias_r, jod_r):
            return {
                "cases": [
                    {
                        "name": "real_0",
                        "exact": False,
                        "flip_mean": [0.18],
                        "pu21_bias_mean": [bias_r],
                        "cvvdp_jod": jod_r,
                        "gt_metrics": {
                            "flip_mean": [flip_g],
                            "pu21_psnr_db": [pu21_g],
                            "cvvdp_jod": jod_g,
                            "t_mae": [0.025],
                        },
                    },
                    {
                        "name": "real_1",
                        "exact": False,
                        "flip_mean": [0.18],
                        "pu21_bias_mean": [bias_r],
                        "cvvdp_jod": jod_r,
                        "gt_metrics": {
                            "flip_mean": [flip_g + 0.02],
                            "pu21_psnr_db": [pu21_g - 0.5],
                            "cvvdp_jod": jod_g - 0.1,
                            "t_mae": [0.025],
                        },
                    },
                ]
            }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_p = root / "cand.json"
            stock_p = root / "stock.json"
            out_p = root / "out.json"
            stock_p.write_text(json.dumps(_rep(0.37, 25.5, 4.0, -3.77, 7.51)), encoding="utf-8")
            cand_p.write_text(json.dumps(_rep(0.37, 24.8, 3.9, -4.50, 7.62)), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = grade_model.main([
                    "--weight-delta",
                    "--cand-json", str(cand_p),
                    "--stock-json", str(stock_p),
                    "--ref-t-mae", "0.02465",
                    "--json-out", str(out_p),
                ])
            self.assertEqual(rc, 1)
            doc = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(doc["verdict"], "FAIL")
            self.assertEqual(doc["table1"]["stock_grade"], "D")
            self.assertFalse(doc["table1"]["passed"])
            self.assertFalse(doc["safety"]["pu21_bias_abs_max"]["passed"])

    def test_cli_weight_delta_mode(self) -> None:
        cand, stock = _passing_pair()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_path = root / "wd.json"
            out_path = root / "grade.json"
            in_path.write_text(
                json.dumps({"candidate": cand, "stock": stock}), encoding="utf-8"
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = grade_model.main([
                    "--weight-delta", "--weight-delta-json", str(in_path),
                    "--json-out", str(out_path),
                ])
            self.assertEqual(rc, 0, stdout.getvalue())
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["verdict"], "PASS")
            self.assertEqual(doc["schema"], "fsr4_weight_delta_grade_v1")

            # Failing candidate returns non-zero and emits FAIL JSON.
            bad_cand = dict(cand, badexp=1)
            in_path.write_text(
                json.dumps({"candidate": bad_cand, "stock": stock}), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc_bad = grade_model.main([
                    "--weight-delta", "--weight-delta-json", str(in_path),
                    "--json-out", str(out_path),
                ])
            self.assertEqual(rc_bad, 1)
            doc_bad = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc_bad["verdict"], "FAIL")

    def test_cli_table1_accepts_v2_axes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "grade.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = grade_model.main([
                    "--exact",
                    "--legacy-passed", "14",
                    "--motion-hf-ratio", "1.0",
                    "--plaster-idle-shim", "0.00024",
                    "--idle-shim-source", "plaster",
                    "--real-flip-max", "0.0",
                    "--real-flip-p99-max", "0.0",
                    "--cvvdp-jod-min", "10.0",
                    "--pu21-bias-abs-max", "0.0",
                    "--t-mae-ratio", "1.0",
                    "--disocc-flip-max", "0.0",
                    "--depth-edge-flip-max", "0.0",
                    "--highlight-flip-max", "0.0",
                    "--json-out", str(out_path),
                ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["grade"], "S")
            self.assertFalse(doc["provisional"])
            self.assertEqual(doc["vdp_backend"], "cvvdp")


if __name__ == "__main__":
    unittest.main()
