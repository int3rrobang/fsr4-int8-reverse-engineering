#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for provider/scripts/verify_dll.py accuracy tier gates & summaries."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "provider" / "scripts"))

import validate_report as vr  # noqa: E402
import verify_dll as vd  # noqa: E402


def _make_frame(rc: int = 0, removed: int = 0, badexp: int = 0, fnv: str = "0x1234") -> dict:
    return {
        "rc": rc,
        "removed": removed,
        "badexp": badexp,
        "fnv": fnv,
        "nz_ratio": 0.95,
        "d_temp": 0.01,
    }


def _make_ref_frame(**overrides) -> dict:
    base = {
        "exact": True,
        "mismatch_bytes": 0,
        "max_abs_diff": 0.0,
        "rmse": 0.0,
        "psnr_db": 999.0,
        "signed_bias": 0.0,
        "p999_abs_diff": 0.0,
        "q_corr": 1.0,
        "q_resid": 0.0,
        "border_max_abs_diff": 0.0,
        "border_rmse": 0.0,
        "interior_rmse": 0.0,
        "border_max_rel": 0.0,
        "nan_inf_count": 0,
        "border_p99_rel": 0.0,
    }
    base.update(overrides)
    return base


def _make_run(frames: list[dict], ref_frames: list[dict] | None = None,
              exit_code: int = 0, ok: bool = True, error: str | None = None) -> dict:
    data = {
        "schema": "ffx_oracle_v1",
        "ok": ok,
        "adapter": "Mock GPU",
        "provider_version": "4.1.2-lite",
        "frames": frames,
        "ref": {"frames": ref_frames} if ref_frames is not None else None,
    }
    return {"exit_code": exit_code, "data": data, "error": error}


class TestVerifyDllGates(unittest.TestCase):
    def test_exact_passes_when_bit_identical(self):
        run = _make_run([_make_frame(), _make_frame()], [_make_ref_frame(), _make_ref_frame()])
        res = vd.summarize_case("std_1080_q", "1280x720", "1920x1080", 2, [], run, tier="exact")
        self.assertTrue(res["passed"])
        self.assertTrue(res["exact"])
        self.assertIsNone(res["error"])

    def test_exact_fails_on_single_byte_mismatch(self):
        run = _make_run(
            [_make_frame(), _make_frame()],
            [_make_ref_frame(), _make_ref_frame(exact=False, mismatch_bytes=1, max_abs_diff=1e-4)],
        )
        res = vd.summarize_case("std_1080_q", "1280x720", "1920x1080", 2, [], run, tier="exact")
        self.assertFalse(res["passed"])
        self.assertFalse(res["exact"])
        self.assertEqual(res["error"], "reference mismatch")

    def test_hard_failures_reject_all_tiers(self):
        for bad_kwargs in ({"badexp": 1}, {"removed": 1}, {"rc": 2}):
            run = _make_run([_make_frame(**bad_kwargs)], [_make_ref_frame()])
            for tier in ("exact", "inexact", "approximate"):
                res = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], run, tier=tier)
                self.assertFalse(res["passed"], f"should fail on {bad_kwargs} under {tier}")

    def test_missing_data_or_frame_count_mismatch_fails(self):
        res = vd.summarize_case(
            "std_1080_q", "1280x720", "1920x1080", 2, [],
            {"exit_code": -1, "data": None, "error": "oracle timed out"},
            tier="exact",
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["error"], "oracle timed out")

        short = _make_run([_make_frame()], [_make_ref_frame()])
        res2 = vd.summarize_case("std_1080_q", "1280x720", "1920x1080", 2, [], short, tier="exact")
        self.assertFalse(res2["passed"])

    def test_inexact_and_approx_require_ref(self):
        run = _make_run([_make_frame()], ref_frames=None)
        for tier in ("inexact", "approximate"):
            res = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], run, tier=tier)
            self.assertFalse(res["passed"])
            self.assertIn("requires --ref", res["error"])

    def test_inexact_boundaries(self):
        good = _make_ref_frame(
            exact=False, mismatch_bytes=100,
            psnr_db=48.0, signed_bias=0.005, q_corr=0.9999,
            p999_abs_diff=0.02, border_max_abs_diff=0.05,
        )
        res = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [good]), tier="inexact")
        self.assertTrue(res["passed"])

        bad_cases = [
            ({"psnr_db": 47.99}, "psnr_db < 48.0"),
            ({"signed_bias": -0.0051}, "|signed_bias| > 0.005"),
            ({"q_corr": 0.99989}, "q_corr < 0.9999"),
            ({"p999_abs_diff": 0.0201}, "p999_abs_diff > 0.02"),
            ({"border_max_abs_diff": 0.0501}, "border_max_abs_diff > 0.05"),
        ]
        for delta, expected_err in bad_cases:
            rf = dict(good)
            rf.update(delta)
            r = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [rf]), tier="inexact")
            self.assertFalse(r["passed"], f"expected fail for {delta}")
            self.assertEqual(r["error"], expected_err)

    def test_approximate_boundaries(self):
        good = _make_ref_frame(
            exact=False, mismatch_bytes=500,
            psnr_db=38.0, signed_bias=-0.02, q_corr=0.995,
            q_resid=0.03, border_max_abs_diff=0.10,
        )
        res = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [good]), tier="approximate")
        self.assertTrue(res["passed"])

        bad_cases = [
            ({"psnr_db": 37.99}, "psnr_db < 38.0"),
            ({"signed_bias": 0.0201}, "|signed_bias| > 0.02"),
            ({"q_corr": 0.9949}, "q_corr < 0.995"),
            ({"q_resid": 0.0301}, "q_resid > 0.03"),
            ({"border_rmse": 0.016}, "border_rmse > max(2.5*interior_rmse, 0.015)"),
            ({"border_max_rel": 0.8}, "border_max_rel > 0.75"),
            ({"nan_inf_count": 1}, "nan_inf_count != 0"),
            ({"border_p99_rel": 0.05}, "border_p99_rel > 0.04"),
        ]
        for delta, expected_err in bad_cases:
            rf = dict(good)
            rf.update(delta)
            r = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [rf]), tier="approximate")
            self.assertFalse(r["passed"], f"expected fail for {delta}")
            self.assertEqual(r["error"], expected_err)

    def test_temporal_error_amplification_gate(self):
        # 16 frames: frame[1] rmse=0.001, frame[15] rmse=0.0016 (> 1.5x for inexact, <= 2.0x for approx)
        frames = [_make_frame() for _ in range(16)]
        ref_frames = [
            _make_ref_frame(exact=False, psnr_db=50.0, signed_bias=0.0, q_corr=0.99995,
                            p999_abs_diff=0.005, q_resid=0.005, border_max_abs_diff=0.01,
                            rmse=0.001)
            for _ in range(16)
        ]
        ref_frames[-1]["rmse"] = 0.0016
        run = _make_run(frames, ref_frames)

        r_inexact = vd.summarize_case("temporal_mv_1080", "1280x720", "1920x1080", 16, ["--mv", "4.5,-2.25"], run, tier="inexact")
        self.assertFalse(r_inexact["passed"])
        self.assertEqual(r_inexact["error"], "temporal error amplification")

        r_approx = vd.summarize_case("temporal_mv_1080", "1280x720", "1920x1080", 16, ["--mv", "4.5,-2.25"], run, tier="approximate")
        self.assertTrue(r_approx["passed"])

        # Blow past 2.0x for approximate too
        ref_frames[-1]["rmse"] = 0.0021
        r_approx_fail = vd.summarize_case("temporal_mv_1080", "1280x720", "1920x1080", 16, ["--mv", "4.5,-2.25"], run, tier="approximate")
        self.assertFalse(r_approx_fail["passed"])
        self.assertEqual(r_approx_fail["error"], "temporal error amplification")

    def test_suite_hash_is_deterministic_and_matches_validator(self):
        cases = [
            {"name": "std_1080_q", "render": "1280x720", "output": "1920x1080",
             "frames": 2, "flags": [], "passed": True},
            {"name": "drs_1080", "render": "1280x720", "output": "1920x1080",
             "frames": 2, "flags": ["--drs"], "passed": True},
        ]
        h1 = vd.compute_suite_hash(cases)
        h2 = vd.compute_suite_hash(cases)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)
        self.assertEqual(h1, vr.compute_suite_hash(cases))

        # Any case metadata change (including flag order/content) changes the hash
        changed_flags = [dict(c) for c in cases]
        changed_flags[1]["flags"] = ["--ae"]
        self.assertNotEqual(h1, vd.compute_suite_hash(changed_flags))

        changed_frames = [dict(c) for c in cases]
        changed_frames[0]["frames"] = 3
        self.assertNotEqual(h1, vd.compute_suite_hash(changed_frames))

        reordered = list(reversed(cases))
        self.assertNotEqual(h1, vd.compute_suite_hash(reordered))

    def test_summarize_timing_and_metrics(self):
        t_run = {
            "exit_code": 0,
            "data": {
                "ok": True,
                "frames": [
                    {"passes_us": [1000.0, 2000.0]},
                    {"passes_us": [900.0, 1800.0]},
                    {"passes_us": [800.0, 1700.0]},
                ],
            },
        }
        t = vd.summarize_timing("1080p_q", "1280x720", "1920x1080", 3, t_run)
        self.assertTrue(t["passed"])
        self.assertEqual(t["passes_ms"], [0.8, 1.7])
        self.assertEqual(t["total_ms"], 2.5)

        summary = vd.summarize_metrics([
            {"name": "std_1080_q", "psnr_db": [52.0, 51.0], "max_abs_diff": [0.002, 0.004],
             "signed_bias": [-0.003, 0.001], "q_corr": [0.9999, 0.9998], "rmse": [0.001, 0.001]},
            {"name": "temporal_mv_1080", "psnr_db": [50.0, 49.5], "max_abs_diff": [0.005, 0.006],
             "signed_bias": [0.002, -0.004], "q_corr": [0.9997, 0.9996], "rmse": [0.001, 0.002, 0.003]},
        ])
        self.assertEqual(summary["min_psnr_db"], 49.5)
        self.assertEqual(summary["max_abs_diff"], 0.006)
        self.assertEqual(summary["max_signed_bias"], 0.004)
        self.assertEqual(summary["min_q_corr"], 0.9996)
        self.assertAlmostEqual(summary["temporal_growth_ratio"], 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
