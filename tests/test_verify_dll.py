#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for eval/verify_dll.py accuracy tier gates & summaries."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "provider" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "report"))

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
        "border_p99_mulaw": 0.0,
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
            ({"border_p99_mulaw": 0.081}, "border_p99_mulaw > 0.08"),
            ({"nan_inf_count": 1}, "nan_inf_count != 0"),
        ]
        for delta, expected_err in bad_cases:
            rf = dict(good)
            rf.update(delta)
            r = vd.summarize_case("cs_srgb", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [rf]), tier="approximate")
            self.assertFalse(r["passed"], f"expected fail for {delta}")
            self.assertEqual(r["error"], expected_err)

        # border_max_rel and border_p99_rel are diagnostics only (still emitted, never fail gate)
        diag_rf = dict(good)
        diag_rf.update({"border_max_rel": 1.70, "border_p99_rel": 0.14, "border_p99_mulaw": 0.048})
        r_diag = vd.summarize_case("dev_4", "1280x720", "1920x1080", 1, [], _make_run([_make_frame()], [diag_rf]), tier="approximate")
        self.assertTrue(r_diag["passed"])
        self.assertTrue(r_diag["sanity_passed"])
        self.assertTrue(r_diag["target_passed"])
        self.assertEqual(r_diag["border_max_rel"], [1.70])
        self.assertEqual(r_diag["border_p99_rel"], [0.14])
        self.assertEqual(r_diag["border_p99_mulaw"], [0.048])

        # regression_check tracks border_p99_mulaw rather than noisy border_p99_rel
        base_case = {"passed": True, "sanity_passed": True, "psnr_db": [45.0],
                     "border_p99_rel": [0.02], "border_p99_mulaw": [0.03], "border_rmse": [0.01]}
        cand_ok = {"passed": True, "sanity_passed": True, "psnr_db": [45.0],
                   "border_p99_rel": [0.12], "border_p99_mulaw": [0.034], "border_rmse": [0.01]}
        cand_bad = {"passed": True, "sanity_passed": True, "psnr_db": [45.0],
                    "border_p99_rel": [0.02], "border_p99_mulaw": [0.05], "border_rmse": [0.01]}
        self.assertEqual(vd.regression_check(cand_ok, base_case), (True, None))
        ok_bad, err_bad = vd.regression_check(cand_bad, base_case)
        self.assertFalse(ok_bad)
        self.assertIn("border_p99_mulaw", err_bad)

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

    def test_hdr_flip_target_gates_by_tier(self):
        ref = _make_ref_frame(
            exact=False, mismatch_bytes=100,
            psnr_db=50.0, signed_bias=0.0, q_corr=0.99995,
            p999_abs_diff=0.005, q_resid=0.005, border_max_abs_diff=0.01,
        )
        run = _make_run([_make_frame()], [ref])

        def gate(tier, mean, p99):
            return vd.summarize_case(
                "real_0", "1280x720", "1920x1080", 1, ["--clip-dir", "clip0"], run,
                tier=tier, flip_means=[mean], flip_p99s=[p99],
            )

        # inexact: flip_mean <= 0.035, flip_p99 <= 0.12
        r = gate("inexact", 0.034, 0.11)
        self.assertTrue(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertTrue(r["target_passed"])

        r = gate("inexact", 0.045, 0.11)
        self.assertFalse(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertFalse(r["target_passed"])
        self.assertEqual(r["target_error"], "HDR-FLIP mean > 0.035")

        r = gate("inexact", 0.030, 0.15)
        self.assertFalse(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertFalse(r["target_passed"])
        self.assertEqual(r["target_error"], "HDR-FLIP p99 > 0.12")

        # approximate: flip_mean <= 0.065, flip_p99 <= 0.20 (Grade A near-ref builds)
        r = gate("approximate", 0.055, 0.18)
        self.assertTrue(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertTrue(r["target_passed"])

        r = gate("approximate", 0.066, 0.18)
        self.assertFalse(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertFalse(r["target_passed"])
        self.assertEqual(r["target_error"], "HDR-FLIP mean > 0.065")

        r = gate("approximate", 0.050, 0.21)
        self.assertFalse(r["passed"])
        self.assertTrue(r["sanity_passed"])
        self.assertFalse(r["target_passed"])
        self.assertEqual(r["target_error"], "HDR-FLIP p99 > 0.20")

        # Temporal growth (> 2.0x) is a sanity failure on both tiers
        for tier in ("inexact", "approximate"):
            r = vd.summarize_case(
                "real_0", "1280x720", "1920x1080", 3, ["--clip-dir", "clip0"],
                _make_run([_make_frame() for _ in range(3)], [dict(ref) for _ in range(3)]),
                tier=tier, flip_means=[0.01, 0.01, 0.025], flip_p99s=[0.05, 0.05, 0.05],
            )
            self.assertFalse(r["passed"])
            self.assertFalse(r["sanity_passed"])
            self.assertEqual(r["sanity_error"], "HDR-FLIP temporal growth")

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


class TestVerifyDllDiagnostics(unittest.TestCase):
    def test_warp_bilinear_shift_bounds_and_channels(self):
        img = np.arange(64, dtype=np.float32).reshape(8, 8)
        zero_mv = np.zeros((8, 8, 2), dtype=np.float32)
        warped, in_bounds = vd.warp_bilinear(img, zero_mv)
        self.assertTrue(bool(in_bounds.all()))
        np.testing.assert_allclose(warped, img, atol=1e-6)

        mv = np.zeros((8, 8, 2), dtype=np.float32)
        mv[..., 0] = 1.0 / 8.0
        mv[..., 1] = 1.0 / 8.0
        warped, in_bounds = vd.warp_bilinear(img, mv)
        self.assertFalse(bool(in_bounds[-1, :].any()))
        self.assertFalse(bool(in_bounds[:, -1].any()))
        self.assertTrue(bool(in_bounds[:-1, :-1].all()))
        np.testing.assert_allclose(warped[:-1, :-1], img[1:, 1:], atol=1e-6)

        rgb = np.stack([img, img * 2.0, img * 0.5], axis=-1)
        warped_rgb, in_bounds = vd.warp_bilinear(rgb, zero_mv)
        self.assertTrue(bool(in_bounds.all()))
        np.testing.assert_allclose(warped_rgb, rgb, atol=1e-6)

    def test_temporal_residual_identical_shift_is_zero(self):
        oh, ow = 8, 8
        base = np.arange(oh * ow, dtype=np.float32).reshape(oh, ow) / 64.0
        ref_prev = base
        cand_prev = base * 1.5 + 0.25
        ref_curr = np.zeros_like(base)
        ref_curr[:-1, :-1] = ref_prev[1:, 1:]
        cand_curr = np.zeros_like(base)
        cand_curr[:-1, :-1] = cand_prev[1:, 1:]
        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        mv[..., 0] = 1.0 / ow
        mv[..., 1] = 1.0 / oh

        t_mae, t_rmse = vd.compute_temporal_residual(
            cand_curr, cand_prev, ref_curr, ref_prev, mv
        )
        self.assertIsNotNone(t_mae)
        self.assertIsNotNone(t_rmse)
        self.assertAlmostEqual(t_mae, 0.0, places=6)
        self.assertAlmostEqual(t_rmse, 0.0, places=6)

    def test_temporal_residual_flicker_magnitude(self):
        oh, ow = 8, 8
        ref_prev = np.full((oh, ow), 0.5, dtype=np.float32)
        ref_curr = ref_prev.copy()
        cand_prev = ref_prev.copy()
        cand_curr = ref_prev.copy()
        cand_curr[:, :4] += 0.1
        cand_curr[:, 4:] -= 0.3
        mv = np.zeros((oh, ow, 2), dtype=np.float32)

        t_mae, t_rmse = vd.compute_temporal_residual(
            cand_curr, cand_prev, ref_curr, ref_prev, mv
        )
        self.assertAlmostEqual(t_mae, 0.2, places=6)
        self.assertAlmostEqual(t_rmse, float(np.sqrt(0.05)), places=6)

    def test_temporal_residual_masks_oob_and_disoccluded_pixels(self):
        oh, ow = 4, 4
        ref_prev = np.zeros((oh, ow), dtype=np.float32)
        ref_curr = np.zeros((oh, ow), dtype=np.float32)
        cand_prev = np.zeros((oh, ow), dtype=np.float32)
        cand_curr = np.zeros((oh, ow), dtype=np.float32)
        # Huge flicker only in pixels that must be masked out.
        cand_curr[0, 0] = 100.0  # out-of-bounds
        cand_curr[1, 1] = 100.0  # depth-disoccluded
        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        mv[0, 0, 0] = 5.0
        depth_curr = np.ones((oh, ow), dtype=np.float32)
        depth_prev = np.ones((oh, ow), dtype=np.float32)
        depth_prev[1, 1] = 0.0

        t_mae, t_rmse = vd.compute_temporal_residual(
            cand_curr, cand_prev, ref_curr, ref_prev, mv,
            depth_curr=depth_curr, depth_prev=depth_prev,
        )
        self.assertAlmostEqual(t_mae, 0.0, places=6)
        self.assertAlmostEqual(t_rmse, 0.0, places=6)

        mv_all = np.full((oh, ow, 2), 5.0, dtype=np.float32)
        self.assertEqual(
            vd.compute_temporal_residual(
                cand_curr, cand_prev, ref_curr, ref_prev, mv_all
            ),
            (None, None),
        )

    def test_masked_flip_partitions_static_motion_disocc(self):
        oh, ow = 4, 4
        err_map = np.zeros((oh, ow), dtype=np.float32)
        err_map[0:2, 0:2] = 0.1  # static
        err_map[0:2, 2:4] = 0.2  # motion
        err_map[2:4, 0:2] = 0.4  # depth-disoccluded
        err_map[2:4, 2:4] = 0.8  # out-of-bounds
        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        mv[0:2, 2:4, 0] = -1.0 / ow  # mv_px == 1.0 >= 0.5, still in bounds
        mv[2:4, 2:4, 0] = 10.0 / ow  # out-of-bounds
        depth_curr = np.ones((oh, ow), dtype=np.float32)
        depth_prev = np.ones((oh, ow), dtype=np.float32)
        depth_prev[2:4, 0:2] = 0.0

        res = vd.compute_masked_flip(err_map[None, ...], mv, depth_curr, depth_prev)
        self.assertAlmostEqual(res["flip_static"], 0.1, places=6)
        self.assertAlmostEqual(res["flip_motion"], 0.2, places=6)
        self.assertAlmostEqual(res["flip_disocc"], 0.6, places=6)

        mv_zero = np.zeros((oh, ow, 2), dtype=np.float32)
        res_static = vd.compute_masked_flip(err_map, mv_zero)
        self.assertAlmostEqual(
            res_static["flip_static"], float(np.mean(err_map)), places=6
        )
        self.assertIsNone(res_static["flip_motion"])
        self.assertIsNone(res_static["flip_disocc"])

        mv_oob = np.full((oh, ow, 2), 5.0, dtype=np.float32)
        res_oob = vd.compute_masked_flip(err_map, mv_oob)
        self.assertIsNone(res_oob["flip_static"])
        self.assertIsNone(res_oob["flip_motion"])
        self.assertAlmostEqual(
            res_oob["flip_disocc"], float(np.mean(err_map)), places=6
        )

    def test_load_clip_mv_depth_and_upsample(self):
        rw, rh = 3, 2
        mv = np.arange(rw * rh * 2, dtype=np.float16).reshape(rh, rw, 2)
        depth = np.linspace(0.0, 1.0, rw * rh, dtype=np.float32).reshape(rh, rw)
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td)
            (clip / "f03_mv.bin").write_bytes(mv.astype("<f2").tobytes())
            (clip / "f03_depth.bin").write_bytes(depth.astype("<f4").tobytes())
            got_mv, got_depth = vd.load_clip_mv_depth(clip, 3, rw, rh)
            self.assertEqual(got_mv.shape, (rh, rw, 2))
            self.assertEqual(got_depth.shape, (rh, rw))
            np.testing.assert_allclose(got_mv, mv.astype(np.float32))
            np.testing.assert_allclose(got_depth, depth)
            self.assertEqual(vd.load_clip_mv_depth(clip, 4, rw, rh), (None, None))

        img = np.arange(12, dtype=np.float32).reshape(3, 4)
        same = vd.upsample_bilinear_2d(img, 3, 4)
        np.testing.assert_allclose(same, img, atol=1e-6)
        rgb = np.stack([img, img + 100.0], axis=-1)
        up = vd.upsample_bilinear_2d(rgb, 6, 8)
        self.assertEqual(up.shape, (6, 8, 2))
        self.assertEqual(up.dtype, np.float32)

    def test_fvvdp_is_lazy_and_optional(self):
        self.assertNotIn("pyfvvdp", sys.modules)
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"pyfvvdp": None}):
            with contextlib.redirect_stderr(stderr):
                mod = vd.load_fvvdp_evaluator()
        self.assertIsNone(mod)
        lines = stderr.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("--fvvdp requested but pyfvvdp is not installed", lines[0])
        self.assertIn("skipping FovVideoVDP", lines[0])

    def test_fvvdp_jod_with_mock_evaluator_and_summary(self):
        created = []

        class _FakeTensor:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        class _FakeFvvdp:
            def __init__(self, display_name=None, heatmap=None):
                self.display_name = display_name
                self.heatmap = heatmap
                self.predict_args = None
                created.append(self)

            def predict(self, test_vid, ref_vid, dim_order="FHWC",
                        frames_per_second=60.0):
                self.predict_args = (test_vid, ref_vid, dim_order, frames_per_second)
                return _FakeTensor(9.25), {"stats": True}

        class _FakeModule:
            @staticmethod
            def fvvdp(display_name=None, heatmap=None):
                return _FakeFvvdp(display_name=display_name, heatmap=heatmap)

        test_frames = [
            np.full((4, 4, 3), -0.2, dtype=np.float32),
            np.full((4, 4, 3), 0.8, dtype=np.float32),
        ]
        ref_frames = [
            np.full((4, 4, 3), 0.1, dtype=np.float32),
            np.full((4, 4, 3), 0.6, dtype=np.float32),
        ]
        jod = vd.compute_fvvdp_jod(_FakeModule, test_frames, ref_frames, fps=30.0)
        self.assertAlmostEqual(jod, 9.25, places=6)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].display_name, "standard_hdr_linear")
        self.assertIsNone(created[0].heatmap)
        test_vid, ref_vid, dim_order, fps = created[0].predict_args
        self.assertEqual(test_vid.shape, (2, 4, 4, 3))
        self.assertEqual(ref_vid.shape, (2, 4, 4, 3))
        self.assertEqual(dim_order, "FHWC")
        self.assertEqual(fps, 30.0)
        # standard_hdr_linear expects absolute cd/m^2: scene-linear frames are
        # multiplied by ref_white_nits=200.0 and negatives clamp to 0.
        np.testing.assert_allclose(test_vid[0], np.zeros((4, 4, 3)), atol=1e-6)
        np.testing.assert_allclose(test_vid[1], np.full((4, 4, 3), 160.0), atol=1e-4)
        np.testing.assert_allclose(ref_vid[0], np.full((4, 4, 3), 20.0), atol=1e-4)
        np.testing.assert_allclose(ref_vid[1], np.full((4, 4, 3), 120.0), atol=1e-4)

        run = _make_run(
            [_make_frame() for _ in range(2)],
            [_make_ref_frame() for _ in range(2)],
        )
        case = vd.summarize_case(
            "real_0", "1280x720", "1920x1080", 2,
            ["--clip-dir", "clip0"], run, tier="exact",
            t_mae=[None, 0.01], t_rmse=[None, 0.02],
            flip_static=[0.10, 0.11], flip_motion=[0.20, 0.22],
            flip_disocc=[0.30, 0.33], fvvdp_jod=jod,
        )
        case_pu21 = vd.summarize_case(
            "real_0", "1280x720", "1920x1080", 2,
            ["--clip-dir", "clip0"], run, tier="approximate",
            pu21_metrics={"pu21_bias_mean": [0.25, -0.75], "pu21_psnr_db": [99.0, 42.0]},
        )
        self.assertEqual(case_pu21["pu21_bias_mean"], [0.25, -0.75])
        self.assertEqual(case_pu21["pu21_psnr_db"], [99.0, 42.0])
        self.assertEqual(case_pu21["pu21_mae"], [])
        self.assertAlmostEqual(
            vd.summarize_metrics([case_pu21])["max_pu21_bias_abs"], 0.25, places=6
        )
        self.assertIsNone(vd.summarize_metrics([{"name": "std_1080_q"}])["max_pu21_bias_abs"])

        self.assertTrue(case["passed"])
        self.assertEqual(case["t_mae"], [None, 0.01])
        self.assertEqual(case["t_rmse"], [None, 0.02])
        self.assertEqual(case["flip_static"], [0.10, 0.11])
        self.assertEqual(case["flip_motion"], [0.20, 0.22])
        self.assertEqual(case["flip_disocc"], [0.30, 0.33])
        self.assertAlmostEqual(case["fvvdp_jod"], 9.25, places=6)

        summary = vd.summarize_metrics([case])
        self.assertAlmostEqual(summary["max_t_mae"], 0.01, places=6)
        self.assertAlmostEqual(summary["max_t_rmse"], 0.02, places=6)
        self.assertAlmostEqual(summary["max_flip_static"], 0.11, places=6)
        self.assertAlmostEqual(summary["max_flip_motion"], 0.22, places=6)
        self.assertAlmostEqual(summary["max_flip_disocc"], 0.33, places=6)
        self.assertAlmostEqual(summary["min_fvvdp_jod"], 9.25, places=6)

        empty = vd.summarize_metrics([{"name": "std_1080_q"}])
        for key in ("max_t_mae", "max_t_rmse", "max_flip_static",
                    "max_flip_motion", "max_flip_disocc", "min_fvvdp_jod"):
            self.assertIsNone(empty[key])


class _MockFlip:
    """Minimal stand-in for flip_evaluator's HDR-FLIP interface."""

    def __init__(self):
        self.calls = []

    def evaluate(self, ref, test, mode, applyMagma=False):
        self.calls.append((mode, applyMagma))
        diff = np.abs(np.asarray(ref, dtype=np.float32) - np.asarray(test, dtype=np.float32))
        err_map = diff.mean(axis=-1)
        return err_map, float(np.mean(err_map)), {}


class _ParamFlip(_MockFlip):
    """HDR-FLIP stand-in that accepts and records locked exposure parameters."""

    def evaluate(self, ref, test, mode, applyMagma=False, parameters=None):
        self.calls.append((mode, applyMagma, parameters))
        diff = np.abs(np.asarray(ref, dtype=np.float32) - np.asarray(test, dtype=np.float32))
        err_map = diff.mean(axis=-1)
        return err_map, float(np.mean(err_map)), parameters or {}


def _write_clip_mv_depth(clip_dir: Path, frame_idx: int,
                         mv: np.ndarray, depth: np.ndarray) -> None:
    (clip_dir / f"f{frame_idx:02d}_mv.bin").write_bytes(mv.astype("<f2").tobytes())
    (clip_dir / f"f{frame_idx:02d}_depth.bin").write_bytes(depth.astype("<f4").tobytes())


class TestVerifyDllHdrFrameLoading(unittest.TestCase):
    def test_load_hdr_frame_detects_raw_bin_and_array_formats(self):
        oh, ow = 2, 2
        rgb = np.array([
            [[1.0, 0.5, 1.5], [0.25, 2.0, 0.0]],
            [[0.0, 0.125, 4.0], [3.0, 0.75, 1.25]],
        ], dtype=np.float32)
        alpha = np.full((oh, ow, 1), 0.5, dtype=np.float32)
        rgba = np.concatenate([rgb, alpha], axis=-1)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # R11G11B10F packed uint32 LE (4 B/px)
            r_bits = np.array([[960, 832], [0, 1056]], dtype=np.uint32)
            g_bits = np.array([[896, 1024], [768, 928]], dtype=np.uint32)
            b_bits = np.array([[496, 0], [544, 488]], dtype=np.uint32)
            packed = r_bits | (g_bits << 11) | (b_bits << 22)
            p_r11 = d / "frame_r11.bin"
            p_r11.write_bytes(packed.astype("<u4").tobytes())
            got = vd.load_hdr_frame(p_r11, ow, oh)
            self.assertEqual(got.shape, (oh, ow, 3))
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_allclose(got, rgb, atol=1e-6)

            # RGB16F (6 B/px)
            p_rgb16 = d / "frame_rgb16.bin"
            p_rgb16.write_bytes(rgb.astype("<f2").tobytes())
            np.testing.assert_allclose(vd.load_hdr_frame(p_rgb16, ow, oh), rgb, atol=1e-6)

            # RGBA16F (8 B/px, alpha dropped)
            p_rgba16 = d / "frame_rgba16.bin"
            p_rgba16.write_bytes(rgba.astype("<f2").tobytes())
            got = vd.load_hdr_frame(p_rgba16, ow, oh)
            self.assertEqual(got.shape, (oh, ow, 3))
            np.testing.assert_allclose(got, rgb, atol=1e-6)

            # RGB32F (12 B/px)
            p_rgb32 = d / "frame_rgb32.bin"
            p_rgb32.write_bytes(rgb.astype("<f4").tobytes())
            np.testing.assert_allclose(vd.load_hdr_frame(p_rgb32, ow, oh), rgb, atol=1e-7)

            # .npy (extra alpha channel dropped, cast to float32)
            p_npy = d / "frame.npy"
            np.save(p_npy, rgba.astype(np.float32))
            got = vd.load_hdr_frame(p_npy, ow, oh)
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_allclose(got, rgb, atol=1e-7)

            # .npz keyed by gt_color
            p_npz = d / "frame.npz"
            np.savez(p_npz, gt_color=rgb.astype(np.float16),
                     unused=np.zeros((oh, ow), dtype=np.float32))
            np.testing.assert_allclose(vd.load_hdr_frame(p_npz, ow, oh), rgb, atol=1e-6)

            # unsupported raw size is rejected
            p_bad = d / "bad.bin"
            p_bad.write_bytes(b"\x00" * 7)
            with self.assertRaises(ValueError):
                vd.load_hdr_frame(p_bad, ow, oh)


class TestVerifyDllGroundTruthMetrics(unittest.TestCase):
    def test_evaluate_frames_vs_reference_and_summarize_gt_metrics(self):
        rw, rh, ow, oh = 4, 2, 4, 2
        cols = np.array([0.1, 0.2, 0.4, 0.8], dtype=np.float32)
        zeros = np.zeros((oh, ow, 3), dtype=np.float32)
        test_frames = [
            zeros.copy(),
            np.broadcast_to(cols[None, :, None], (oh, ow, 3)).astype(np.float32).copy(),
        ]
        ref_frames = [zeros.copy(), zeros.copy()]

        mv0 = np.zeros((rh, rw, 2), dtype=np.float32)
        mv1 = np.zeros((rh, rw, 2), dtype=np.float32)
        mv1[:, 1, 0] = -1.0 / ow  # motion: 1 px shift, in bounds, depth-consistent
        mv1[:, 3, 0] = 10.0 / ow  # out of bounds -> disoccluded
        depth0 = np.ones((rh, rw), dtype=np.float32)
        depth1 = np.ones((rh, rw), dtype=np.float32)
        depth1[:, 2] = 0.0  # depth mismatch vs warped prev -> disoccluded

        with tempfile.TemporaryDirectory() as td:
            clip = Path(td)
            _write_clip_mv_depth(clip, 0, mv0, depth0)
            _write_clip_mv_depth(clip, 1, mv1, depth1)
            flip = _MockFlip()
            metrics = vd.evaluate_frames_vs_reference(
                test_frames, ref_frames, clip, rw, rh, ow, oh, flip, None,
            )

        self.assertEqual([c[0] for c in flip.calls], ["HDR", "HDR"])
        self.assertTrue(all(c[1] is False for c in flip.calls))

        err1 = np.broadcast_to(cols[None, :], (oh, ow))
        self.assertAlmostEqual(metrics["flip_mean"][0], 0.0, places=6)
        self.assertAlmostEqual(metrics["flip_mean"][1], float(np.mean(err1)), places=6)
        self.assertAlmostEqual(metrics["flip_p99"][1], float(np.percentile(err1, 99)), places=6)
        self.assertEqual(metrics["flip_static"][0], 0.0)
        self.assertIsNone(metrics["flip_motion"][0])
        self.assertIsNone(metrics["flip_disocc"][0])
        self.assertAlmostEqual(metrics["flip_static"][1], 0.1, places=6)
        self.assertAlmostEqual(metrics["flip_motion"][1], 0.2, places=6)
        self.assertAlmostEqual(metrics["flip_disocc"][1], 0.6, places=6)
        self.assertIsNone(metrics["t_mae"][0])
        self.assertAlmostEqual(metrics["t_mae"][1], 0.15, places=6)
        self.assertAlmostEqual(metrics["t_rmse"][1], float(np.sqrt(0.025)), places=6)
        # Locked clip-level exposure range is recorded and shared by all frames.
        self.assertEqual(
            metrics["hdr_exposure_range"],
            list(vd.estimate_clip_hdr_exposures(ref_frames)),
        )
        self.assertEqual(len(metrics["hdr_exposure_range"]), 2)
        # PU21 statistics are computed per frame (frame 0 identical -> 99 dB).
        for key in ("pu21_psnr_db", "pu21_mae", "pu21_bias_mean",
                    "pu21_bias_p95", "chroma_bias_rg", "chroma_bias_yb"):
            self.assertEqual(len(metrics[key]), 2)
        self.assertEqual(metrics["pu21_psnr_db"][0], 99.0)
        self.assertLess(metrics["pu21_psnr_db"][1], 99.0)
        self.assertEqual(metrics["pu21_bias_mean"][0], 0.0)
        self.assertGreater(metrics["pu21_bias_mean"][1], 0.0)
        # Attribution lists exist; ref is black so no highlight pixels.
        self.assertEqual(metrics["flip_highlight"], [None, None])
        self.assertEqual(len(metrics["flip_depth_edge"]), 2)

        mse1 = float(np.mean(cols ** 2))
        psnr1 = float(10.0 * np.log10(1.0 / mse1))
        mu = 0.1174 * np.log1p(150.0 * cols)
        mu_psnr1 = float(10.0 * np.log10(1.0 / float(np.mean(mu ** 2))))
        self.assertEqual(metrics["psnr_db"][0], 99.0)
        self.assertAlmostEqual(metrics["psnr_db"][1], psnr1, places=6)
        self.assertEqual(metrics["mulaw_psnr_db"][0], 99.0)
        self.assertAlmostEqual(metrics["mulaw_psnr_db"][1], mu_psnr1, places=6)
        self.assertIsNone(metrics["fvvdp_jod"])

        cases = [
            {"name": "real_0", "gt_metrics": metrics},
            {"name": "std_1080_q", "gt_metrics": None},
        ]
        summary = vd.summarize_gt_metrics(cases)
        self.assertIsNotNone(summary["mean_pu21_psnr_db"])
        self.assertIsNotNone(summary["max_pu21_bias_abs"])
        self.assertGreater(summary["max_pu21_bias_abs"], 0.0)
        self.assertIn("mean_pu21_mae", summary)
        self.assertIn("max_flip_highlight", summary)
        self.assertAlmostEqual(summary["mean_flip"], 0.1875, places=6)
        self.assertAlmostEqual(summary["max_flip_mean"], 0.375, places=6)
        self.assertAlmostEqual(summary["max_flip_p99"],
                               float(np.percentile(err1, 99)), places=6)
        self.assertAlmostEqual(summary["mean_flip_static"], 0.05, places=6)
        self.assertAlmostEqual(summary["mean_flip_motion"], 0.2, places=6)
        self.assertAlmostEqual(summary["mean_flip_disocc"], 0.6, places=6)
        self.assertAlmostEqual(summary["mean_t_mae"], 0.15, places=6)
        self.assertAlmostEqual(summary["max_t_mae"], 0.15, places=6)
        self.assertAlmostEqual(summary["mean_psnr_db"], (99.0 + psnr1) / 2.0, places=6)
        self.assertAlmostEqual(summary["mean_mulaw_psnr_db"], (99.0 + mu_psnr1) / 2.0, places=6)
        self.assertIsNone(summary["mean_fvvdp_jod"])
        self.assertIsNone(summary["min_fvvdp_jod"])
        self.assertEqual(vd.summarize_gt_metrics([{"name": "real_0"}]), {})

    def test_evaluate_frames_locks_clip_exposure_across_frames(self):
        rw, rh, ow, oh = 4, 2, 4, 2
        dark = np.full((oh, ow, 3), 0.05, dtype=np.float32)
        bright = np.full((oh, ow, 3), 1.5, dtype=np.float32)
        ref_frames = [dark, bright]
        test_frames = [dark * 0.9, bright * 0.9]
        flip = _ParamFlip()
        metrics = vd.evaluate_frames_vs_reference(
            test_frames, ref_frames, None, rw, rh, ow, oh, flip, None
        )
        exp = vd.estimate_clip_hdr_exposures(ref_frames)
        expected_params = {"startExposure": exp[0], "stopExposure": exp[1]}
        self.assertEqual(metrics["hdr_exposure_range"], [exp[0], exp[1]])
        self.assertEqual(len(flip.calls), 2)
        for mode, apply_magma, params in flip.calls:
            self.assertEqual(mode, "HDR")
            self.assertIs(apply_magma, False)
            self.assertEqual(params, expected_params)
        # Per-frame auto stops would drift between dark and bright frames; the
        # locked clip-wide range matches neither single-frame estimate.
        dark_exp = vd.estimate_clip_hdr_exposures([dark])
        bright_exp = vd.estimate_clip_hdr_exposures([bright])
        self.assertNotEqual(dark_exp, bright_exp)
        self.assertNotEqual(exp, dark_exp)
        self.assertNotEqual(exp, bright_exp)


class TestVerifyDllOfflineGtCli(unittest.TestCase):
    def test_primary_dumps_with_gt_dir_emits_gt_report(self):
        oh, ow = 12, 16
        frames = 2
        cols = np.linspace(0.0, 0.5, ow, dtype=np.float32)
        expected = np.broadcast_to(cols[None, :, None], (oh, ow, 3)).astype(np.float32)
        loaded = expected.astype("<f2").astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clips_dir = root / "clips"
            dumps_dir = root / "dumps"
            gt_dir = root / "gt"
            for sub in (clips_dir / "clip0", dumps_dir / "clip0", gt_dir / "clip0"):
                sub.mkdir(parents=True)
            for fi in range(frames):
                (dumps_dir / "clip0" / f"f{fi:02d}.bin").write_bytes(
                    expected.astype("<f2").tobytes()
                )
                (gt_dir / "clip0" / f"f{fi:02d}_gt.bin").write_bytes(
                    np.zeros((oh, ow, 3), dtype="<f2").tobytes()
                )
                _write_clip_mv_depth(
                    clips_dir / "clip0", fi,
                    np.zeros((oh, ow, 2), dtype=np.float32),
                    np.ones((oh, ow), dtype=np.float32),
                )
            json_out = root / "report.json"
            flip = _MockFlip()
            cases = [("real_0", f"{ow}x{oh}", f"{ow}x{oh}", frames, [])]
            stdout = io.StringIO()
            with mock.patch.object(vd, "suite_cases", return_value=cases), \
                    mock.patch.object(vd, "load_flip_evaluator", return_value=flip):
                with contextlib.redirect_stdout(stdout):
                    rc = vd.main([
                        "--primary-dumps", str(dumps_dir),
                        "--gt-dir", str(gt_dir),
                        "--clips-dir", str(clips_dir),
                        "--suite", "real",
                        "--cases", "real_0",
                        "--label", "xess-test",
                        "--skip-timings",
                        "--lock-file", str(root / ".gpu.lock"),
                        "--git-sha", "deadbeef",
                        "--json-out", str(json_out),
                    ])
            self.assertEqual(rc, 0, stdout.getvalue())
            report = json.loads(json_out.read_text(encoding="utf8"))
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["provider"]["dll"], "xess-test")
            self.assertEqual(report["gt_dir"], "gt")
            self.assertEqual(len(report["cases"]), 1)
            case = report["cases"][0]
            self.assertTrue(case["passed"])
            gt_metrics = case["gt_metrics"]
            self.assertIsInstance(gt_metrics, dict)
            expected_flip = float(np.mean(loaded))
            self.assertEqual(len(gt_metrics["flip_mean"]), frames)
            for v in gt_metrics["flip_mean"]:
                self.assertAlmostEqual(v, expected_flip, places=6)
            for key in ("flip_static", "flip_motion", "flip_disocc",
                        "t_mae", "psnr_db", "mulaw_psnr_db"):
                self.assertEqual(len(gt_metrics[key]), frames)
            gt_summary = report["gt_summary"]
            self.assertIsInstance(gt_summary, dict)
            self.assertAlmostEqual(gt_summary["mean_flip"], expected_flip, places=6)
            expected_psnr = float(10.0 * np.log10(1.0 / float(np.mean(loaded ** 2))))
            self.assertAlmostEqual(gt_summary["mean_psnr_db"], expected_psnr, places=4)
            self.assertEqual(len(flip.calls), frames)

    def test_real_cases_discovers_numeric_clip_dirs_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("clip0", "clip2", "clip10", "clip1", "_tmp", "notes"):
                (root / name).mkdir()
            cases = vd.real_cases(root)
            self.assertEqual([c[0] for c in cases], ["real_0", "real_1", "real_2", "real_10"])
            missing = vd.real_cases(root / "does_not_exist")
            self.assertEqual([c[0] for c in missing], ["real_0", "real_1", "real_2", "real_3"])


if __name__ == "__main__":
    unittest.main()
