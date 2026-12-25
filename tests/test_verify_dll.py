#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for provider/scripts/verify_dll.py accuracy tier gates & summaries."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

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
        self.assertGreaterEqual(float(test_vid.min()), 0.0)
        self.assertGreaterEqual(float(ref_vid.min()), 0.0)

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


if __name__ == "__main__":
    unittest.main()
