#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for the shared Rubric v2 evaluation metrics."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import metrics as em  # noqa: E402
import verify_dll as vd  # noqa: E402


class TestPU21Encoding(unittest.TestCase):
    def test_encode_bounds_anchors_and_monotonicity(self) -> None:
        # Clamping at the published valid domain.
        self.assertEqual(em.pu21_encode(-5.0), em.pu21_encode(0.005))
        self.assertEqual(em.pu21_encode(0.001), em.pu21_encode(em.PU21_L_MIN))
        self.assertEqual(em.pu21_encode(1e9), em.pu21_encode(em.PU21_L_MAX))
        self.assertIsInstance(em.pu21_encode(100.0), float)

        # Published banding_glare anchors: ~0 at 0.005, 100 nits ~256, ~595 at 10k.
        self.assertLess(em.pu21_encode(em.PU21_L_MIN), 1e-3)
        self.assertAlmostEqual(em.pu21_encode(100.0), 256.38, delta=0.05)
        self.assertAlmostEqual(em.pu21_encode(10000.0), 595.39, delta=0.05)
        self.assertAlmostEqual(em.PU21_PEAK, 595.39, delta=0.05)
        self.assertAlmostEqual(em.PU21_PEAK, em.pu21_encode(10000.0) - em.pu21_encode(0.005))

        # Strictly increasing over the valid luminance domain.
        lum = np.geomspace(em.PU21_L_MIN, em.PU21_L_MAX, 64)
        enc = em.pu21_encode(lum)
        self.assertEqual(enc.shape, lum.shape)
        self.assertTrue(bool(np.all(np.diff(enc) > 0.0)))

    def test_rgb_to_pu21_luma_weights_ref_white_and_sanitization(self) -> None:
        gray = np.ones((3, 4, 3), dtype=np.float32)
        np.testing.assert_allclose(
            em.rgb_to_pu21_luma(gray, ref_white_nits=200.0),
            em.pu21_encode(200.0),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            em.rgb_to_pu21_luma(gray, ref_white_nits=100.0),
            em.pu21_encode(100.0),
            atol=1e-9,
        )
        red = np.zeros((2, 2, 3), dtype=np.float32)
        red[..., 0] = 1.0
        np.testing.assert_allclose(
            em.rgb_to_pu21_luma(red, ref_white_nits=200.0),
            em.pu21_encode(0.2126 * 200.0),
            atol=1e-9,
        )
        dirty = np.full((2, 2, 3), -1.0, dtype=np.float32)
        dirty[0, 0, 0] = np.nan
        dirty[0, 0, 1] = np.inf
        np.testing.assert_allclose(
            em.rgb_to_pu21_luma(dirty, ref_white_nits=200.0),
            em.pu21_encode(0.0),
            atol=1e-9,
        )

    def test_compute_pu21_stats_identical_and_validation(self) -> None:
        ref = np.array([
            [[0.1, 0.2, 0.3], [0.5, 0.4, 0.3]],
            [[1.2, 1.0, 0.8], [0.0, 0.0, 0.0]],
        ], dtype=np.float32)
        st = em.compute_pu21_stats(ref, ref)
        self.assertEqual(st["pu21_psnr_db"], 99.0)
        self.assertEqual(st["pu21_mae"], 0.0)
        self.assertEqual(st["pu21_bias_mean"], 0.0)
        self.assertEqual(st["pu21_bias_p95"], 0.0)
        self.assertEqual(st["pu21_bias_abs_p95"], 0.0)
        self.assertAlmostEqual(st["chroma_bias_rg"], 0.0, places=12)
        self.assertAlmostEqual(st["chroma_bias_yb"], 0.0, places=12)

        with self.assertRaises(ValueError):
            em.compute_pu21_stats(ref[:1], ref)
        with self.assertRaises(ValueError):
            em.compute_pu21_stats(np.zeros((2, 2, 1)), np.zeros((2, 2, 1)))

    def test_signed_bias_catches_darkening_brightening_and_clamping(self) -> None:
        rng = np.random.default_rng(7)
        ref = rng.uniform(0.02, 0.6, size=(16, 16, 3)).astype(np.float32)
        ref[:2, :2, :] = 2.5  # HDR highlights above display white

        dark = em.compute_pu21_stats(ref * 0.8, ref)
        self.assertLess(dark["pu21_bias_mean"], -1.0)
        self.assertLess(dark["pu21_bias_p95"], 0.0)  # uniform darkening: tail signed too
        self.assertGreater(dark["pu21_bias_abs_p95"], abs(dark["pu21_bias_mean"]))
        self.assertGreaterEqual(dark["pu21_mae"], abs(dark["pu21_bias_mean"]))
        self.assertLess(dark["pu21_psnr_db"], 99.0)

        brighter = em.compute_pu21_stats(ref * 1.2, ref)
        self.assertGreater(brighter["pu21_bias_mean"], 1.0)
        self.assertGreater(brighter["pu21_bias_p95"], 0.0)

        clamped = em.compute_pu21_stats(np.minimum(ref, 1.0), ref)
        self.assertLess(clamped["pu21_bias_mean"], 0.0)
        # Different overall scale: identical stats (perceptual, not absolute).
        st_a = em.compute_pu21_stats(ref * 0.5, ref * 0.5)
        st_b = em.compute_pu21_stats(ref, ref)
        self.assertEqual(st_a["pu21_psnr_db"], st_b["pu21_psnr_db"])

    def test_chroma_bias_catches_color_shift_but_not_uniform_scale(self) -> None:
        ref = np.full((8, 8, 3), 0.2, dtype=np.float32)
        warm = ref.copy()
        warm[..., 0] *= 1.2
        warm[..., 2] *= 0.8
        st = em.compute_pu21_stats(warm, ref)
        self.assertGreater(st["chroma_bias_rg"], 0.1)
        self.assertGreater(st["chroma_bias_yb"], 0.1)

        cool = ref.copy()
        cool[..., 0] *= 0.8
        cool[..., 2] *= 1.2
        st_cool = em.compute_pu21_stats(cool, ref)
        self.assertLess(st_cool["chroma_bias_rg"], -0.1)
        self.assertLess(st_cool["chroma_bias_yb"], -0.1)

        uniform = em.compute_pu21_stats(ref * 0.7, ref)
        self.assertAlmostEqual(uniform["chroma_bias_rg"], 0.0, places=9)
        self.assertAlmostEqual(uniform["chroma_bias_yb"], 0.0, places=9)

    def test_pu21_error_map_matches_abs_diff(self) -> None:
        ref = np.full((2, 2, 3), 0.3, dtype=np.float32)
        cand = ref * 0.9
        err = em.pu21_error_map(cand, ref)
        expected = abs(em.rgb_to_pu21_luma(cand) - em.rgb_to_pu21_luma(ref))
        np.testing.assert_allclose(err, expected, atol=1e-5)
        self.assertEqual(err.dtype, np.float32)


class TestHdrExposureLocking(unittest.TestCase):
    def test_uniform_luminance_matches_flip_formula(self) -> None:
        frame = np.full((4, 4, 3), 0.2, dtype=np.float32)
        start, stop = em.estimate_clip_hdr_exposures([frame])
        expected = math.log2(em.HDR_FLIP_X_MAX / 0.2)
        self.assertAlmostEqual(start, expected, places=6)
        self.assertAlmostEqual(stop, expected, places=6)

        bright = np.full((4, 4, 3), 5.0, dtype=np.float32)
        dark = np.full((4, 4, 3), 0.05, dtype=np.float32)
        b = em.estimate_clip_hdr_exposures([bright])
        d = em.estimate_clip_hdr_exposures([dark])
        self.assertLess(b[0], d[0])
        self.assertLess(b[1], d[1])

    def test_clip_wide_max_and_median_lock_across_frames(self) -> None:
        f0 = np.full((4, 4, 3), 0.1, dtype=np.float32)
        f1 = np.full((4, 4, 3), 1.0, dtype=np.float32)
        start, stop = em.estimate_clip_hdr_exposures([f0, f1])
        y_max = 1.0
        y_median = float(np.median(np.concatenate([np.full(16, 0.1), np.full(16, 1.0)])))
        self.assertAlmostEqual(start, math.log2(em.HDR_FLIP_X_MAX / y_max), places=6)
        self.assertAlmostEqual(stop, math.log2(em.HDR_FLIP_X_MAX / y_median), places=6)
        self.assertLess(start, stop)

        # Same clip content in reverse order yields the same locked range.
        self.assertEqual(
            em.estimate_clip_hdr_exposures([f0, f1]),
            em.estimate_clip_hdr_exposures([f1, f0]),
        )
        # Explicit parameters dict carries both locked stops.
        self.assertEqual(
            em.hdr_flip_parameters((start, stop)),
            {"startExposure": start, "stopExposure": stop},
        )
        self.assertIsNone(em.hdr_flip_parameters(None))

    def test_zero_empty_dark_and_nonfinite_guards(self) -> None:
        zero = np.zeros((4, 4, 3), dtype=np.float32)
        self.assertEqual(em.estimate_clip_hdr_exposures([zero, zero]), (0.0, 0.0))
        self.assertEqual(em.estimate_clip_hdr_exposures([]), (0.0, 0.0))

        # Non-finite / negative pixels never poison the estimate.
        dirty = np.full((4, 4, 3), 0.2, dtype=np.float32)
        dirty[0, 0] = [np.nan, np.inf, -np.inf]
        dirty[1, 1] = [-5.0, -1.0, -2.0]
        clean = np.full((4, 4, 3), 0.2, dtype=np.float32)
        self.assertEqual(
            em.estimate_clip_hdr_exposures([dirty]),
            em.estimate_clip_hdr_exposures([clean]),
        )

        # Ultra-dark positive clip clamps to the guard floor and stays finite.
        tiny = np.full((2, 2, 3), 1e-9, dtype=np.float32)
        start, stop = em.estimate_clip_hdr_exposures([tiny])
        self.assertTrue(math.isfinite(start) and math.isfinite(stop))
        self.assertLessEqual(start, stop)
        self.assertAlmostEqual(
            start, math.log2(em.HDR_FLIP_X_MAX / em.HDR_FLIP_MIN_LUMA), places=6
        )

        # 2D grayscale frames are accepted as luminance directly.
        luma2d = np.full((4, 4), 0.3, dtype=np.float32)
        self.assertEqual(
            em.estimate_clip_hdr_exposures([luma2d]),
            em.estimate_clip_hdr_exposures([np.full((4, 4, 3), 0.3, dtype=np.float32)]),
        )

    def test_flip_evaluate_passes_parameters_only_when_supported(self) -> None:
        class _ParamFlip:
            def __init__(self):
                self.calls = []

            def evaluate(self, ref, test, mode, applyMagma=False, parameters=None):
                self.calls.append((mode, applyMagma, parameters))
                return np.zeros((2, 2), dtype=np.float32), 0.0, parameters

        class _LegacyFlip:
            def __init__(self):
                self.calls = []

            def evaluate(self, ref, test, mode, applyMagma=False):
                self.calls.append((mode, applyMagma))
                return np.zeros((2, 2), dtype=np.float32), 0.0, {}

        params = {"startExposure": -1.5, "stopExposure": 2.5}
        img = np.zeros((2, 2, 3), dtype=np.float32)
        pf = _ParamFlip()
        em.flip_evaluate(pf, img, img, "HDR", parameters=params)
        self.assertEqual(pf.calls[0], ("HDR", False, params))

        lf = _LegacyFlip()
        err, mean, _ = em.flip_evaluate(lf, img, img, "HDR", parameters=params)
        self.assertEqual(lf.calls[0], ("HDR", False))
        self.assertEqual(err.shape, (2, 2))

        # Signature accepts parameters but rejects them at runtime -> fallback.
        class _RuntimeRejectFlip:
            def __init__(self):
                self.calls = []

            def evaluate(self, ref, test, mode, applyMagma=False, parameters=None):
                if parameters:
                    raise TypeError("parameters unsupported")
                self.calls.append((mode, applyMagma))
                return np.zeros((2, 2), dtype=np.float32), 0.0, {}

        rf = _RuntimeRejectFlip()
        em.flip_evaluate(rf, img, img, "HDR", parameters=params)
        self.assertEqual(rf.calls, [("HDR", False)])


class TestAttributionMasks(unittest.TestCase):
    def test_masks_split_static_motion_disocc_and_depth_highlight(self) -> None:
        oh, ow = 8, 8
        err = np.zeros((oh, ow), dtype=np.float32)
        err[:, :] = 0.1
        err[0:2, 0:2] = 0.2  # motion region
        err[0:2, 2:4] = 0.8  # highlight region
        err[7, 7] = 0.6  # depth edge region / static

        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        mv[0:2, 0:2, 0] = 1.0 / ow  # mv_px == 1 >= 0.5 -> motion

        depth = np.zeros((oh, ow), dtype=np.float32)
        depth[:, 4:] = 1.0  # vertical step at column 3/4
        depth[7, 7] = 0.4  # isolated discontinuity
        prev_depth = depth.copy()

        ref = np.full((oh, ow, 3), 0.2, dtype=np.float32)
        ref[0:2, 2:4, :] = 2.0  # highlights above scene-linear 1.0

        masks = em.compute_attribution_masks(
            err, mv_up=mv, depth_up=depth, prev_depth_up=prev_depth, ref_rgb=ref
        )
        self.assertEqual(set(masks), {"static", "motion", "disocc", "depth_edge", "highlight"})
        # static/motion/disocc partition all pixels exactly once.
        total = (
            masks["static"].astype(int)
            + masks["motion"].astype(int)
            + masks["disocc"].astype(int)
        )
        np.testing.assert_array_equal(total, np.ones((oh, ow), dtype=int))
        self.assertFalse(bool(np.any(masks["disocc"])))
        self.assertTrue(bool(masks["motion"][0, 0]))
        self.assertTrue(bool(masks["static"][5, 5]))

        # Highlight mask is exactly the pixels with reference luminance > 1.0.
        highlight = np.zeros((oh, ow), dtype=bool)
        highlight[0:2, 2:4] = True
        np.testing.assert_array_equal(masks["highlight"], highlight)

        # Depth edge mask catches the vertical step but not flat interior columns.
        self.assertTrue(bool(np.any(masks["depth_edge"])))
        self.assertTrue(bool(masks["depth_edge"][4, 3]) or bool(masks["depth_edge"][4, 4]))
        self.assertFalse(bool(masks["depth_edge"][4, 1]))
        # A flat depth field yields no depth-edge pixels at all.
        flat_masks = em.compute_attribution_masks(
            err, depth_up=np.full((oh, ow), 0.5, np.float32)
        )
        self.assertFalse(bool(np.any(flat_masks["depth_edge"])))

        buckets = em.bucket_error_map(err, masks)
        self.assertAlmostEqual(buckets["highlight"], 0.8, places=6)
        self.assertAlmostEqual(buckets["motion"], 0.2, places=6)
        self.assertIsNotNone(buckets["depth_edge"])
        static_vals = err[masks["static"]]
        self.assertAlmostEqual(buckets["static"], float(static_vals.mean()), places=6)

    def test_masked_flip_preserves_verify_semantics_and_optional_masks(self) -> None:
        oh, ow = 4, 4
        err = np.zeros((oh, ow), dtype=np.float32)
        err[0:2, 0:2] = 0.1
        err[0:2, 2:4] = 0.2
        err[2:4, 0:2] = 0.4
        err[2:4, 2:4] = 0.8
        mv = np.zeros((oh, ow, 2), dtype=np.float32)
        mv[0:2, 2:4, 0] = -1.0 / ow
        mv[2:4, 2:4, 0] = 10.0 / ow
        depth_curr = np.ones((oh, ow), dtype=np.float32)
        depth_prev = np.ones((oh, ow), dtype=np.float32)
        depth_prev[2:4, 0:2] = 0.0
        res = em.compute_masked_flip(err, mv, depth_curr, depth_prev)
        self.assertAlmostEqual(res["flip_static"], 0.1, places=6)
        self.assertAlmostEqual(res["flip_motion"], 0.2, places=6)
        self.assertAlmostEqual(res["flip_disocc"], 0.6, places=6)
        # Flat depth -> no depth-edge bucket; no ref_rgb -> no highlight bucket.
        self.assertIsNone(res["flip_depth_edge"])
        self.assertIsNone(res["flip_highlight"])

        ref = np.full((oh, ow, 3), 0.1, dtype=np.float32)
        ref[0, 0] = 5.0
        res2 = em.compute_masked_flip(err, mv, depth_curr, depth_prev, ref_rgb=ref)
        self.assertAlmostEqual(res2["flip_highlight"], 0.1, places=6)
        self.assertIsNone(res2["flip_depth_edge"])

        # Without MV buffers, motion/static/disocc masks are unavailable but
        # the reference-only highlight mask still applies.
        masks = em.compute_attribution_masks(err, mv_up=None, depth_up=None, ref_rgb=ref)
        buckets = em.bucket_error_map(err, masks)
        self.assertIsNone(buckets["static"])
        self.assertIsNone(buckets["motion"])
        self.assertIsNone(buckets["disocc"])
        self.assertIsNone(buckets["depth_edge"])
        self.assertAlmostEqual(buckets["highlight"], 0.1, places=6)

    def test_highlight_threshold_is_strict_scene_linear(self) -> None:
        ref = np.full((2, 2, 3), 1.0, dtype=np.float32)
        ref[0, 0] = 1.0001
        ref[1, 1] = 0.9999
        err = np.zeros((2, 2), dtype=np.float32)
        masks = em.compute_attribution_masks(err, ref_rgb=ref)
        self.assertEqual(int(masks["highlight"].sum()), 1)
        self.assertTrue(bool(masks["highlight"][0, 0]))
        # 2D luma is accepted directly.
        masks2 = em.compute_attribution_masks(err, ref_rgb=np.array([[2.0, 0.5], [0.0, 0.5]]))
        self.assertEqual(int(masks2["highlight"].sum()), 1)

    def test_bucket_error_map_ignores_nonfinite_and_validates(self) -> None:
        err = np.array([[0.5, np.nan], [0.5, 1.0]], dtype=np.float32)
        masks = {
            "a": np.array([[True, True], [True, False]]),
            "empty": np.zeros((2, 2), dtype=bool),
        }
        out = em.bucket_error_map(err, masks)
        self.assertAlmostEqual(out["a"], 0.5, places=6)
        self.assertIsNone(out["empty"])
        with self.assertRaises(ValueError):
            em.bucket_error_map(err, {"bad": np.ones((3, 3), dtype=bool)})
        with self.assertRaises(ValueError):
            em.compute_attribution_masks(np.zeros((2, 2, 2)), ref_rgb=np.zeros((2, 2, 3)))


class TestPairedBootstrap(unittest.TestCase):
    def test_deterministic_improvement_lower_is_better(self) -> None:
        base = [0.10, 0.20, 0.30, 0.25, 0.15, 0.22, 0.18, 0.12]
        cand = [b * 0.85 for b in base]
        r1 = em.paired_bootstrap_delta(cand, base, higher_is_better=False, seed=0)
        r2 = em.paired_bootstrap_delta(cand, base, higher_is_better=False, seed=0)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["n"], 8)
        self.assertEqual(r1["verdict"], "improved")
        self.assertLess(r1["ci95_high"], 0.0)
        self.assertLess(r1["ci95_low"], r1["ci95_high"])
        self.assertAlmostEqual(r1["mean_delta"], float(np.mean(np.array(cand) - np.array(base))), places=12)
        self.assertAlmostEqual(r1["worst_delta"], max(c - b for c, b in zip(cand, base)), places=12)
        self.assertEqual((r1["wins"], r1["ties"], r1["losses"]), (8, 0, 0))

    def test_regression_and_higher_is_better_direction(self) -> None:
        base = [9.0, 9.2, 8.8, 9.5, 9.1, 9.3]
        worse = [b - 0.5 for b in base]
        r = em.paired_bootstrap_delta(worse, base, higher_is_better=True, seed=0)
        self.assertEqual(r["verdict"], "regressed")
        self.assertLess(r["ci95_high"], 0.0)
        self.assertAlmostEqual(r["worst_delta"], min(w - b for w, b in zip(worse, base)), places=12)
        self.assertEqual((r["wins"], r["ties"], r["losses"]), (0, 0, 6))

        better = [b + 0.4 for b in base]
        rb = em.paired_bootstrap_delta(better, base, higher_is_better=True, seed=0)
        self.assertEqual(rb["verdict"], "improved")
        self.assertGreater(rb["ci95_low"], 0.0)
        self.assertAlmostEqual(rb["worst_delta"], min(x - b for x, b in zip(better, base)), places=12)

        lower_worse = em.paired_bootstrap_delta([b + 0.1 for b in base], base, higher_is_better=False)
        self.assertEqual(lower_worse["verdict"], "regressed")
        self.assertGreater(lower_worse["ci95_low"], 0.0)
        self.assertAlmostEqual(lower_worse["worst_delta"], 0.1, places=12)

    def test_inconclusive_zero_and_symmetric_deltas(self) -> None:
        base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        zero = em.paired_bootstrap_delta(base, base, seed=0)
        self.assertEqual(zero["verdict"], "inconclusive")
        self.assertEqual((zero["wins"], zero["ties"], zero["losses"]), (0, 8, 0))
        self.assertEqual(zero["ci95_low"], 0.0)
        self.assertEqual(zero["ci95_high"], 0.0)

        sym = [-0.01, 0.01] * 4
        cand = [b + d for b, d in zip(base, sym)]
        r = em.paired_bootstrap_delta(cand, base, seed=0)
        self.assertEqual(r["verdict"], "inconclusive")
        self.assertLessEqual(r["ci95_low"], 0.0)
        self.assertGreaterEqual(r["ci95_high"], 0.0)
        self.assertEqual(r["wins"], 4)
        self.assertEqual(r["losses"], 4)

    def test_ci_boundary_constant_delta_and_empty_validation(self) -> None:
        base = [0.2] * 10
        improved = em.paired_bootstrap_delta([b - 0.01 for b in base], base, seed=0)
        self.assertEqual(improved["verdict"], "improved")
        self.assertAlmostEqual(improved["ci95_high"], -0.01, places=12)
        self.assertAlmostEqual(improved["ci95_low"], -0.01, places=12)

        flipped = em.paired_bootstrap_delta([b - 0.01 for b in base], base, higher_is_better=True, seed=0)
        self.assertEqual(flipped["verdict"], "regressed")

        empty = em.paired_bootstrap_delta([], [], seed=0)
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean_delta"])
        self.assertEqual(empty["verdict"], "inconclusive")

        dirty = em.paired_bootstrap_delta([0.1, float("nan"), 0.2], [0.2, 0.1, 0.3], seed=0)
        self.assertEqual(dirty["n"], 2)
        self.assertTrue(np.isfinite(dirty["mean_delta"]))

        with self.assertRaises(ValueError):
            em.paired_bootstrap_delta([0.1, 0.2], [0.1])


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _VdpMetricBase:
    def __init__(self, display_name=None, heatmap=None):
        self.display_name = display_name
        self.heatmap = heatmap
        self.predict_args = None

    def predict(self, test_vid, ref_vid, dim_order="FHWC", frames_per_second=60.0):
        self.predict_args = (
            np.array(test_vid, copy=True),
            np.array(ref_vid, copy=True),
            dim_order,
            frames_per_second,
        )
        return _FakeTensor(9.5), {}


def _vdp_module(ctor_name: str, fail_displays: tuple[str, ...] = ()):
    created = []

    class _Metric(_VdpMetricBase):
        def __init__(self, display_name=None, heatmap=None):
            super().__init__(display_name=display_name, heatmap=heatmap)
            created.append(self)

    mod = types.ModuleType(f"fake_{ctor_name}")
    if ctor_name == "fvvdp":
        def _ctor(display_name=None, heatmap=None):
            if display_name in fail_displays:
                raise RuntimeError(f"unsupported display {display_name}")
            return _Metric(display_name=display_name, heatmap=heatmap)
    else:
        def _ctor(display_name=None, heatmap=None):
            if display_name in fail_displays:
                raise RuntimeError(f"unsupported display {display_name}")
            return _Metric(display_name=display_name, heatmap=heatmap)
    setattr(mod, ctor_name, _ctor)
    return mod, created


class TestVdpNitsScaling(unittest.TestCase):
    def setUp(self) -> None:
        self.test_frames = [
            np.array([[[-0.5, 0.25, 2.0]]], dtype=np.float32),
            np.array([[[0.8, 0.0, 0.1]]], dtype=np.float32),
        ]
        self.ref_frames = [
            np.array([[[0.1, 0.1, 0.1]]], dtype=np.float32),
            np.array([[[0.6, 0.6, 0.6]]], dtype=np.float32),
        ]

    def test_fvvdp_and_cvvdp_scale_hdr_linear_to_nits(self) -> None:
        for ctor_name, fn in (
            ("fvvdp", vd.compute_fvvdp_jod),
            ("cvvdp", vd.compute_cvvdp_jod),
        ):
            mod, created = _vdp_module(ctor_name)
            jod = fn(mod, self.test_frames, self.ref_frames, fps=24.0, ref_white_nits=200.0)
            self.assertAlmostEqual(jod, 9.5, places=6)
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].display_name, "standard_hdr_linear")
            test_vid, ref_vid, dim_order, fps = created[0].predict_args
            self.assertEqual(test_vid.shape, (2, 1, 1, 3))
            np.testing.assert_allclose(test_vid[0], [[[0.0, 50.0, 400.0]]], atol=1e-4)
            np.testing.assert_allclose(test_vid[1], [[[160.0, 0.0, 20.0]]], atol=1e-4)
            np.testing.assert_allclose(ref_vid[0], [[[20.0, 20.0, 20.0]]], atol=1e-4)
            np.testing.assert_allclose(ref_vid[1], [[[120.0, 120.0, 120.0]]], atol=1e-4)
            self.assertEqual(dim_order, "FHWC")
            self.assertEqual(fps, 24.0)

            mod2, created2 = _vdp_module(ctor_name)
            fn(mod2, self.test_frames, self.ref_frames, ref_white_nits=100.0)
            test_vid2, ref_vid2, _, _ = created2[0].predict_args
            np.testing.assert_allclose(test_vid2[0], [[[0.0, 25.0, 200.0]]], atol=1e-4)
            np.testing.assert_allclose(ref_vid2[0], [[[10.0, 10.0, 10.0]]], atol=1e-4)

    def test_sdr_fallback_clips_to_unit_range_not_nits(self) -> None:
        for ctor_name, fn in (
            ("fvvdp", vd.compute_fvvdp_jod),
            ("cvvdp", vd.compute_cvvdp_jod),
        ):
            mod, created = _vdp_module(ctor_name, fail_displays=("standard_hdr_linear",))
            jod = fn(mod, self.test_frames, self.ref_frames, ref_white_nits=200.0)
            self.assertAlmostEqual(jod, 9.5, places=6)
            self.assertEqual(created[0].display_name, "standard_4k")
            test_vid, ref_vid, _, _ = created[0].predict_args
            np.testing.assert_allclose(test_vid[0], [[[0.0, 0.25, 1.0]]], atol=1e-6)
            np.testing.assert_allclose(test_vid[1], [[[0.8, 0.0, 0.1]]], atol=1e-6)
            np.testing.assert_allclose(ref_vid[0], [[[0.1, 0.1, 0.1]]], atol=1e-6)
            # Never multiplied by 200 in the SDR fallback.
            self.assertLessEqual(float(test_vid.max()), 1.0)

    def test_vdp_loaders_lazy_optional_and_cvvdp_preference(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"pycvvdp": None}):
            with contextlib.redirect_stderr(stderr):
                self.assertIsNone(vd.load_cvvdp_evaluator())
        self.assertIn("pycvvdp is not installed", stderr.getvalue())

        cv_mod, _ = _vdp_module("cvvdp")
        fv_mod, _ = _vdp_module("fvvdp")
        with mock.patch.dict(sys.modules, {"pycvvdp": cv_mod, "pyfvvdp": fv_mod}):
            backend, mod = vd.load_vdp_evaluator(prefer_cvvdp=True)
            self.assertEqual(backend, "cvvdp")
            self.assertIs(mod, cv_mod)
        with mock.patch.dict(sys.modules, {"pycvvdp": None, "pyfvvdp": fv_mod}):
            backend, mod = vd.load_vdp_evaluator(prefer_cvvdp=True)
            self.assertEqual(backend, "fvvdp")
            self.assertIs(mod, fv_mod)
        with mock.patch.dict(sys.modules, {"pycvvdp": None, "pyfvvdp": None}):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(vd.load_vdp_evaluator(prefer_cvvdp=True), (None, None))

    def test_evaluate_frames_uses_cvvdp_backend_when_selected(self) -> None:
        cv_mod, created = _vdp_module("cvvdp")
        test_frames = [np.full((4, 4, 3), 0.4, dtype=np.float32) for _ in range(2)]
        ref_frames = [np.full((4, 4, 3), 0.4, dtype=np.float32) for _ in range(2)]
        metrics = vd.evaluate_frames_vs_reference(
            test_frames, ref_frames, None, 4, 4, 4, 4,
            None, None, cvvdp_mod=cv_mod, vdp_backend="cvvdp",
        )
        self.assertEqual(metrics["vdp_backend"], "cvvdp")
        self.assertAlmostEqual(metrics["cvvdp_jod"], 9.5, places=6)
        self.assertIsNone(metrics["fvvdp_jod"])
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].display_name, "standard_hdr_linear")
        self.assertEqual(metrics["hdr_exposure_range"], list(vd.estimate_clip_hdr_exposures(ref_frames)))


if __name__ == "__main__":
    unittest.main()
