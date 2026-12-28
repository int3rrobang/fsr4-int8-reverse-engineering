# SPDX-License-Identifier: MIT
"""CPU unit tests for the FSR 4.1.2 Lite training/t18 utilities (no PyTorch required)."""
from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

import numpy as np

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PUBLIC_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from t18_io import INT8_LAYERS, T18_SIZE, pack_t18, parse_t18
from lite_numpy_ref import run_post_numpy, run_pre_numpy, run_unet_numpy, unpack_r11g11b10f
from prepare_s2r_hdr import (
    convert_s2r_depth_to_inv,
    convert_s2r_flow_to_px,
    select_stratified_scenes,
    verify_scene_warp,
)


def _make_random_t18(seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {
        "pre_stem_w": rng.uniform(-0.25, 0.25, size=(4, 16, 8)).astype(np.float16),
        "pre_stem_b": rng.uniform(-0.1, 0.1, size=(16,)).astype(np.float32),
    }
    t["pre_stem_w"][:, :, 7] = 0
    for spec in INT8_LAYERS:
        t[f"{spec.name}_w"] = rng.integers(-64, 64, size=spec.w_shape, dtype=np.int8)
        t[f"{spec.name}_b"] = rng.integers(-512, 512, size=(spec.b_count,), dtype=np.int32)
    return pack_t18(t)


class TestTrainingT18(unittest.TestCase):
    def test_t18_pack_parse_roundtrip_byte_exact(self) -> None:
        raw = _make_random_t18(42)
        self.assertEqual(len(raw), T18_SIZE)
        # Unused padding regions must stay zero
        self.assertEqual(raw[1088:1152], b"\x00" * 64)
        parsed = parse_t18(raw)
        repacked = pack_t18(parsed)
        self.assertEqual(repacked, raw)

    def test_r11g11b10f_unpack_known_values(self) -> None:
        # 1.0 in R11/G11 (exp=15, mant=0 -> 15<<6 = 960), B10 (exp=15, mant=0 -> 15<<5 = 480)
        one = np.array([(480 << 22) | (960 << 11) | 960], dtype=np.uint32)
        rgb = unpack_r11g11b10f(one)
        np.testing.assert_allclose(rgb[0], [1.0, 1.0, 1.0], atol=1e-6)
        zero = np.array([0], dtype=np.uint32)
        np.testing.assert_allclose(unpack_r11g11b10f(zero)[0], [0.0, 0.0, 0.0], atol=1e-6)

    def test_numpy_ref_full_and_stride05_finite(self) -> None:
        tensors = parse_t18(_make_random_t18(9))
        rng = np.random.default_rng(11)
        lr_c = rng.uniform(0.0, 2.0, size=(24, 32, 3)).astype(np.float32)
        lr_d = rng.uniform(0.0, 1.0, size=(24, 32)).astype(np.float32)
        lr_mv = rng.uniform(-0.02, 0.02, size=(24, 32, 2)).astype(np.float32)
        hist = np.zeros((32, 48, 3), dtype=np.float32)
        rec = np.zeros((32, 48, 4), dtype=np.float32)

        for grid_mode, h_mode in (("full", "catmull9"), ("stride05", "catmull5")):
            stem, reproj = run_pre_numpy(
                lr_c, lr_d, lr_mv, hist, rec, tensors, (32, 48), (0.0, 0.0),
                reset=True, grid_mode=grid_mode, history_mode=h_mode,
            )
            unet = run_unet_numpy(stem, tensors)
            out_lin, new_h, new_r, steer = run_post_numpy(
                unet, lr_c, reproj, tensors, (32, 48), (0.0, 0.0), grid_mode=grid_mode,
            )
            self.assertEqual(out_lin.shape, (32, 48, 3))
            self.assertEqual(new_h.shape, (32, 48, 3))
            self.assertEqual(new_r.shape, (32, 48, 4))
            self.assertEqual(steer.shape, (32, 48, 4))
            self.assertTrue(np.all(np.isfinite(out_lin)))
            self.assertTrue(np.all(out_lin >= 0.0))

    def test_all_training_modules_compile_cleanly(self) -> None:
        for py in sorted(TRAINING_DIR.glob("*.py")):
            py_compile.compile(str(py), doraise=True)

    def test_s2r_hdr_flow_depth_and_warp_conventions(self) -> None:
        # Synthetic 128x160 HDR frame shifted by (+6 px X, -4 px Y) between f0 and f1
        # curr_ndc - prev_ndc: dx_curr=+6 -> flow_R = +2*6/W; dy_curr=-4 (Y-down -> +4 Y-up) -> flow_G = +2*4/H
        h, w = 128, 160
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        f0 = np.stack([
            0.2 + 1.8 * (0.5 + 0.5 * np.sin(xx * 0.25) * np.cos(yy * 0.20)),
            0.1 + 1.2 * (0.5 + 0.5 * np.cos(xx * 0.18 + yy * 0.15)),
            0.3 + 2.5 * ((np.sin(xx * 0.35) > 0.7).astype(np.float32)),
        ], axis=-1).astype(np.float16)
        # f1(x, y) = f0(x - 6, y + 4)  => backward displacement (curr -> prev) is (-6, +4)
        f1 = np.roll(np.roll(f0, shift=6, axis=1), shift=-4, axis=0)
        flow_rgb = np.zeros((h, w, 3), dtype=np.float32)
        flow_rgb[..., 0] = +2.0 * 6.0 / float(w)   # R -> dx_px = -0.5 * R * W = -6
        flow_rgb[..., 1] = +2.0 * 4.0 / float(h)   # G -> dy_px = +0.5 * G * H = +4
        mv_px = convert_s2r_flow_to_px(flow_rgb)
        np.testing.assert_allclose(mv_px[..., 0], -6.0, atol=1e-4)
        np.testing.assert_allclose(mv_px[..., 1], +4.0, atol=1e-4)

        nw, ww = verify_scene_warp(np.stack([f0, f1], axis=0), np.stack([mv_px, mv_px], axis=0).astype(np.float16))
        self.assertLess(ww, nw * 0.15)

        # Depth inversion: closer (smaller cm) -> larger inv_depth; sky (>=60000) -> 0.0
        dep_rgb = np.zeros((2, 3, 3), dtype=np.float32)
        dep_rgb[0, 0, 0] = 200.0
        dep_rgb[0, 1, 0] = 2000.0
        dep_rgb[0, 2, 0] = 65504.0
        inv_d = convert_s2r_depth_to_inv(dep_rgb)
        self.assertGreater(inv_d[0, 0], inv_d[0, 1])
        self.assertGreater(inv_d[0, 1], 0.0)
        self.assertEqual(inv_d[0, 2], 0.0)

    def test_s2r_hdr_stratified_scene_selection(self) -> None:
        scenes = (
            [f"scene_{i}_FM" for i in range(20)]
            + [f"scene_{20 + i}_FM_Shake" for i in range(20)]
            + [f"scene_{40 + i}_LM" for i in range(20)]
            + [f"scene_{60 + i}_LM_Shake" for i in range(20)]
        )
        tr, va = select_stratified_scenes(scenes, n_train=24, n_val=4)
        self.assertEqual(len(tr), 24)
        self.assertEqual(len(va), 4)
        self.assertEqual(len(set(tr) & set(va)), 0)
        # All 4 motion categories represented in train
        cats = {"_".join(s.split("_")[2:]) for s in tr}
        self.assertEqual(cats, {"FM", "FM_Shake", "LM", "LM_Shake"})

    def test_locked_ood_scenes_strictly_disjoint_and_r11g11b10_roundtrip(self) -> None:
        import importlib.util

        ood_path = TRAINING_DIR.parent / "provider" / "scripts" / "build_ood_clips.py"
        spec = importlib.util.spec_from_file_location("build_ood_clips", ood_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        scenes = (
            [f"scene_{i}_FM" for i in range(40)]
            + [f"scene_{40 + i}_FM_Shake" for i in range(40)]
            + [f"scene_{80 + i}_LM" for i in range(40)]
            + [f"scene_{120 + i}_LM_Shake" for i in range(40)]
        )
        tr, va = select_stratified_scenes(scenes, n_train=30, n_val=4)
        ood = mod.select_locked_ood_scenes(scenes, exclude_train=30, exclude_val=4)
        ood_names = [s for s, _ in ood]
        self.assertEqual(len(ood), 6)
        self.assertEqual(len(set(ood_names)), 6)
        self.assertEqual(len(set(ood_names) & (set(tr) | set(va))), 0)
        self.assertEqual(sum(1 for _, m in ood if m == "static"), 1)
        cats = {"_".join(s.split("_")[2:]) for s in ood_names}
        self.assertEqual(cats, {"FM", "FM_Shake", "LM", "LM_Shake"})

        # R11G11B10F encode -> unpack round-trip across shadows, midtones, and bright HDR
        vals = np.array([[[0.0, 0.0, 0.0], [0.015, 0.18, 1.5], [12.0, 128.0, 400.0]]], dtype=np.float32)
        packed = mod.encode_r11g11b10(vals)
        unpacked = unpack_r11g11b10f(packed)
        np.testing.assert_allclose(unpacked, vals, rtol=0.05, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
