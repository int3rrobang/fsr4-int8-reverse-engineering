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


if __name__ == "__main__":
    unittest.main()
