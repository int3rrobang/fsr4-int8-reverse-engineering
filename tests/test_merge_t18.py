# SPDX-License-Identifier: MIT
"""CPU unit tests for the FP32-EMA semantic / Fisher t18 merger."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PUBLIC_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

try:
    import torch

    from lite_model import LiteArchConfig, LiteUpscaler
    from t18_io import INT8_LAYERS, T18_SIZE, parse_t18
    import merge_t18

    _HAS_TORCH = True
except ModuleNotFoundError:
    _HAS_TORCH = False


def _base_state(seed: int = 0) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = LiteUpscaler(LiteArchConfig.from_preset("fast_grid_v2"))
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _perturbed_state(base: dict[str, torch.Tensor], seed: int, scale: float = 1.5) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for k, v in base.items():
        noise = torch.randn(v.shape, generator=g) * scale
        if k == "pre_stem_w":
            noise[:, :, 7] = 0.0
        if k.endswith("_w"):
            out[k] = (v + noise).clamp(-110.0, 110.0).float()
        else:
            out[k] = (v + noise).float()
    return out


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestMergeT18(unittest.TestCase):
    def test_semantic_identity_roundtrip_byte_identical(self) -> None:
        base = _base_state(1)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_pt = td / "a.pt"
            a2_pt = td / "a2.pt"
            torch.save({"ema": base}, a_pt)
            torch.save({"ema": base}, a2_pt)
            out = td / "merged.bin"
            rc = merge_t18.main(
                ["--mode", "semantic", "--model", str(a_pt), "--model", str(a2_pt), "--out", str(out)]
            )
            self.assertEqual(rc, 0)
            expected = merge_t18.state_to_t18(base)
            raw = out.read_bytes()
            self.assertEqual(len(raw), T18_SIZE)
            self.assertEqual(raw, expected)

            # Also verify the raw t18 .bin loader path (A, A) -> A.
            a_bin = td / "a.bin"
            a_bin.write_bytes(expected)
            out_bin = td / "merged_from_bin.bin"
            merge_t18.main(
                ["--mode", "semantic", "--model", str(a_bin), "--model", str(a_bin), "--out", str(out_bin)]
            )
            self.assertEqual(out_bin.read_bytes(), expected)

    def test_semantic_sharp_head_isolation(self) -> None:
        base = _base_state(2)
        other = _perturbed_state(base, 99, scale=2.0)
        # Ensure the sharp head actually changes after quantization.
        other["post_ct2d_w"][:, 1:3, :] += 2.0
        other["post_ct2d_b"][1:3] += 2.0
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_pt = td / "a.pt"
            b_pt = td / "b.pt"
            torch.save({"ema": base}, a_pt)
            torch.save({"ema": other}, b_pt)
            out = td / "sharp_only.bin"
            merge_t18.main(
                [
                    "--mode", "semantic",
                    "--model", str(a_pt), "--model", str(b_pt),
                    "--fine", "1,0",
                    "--coarse", "1,0",
                    "--post-trunk", "1,0",
                    "--corr", "1,0",
                    "--sharp", "0,1",
                    "--bf", "1,0",
                    "--rec", "1,0",
                    "--out", str(out),
                ]
            )
            got = parse_t18(out.read_bytes())
            ref_a = parse_t18(merge_t18.state_to_t18(base))
            ref_b = parse_t18(merge_t18.state_to_t18(other))

            self.assertEqual(set(got), set(ref_a))
            for key, val in got.items():
                if key == "post_ct2d_w":
                    keep = [0, 3, 4, 5, 6, 7]
                    np.testing.assert_array_equal(val[:, keep, :], ref_a[key][:, keep, :])
                    np.testing.assert_array_equal(val[:, 1:3, :], ref_b[key][:, 1:3, :])
                    self.assertFalse(np.array_equal(val[:, 1:3, :], ref_a[key][:, 1:3, :]))
                elif key == "post_ct2d_b":
                    keep = [0, 3, 4, 5, 6, 7]
                    np.testing.assert_array_equal(val[keep], ref_a[key][keep])
                    np.testing.assert_array_equal(val[1:3], ref_b[key][1:3])
                    self.assertFalse(np.array_equal(val[1:3], ref_a[key][1:3]))
                else:
                    self.assertEqual(val.tobytes(), ref_a[key].tobytes(), f"{key} changed")

    def test_fp32_half_tie_rescue(self) -> None:
        zero = {k: torch.zeros_like(v) for k, v in _base_state(0).items()}
        layer = "p1_pw1_w"
        state_a = {k: v.clone() for k, v in zero.items()}
        state_b = {k: v.clone() for k, v in zero.items()}
        state_a[layer] = torch.full_like(zero[layer], 0.46)
        state_b[layer] = torch.full_like(zero[layer], 0.62)

        # Naive quantized merge: round(0.46)=0, round(0.62)=1 -> 0.5 tie -> banker's 0.
        qa = np.clip(np.rint(state_a[layer].numpy()), -128, 127).astype(np.int64)
        qb = np.clip(np.rint(state_b[layer].numpy()), -128, 127).astype(np.int64)
        self.assertTrue(np.all(qa == 0))
        self.assertTrue(np.all(qb == 1))
        q_naive = np.rint(0.5 * (qa + qb)).astype(np.int64)
        self.assertTrue(np.all(q_naive == 0))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_pt = td / "a.pt"
            b_pt = td / "b.pt"
            torch.save({"ema": state_a}, a_pt)
            torch.save({"ema": state_b}, b_pt)
            out = td / "merged.bin"
            merge_t18.main(
                ["--mode", "semantic", "--model", str(a_pt), "--model", str(b_pt), "--out", str(out)]
            )
            parsed = parse_t18(out.read_bytes())
            np.testing.assert_array_equal(parsed[layer], np.ones_like(parsed[layer], dtype=np.int8))
            for spec in INT8_LAYERS:
                if spec.name != "p1_pw1":
                    np.testing.assert_array_equal(parsed[f"{spec.name}_w"], np.zeros(spec.w_shape, dtype=np.int8))

        report = merge_t18.inspect_models([state_a, state_b], zero, ["a", "b"])
        t = report["ties"]["pairs"]["0,1"]["layers"]["p1_pw1"]
        n_elem = int(state_a[layer].numel())
        self.assertEqual(t["ties"], n_elem)
        self.assertEqual(t["rescued"], n_elem)
        self.assertEqual(t["changed"], n_elem)

    def test_fisher_merge_sanity_deterministic_and_shares(self) -> None:
        base = _base_state(3)
        other = _perturbed_state(base, 123, scale=1.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_pt = td / "a.pt"
            b_pt = td / "b.pt"
            torch.save({"ema": base}, a_pt)
            torch.save({"ema": other}, b_pt)
            out1 = td / "fisher1.bin"
            out2 = td / "fisher2.bin"
            pt1 = td / "fisher1.pt"
            common = [
                "--mode", "fisher",
                "--model", str(a_pt), "--model", str(b_pt),
                "--fisher-probe", "strobe_static",
                "--loss-focus", "balanced",
                "--probe-frames", "3",
                "--device", "cpu",
                "--seed", "7",
                "--prior", "1e-12",
            ]
            merge_t18.main(common + ["--out", str(out1), "--pt-out", str(pt1)])
            merge_t18.main(common + ["--out", str(out2)])

            raw1 = out1.read_bytes()
            raw2 = out2.read_bytes()
            self.assertEqual(len(raw1), T18_SIZE)
            self.assertEqual(raw1, raw2)
            parsed = parse_t18(raw1)
            for spec in INT8_LAYERS:
                self.assertEqual(parsed[f"{spec.name}_w"].shape, spec.w_shape)
                self.assertEqual(parsed[f"{spec.name}_b"].shape, (spec.b_count,))
                self.assertTrue(np.all(np.abs(parsed[f"{spec.name}_w"]) <= 128))

            payload = torch.load(pt1, map_location="cpu", weights_only=False)
            self.assertEqual(set(payload), {"ema", "model", "merge_meta"})
            merged = payload["ema"]
            self.assertEqual(set(merged), set(merge_t18.PARAM_KEYS))
            for k, v in merged.items():
                self.assertTrue(torch.isfinite(v).all(), f"non-finite merged parameter {k}")
                self.assertTrue(torch.equal(v, payload["model"][k]))

            meta = payload["merge_meta"]
            eff = meta["effective_shares"]
            self.assertEqual(set(eff), set(merge_t18.PARAM_KEYS))
            for k, vals in eff.items():
                self.assertEqual(len(vals), 2)
                self.assertAlmostEqual(sum(vals), 1.0, places=5, msg=f"layer share sum {k}")
                self.assertTrue(all(0.0 <= x <= 1.0 + 1e-9 for x in vals))
            heads = meta["head_shares"]
            self.assertEqual(set(heads), set(merge_t18.HEAD_NAMES))
            for h, d in heads.items():
                self.assertAlmostEqual(sum(d["weight"]), 1.0, places=5, msg=f"{h} weight share sum")
                self.assertAlmostEqual(sum(d["bias"]), 1.0, places=5, msg=f"{h} bias share sum")


if __name__ == "__main__":
    unittest.main()
