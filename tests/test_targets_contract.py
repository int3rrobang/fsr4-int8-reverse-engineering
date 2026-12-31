#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Contract tests for plug-and-play GPU targets, scaffolder, and PR report validator."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "provider" / "scripts"
REPORT_TOOLS_DIR = REPO_ROOT / "tools" / "report"
TARGETS_DIR = REPO_ROOT / "provider" / "shaders" / "targets"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPORT_TOOLS_DIR))

import build_412_lite_dll as bld  # noqa: E402
import new_target as nt  # noqa: E402
import validate_report as vr  # noqa: E402

REQUIRED_TARGET_KEYS = (
    "schema",
    "name",
    "description",
    "release_default",
    "accuracy_tier",
    "gpus",
    "t18_layout",
    "overrides",
)


def _make_valid_report(tier: str = "exact", total_1080: float = 10.0,
                       total_720: float = 5.0, include_ref: bool = True) -> dict:
    cases = [
        {
            "name": c,
            "render": "1280x720",
            "output": "1920x1080",
            "frames": 2,
            "flags": [],
            "passed": True,
            "exact": (tier == "exact"),
            "fnv": ["0000000000000000", "0000000000000000"],
            "psnr_db": [999.0 if tier == "exact" else 44.0],
            "max_abs_diff": [0.0 if tier == "exact" else 0.005],
        }
        for c in vr.EXPECTED_CASES
    ]
    return {
        "report_schema_version": 1,
        "schema": vr.EXPECTED_SCHEMA,
        "generated_utc": "2026-12-24T00:00:00Z",
        "git_sha": "6161c82",
        "release_tag": None,
        "target_id": "generic",
        "adapter": "AMD Radeon RX 6600",
        "pci_id": "0x1002:0x73ff",
        "driver_version": "31.0.21921.1000",
        "vram_mb": 8192,
        "uma": False,
        "stable_power_active": False,
        "warmup_frames": 0,
        "measured_frames": 28,
        "suite_hash": vr.compute_suite_hash(cases),
        "environment": {
            "os": "Windows 11",
            "runtime": "native",
            "dxc_version": "1.9.2602.17",
        },
        "provider": {"dll": "amd_fidelityfx_upscaler_dx12.dll", "version": "4.1.2-lite", "version_id": 1},
        "ref": {"dll": "official.dll", "version": "4.1.2"} if include_ref else None,
        "tier": tier,
        "all_passed": True,
        "matrix_passed": True,
        "timings_passed": True,
        "summary": {"min_psnr_db": 999.0 if tier == "exact" else 44.0, "max_abs_diff": 0.0},
        "cases": cases,
        "timings": {
            "1080p_q": {"passed": True, "total_ms": total_1080},
            "720p_q": {"passed": True, "total_ms": total_720},
        },
    }


class TestTargetsContract(unittest.TestCase):
    def test_all_registered_targets_conform_to_schema(self):
        self.assertTrue(TARGETS_DIR.is_dir(), "provider/shaders/targets/ must exist")
        seen_names = set(nt.BUILTIN_TARGETS)
        cfgs = sorted(TARGETS_DIR.glob("*/target.json"))
        self.assertGreaterEqual(len(cfgs), 1, "expected at least one plugin target")

        for cfg_path in cfgs:
            tdir = cfg_path.parent
            data = json.loads(cfg_path.read_text(encoding="utf8"))
            for key in REQUIRED_TARGET_KEYS:
                self.assertIn(key, data, f"{cfg_path} missing key {key!r}")
            self.assertEqual(data["schema"], "fsr4_lite_target_v1")
            self.assertIsInstance(data["release_default"], bool)
            self.assertIn(data["accuracy_tier"], nt.VALID_TIERS)
            self.assertIn(data["t18_layout"], nt.VALID_T18_LAYOUTS)
            self.assertIsInstance(data["gpus"], list)
            self.assertGreater(len(data["gpus"]), 0)
            self.assertTrue((tdir / "README.md").is_file(), f"{tdir.name} missing README.md")

            for alias in [data["name"], *data.get("aliases", [])]:
                self.assertNotIn(alias, seen_names, f"duplicate target name/alias {alias!r}")
                seen_names.add(alias)

            self.assertIsInstance(data["overrides"], dict)
            for pix, rel in data["overrides"].items():
                self.assertTrue(pix.startswith("FFX_FSR4_PASS_"), f"unexpected pass key {pix!r}")
                shader_path = (tdir / rel).resolve()
                self.assertTrue(shader_path.is_file(), f"{cfg_path} override missing: {rel}")
                # Overrides may share shaders with a sibling target but must
                # stay inside provider/shaders/targets/.
                self.assertTrue(
                    shader_path.is_relative_to(TARGETS_DIR.resolve()),
                    f"{cfg_path} override escapes targets directory: {rel}",
                )

            # Optional declarative SPIR-V unroll config (absent = disabled).
            if "spirv_unroll_passes" in data:
                passes = data["spirv_unroll_passes"]
                self.assertIsInstance(passes, list, f"{cfg_path} spirv_unroll_passes must be a list")
                for pix in passes:
                    self.assertTrue(pix.startswith("FFX_FSR4_PASS_"), f"unexpected unroll pass {pix!r}")
            if "spirv_unroll_scales" in data:
                scales = data["spirv_unroll_scales"]
                self.assertIsInstance(scales, list, f"{cfg_path} spirv_unroll_scales must be a list")
                self.assertTrue(scales, f"{cfg_path} spirv_unroll_scales must not be empty")
                self.assertTrue(set(scales).issubset({1, 2, 4}),
                                f"{cfg_path} unsupported unroll scales {scales!r}")

    def test_build_script_list_targets_json(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "build_412_lite_dll.py"), "--list-targets", "--json"],
            capture_output=True, text=True, check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], "fsr4_lite_targets_v1")
        names = {t["name"] for t in payload["targets"]}
        self.assertTrue(
            {"generic", "fp32-exact", "vega-fast", "vega-fix", "vega-fp16"}.issubset(names)
        )
        # Aliases resolve to their canonical target instead of listing separately.
        self.assertNotIn("vega-opt", names)
        self.assertNotIn("vega_gfx9", names)
        by_name = {t["name"]: t for t in payload["targets"]}
        self.assertEqual(by_name["fp32-exact"]["accuracy_tier"], "exact")
        self.assertIn("vega-opt", by_name["fp32-exact"]["aliases"])
        self.assertIn("vega_gfx9", by_name["fp32-exact"]["aliases"])
        self.assertEqual(by_name["vega-fp16"]["accuracy_tier"], "approximate")

        # Declarative SPIR-V unroll config lives in target.json.
        discovered = bld.discover_targets()
        vega_fast = discovered["vega-fast"]
        self.assertEqual(vega_fast["spirv_unroll_passes"], [
            "FFX_FSR4_PASS_2", "FFX_FSR4_PASS_4", "FFX_FSR4_PASS_6",
            "FFX_FSR4_PASS_7", "FFX_FSR4_PASS_25",
        ])
        self.assertEqual(vega_fast["spirv_unroll_scales"], [1, 2])
        self.assertNotIn("spirv_unroll_passes", discovered["fp32-exact"])

        self.assertTrue(by_name["generic"]["release_default"])
        self.assertTrue(by_name["fp32-exact"]["release_default"])
        self.assertTrue(by_name["vega-fast"]["release_default"])
        self.assertFalse(by_name["vega-fix"]["release_default"])
        self.assertFalse(by_name["vega-fp16"]["release_default"])

        # CLI target lookup resolves aliases to the canonical fp32-exact spec.
        discovered = bld.discover_targets()
        for alias in ("fp32-exact", "vega-opt", "vega_gfx9"):
            self.assertEqual(discovered[alias]["name"], "fp32-exact")
        self.assertEqual(vr.resolve_target_tier("fp32-exact"), "exact")
        self.assertEqual(vr.resolve_target_tier("vega-opt"), "exact")
        self.assertEqual(vr.resolve_target_tier("vega_gfx9"), "exact")
        self.assertEqual(vr.resolve_target_tier("vega-fast"), "approximate")

    def test_neural_grid_capability_gate_generic_and_vega_fast(self):
        # FSR411_NEURAL_GRID is the shared capability gate for generic + fp32-exact + vega-fast.
        self.assertTrue(bld.neural_grid_enabled_for("generic", False))
        self.assertTrue(bld.neural_grid_enabled_for("fp32-exact", False))
        self.assertTrue(bld.neural_grid_enabled_for("vega-fast", True))
        for other in ("vega-fix", "vega-fp16"):
            self.assertFalse(bld.neural_grid_enabled_for(other, False))

        for rel in ("provider/host/CMakeLists.txt", "provider/vk/CMakeLists.txt"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf8")
            self.assertIn("option(FSR411_NEURAL_GRID", txt)
            self.assertIn("FSR411_NEURAL_GRID=1", txt)
            self.assertIn("if(FSR411_NEURAL_GRID)", txt)

        rt_cpp = (REPO_ROOT / "provider/common/runtime_config.cpp").read_text(encoding="utf8")
        self.assertIn(
            "bool NeuralGridCompiled() { return FSR411_LITE_1080 != 0 && FSR411_NEURAL_GRID != 0; }",
            rt_cpp,
        )
        rt_h = (REPO_ROOT / "provider/common/runtime_config.h").read_text(encoding="utf8")
        self.assertIn("#ifndef FSR411_NEURAL_GRID", rt_h)
        # ghost_guard MUST stay default off; hist_filter default on for the grid.
        self.assertIn("int ghostGuard = 0;", rt_h)
        self.assertIn("int histFilter = 1;", rt_h)

        pre, posta, postb = bld.grid_shader_sources("generic", False)
        self.assertEqual(
            [p.name for p in (pre, posta, postb)],
            ["pre_grid05.hlsl", "lite_postpass_a_grid.hlsl", "lite_postpass_b_grid.hlsl"],
        )
        for p in (pre, posta, postb):
            self.assertTrue(p.is_file(), f"missing generic grid shader {p}")

        f_pre, f_posta, f_postb = bld.grid_shader_sources("fp32-exact", False)
        self.assertEqual(
            [p.name for p in (f_pre, f_posta, f_postb)],
            ["pre_grid05_vega.hlsl", "lite_postpass_a_grid_vega.hlsl",
             "lite_postpass_b_grid.hlsl"],
        )
        for p in (f_pre, f_posta):
            self.assertIn("targets/fp32_exact", p.as_posix())
        for p in (f_pre, f_posta, f_postb):
            self.assertTrue(p.is_file(), f"missing fp32-exact grid shader {p}")

        v_pre, v_posta, v_postb = bld.grid_shader_sources("vega-fast", True)
        for p in (v_pre, v_posta, v_postb):
            self.assertIn("targets/vega_fast", p.as_posix())
            self.assertTrue(p.is_file())

    def test_new_target_scaffolder_and_collision_guard(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_targets = Path(td)
            tdir = nt.scaffold_target(
                name="rdna2-test",
                dir_name="rdna2_test",
                gpus=["AMD RX 6600"],
                tier="inexact",
                copy_passes=["FFX_FSR4_PASS_2"],
                targets_root=tmp_targets,
                shaders_root=REPO_ROOT / "provider" / "shaders",
            )
            cfg = json.loads((tdir / "target.json").read_text(encoding="utf8"))
            self.assertEqual(cfg["schema"], "fsr4_lite_target_v1")
            self.assertEqual(cfg["accuracy_tier"], "inexact")
            self.assertIs(cfg["release_default"], False)
            self.assertTrue((tdir / "README.md").is_file())
            self.assertTrue((tdir / cfg["overrides"]["FFX_FSR4_PASS_2"]).is_file())

            # Collision with existing plugin or builtin must raise
            with self.assertRaises(ValueError):
                nt.scaffold_target(
                    name="rdna2-test", dir_name="rdna2_other", gpus=["X"],
                    targets_root=tmp_targets, shaders_root=REPO_ROOT / "provider" / "shaders",
                )
            with self.assertRaises(ValueError):
                nt.scaffold_target(
                    name="generic", dir_name="gen_dup", gpus=["X"],
                    targets_root=tmp_targets, shaders_root=REPO_ROOT / "provider" / "shaders",
                )

    def test_validate_report_checks_tier_privacy_and_speedup(self):
        ok, errs, _ = vr.validate_report(_make_valid_report("exact"), expected_tier="exact")
        self.assertTrue(ok, errs)

        # Looser report cannot satisfy stricter target
        ok, errs, _ = vr.validate_report(_make_valid_report("approximate"), expected_tier="exact")
        self.assertFalse(ok)
        self.assertTrue(any("looser" in e for e in errs))

        # Stricter report satisfies looser target
        ok, errs, _ = vr.validate_report(_make_valid_report("exact"), expected_tier="inexact")
        self.assertTrue(ok, errs)

        # Path leak rejected
        leaked = _make_valid_report("exact")
        leaked["provider"]["dll"] = "C:\\Users\\alice\\amd_fidelityfx_upscaler_dx12.dll"
        ok, errs, _ = vr.validate_report(leaked)
        self.assertFalse(ok)
        self.assertTrue(any("local path" in e for e in errs))

        # Approximate tier speedup >= 5% enforced when baseline given
        base = _make_valid_report("exact", total_1080=10.0, total_720=5.0)
        too_slow = _make_valid_report("approximate", total_1080=9.7, total_720=4.9)  # 3.0% / 2.0%
        ok, errs, _ = vr.validate_report(too_slow, expected_tier="approximate", baseline=base)
        self.assertFalse(ok)
        self.assertTrue(any(">= 5.0%" in e for e in errs))

        fast_enough = _make_valid_report("approximate", total_1080=9.2, total_720=4.5)  # 8% / 10%
        ok, errs, speedups = vr.validate_report(fast_enough, expected_tier="approximate", baseline=base)
        self.assertTrue(ok, errs)
        self.assertAlmostEqual(speedups["1080p_q"], 8.0, places=3)
        md = vr.format_markdown(fast_enough, speedups)
        self.assertIn("+8.0%", md)
        self.assertIn("14/14 PASS", md)
        self.assertIn("0x1002:0x73ff", md)
        self.assertIn("31.0.21921.1000", md)
        self.assertIn("Windows 11", md)
        self.assertIn("1.9.2602.17", md)
        self.assertIn("report_schema_version 1", md)
        self.assertIn("6161c82", md)
        self.assertIn("| Target | `generic` |", md)
        self.assertIn("8192 MB", md)
        self.assertIn("Suite Hash", md)

    def test_validate_report_requires_schema_version_and_metadata(self):
        ok, errs, _ = vr.validate_report(_make_valid_report("exact"))
        self.assertTrue(ok, errs)

        # report_schema_version must be exactly the integer 1
        for bad in (2, True, "1", None):
            rep = _make_valid_report("exact")
            if bad is None:
                rep.pop("report_schema_version")
            else:
                rep["report_schema_version"] = bad
            ok, errs, _ = vr.validate_report(rep)
            self.assertFalse(ok, f"report_schema_version={bad!r} should fail")
            self.assertTrue(any("report_schema_version" in e for e in errs), errs)

        # Required metadata keys must exist
        required = (
            "git_sha", "release_tag", "target_id", "pci_id", "driver_version",
            "vram_mb", "uma", "stable_power_active", "warmup_frames",
            "measured_frames", "suite_hash",
        )
        for key in required:
            rep = _make_valid_report("exact")
            rep.pop(key)
            ok, errs, _ = vr.validate_report(rep)
            self.assertFalse(ok, f"missing {key} should fail")
            self.assertTrue(any(key in e for e in errs), errs)

        # git_sha / release_tag may be null; empty target_id is rejected
        rep = _make_valid_report("exact")
        rep["git_sha"] = None
        rep["release_tag"] = None
        ok, errs, _ = vr.validate_report(rep)
        self.assertTrue(ok, errs)
        rep["target_id"] = ""
        ok, errs, _ = vr.validate_report(rep)
        self.assertFalse(ok)
        self.assertTrue(any("target_id" in e for e in errs), errs)

        # Type / range checks
        bad_values = (
            ("vram_mb", -1), ("vram_mb", "8192"),
            ("uma", 0), ("stable_power_active", "false"),
            ("warmup_frames", -1), ("warmup_frames", 1.5),
            ("measured_frames", 0), ("measured_frames", True),
        )
        for key, val in bad_values:
            rep = _make_valid_report("exact")
            rep[key] = val
            ok, errs, _ = vr.validate_report(rep)
            self.assertFalse(ok, f"{key}={val!r} should fail")
            self.assertTrue(any(key in e for e in errs), errs)

        # suite_hash must match the canonical case list
        rep = _make_valid_report("exact")
        rep["suite_hash"] = "0" * 64
        ok, errs, _ = vr.validate_report(rep)
        self.assertFalse(ok)
        self.assertTrue(any("suite_hash mismatch" in e for e in errs), errs)

        # Partial cases still recompute suite_hash from the present cases
        rep = _make_valid_report("exact")
        rep["cases"] = rep["cases"][:2]
        rep["suite_hash"] = vr.compute_suite_hash(rep["cases"])
        ok, errs, _ = vr.validate_report(rep, allow_partial_cases=True)
        self.assertTrue(ok, errs)


if __name__ == "__main__":
    unittest.main()
