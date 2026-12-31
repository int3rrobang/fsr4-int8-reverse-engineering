#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-side contract and unit tests for the Vulkan provider backend."""
from __future__ import annotations

import re
import struct
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "provider" / "scripts"
VK_DIR = REPO_ROOT / "provider" / "vk"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_412_lite_dll as lite_bld  # noqa: E402


def _spv_str(text: str) -> list[int]:
    raw = text.encode("utf8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _spv_inst(opcode: int, *operands: int) -> list[int]:
    wc = 1 + len(operands)
    return [(wc << 16) | (opcode & 0xFFFF), *operands]


def _build_minimal_spv(
    *,
    version: int = 0x00010500,  # SPIR-V 1.5
    capabilities: list[int] | None = None,
    extensions: list[str] | None = None,
    entry_interface: list[int] | None = None,
    names: dict[int, str] | None = None,
    bindings: dict[int, int] | None = None,
    sets: dict[int, int] | None = None,
    uniform_vars: list[int] | None = None,
) -> bytes:
    """Assemble a minimal valid SPIR-V module exercising the words parse_spirv reads."""
    words: list[int] = [
        lite_bld.SPIRV_MAGIC,
        version,
        0,     # generator
        100,   # bound
        0,     # schema
    ]
    for cap in (capabilities or [1]):  # Shader = 1
        words.extend(_spv_inst(lite_bld._SPIRV_OP_CAPABILITY, cap))
    for ext in (extensions or []):
        words.extend(_spv_inst(lite_bld._SPIRV_OP_EXTENSION, *_spv_str(ext)))
    # OpEntryPoint GLCompute(5) %1 "main" [interface...]
    words.extend(
        _spv_inst(
            lite_bld._SPIRV_OP_ENTRY_POINT,
            5,
            1,
            *_spv_str("main"),
            *(entry_interface or []),
        )
    )
    for vid, nm in (names or {}).items():
        words.extend(_spv_inst(lite_bld._SPIRV_OP_NAME, vid, *_spv_str(nm)))
    for vid, b in (bindings or {}).items():
        words.extend(_spv_inst(lite_bld._SPIRV_OP_DECORATE, vid, lite_bld._SPIRV_DEC_BINDING, b))
    for vid, s in (sets or {}).items():
        words.extend(_spv_inst(lite_bld._SPIRV_OP_DECORATE, vid, lite_bld._SPIRV_DEC_DESCRIPTOR_SET, s))
    for vid in (uniform_vars or []):
        # OpVariable ResultType(%2) Result(%vid) StorageClass(UniformConstant=0)
        words.extend(
            _spv_inst(
                lite_bld._SPIRV_OP_VARIABLE,
                2,
                vid,
                lite_bld._SPIRV_STORAGE_UNIFORM_CONSTANT,
            )
        )
    return struct.pack(f"<{len(words)}I", *words)


class TestVkSpirvProbing(unittest.TestCase):
    def test_probe_exposure_srv_ae_and_no_ae(self):
        ae_spv = _build_minimal_spv(
            entry_interface=[10],
            names={10: "r_auto_exposure_texture"},
            bindings={10: 17},
            sets={10: 0},
            uniform_vars=[10],
        )
        self.assertEqual(lite_bld.probe_exposure_srv_spv(ae_spv), 17)

        no_ae_spv = _build_minimal_spv(
            entry_interface=[11],
            names={11: "r_input_exposure"},
            bindings={11: 6},
            sets={11: 0},
            uniform_vars=[11],
        )
        self.assertEqual(lite_bld.probe_exposure_srv_spv(no_ae_spv), 6)

    def test_probe_ignores_unused_globals_in_spirv_14_plus(self):
        # Declared as UniformConstant binding 17, but omitted from OpEntryPoint interface
        # (dead global in SPIR-V >= 1.4, as in cs1/2/3 colorspace variants).
        dead_spv = _build_minimal_spv(
            version=0x00010400,
            entry_interface=[],
            names={10: "r_auto_exposure_texture"},
            bindings={10: 17},
            sets={10: 0},
            uniform_vars=[10],
        )
        self.assertIsNone(lite_bld.probe_exposure_srv_spv(dead_spv))

    def test_probe_ignores_non_zero_descriptor_set(self):
        other_set = _build_minimal_spv(
            entry_interface=[10],
            names={10: "r_auto_exposure_texture"},
            bindings={10: 17},
            sets={10: 1},
            uniform_vars=[10],
        )
        self.assertIsNone(lite_bld.probe_exposure_srv_spv(other_set))

    def test_parse_spirv_rejects_malformed_blobs(self):
        for bad in (b"", b"\x00" * 16, b"\x00" * 21, struct.pack("<5I", 0xDEADBEEF, 0, 0, 1, 0)):
            with self.assertRaises(ValueError):
                lite_bld.parse_spirv(bad)
            self.assertIsNone(lite_bld.probe_exposure_srv_spv(bad))

    def test_spirv_manifest_entry_decodes_capabilities_and_extensions(self):
        spv = _build_minimal_spv(
            capabilities=[1, 9, 39],  # Shader, Float16, Int8
            extensions=["SPV_KHR_integer_dot_product"],
        )
        entry = lite_bld.spirv_manifest_entry(spv)
        self.assertEqual(entry["capabilities"], ["Float16", "Int8", "Shader"])
        self.assertEqual(entry["extensions"], ["SPV_KHR_integer_dot_product"])

    def test_spirv_extra_args_binding_shift_and_no_o3(self):
        args = lite_bld.spirv_extra_args()
        self.assertIn("-spirv", args)
        self.assertIn("-fspv-target-env=vulkan1.3", args)
        self.assertIn("-fvk-use-dx-layout", args)
        # Explicit -Oconfig pass list prevents DXC -O3 SPIR-V OOM on ML loops.
        self.assertTrue(any(a.startswith("-Oconfig=") for a in args))
        for forbidden in ("-O3", "-O2", "-O1"):
            self.assertNotIn(forbidden, args)
        # Register-shift contract shared with provider/vk/vk_descriptors.cpp:
        # t -> 0, u -> 32, b -> 64, s -> 80 (all set 0).
        for flag, shift in (
            ("-fvk-t-shift", "0"),
            ("-fvk-u-shift", "32"),
            ("-fvk-b-shift", "64"),
            ("-fvk-s-shift", "80"),
        ):
            idx = args.index(flag)
            self.assertEqual(args[idx + 1 : idx + 3], [shift, "0"])

    def test_spirv_unroll_extra_args_extends_pass_list_without_forbidden_opts(self):
        args = lite_bld.spirv_unroll_extra_args()
        self.assertIn("-spirv", args)
        self.assertIn("-fspv-target-env=vulkan1.3", args)
        self.assertIn("-fvk-use-dx-layout", args)
        oconfig = next(a for a in args if a.startswith("-Oconfig="))
        passes = oconfig[len("-Oconfig=") :].split(",")
        self.assertIn("--loop-unroll", passes)
        self.assertIn("--scalar-replacement=100", passes)
        self.assertIn("--compact-ids", passes)
        self.assertNotIn("--redundancy-elimination", passes)
        for forbidden in ("-O3", "-O2", "-O1"):
            self.assertNotIn(forbidden, args)
        for flag, shift in (
            ("-fvk-t-shift", "0"),
            ("-fvk-u-shift", "32"),
            ("-fvk-b-shift", "64"),
            ("-fvk-s-shift", "80"),
        ):
            idx = args.index(flag)
            self.assertEqual(args[idx + 1 : idx + 3], [shift, "0"])

    def test_should_unroll_spirv_reads_declarative_target_config(self):
        vega_fast = lite_bld.discover_targets()["vega-fast"]
        self.assertEqual(
            vega_fast["spirv_unroll_passes"],
            [
                "FFX_FSR4_PASS_2",
                "FFX_FSR4_PASS_4",
                "FFX_FSR4_PASS_6",
                "FFX_FSR4_PASS_7",
                "FFX_FSR4_PASS_25",
            ],
        )
        self.assertEqual(vega_fast["spirv_unroll_scales"], [1, 2])

        hot_pix = vega_fast["spirv_unroll_passes"]
        for pix in hot_pix:
            self.assertTrue(lite_bld.should_unroll_spirv(("base", pix), vega_fast))
            for scale in (1, 2):
                self.assertTrue(
                    lite_bld.should_unroll_spirv(("var", scale, pix, False), vega_fast)
                )
            self.assertFalse(lite_bld.should_unroll_spirv(("var", 4, pix, False), vega_fast))
        for stem in ("post_lite", "post_lite_k2", "post_lite_k4", "pre_lite_k1", "pre_lite_k2"):
            self.assertFalse(lite_bld.should_unroll_spirv(("color", stem, 0), vega_fast))
        for key in (
            ("base", "FFX_FSR4_PASS_0"),
            ("base", "FFX_FSR4_PASS_1"),
            ("base", "FFX_FSR4_PASS_26"),
            ("base", "FFX_FSR4_SPD_AUTOEXPOSURE_PASS"),
            ("checker", "checker_a", 0),
            ("checker_postb", 0, 0),
            ("checker_guard", 0),
            ("reuse", 0),
            ("cas", "default"),
            ("grid_pre", 1, 0),
            ("grid_posta", 1),
            ("grid_postb", 0),
            ("grid_postb_gg", 0),
            ("grid_postb_lap5", 0),
            ("grid_postb_gg_lap5", 0),
        ):
            self.assertFalse(lite_bld.should_unroll_spirv(key, vega_fast))

        # Targets without spirv_unroll_passes/scales stay on the base args.
        self.assertEqual(lite_bld.discover_targets()["fp32-exact"].get("spirv_unroll_passes", []), [])
        for spec in (None, {}, lite_bld.discover_targets()["fp32-exact"]):
            self.assertFalse(lite_bld.should_unroll_spirv(("base", "FFX_FSR4_PASS_25"), spec))
            self.assertFalse(lite_bld.should_unroll_spirv(("var", 1, "FFX_FSR4_PASS_2", False), spec))

        # A pass list without scales (or vice versa) disables unrolling.
        self.assertFalse(lite_bld.should_unroll_spirv(
            ("base", "FFX_FSR4_PASS_25"), {"spirv_unroll_passes": ["FFX_FSR4_PASS_25"]}))
        self.assertFalse(lite_bld.should_unroll_spirv(
            ("base", "FFX_FSR4_PASS_25"), {"spirv_unroll_scales": [1]}))

        # Scales are honored for base (k=1) and var compiles alike.
        only_k2 = {"spirv_unroll_passes": ["FFX_FSR4_PASS_25"], "spirv_unroll_scales": [2]}
        self.assertFalse(lite_bld.should_unroll_spirv(("base", "FFX_FSR4_PASS_25"), only_k2))
        self.assertFalse(lite_bld.should_unroll_spirv(("var", 1, "FFX_FSR4_PASS_25", False), only_k2))
        self.assertTrue(lite_bld.should_unroll_spirv(("var", 2, "FFX_FSR4_PASS_25", False), only_k2))


class TestNeuralGridJobs(unittest.TestCase):
    def test_generic_grid_jobs_are_generated_and_spirv_safe(self):
        self.assertTrue(lite_bld.neural_grid_enabled_for("generic", False))
        self.assertTrue(lite_bld.neural_grid_enabled_for("vega-fast", True))
        self.assertTrue(lite_bld.neural_grid_enabled_for("fp32-exact", False))
        self.assertFalse(lite_bld.neural_grid_enabled_for("vega-fix", False))

        jobs = lite_bld.grid_compile_jobs(
            Path("gen"), lambda k: [f"-DFULL_K={k}"], [], vega_fast=False
        )
        # 3 classes x 4 PRE colours + 3 POST_A + 4 colours x 4 POST_B variants.
        self.assertEqual(len(jobs), 31)
        keys = {j.key for j in jobs}
        for k in (1, 2, 4):
            for cs in (0, 1, 2, 3):
                self.assertIn(("grid_pre", k, cs), keys)
            self.assertIn(("grid_posta", k), keys)
        for cs in (0, 1, 2, 3):
            for name in ("grid_postb", "grid_postb_gg",
                         "grid_postb_lap5", "grid_postb_gg_lap5"):
                self.assertIn((name, cs), keys)

        for job in jobs:
            self.assertIn("reimpl412_lite", job.src.as_posix())
            self.assertTrue(job.src.is_file(), f"missing grid shader {job.src}")
            # Generic grid must stay on the standard t18 layout, not vega-fast.
            self.assertNotIn("-DVEGA_FAST_HISTORY_MODE=2", job.args)
        # Ghost guard is a compile-time variant; default (no suffix) has both off.
        for job in jobs:
            if job.key[0] == "grid_postb":
                self.assertIn("-DFSR4_GRID_GHOST_GUARD=0", job.args)
                self.assertIn("-DFSR4_GRID_HIST_LAP5=0", job.args)
            elif job.key[0] == "grid_postb_lap5":
                self.assertIn("-DFSR4_GRID_GHOST_GUARD=0", job.args)
                self.assertIn("-DFSR4_GRID_HIST_LAP5=1", job.args)
            elif job.key[0] == "grid_postb_gg":
                self.assertIn("-DFSR4_GRID_GHOST_GUARD=1", job.args)
                self.assertIn("-DFSR4_GRID_HIST_LAP5=0", job.args)
            elif job.key[0] == "grid_postb_gg_lap5":
                self.assertIn("-DFSR4_GRID_GHOST_GUARD=1", job.args)
                self.assertIn("-DFSR4_GRID_HIST_LAP5=1", job.args)

        # SPIR-V rejects half sampled/storage texture declarations; the three
        # generic grid shaders must not use them.
        for name in ("pre_grid05.hlsl", "lite_postpass_a_grid.hlsl",
                     "lite_postpass_b_grid.hlsl"):
            src = (REPO_ROOT / "provider" / "shaders" / "reimpl412_lite" / name).read_text(
                encoding="utf8"
            )
            self.assertNotRegex(src, r"Texture2D<\s*half3\s*>")
            self.assertNotRegex(src, r"RWTexture2D<\s*half4\s*>")
            self.assertNotRegex(src, r"Texture2D<\s*half4\s*>")

    def test_vega_fast_grid_jobs_keep_existing_shader_set(self):
        jobs = lite_bld.grid_compile_jobs(
            Path("gen"), lambda k: [f"-DFULL_K={k}"], [], vega_fast=True
        )
        self.assertEqual(len(jobs), 31)
        for job in jobs:
            self.assertIn("targets/vega_fast", job.src.as_posix())

    def test_fp32_exact_grid_jobs_and_spirv_safe_shaders(self):
        jobs = lite_bld.grid_compile_jobs(
            Path("gen"), lambda k: [f"-DFULL_K={k}"], [], vega_fast=False,
            target="fp32-exact",
        )
        self.assertEqual(len(jobs), 31)
        keys = {j.key for j in jobs}
        for k in (1, 2, 4):
            for cs in (0, 1, 2, 3):
                self.assertIn(("grid_pre", k, cs), keys)
            self.assertIn(("grid_posta", k), keys)
        for cs in (0, 1, 2, 3):
            for name in ("grid_postb", "grid_postb_gg",
                         "grid_postb_lap5", "grid_postb_gg_lap5"):
                self.assertIn((name, cs), keys)

        for job in jobs:
            src = job.src.as_posix()
            if job.key[0] == "grid_pre":
                self.assertIn("targets/fp32_exact/pre_grid05_vega.hlsl", src)
            elif job.key[0] == "grid_posta":
                self.assertIn("targets/fp32_exact/lite_postpass_a_grid_vega.hlsl", src)
            else:
                self.assertIn("reimpl412_lite/lite_postpass_b_grid.hlsl", src)
            self.assertTrue(job.src.is_file(), f"missing grid shader {job.src}")
            self.assertNotIn("-DVEGA_FAST_HISTORY_MODE=2", job.args)
        for name in ("pre_grid05_vega.hlsl", "lite_postpass_a_grid_vega.hlsl"):
            src = (REPO_ROOT / "provider" / "shaders" / "targets" / "fp32_exact" / name).read_text(
                encoding="utf8"
            )
            self.assertNotRegex(src, r"Texture2D<\s*half3\s*>")
            self.assertNotRegex(src, r"RWTexture2D<\s*half4\s*>")
            self.assertNotRegex(src, r"Texture2D<\s*half4\s*>")


class TestVkBackendContracts(unittest.TestCase):
    def test_fp32_exact_is_enabled_for_vk_and_spirv_safe_shader(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "ci-build.yml").read_text(encoding="utf8")
        self.assertIn('("generic", "fp32-exact", "vega-fast")', workflow)
        postpass = (
            REPO_ROOT / "provider" / "shaders" / "targets" / "fp32_exact" / "lite_postpass_vega.hlsl"
        ).read_text(encoding="utf8")
        # DXC rejects Texture2D<half3> for SPIR-V; the reprojected SRV must be float3.
        self.assertNotRegex(postpass, r"Texture2D<\s*half3\s*>")
        self.assertRegex(postpass, r"Texture2D<float3>\s+r_reprojected_color\b")

    def test_vk_frame_logs_checker_guard_when_enabled(self):
        src = (VK_DIR / "vk_frame.cpp").read_text(encoding="utf8")
        self.assertRegex(
            src,
            r"if\s*\(\s*checkerAdaptLog_\s*\)\s*\n\s*fprintf\(stderr,\s*"
            r'"\[checker-guard\] f=%u mean=%\.5f frac=%\.4f max=%\.4f full=%d\\n",\s*\n'
            r"\s*checkerFrame_,\s*v\[0\],\s*v\[1\],\s*v\[2\],\s*guardFull\s*\?\s*1\s*:\s*0\s*\);",
        )

    def test_vk_def_exports_match_abi_contract(self):
        lite_def = (VK_DIR / "ffx411_vk.def").read_text(encoding="utf8")
        full_def = (VK_DIR / "ffx411_vk_full.def").read_text(encoding="utf8")
        # No LIBRARY directive so amd_fidelityfx_vk.dll alias copy stays clean.
        self.assertNotRegex(lite_def, r"(?mi)^\s*LIBRARY\b")
        self.assertNotRegex(full_def, r"(?mi)^\s*LIBRARY\b")

        core = [
            "ffxConfigure @1",
            "ffxCreateContext @2",
            "ffxDestroyContext @3",
            "ffxDispatch @4",
            "ffxQuery @5",
        ]
        for sym in core:
            self.assertIn(sym, lite_def)
            self.assertIn(sym, full_def)
        self.assertIn("OptiPluginInit @6", lite_def)
        self.assertNotIn("OptiPluginInit", full_def)

    def test_vendored_vulkan_headers_and_dynamic_loader_cmake(self):
        for hdr in ("vulkan/vulkan.h", "vulkan/vulkan_core.h", "vulkan/vk_platform.h"):
            self.assertTrue((VK_DIR / "third_party" / hdr).is_file(), f"missing vendored {hdr}")

        cmake_txt = (VK_DIR / "CMakeLists.txt").read_text(encoding="utf8")
        for target in ("fsr411_ffx_vk", "ffx_vk_smoke", "ffx_vk_oracle"):
            self.assertIn(target, cmake_txt)
        # Dynamic VK_NO_PROTOTYPES loader: must never link vulkan-1/d3d12/dxgi.
        self.assertIsNone(re.search(r"target_link_libraries\s*\([^)]*(vulkan-1|d3d12|dxgi)", cmake_txt, re.I))

    def test_build_scripts_reject_vk_tools_under_dx12_backend(self):
        for script in ("build_411_dll.py", "build_412_lite_dll.py"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / script),
                    "--backend", "dx12",
                    "--vk-smoke",
                    "--dxc", "dummy_dxc",
                    "--cmake", "dummy_cmake",
                    "--dll", "nonexistent.dll",
                    "--ffx-sdk-root", ".",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2, f"{script} should fail closed: {proc.stdout}\n{proc.stderr}")
            self.assertIn("--backend vk", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
